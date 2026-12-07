
# os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["WANDB_API_KEY"]="52e737ea9746c53a8c265d89a437a79eece3001d"
import torch
import numpy as np
import pandas as pd
import random
import math
from fastai.vision.all import *
from fastai.metrics import AccumMetric
from lifelines.utils import concordance_index
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from timm import create_model
import torch.nn as nn

from fastai.metrics import Metric
from torch.optim import AdamW
from functools import partial
from fastai.learner import Learner
from fastai.callback.core import OptimWrapper
import nibabel as nib
import datetime as dt
import wandb
from fastai.callback.wandb import WandbCallback
wandb.require("core")
from model import *  # <-- use joint probability model
from fastai.metrics import Metric
from lifelines.utils import concordance_index
from loss import *
from dataset import *





def cumulative_incidence(preds):
    """Compute cumulative incidence from DeepHit outputs."""
    return torch.cumsum(preds, dim=1)

def time_dependent_c_index(preds, times, events):
    preds = cumulative_incidence(preds).detach().cpu().numpy()
    times = times.detach().cpu().numpy()
    events = events.detach().cpu().numpy()
    
    n = len(times)
    num_concordant = 0
    num_comparable = 0
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (times[i] < times[j] and events[i] == 1) or (times[j] < times[i] and events[j] == 1):
                num_comparable += 1
                ti = int(min(times[i], preds.shape[1]-1))
                tj = int(min(times[j], preds.shape[1]-1))
                risk_i = preds[i, ti]
                risk_j = preds[j, tj]
                
                if times[i] < times[j] and risk_i > risk_j:
                    num_concordant += 1
                elif times[j] < times[i] and risk_j > risk_i:
                    num_concordant += 1

    if num_comparable == 0:
        return 0.5
    return num_concordant / num_comparable

# ----------- Custom Dataset -----------

class CustomDataset(Dataset):
    def __init__(self, df, label_columns, size):
        self.df = df
        self.label_columns = label_columns
        self.size = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = self.nifti_to_6channel(row)
        y = self.get_y(row)
        return x, y

    def nifti_to_6channel(self, row):
        path, seg_path = row['nii_converted_path'], row['nii_seg_path']
        nifti_data = nib.load(str(path)).get_fdata()
        window_min, window_max = -200, 200
        nifti_data = np.clip(nifti_data, window_min, window_max)
        nifti_data = (nifti_data - window_min) / (window_max - window_min)
        array_data = np.transpose(nifti_data, (2, 0, 1))
        tensor = torch.tensor(array_data.astype('float32'))
        return tensor

    def get_y(self, row):
        y_reg = torch.tensor(row[self.label_columns].astype(float).values, dtype=torch.float)
        time_bin = torch.tensor([row['time_bin']], dtype=torch.float)
        event = torch.tensor([row['event']], dtype=torch.float)
        return torch.cat((y_reg, time_bin, event))

# ----------- Evaluation Function -----------

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            all_preds.append(preds.cpu())
            all_targets.append(yb.cpu())
    return torch.cat(all_targets), torch.cat(all_preds)

def main():
    ## Paths
    model_path = '<PROJECT_ROOT>/CT/fastai/deephit/models/experiment1'   # <<< Change this
    model_name = 'efficientnet_b3'             # <<< Change if needed
    test_csv = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox.csv"        # <<< Change this
    output_csv = 'predicted_output_experiment1.csv'         # <<< Change this
    size = 512
    num_bins = 26  # <<< Your setting
    BIN_SIZE_YEARS = 0.5   # 6 months
    MAX_TIME_YEARS = 13
    NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))



    LABEL_COLUMNS = ["STDY_AGE", "SEX"]

    ## Prepare data
    df_test = pd.read_csv(test_csv)
    df_test['time_bin'] = np.floor(df_test['time_years'] / BIN_SIZE_YEARS).astype(int)
    df_test ['time_bin'] = df_test['time_bin'].clip(0, num_bins-1)
    for column in LABEL_COLUMNS:
        df_test[column] = df_test[column].fillna(df_test[column].mean())
    dataset_test = CustomDataset(df_test, LABEL_COLUMNS, size)
    dataloader_test = DataLoader(dataset_test, batch_size=1, shuffle=False)
    dls = DataLoaders(dataloader_test, dataloader_test)

    ## Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = create_timm_model(model_name, n_out=num_bins, n_in=6, pretrained=False)
    learn = Learner(dls, model,loss_func=MSELossFlat())  # dummy dls just for loading
    # learn = Learner(None, model)
    learn.load(model_path)
    model = learn.model.to(device)

    ## Inference
    y_true, y_pred = evaluate_model(model, dataloader_test, device)
    
    ## Processing predictions
    y_times = y_true[:, -2]  # binned times
    y_events = y_true[:, -1]
    pred_cumulative = cumulative_incidence(torch.softmax(y_pred, dim=1))
    
    # --- C-Index (normal)
    pred_final_risk = pred_cumulative[:, -1]  # last bin cumulative
    c_index_normal = concordance_index(y_times.numpy(), pred_final_risk.numpy(), y_events.numpy())
    print(f"C-Index (normal): {c_index_normal:.4f}")

    # --- Time-Dependent C-Index
    c_index_td = time_dependent_c_index(y_pred, y_times, y_events)
    print(f"Time-Dependent C-Index: {c_index_td:.4f}")

    ## Save predictions
    preds_np = pred_cumulative.numpy()
    df_preds = pd.DataFrame(preds_np, columns=[f"bin_{i}" for i in range(num_bins)])
    df_preds['true_time_bin'] = y_times.numpy()
    df_preds['event'] = y_events.numpy()

    output_path = os.path.join('./', output_csv)
    df_preds.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")

    ## Cleanup
    del model
    del learn
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()
