import os
os.environ["CUDA_VISIBLE_DEVICES"]="9"
import os
import argparse
from torch.utils.data import Sampler
import numpy as np
import math
import pandas as pd
import numpy as np
import datetime as dt
import torch
import nibabel as nib
import datetime
import wandb
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import Resize
from fastai.vision.all import *
from fastai.callback.wandb import WandbCallback
from fastai.data.transforms import FuncSplitter
from fastai.data.block import TransformBlock
from sklearn.model_selection import train_test_split
import joblib
from lifelines.utils import concordance_index
from fastai.metrics import Metric
from fastai.metrics import AccumMetric
import numpy as np
from sksurv.metrics import concordance_index_censored
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import math
from torch.utils.data.sampler import Sampler

import numpy as np
from torch.utils.data import Sampler

class CustomSampler(Sampler):
    def __init__(self, event_indices, non_event_indices, batch_size, event_per_batch):
        """
        Custom sampler for creating batches with a specific number of event and non-event samples.
        Parameters:
        - event_indices: Indices of the event samples.
        - non_event_indices: Indices of the non-event samples.
        - batch_size: Total size of each batch.
        - event_per_batch: Number of event samples to include in each batch.
        """
        self.event_indices = np.array(event_indices)
        self.non_event_indices = np.array(non_event_indices)
        self.batch_size = batch_size
        self.event_per_batch = event_per_batch
        self.non_event_per_batch = batch_size - event_per_batch
        np.random.shuffle(self.event_indices)
        np.random.shuffle(self.non_event_indices)
        self.num_batches = max(len(self.event_indices) // self.event_per_batch, len(self.non_event_indices) // self.non_event_per_batch)

    def __iter__(self):
        # Generate batches
        for batch_idx in range(self.num_batches):
            start_event = batch_idx * self.event_per_batch
            end_event = start_event + self.event_per_batch
            start_non_event = batch_idx * self.non_event_per_batch
            end_non_event = start_non_event + self.non_event_per_batch
            batch_indices = np.concatenate([
                self.event_indices[start_event:end_event],
                self.non_event_indices[start_non_event:end_non_event]
            ])
            np.random.shuffle(batch_indices)
            print(f"Batch {batch_idx}: Event indices range {start_event} to {end_event}, Non-event indices range {start_non_event} to {end_non_event}")
            yield from batch_indices.tolist()

    def __len__(self):
        return self.num_batches * self.batch_size


def c_index(preds, targets):
    pred,(times, events) = extract_times_events(preds, targets)
    if not isinstance(times, np.ndarray):
        times = times.numpy()
    if not isinstance(events, np.ndarray):
        events = events.numpy()
    if not isinstance(preds, np.ndarray):
        preds = preds.numpy()

    return concordance_index_censored(events == 1, times, pred)[0]
def extract_times_events(pred, yb):
   
    times = yb[:, -2]  
    events = yb[:, -1]
    risk=pred[:,0]
    return risk, (times, events)
concordance_index_metric = AccumMetric(func=c_index, 
                                       to_np=True,  
                                       activation=None, 
                                       flatten=False, 
                                       invert_arg=False, 
                                       )

            
class CorrectAverageLossCallback(Callback):
    def before_fit(self):
        self.learn.total_loss = 0.
        self.learn.total_batches = 0

    def after_batch(self):
        self.learn.total_loss += self.learn.loss.detach().item()
        self.learn.total_batches += 1

    def after_epoch(self):
        if self.learn.total_batches > 0:
            self.learn.avg_loss = self.learn.total_loss / self.learn.total_batches
        else:
            self.learn.avg_loss = None

        self.learn.total_loss = 0.
        self.learn.total_batches = 0

class CombinedLoss(nn.Module):
    def __init__(self, device, mse_weight=0.7, nll_weight=0.3, eps=1e-7):
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.nll_weight = nll_weight
        self.device = device
        self.eps = eps  # Epsilon value for numerical stability in Cox PH loss
        self.mse_loss = MSELossFlat()

    def forward(self, outputs, targets):
        risk_pred = outputs[:, 0]
        mse_preds = outputs[:, 1:12]
        
        y_reg = targets[:, :-2]
        time = targets[:, -2].unsqueeze(-1)
        event = targets[:, -1].unsqueeze(-1)
        
        sorted_idx = time.squeeze(-1).sort(descending=True)[1]
        sorted_events = event.squeeze(-1)[sorted_idx]
        sorted_risk_pred = risk_pred[sorted_idx]
        cox_loss = cox_ph_loss_sorted(sorted_risk_pred, sorted_events, self.eps)
        if torch.isnan(cox_loss):
            cox_loss = 1
        mse_loss_value =self.mse_loss(mse_preds, y_reg)
        combined_loss = self.nll_weight * cox_loss + self.mse_weight * mse_loss_value
        return combined_loss

def cox_ph_loss_sorted(log_h: Tensor, events: Tensor, eps: float = 1e-7) -> Tensor:

    if events.dtype is torch.bool:
        events = events.float()
    events = events.view(-1)
    log_h = log_h.view(-1)
    gamma = log_h.max()
    log_cumsum_h = log_h.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)
    return - log_h.sub(log_cumsum_h).mul(events).sum().div(events.sum())

def cox_ph_loss(log_h: Tensor, durations: Tensor, events: Tensor, eps: float = 1e-7) -> Tensor:

    idx = durations.sort(descending=True)[1]
    events = events[idx]
    log_h = log_h[idx]
    return cox_ph_loss_sorted(log_h, events, eps)


LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi","is_valid"]
label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/oversampled_deepsurv.csv"
MODEL_DIRECTORY = './models'

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

def nifti_to_6channel_tensor_seg(row, size,is_valid_index):
    path, seg_path = row.nii_converted_path, row.nii_seg_path
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))

    seg_data = nib.load(str(seg_path)).get_fdata()
    array_seg_data = np.transpose(seg_data, (2, 0, 1))

    # if not is_valid_index and random.random() < 0.5: 
    #     chosen_label = random.choice([1, 2, 3, 4])
    #     label_mask = (array_seg_data == chosen_label).astype(np.float32)
    #     array_data = array_data * label_mask
        
    if not is_valid_index and random.random() < 0.5: 
        chosen_label = random.choice([1, 2, 3, 4])
        label_mask = (array_seg_data == chosen_label).astype(np.float32)
        inverted_label_mask = 1 - label_mask  
        array_data = array_data * inverted_label_mask
    tensor = torch.tensor(array_data .astype('float32'))
    return tensor
def custom_transform(row, size):
    is_valid_index = row.is_valid
    return nifti_to_6channel_tensor_seg(row, size, is_valid_index)

# def train(model_name, size):
size=512
bs=64
model_name='efficientnet_b3'
DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train_oversampled.csv"
DATASET_PATH2 = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_valid_oversampled.csv"
MODEL_DIRECTORY = './models'

train_df = pd.read_csv(DATASET_PATH)
valid_df = pd.read_csv(DATASET_PATH2)
for column in label_columns:
    train_df[column] = train_df[column].fillna(train_df[column].mean())
    
    
for column in label_columns:
    valid_df[column] = valid_df[column].fillna(valid_df[column].mean())
# valid_idx = set(valid_df.index)

scaler = StandardScaler()
train_df[label_columns] = scaler.fit_transform(train_df[label_columns])

valid_df[label_columns] = scaler.transform(valid_df[label_columns])
train_df['is_valid'] = False 
valid_df["is_valid"]=True



df = pd.concat([train_df, valid_df], ignore_index=True)
valid_idx = df.index[df['is_valid'] == True].tolist()
def get_y(r):
    y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
    time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
    event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
    return torch.cat((y_reg, time, event))

datablock = DataBlock(
    blocks=(TransformBlock(type_tfms=lambda row: custom_transform(row, size)), 
            RegressionBlock(n_out=len(LABEL_COLUMNS) + 2)),
    get_x=lambda r: r,
    get_y=get_y,
    splitter=IndexSplitter(valid_idx),
    batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
)

# dsets_train = datablock.datasets(train_df)
# dsets_val = datablock.datasets(valid_df)

# is_event = train_df['event'] == 1
# train_event_indices = is_event[is_event].index.tolist()
# train_non_event_indices = is_event[~is_event].index.tolist()

# valid_event_indices = valid_df[valid_df['event'] == 1].index.tolist()
# valid_non_event_indices = valid_df[valid_df['event'] == 0].index.tolist()
# event_per_batch=8
# train_sampler = CustomSampler(train_event_indices, train_non_event_indices, batch_size=bs, event_per_batch=event_per_batch)
# valid_sampler = CustomSampler(valid_event_indices, valid_non_event_indices, batch_size=bs, event_per_batch=event_per_batch)

# # Create DataLoader instances
# train_dl = DataLoader(dsets_train, batch_size=bs, sampler=train_sampler, shuffle=False, drop_last=True,num_workers=25)
# valid_dl = DataLoader(dsets_val, batch_size=bs, sampler=valid_sampler, shuffle=False, drop_last=True,num_workers=25)

# 
dls = datablock.dataloaders(df,bs=72,num_workers=24,shuffle=False)

current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
weights=f"2checkingwithfastaidl"
wandb.init(name=f"2checkingwithfastaidl",project="deepsurv")
callbacks = [
    WandbCallback(log='all', log_preds=False, log_model=True),
    SaveModelCallback(monitor='valid_loss', fname=weights),
    EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=20),

]
device='cuda'
custom_loss_func = CombinedLoss(device)
model, meta = create_timm_model(model_name, n_out=len(label_columns)+2, n_in=6)
learn = Learner(dls, model, loss_func=custom_loss_func , metrics=[concordance_index_metric,mse], cbs=callbacks)
learn.to_channelslast()
learn.cuda()
learn.lr_find(start_lr=1e-7, end_lr=1e-2)
learn.fine_tune(100, freeze_epochs=5)

# def check_event_distribution(dataloader, label_index=-1):
#     for i, (_, targets) in enumerate(dataloader):
#         events = targets[:, label_index]  # Assuming the event label is the last in your target tensor
#         num_events = torch.sum(events == 1).item()  # Count event==1
#         batch_size = len(events)
#         event_percentage = (num_events / batch_size) * 100
#         # if event_percentage==0.0:
#         print(f"Batch {i+1}: Event Percentage = {event_percentage:.2f}% (Events: {num_events}, Batch size: {batch_size})")

# # Check event distribution in training DataLoader
# print("Training DataLoader Event Distribution:")
# check_event_distribution(train_dl)

# # Check event distribution in validation DataLoader
# print("\nValidation DataLoader Event Distribution:")
# check_event_distribution(valid_dl)
# def check_sampler(dataloader):
#     # Iterate over the DataLoader
#     for i, (inputs, targets) in enumerate(dataloader):
#         # Assume targets are directly the event labels
#         # Convert targets to numpy array if not already
#         # print(targets)
#         # event_labels = targets.numpy() if not isinstance(targets, list) else targets
#         event_labels=targets[:,-1]
#         event_count = (event_labels == 1).sum()
#         non_event_count = (event_labels == 0).sum()
#         if event_count==0:
            
#             print(f"Batch {i}: {event_count} event samples, {non_event_count} non-event samples. Requirements met.")


# # # Example usage with the train DataLoader and DataFrame
# check_sampler(dls.train)
# check_sampler(dls.valid)
