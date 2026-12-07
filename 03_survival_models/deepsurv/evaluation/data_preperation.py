import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from fastai.vision.all import DataBlock, TransformBlock, RegressionBlock, RandomSplitter, aug_transforms, IndexSplitter
import nibabel as nib
import glob
from statistics import median
from fastai.vision.all import *
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from pathlib import Path
import joblib
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

DATASET_PATH =  "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox.csv"
# DATASET_PATH ='<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/merged_oversampled_data.csv'
# DATASET_PATH =  "<PROJECT_ROOT>/CT/val_deepsurv.csv"
# LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
#                  "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
#                  "gfr_updated", "bmi"]

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib

LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi","Muscle HU Mean","Muscle CSA (cm^2) Mean", 
                 "SAT HU Mean", "SAT CSA (cm^2) Mean", "VAT HU Mean", "VAT CSA (cm^2) Mean"]
label_columns = LABEL_COLUMNS
size = 512

class CustomDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = get_x(row)  
        y = get_y(row) 
        return x, y

def get_x(r):
    return nifti_to_6channel(r, size)

def get_y(r):
    y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
    time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
    event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
    return torch.cat((y_reg, time, event))

def nifti_to_6channel(row, size):
    path, seg_path = row['nii_converted_path'], row['nii_seg_path']
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))
    tensor = torch.tensor(array_data.astype('float32'))
    return tensor

def prepare_data(bs=8):
    scaler = []
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())
    print("Initial PAT_IDs:", df.PAT_ID[:10])

    dataset = CustomDataset(df)
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=False)

    return df, scaler, dataloader




