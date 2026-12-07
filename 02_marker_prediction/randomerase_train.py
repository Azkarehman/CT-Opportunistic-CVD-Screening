#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.environ["CUDA_VISIBLE_DEVICES"]="7"
import os
import argparse
import pandas as pd
import numpy as np
import datetime as dt
import torch
import nibabel as nib
import datetime
import wandb
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from torchvision.transforms import Resize
from fastai.vision.all import *
from torch.nn import L1Loss
from fastai.callback.wandb import WandbCallback

LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]

DATASET_PATH = '<PROJECT_ROOT>/CT/data.csv'
MODEL_DIRECTORY = './models'

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

def nifti_to_6channel_tensor_with_consistent_random_erase(row, size, valid_idx, erase_prob=0.5, scale=(0.02, 0.3), ratio=(0.3, 3.3)):
    path, seg_path = row['nii_converted_path'], row['nii_seg_path']
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))

    seg_data = nib.load(str(seg_path)).get_fdata()
    # seg_data = (seg_data - seg_data.min()) / (seg_data.max() - seg_data.min())
    array_seg_data = np.transpose(seg_data, (2, 0, 1))
    is_valid_index = row.name in valid_idx
    tensor = torch.tensor(array_data.astype('float32'))
    if not is_valid_index and random.uniform(0, 1) < erase_prob:
        C, H, W = tensor.shape
        area = H * W

        for attempt in range(100):
            target_area = random.uniform(*scale) * area
            aspect_ratio = random.uniform(*ratio)

            h = int(round(np.sqrt(target_area * aspect_ratio)))
            w = int(round(np.sqrt(target_area / aspect_ratio)))

            if w < W and h < H:
                top = random.randint(0, H - h)
                left = random.randint(0, W - w)
                mask = torch.zeros((h, w))
                tensor[:, top:top + h, left:left + w] = mask
                break
    seg_data  = (seg_data  - seg_data.min()) / 4
    array_seg_data = np.transpose(seg_data, (2, 0, 1))
    combined_data = np.concatenate((array_data, array_seg_data), axis=0)
    tensor = torch.tensor(combined_data.astype('float32'))
    return tensor
    # return tensor

def custom_transform(row, size, valid_idx):
    return nifti_to_6channel_tensor_with_consistent_random_erase(row, size, valid_idx)

def train(model_name, size):
    """
    Trains a model on the specified dataset.

    :param model_name: Name of the model to train
    :param size: Size of the images
    """


    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = set(valid_df.index)

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]


    datablock = DataBlock(
        blocks=(TransformBlock(type_tfms=lambda row: custom_transform(row, size, valid_idx)), 
                RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=lambda r: r,
        get_y=lambda r: r[LABEL_COLUMNS].astype(float).values,
        splitter=IndexSplitter(valid_idx),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )

    dls = datablock.dataloaders(df, bs=16)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")

    directory_name = f"{MODEL_DIRECTORY}/{model_name}_{size}_{current_time}"
    # os.makedirs(directory_name, exist_ok=True)
    weights=f"{model_name}_{size}_randomerased12_{current_time}_best_model"
    wandb.init(name=f"{model_name}_{size}_run",project="randomerased")
    callbacks = [
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=os.path.join(weights)),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=10)
    ]

    model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS), n_in=12)
    learn = Learner(dls, model, loss_func=MSELossFlat(), metrics=[mse, rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    learn.lr_find(start_lr=1e-7, end_lr=1e-2)
    learn.fine_tune(400, freeze_epochs=5)

def main():
    parser = argparse.ArgumentParser(description='Train a model on CT scan data.')
    parser.add_argument('model_name', type=str, help='Model name, e.g., "resnet101"')
    parser.add_argument('size', type=int, help='Image size, e.g., 224')
    args = parser.parse_args()
    train(args.model_name, args.size)

if __name__ == '__main__':
    main()
