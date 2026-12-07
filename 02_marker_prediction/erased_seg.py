#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.environ["CUDA_VISIBLE_DEVICES"]="8"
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
from torchvision.transforms import Resize
from fastai.vision.all import *
from fastai.callback.wandb import WandbCallback
from fastai.data.transforms import FuncSplitter
from fastai.data.block import TransformBlock
from sklearn.model_selection import train_test_split
import joblib

LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
DATASET_PATH = '<PROJECT_ROOT>/CT/for_train.csv'
MODEL_DIRECTORY = './models'

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

def nifti_to_6channel_tensor_seg(row, size,is_valid_index):
    path, seg_path = row['nii_converted_path'], row['nii_seg_path']
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))

    seg_data = nib.load(str(seg_path)).get_fdata()
    # seg_data = (seg_data - seg_data.min()) / (seg_data.max() - seg_data.min())
    array_seg_data = np.transpose(seg_data, (2, 0, 1))

    if not is_valid_index and random.random() < 0.5: 
        chosen_label = random.choice([1, 2, 3, 4])
        label_mask = (array_seg_data == chosen_label).astype(np.float32)
        array_data = array_data * label_mask
        
    if not is_valid_index and random.random() < 0.5: 
        chosen_label = random.choice([1, 2, 3, 4])
        label_mask = (array_seg_data == chosen_label).astype(np.float32)
        inverted_label_mask = 1 - label_mask  
        array_data = array_data * inverted_label_mask
    # seg_data  = (seg_data  - seg_data.min()) / 4
    # array_seg_data = np.transpose(seg_data, (2, 0, 1))
    # combined_data = np.concatenate((array_data, array_seg_data), axis=0)
    tensor = torch.tensor(array_data .astype('float32'))
    return tensor
    # tensor = torch.tensor(array_data.astype('float32'))
    # return tensor

def custom_transform(row, size, valid_idx):
    is_valid_index = row.name in valid_idx
    return nifti_to_6channel_tensor_seg(row, size, is_valid_index)

def train(model_name, size):
    """
    Trains a model on the specified dataset.

    :param model_name: Name of the model to train
    :param size: Size of the images
    """

    def get_y(r): return r[LABEL_COLUMNS].astype(float).values



    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = set(valid_df.index)

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    joblib.dump(scaler, 'scaler_new.gz')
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

    dls = datablock.dataloaders(df, bs=32,num_workers=24)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")

    directory_name = f"{MODEL_DIRECTORY}/{model_name}_{size}_{current_time}"
    weights=f"{model_name}_{size}_erasedseg_{current_time}_best_model"
    # wandb.init(name=f"{model_name}_erased12_run",project="erasedseg")
    callbacks = [
        # WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=weights),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=10)
    ]

    model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS), n_in=6)
    learn = Learner(dls, model, loss_func=MSELossFlat(), metrics=[mse, rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    learn.lr_find(start_lr=1e-7, end_lr=1e-2)
    learn.fine_tune(60, freeze_epochs=5)

def main():
    parser = argparse.ArgumentParser(description='Train a model on CT scan data.')
    parser.add_argument('model_name', type=str, help='Model name, e.g., "resnet101"')
    parser.add_argument('size', type=int, help='Image size, e.g., 224')
    args = parser.parse_args()
    train(args.model_name, args.size)

if __name__ == '__main__':
    main()
