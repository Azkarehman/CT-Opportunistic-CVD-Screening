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
from sklearn.preprocessing import RobustScaler 
from sklearn.model_selection import train_test_split
from torchvision.transforms import Resize
from fastai.vision.all import *
from torch.nn import L1Loss
from fastai.callback.wandb import WandbCallback

LABEL_COLUMNS = ["glucose_updated"
                 # "cholesterol_updated"
              ]

DATASET_PATH = '<PROJECT_ROOT>/CT/data.csv'
MODEL_DIRECTORY = './models'

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

def nifti_to_6channel_tensor(path, size):
    """
    Converts a NIfTI file to a 6-channel tensor.

    :param path: Path to the NIfTI file
    :param size: Size to resize the images to
    :return: A 6-channel tensor
    """
    size = (6, size,size) 

    
    nifti_data = nib.load(str(path)).get_fdata()

    # Apply windowing
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)

    # Transpose the axes
    array_data = np.transpose(nifti_data, (2, 0, 1))

    # Convert to torch tensor
    tensor = torch.tensor(array_data.astype('float32'))

    # Resize the tensor using F.interpolate
    resized_tensor = F.interpolate(
        tensor.unsqueeze(0).unsqueeze(0),  # Add batch and channel dimensions
        size=size,
        mode='trilinear',  # Use trilinear interpolation for 3D data
        align_corners=False
    )

    # Remove extra dimensions
    resized_tensor = resized_tensor.squeeze()

    return resized_tensor

def train(model_name, size):
    """
    Trains a model on the specified dataset.

    :param model_name: Name of the model to train
    :param size: Size of the images
    """
    print(size)
    def get_x(r): return Path(r['nii_converted_path'])

    def get_y(r): return r[LABEL_COLUMNS].astype(float).values

    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    # scaler =  RobustScaler()
    # df[LABEL_COLUMNS] = scaler.fit_transform(df[LABEL_COLUMNS])
    # datablock = DataBlock(
    # blocks=(TransformBlock(type_tfms=lambda path: nifti_to_6channel_tensor(path, size)), 
    #             RegressionBlock(n_out=len(LABEL_COLUMNS))),
    #     get_x=get_x, 
    #     get_y=get_y,
    #     splitter=RandomSplitter(valid_pct=0.1, seed=SEED),
    #     batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    # )
    
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = valid_df.index  # indices of the validation set
    scaler = RobustScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])

    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]

    datablock = DataBlock(
        blocks=(TransformBlock(type_tfms=lambda path: nifti_to_6channel_tensor(path, size)), 
                RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=get_x, 
        get_y=get_y,
        splitter=IndexSplitter(valid_idx),  # Use the indices for the validation set
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )
    dls = datablock.dataloaders(df, bs=8)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")

    directory_name = f"{MODEL_DIRECTORY}/{model_name}_{size}_{current_time}"
    # os.makedirs(directory_name, exist_ok=True)
    weights=f"_onelabelnew_glucose_{model_name}_{current_time}"
    wandb.init(name=f"{model_name}_glucose_run",project='onelabel')
    callbacks = [
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=os.path.join(weights)),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.05, patience=10)
    ]

    model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS), n_in=6)
    learn = Learner(dls, model, loss_func=MSELossFlat(), metrics=[mse, rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    learn.lr_find(start_lr=1e-9, end_lr=1e-3)
    learn.fine_tune(40, freeze_epochs=4)

def main():
    parser = argparse.ArgumentParser(description='Train a model on CT scan data.')
    parser.add_argument('model_name', type=str, help='Model name, e.g., "resnet101"')
    parser.add_argument('size', type=int, help='Image size, e.g., 224')
    args = parser.parse_args()
    train(args.model_name, args.size)

if __name__ == '__main__':
    main()
