#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.environ["CUDA_VISIBLE_DEVICES"]="9"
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
from sklearn.model_selection import train_test_split

LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
DATASET_PATH = '<PROJECT_ROOT>/CT/data.csv'
MODEL_DIRECTORY = './models'

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

def nifti_to_6channel_tensor_seg(row, size):
    """
    converts a NIfTI file to a 6-channel tensor.

    :param path: Path to the NIfTI file
    :param size: Size to resize the images to
    :return: A 6-channel tensor
    """
    
    path,seg_path=row['nii_converted_path'], row['nii_seg_path']

    
    seg_data = nib.load(str(seg_path)).get_fdata()
    seg_data  = (seg_data  - seg_data.min()) /4 #divide by single number
    array_seg_data = np.transpose(seg_data, (2, 0, 1))

    # tensor = Resize(size)(torch.tensor(array_seg_data.astype('float32')))

    return array_seg_data

def train(model_name, size):
    """
    Trains a model on the specified dataset.

    :param model_name: Name of the model to train
    :param size: Size of the images
    """

    def get_y(r): return r[LABEL_COLUMNS].astype(float).values



#     df = pd.read_csv(DATASET_PATH)
#     for column in LABEL_COLUMNS:
#         df[column] = df[column].fillna(df[column].mean())

#     scaler = StandardScaler()
#     df[LABEL_COLUMNS] = scaler.fit_transform(df[LABEL_COLUMNS])
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = valid_df.index  # indices of the validation set
    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])

    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    # Update the df with the scaled values for validation
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]
    
    datablock = DataBlock(
    blocks=(TransformBlock(type_tfms=lambda row: nifti_to_6channel_tensor_seg(row, size)), 
            RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=lambda r: r,
        get_y=lambda r: r[LABEL_COLUMNS].astype(float).values,
        splitter=IndexSplitter(valid_idx),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )
    
    dls = datablock.dataloaders(df, bs=64)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")

    directory_name = f"{MODEL_DIRECTORY}/{model_name}_{size}_{current_time}"
    weights=f"{model_name}_{size}_segonly_{current_time}_best_model"
    wandb.init(name=f"{model_name}_{size}_run",project="seg_only")
    callbacks = [
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=os.path.join(weights)),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=15)
    ]

    model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS), n_in=6)
    learn = Learner(dls, model, loss_func=MSELossFlat(), metrics=[mse, rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    learn.lr_find(start_lr=1e-7, end_lr=1e-2)
    learn.fine_tune(40, freeze_epochs=2)

def main():
    parser = argparse.ArgumentParser(description='Train a model on CT scan data.')
    parser.add_argument('model_name', type=str, help='Model name, e.g., "resnet101"')
    parser.add_argument('size', type=int, help='Image size, e.g., 224')
    args = parser.parse_args()
    train(args.model_name, args.size)

if __name__ == '__main__':
    main()
