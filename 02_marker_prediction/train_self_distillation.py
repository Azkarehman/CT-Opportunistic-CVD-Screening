#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.environ["CUDA_VISIBLE_DEVICES"]="8"
import argparse
import pandas as pd
import numpy as np
import datetime as dt
import torch
import torch as nn
import nibabel as nib
import datetime
import wandb
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import Resize
from fastai.vision.all import *
from fastai.callback.wandb import WandbCallback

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
    Converts a NIfTI file to a 6-channel tensor.

    :param path: Path to the NIfTI file
    :param size: Size to resize the images to
    :return: A 6-channel tensor
    """
    
    path,seg_path=row['nii_converted_path'], row['nii_seg_path']
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))
    
    seg_data = nib.load(str(seg_path)).get_fdata()
    seg_data  = (seg_data  - seg_data.min()) / (seg_data.max() - seg_data.min())
    array_seg_data = np.transpose(seg_data, (2, 0, 1))
    # combined_data = np.concatenate((array_data, array_seg_data), axis=0)
    combined_channels = []
    for i in range(array_data.shape[0]):
        combined_channels.append(array_data[i])
        combined_channels.append(array_seg_data[i])

    combined_data = np.stack(combined_channels, axis=0)
    # tensor = Resize(size, antialias=True)(torch.tensor(array_data.astype('float32')))
    tensor = Resize(size)(torch.tensor(combined_data .astype('float32')))

    return tensor


class CustomResNet101(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(CustomResNet101, self).__init__()
        
        self.model,self.meta = create_timm_model('resnet101', n_out=num_classes, n_in=12)

        self.distillation_head1 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.model.num_features, num_classes)
        )
        self.distillation_head2 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.model.num_features, num_classes)
        )

        self.classification_head = nn.Linear(self.model.num_features, num_classes)

    def forward(self, x):
        features = self.model(x)

        distillation_output1 = self.distillation_head1(features)
        distillation_output2 = self.distillation_head2(features)

        # Main output
        classification_output = self.classification_head(features)

        return classification_output, distillation_output1, distillation_output2



def custom_loss_function(outputs, targets):
    base_loss_func = MSELossFlat()
    loss_head1 = base_loss_func(outputs[0], targets)
    loss_head2 = base_loss_func(outputs[1], targets)

    main_loss = base_loss_func(outputs[2], targets)
    
    combined_loss = 0.2*loss_head1 + 0.3*loss_head2 + 0.5*main_loss
    return combined_loss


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

    scaler = StandardScaler()
    df[LABEL_COLUMNS] = scaler.fit_transform(df[LABEL_COLUMNS])
    datablock = DataBlock(
    blocks=(TransformBlock(type_tfms=lambda row: nifti_to_6channel_tensor_seg(row, size)), 
            RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=lambda r: r,
        get_y=lambda r: r[LABEL_COLUMNS].astype(float).values,
        splitter=RandomSplitter(valid_pct=0.1, seed=SEED),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )
    dls = datablock.dataloaders(df, bs=16)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")

    directory_name = f"{MODEL_DIRECTORY}/{model_name}_{size}_{current_time}"
    # os.makedirs(directory_name, exist_ok=True)
    weights=f"{model_name}_{size}_seg_{current_time}_best_model"
    wandb.init(name=f"{model_name}_{size}_alternatechannel_run",project="seg")
    callbacks = [
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=os.path.join(weights)),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=5)
    ]
 
    
    # model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS), n_in=12)
    model = CustomResNet101(num_classes=len(LABEL_COLUMNS))
   
    learn = Learner(dls, model, loss_func=custom_loss_function, metrics=[mse, rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    learn.lr_find(start_lr=1e-7, end_lr=1e-2)
    learn.fine_tune(40, freeze_epochs=15)

def main():
    parser = argparse.ArgumentParser(description='Train a model on CT scan data.')
    parser.add_argument('model_name', type=str, help='Model name, e.g., "resnet101"')
    parser.add_argument('size', type=int, help='Image size, e.g., 224')
    args = parser.parse_args()
    train(args.model_name, args.size)

if __name__ == '__main__':
    main()
