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
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

DATASET_PATH = '<PROJECT_ROOT>/CT/for_train.csv'
LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
label_columns=LABEL_COLUMNS
size = 512

def prepare_data(bs=8):
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = set(valid_df.index)  # Use a set for faster lookup

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]

    datablock = DataBlock(
            blocks=(TransformBlock(type_tfms=lambda path: nifti_to_6channel_tensor(path, size)), 
            RegressionBlock(n_out=len(LABEL_COLUMNS))),
         get_x=get_x, 
        get_y=get_y,
        splitter=IndexSplitter(valid_idx),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )
    dls = datablock.dataloaders(df, bs=bs)
    return df, scaler, dls

def prepare_data_erased(bs=4,label=0):
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = set(valid_df.index)  # Use a set for faster lookup

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]

    datablock = DataBlock(
            blocks=(TransformBlock(type_tfms=lambda row: nifti_to_6channel_tensor_erased(row, size,label)), 
            RegressionBlock(n_out=len(LABEL_COLUMNS))),
         get_x=lambda r: r, 
        get_y=get_y,
        splitter=IndexSplitter(valid_idx),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )
    dls = datablock.dataloaders(df, bs=bs,num_workers=24)
    return df, scaler, dls
def get_x(r): return Path(r['nii_converted_path'])
def get_y(r): return r[label_columns].astype(float).values

def nifti_to_6channel_tensor(path, size):
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))
    tensor = Resize(size)(torch.tensor(array_data.astype('float32')))
    return tensor

def nifti_to_6channel_tensor_erased(row, size,label):
    path, seg_path = row['nii_converted_path'], row['nii_seg_path']
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))

    seg_data = nib.load(str(seg_path)).get_fdata()
    # seg_data = (seg_data - seg_data.min()) / (seg_data.max() - seg_data.min())
    array_seg_data = np.transpose(seg_data, (2, 0, 1))
        

    chosen_label = label
    label_mask = (array_seg_data == chosen_label).astype(np.float32)
    inverted_label_mask = 1 - label_mask  
    array_data = array_data * inverted_label_mask

    tensor = torch.tensor(array_data.astype('float32'))
    return tensor

def prepare_data_segonly():
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=42)
    valid_idx = valid_df.index  

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]

    datablock = DataBlock(
        blocks=(TransformBlock(type_tfms=lambda r: nifti_to_6channel_tensor_seg(r, size)), 
                RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=lambda r: r,
        get_y=lambda r: r[LABEL_COLUMNS].astype(float).values,
        splitter=IndexSplitter(valid_idx), 
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )

    
    dls = datablock.dataloaders(df, bs=4)
    return df, scaler, dls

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

    tensor = torch.tensor(array_seg_data.astype('float32'))

    return tensor


def nifti_to_6channel_tensor_12(row, size):
    """
    converts a NIfTI file to a 6-channel tensor.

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
    # array_data=array_data[4].reshape(1, 512, 512)
    
    seg_data = nib.load(str(seg_path)).get_fdata()
    # seg_data  = (seg_data  - seg_data.min()) / 4
    array_seg_data = np.transpose(seg_data, (2, 0, 1))
    # array_seg_data=array_seg_data[4].reshape(1, 512, 512)
    combined_data = np.concatenate((array_data, array_seg_data), axis=0)
#     combined_channels = []
#     for i in range(array_data.shape[0]):
#         combined_channels.append(array_data[i])
#         combined_channels.append(array_seg_data[i])

#     combined_data = np.stack(combined_channels, axis=0)
    # tensor = Resize(size, antialias=True)(torch.tensor(array_data.astype('float32')))
    tensor = torch.tensor(combined_data .astype('float32'))

    return tensor


    
def prepare_data_12():
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())

    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=42)
    valid_idx = valid_df.index  

    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]
    valid_idx = valid_df.index 
    train_idx = train_df.index 
    datablock = DataBlock(
        blocks=(TransformBlock(type_tfms=lambda r: nifti_to_6channel_tensor_12(r, size)), 
                RegressionBlock(n_out=len(LABEL_COLUMNS))),
        get_x=lambda r: r,
        get_y=lambda r: r[LABEL_COLUMNS].astype(float).values,
        splitter=IndexSplitter(valid_idx), 
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )

    
    dls = datablock.dataloaders(df, bs=8,num_workers=24)
    return df, scaler, dls,train_idx,valid_idx


