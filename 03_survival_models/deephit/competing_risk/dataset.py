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


def nifti_to_6channel_tensor_seg(row, size, is_valid_index):
    path, seg_path = row.nii_converted_path, row.nii_seg_path
    nifti_data = nib.load(str(path)).get_fdata()
    window_min, window_max = -200, 200
    nifti_data = np.clip(nifti_data, window_min, window_max)
    nifti_data = (nifti_data - window_min) / (window_max - window_min)
    array_data = np.transpose(nifti_data, (2, 0, 1))

    seg_data = nib.load(str(seg_path)).get_fdata()
    array_seg_data = np.transpose(seg_data, (2, 0, 1))

    if not is_valid_index and random.random() < 0.5: 
        chosen_label = random.choice([1, 2, 3, 4])
        label_mask = (array_seg_data == chosen_label).astype(np.float32)
        inverted_label_mask = 1 - label_mask  
        array_data = array_data * inverted_label_mask
    tensor = torch.tensor(array_data.astype('float32'))
    return tensor

def custom_transform(row, size, is_valid):
    array_data = nifti_to_6channel_tensor_seg(row, size, is_valid)
    if is_valid:
        return array_data
    else:
        return array_data

class MultiEventDataset(Dataset):
    def __init__(self, dataframe, label_columns, time_bin_cols, event_cols, transform=None, is_valid=False):
        self.dataframe = dataframe
        self.label_columns = label_columns
        self.time_bin_cols = time_bin_cols
        self.event_cols = event_cols
        self.transform = transform
        self.is_valid = is_valid

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        x = self._get_x(row)
        y = self._get_y(row)
        if self.transform:
            x = self.transform(x)
        return x, y

    def _get_x(self, row):
        return nifti_to_6channel_tensor_seg(row, size=256, is_valid_index=self.is_valid)

    # def _get_y(self, row):
    #     y_reg = torch.tensor(row[self.label_columns].astype(float).values, dtype=torch.float)
    #     time_bins = torch.tensor(row[self.time_bin_cols].astype(float).values, dtype=torch.float)
    #     events = torch.tensor(row[self.event_cols].astype(float).values, dtype=torch.float)
    #     return torch.cat([y_reg, time_bins, events], dim=0)
    
    def _get_y(self, row):
        time_bins = torch.tensor(row[self.time_bin_cols].astype(float).values, dtype=torch.float)
        events = torch.tensor(row[self.event_cols].astype(float).values, dtype=torch.float)
        return torch.cat([time_bins, events], dim=0)

def get_train_transforms(mult=1.0, do_flip=True, flip_vert=True, max_rotate=10.0, 
                         min_zoom=1.0, max_zoom=1.1, max_lighting=0.2, max_warp=0.2, 
                         p_affine=0.75, p_lighting=0.75, xtra_tfms=None, size=None, 
                         mode='bilinear', pad_mode='reflection', align_corners=True, 
                         batch=False, min_scale=1.0):
    transform_list = []
    size = 256

    if do_flip:
        if flip_vert:
            transform_list.append(transforms.RandomVerticalFlip())
        else:
            transform_list.append(transforms.RandomHorizontalFlip())

    if max_rotate > 0:
        transform_list.append(transforms.RandomRotation(degrees=max_rotate))

    if min_zoom < 1.0 or max_zoom > 1.0:
        transform_list.append(transforms.RandomResizedCrop(size, scale=(min_zoom, max_zoom), ratio=(1, 1), interpolation=transforms.InterpolationMode.BILINEAR))

    if p_affine > 0:
        transform_list.append(transforms.RandomAffine(degrees=max_rotate, translate=(0.1, 0.1), scale=(min_zoom, max_zoom), shear=None, interpolation=transforms.InterpolationMode.BILINEAR, fill=0))

    if xtra_tfms is not None:
        transform_list.extend(xtra_tfms)

    return transforms.Compose(transform_list)

def get_valid_transforms(size=512):
    return transforms.Compose([])


def mixup_data(x, y, alpha=1.0, device='cuda'):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam

def mixup_labels(y_a, y_b, lam):
    y_mix = lam * y_a + (1 - lam) * y_b
    time_a, time_b = y_a[:, -2], y_b[:, -2]
    y_mix[:, -2] = lam * time_a + (1 - lam) * time_b
    y_mix[:, -1] = y_a[:, -1]
    return y_mix

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

class CustomDataset(Dataset):
    def __init__(self, dataframe, label_columns, transform=None, is_valid=False):
        self.dataframe = dataframe
        self.label_columns = label_columns
        self.transform = transform
        self.is_valid = is_valid

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        x = self._get_x(row)
        y = self._get_y(row)
        if self.transform:
            x = self.transform(x)
        return x, y

    def _get_x(self, row):
        return custom_transform(row, 512, self.is_valid)

    def _get_y(self, row):
        y_reg = torch.tensor(row[self.label_columns].astype(float).values, dtype=torch.float)
        time = torch.tensor([row['time_years'].astype(float)], dtype=torch.float)
        event = torch.tensor([row['event'].astype(float)], dtype=torch.float)
        return torch.cat((y_reg, time, event))
    

class CustomBatchDataLoader(Dataset):
    def __init__(self, dataset_one, dataset_two, batch_size=64, num_samples_dataset_one=2, num_workers=4, beta=1.0):
        self.dataset_one = dataset_one
        self.dataset_two = dataset_two
        self.batch_size = batch_size
        self.num_samples_dataset_one = num_samples_dataset_one
        self.num_samples_dataset_two = batch_size - num_samples_dataset_one
        self.total_batches = math.ceil(min(len(dataset_one) / num_samples_dataset_one, len(dataset_two) / self.num_samples_dataset_two))
        self.num_workers = num_workers
        self.beta = beta

        self.loader_one = DataLoader(dataset_one, batch_size=self.num_samples_dataset_one, shuffle=True, num_workers=num_workers)
        self.loader_two = DataLoader(dataset_two, batch_size=self.num_samples_dataset_two, shuffle=True, num_workers=num_workers)
        self.iter_one = iter(self.loader_one)
        self.iter_two = iter(self.loader_two)

        self.used_event_samples = 0
        self.total_event_samples = len(dataset_one)

    def __iter__(self):
        self.iter_one = iter(self.loader_one)
        self.iter_two = iter(self.loader_two)
        self.used_event_samples = 0
        return self

    def __next__(self):
        try:
            samples_one = next(self.iter_one)
            self.used_event_samples += len(samples_one[0])
        except StopIteration:
            self.iter_one = iter(self.loader_one)  
            samples_one = next(self.iter_one)
            self.used_event_samples = len(samples_one[0])
        
        try:
            samples_two = next(self.iter_two)
        except StopIteration:
            self.iter_two = iter(self.loader_two)
            samples_two = next(self.iter_two)

        data_one, labels_one = samples_one
        data_two, labels_two = samples_two

        combined_samples = torch.cat([data_one, data_two]), torch.cat([labels_one, labels_two])
        if self.beta != None:
            data_tensor, labels_tensor = self._mixup_data(*combined_samples)
        else:
            data_tensor, labels_tensor= torch.cat([data_one, data_two]), torch.cat([labels_one, labels_two])
        return data_tensor, labels_tensor

    def __len__(self):
        return self.total_batches

    def _mixup_data(self, x, y):
        event_indices = y[:, -1] == 1
        nonevent_indices = y[:, -1] == 0

        x_event, y_event = x[event_indices], y[event_indices]
        x_nonevent, y_nonevent = x[nonevent_indices], y[nonevent_indices]

        mixed_x_event, y_a_event, y_b_event, lam_event = mixup_data(x_event, y_event, alpha=self.beta, device=x.device)
        mixed_x_nonevent, y_a_nonevent, y_b_nonevent, lam_nonevent = mixup_data(x_nonevent, y_nonevent, alpha=self.beta, device=x.device)

        y_event_mix = mixup_labels(y_a_event, y_b_event, lam_event)
        y_nonevent_mix = mixup_labels(y_a_nonevent, y_b_nonevent, lam_nonevent)

        mixed_x = torch.cat([mixed_x_event, mixed_x_nonevent])
        mixed_y = torch.cat([y_event_mix, y_nonevent_mix])

        return mixed_x, mixed_y

    def __getitem__(self, idx):
        return self.__next__()

    def all_event_samples_used(self):
        return self.used_event_samples >= self.total_event_samples

    
    
    
    
def load_sample(dataset, idx):
    return dataset[idx]


import torch
from torch.utils.data import Dataset, DataLoader
import math

        
class MultiEventBatchDataLoader(Dataset):
    def __init__(self, event1_dataset, event2_dataset, nonevent_dataset, 
                 batch_size=64, num_event1=1, num_event2=1, num_workers=4, beta=None):

        self.event1_dataset = event1_dataset
        self.event2_dataset = event2_dataset
        self.nonevent_dataset = nonevent_dataset

        self.num_event1 = num_event1
        self.num_event2 = num_event2
        self.num_nonevent = batch_size - num_event1 - num_event2
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.beta = beta

        # 🔒 Add safety checks here:
        assert self.num_event1 <= len(self.event1_dataset), "Too few event1 samples for batch"
        assert self.num_event2 <= len(self.event2_dataset), "Too few event2 samples for batch"
        assert self.num_nonevent <= len(self.nonevent_dataset), "Too few nonevent samples for batch"

        self.total_batches = math.ceil(min(
            len(event1_dataset) / num_event1,
            len(event2_dataset) / num_event2,
            len(nonevent_dataset) / self.num_nonevent
        ))

        self.loader_event1 = DataLoader(event1_dataset, batch_size=self.num_event1, shuffle=True, num_workers=num_workers)
        self.loader_event2 = DataLoader(event2_dataset, batch_size=self.num_event2, shuffle=True, num_workers=num_workers)
        self.loader_nonevent = DataLoader(nonevent_dataset, batch_size=self.num_nonevent, shuffle=True, num_workers=num_workers)

        self.iter_event1 = iter(self.loader_event1)
        self.iter_event2 = iter(self.loader_event2)
        self.iter_nonevent = iter(self.loader_nonevent)


    def __iter__(self):
        self.iter_event1 = iter(self.loader_event1)
        self.iter_event2 = iter(self.loader_event2)
        self.iter_nonevent = iter(self.loader_nonevent)
        return self

    def __next__(self):
        sample1 = next(self.iter_event1, None)
        if sample1 is None:
            self.iter_event1 = iter(self.loader_event1)
            sample1 = next(self.iter_event1)
        x1, y1 = sample1

        sample2 = next(self.iter_event2, None)
        if sample2 is None:
            self.iter_event2 = iter(self.loader_event2)
            sample2 = next(self.iter_event2)
        x2, y2 = sample2

        sample3 = next(self.iter_nonevent, None)
        if sample3 is None:
            self.iter_nonevent = iter(self.loader_nonevent)
            sample3 = next(self.iter_nonevent)
        x3, y3 = sample3

        if self.beta is not None:
            x1, y1 = self._mixup(x1, y1, self.beta)
            x2, y2 = self._mixup(x2, y2, self.beta)
            x3, y3 = self._mixup(x3, y3, self.beta)

        data = torch.cat([x1, x2, x3])
        labels = torch.cat([y1, y2, y3])
        return data, labels



    def __len__(self):
        return self.total_batches

    def __getitem__(self, idx):
        return self.__next__()
    def _mixup(self, x, y, beta):
        if x.shape[0] < 2:
            return x, y

        # Split y into time bins and event indicators
        time_bins = y[:, :-2]  # assuming last 2 values are event1, event2
        events = y[:, -2:]

        # Mix only time_bins, keep events unchanged
        mixed_x, tb_a, tb_b, lam = mixup_data(x, time_bins, alpha=beta, device=x.device)
        mixed_time_bins = mixup_labels(tb_a, tb_b, lam)

        # Recombine mixed time bins with original events
        mixed_y = torch.cat([mixed_time_bins, events], dim=1)
        return mixed_x, mixed_y
    
def mixup_data(x, y, alpha=1.0, device='cuda'):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_labels(y_a, y_b, lam):
    return lam * y_a + (1 - lam) * y_b





class CustomMultiEventDataset(CustomDataset):
    def __init__(self, dataframe, label_columns, time_bin_cols, event_cols, transform=None, is_valid=False):
        super().__init__(dataframe, label_columns, transform, is_valid)
        self.time_bin_cols = time_bin_cols
        self.event_cols = event_cols
        
    def _get_y(self, row):
        time_bins = torch.tensor(row[self.time_bin_cols].astype(float).values, dtype=torch.float)
        events = torch.tensor(row[self.event_cols].astype(float).values, dtype=torch.float)
        return torch.cat([time_bins, events], dim=0)  # only return the raw tensor


    # def _get_y(self, row):
    #     time_bins = torch.tensor(row[self.time_bin_cols].astype(float).values, dtype=torch.float)
    #     events = torch.tensor(row[self.event_cols].astype(float).values, dtype=torch.float)
    #     y_tensor = torch.cat([time_bins, events], dim=0)
    #     return {
    #         'event1': {'time_bin': time_bins[0], 'event': events[0]},
    #         'event2': {'time_bin': time_bins[1], 'event': events[1]},
    #         'y_tensor': y_tensor  # for training
    #     }

# class CustomMultiEventBatchDataLoader(CustomBatchDataLoader):
class CustomMultiEventBatchDataLoader(CustomBatchDataLoader):
    def __next__(self):
        samples_one = next(self.iter_one, None)
        if samples_one is None:
            self.iter_one = iter(self.loader_one)
            samples_one = next(self.iter_one)
            self.used_event_samples = 0

        samples_two = next(self.iter_two, None)
        if samples_two is None:
            self.iter_two = iter(self.loader_two)
            samples_two = next(self.iter_two)

        data_one, labels_one = samples_one
        data_two, labels_two = samples_two

        y_tensor_one = labels_one  # now just tensors
        y_tensor_two = labels_two

        y_tensor = torch.cat([y_tensor_one, y_tensor_two])
        X = torch.cat([data_one, data_two])

        if self.beta is not None:
            X, y_tensor = self._mixup_data(X, y_tensor)

        return X, y_tensor




# ✅ Updated Balanced DataLoader using CustomMultiEventDataset
def split_tensor_targets(y):
    if isinstance(y, tuple):  # unpack (y_tensor, y_dict)
        return y[0], y[1]
    return y, {}
