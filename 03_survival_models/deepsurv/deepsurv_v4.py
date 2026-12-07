# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "9"
# import torch
# import numpy as np
# import pandas as pd
# import datetime as dt
# import wandb
# from fastai.vision.all import *
# from fastai.callback.wandb import WandbCallback
# from fastai.data.block import TransformBlock
# from lifelines.utils import concordance_index
# from fastai.metrics import Metric
# from fastai.metrics import AccumMetric
# from torchvision import transforms
# from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# import nibabel as nib

# def get_train_transforms(mult=1.0, do_flip=True, flip_vert=True, max_rotate=10.0, 
#                    min_zoom=1.0, max_zoom=1.1, max_lighting=0.2, max_warp=0.2, 
#                    p_affine=0.75, p_lighting=0.75, xtra_tfms=None, size=None, 
#                    mode='bilinear', pad_mode='reflection', align_corners=True, 
#                    batch=False, min_scale=1.0):
    
#     transform_list = []
#     size=512

#     if do_flip:
#         if flip_vert:
#             transform_list.append(transforms.RandomVerticalFlip())
#         else:
#             transform_list.append(transforms.RandomHorizontalFlip())

#     if max_rotate > 0:
#         transform_list.append(transforms.RandomRotation(degrees=max_rotate))

#     # Simulating zoom with crop and resize since direct zoom isn't available in torchvision
#     if min_zoom < 1.0 or max_zoom > 1.0:
#         transform_list.append(transforms.RandomResizedCrop(size, scale=(min_zoom, max_zoom), ratio=(1, 1), interpolation=transforms.InterpolationMode.BILINEAR))

#     # if max_lighting > 0:
#     #     transform_list.append(transforms.ColorJitter(brightness=max_lighting, contrast=max_lighting, saturation=max_lighting, hue=min(max_lighting, 0.1)))

#     if p_affine > 0:
#         transform_list.append(transforms.RandomAffine(degrees=max_rotate, translate=(0.1, 0.1), scale=(min_zoom, max_zoom), shear=None, interpolation=transforms.InterpolationMode.BILINEAR, fill=0))

#     if xtra_tfms is not None:
#         transform_list.extend(xtra_tfms)

#     # Always end with converting to tensor and normalizing
#     # transform_list.extend([
#     #     transforms.ToTensor(),
#     # ])

#     return transforms.Compose(transform_list)


# def get_valid_transforms(size=512):
#     return transforms.Compose([
#         # transforms.Resize(size),
#     ])

# def c_index(preds, targets):
#     pred, (times, events) = extract_times_events(preds, targets)
#     times = np.asarray(times)
#     events = np.asarray(events)
#     preds = np.asarray(preds)
#     return concordance_index(event_times=times, predicted_scores=pred, event_observed=events)


# def c_index_negative(preds, targets):
#     pred, (times, events) = extract_times_events(preds, targets)
#     times = np.asarray(times)
#     events = np.asarray(events)
#     preds = np.asarray(preds)
#     return concordance_index(event_times=times, predicted_scores=-pred, event_observed=events)


# def extract_times_events(pred, yb):
#     times = yb[:, -2]  
#     events = yb[:, -1]
#     risk = pred[:, 0]
#     # print(pred.shape,yb.shape)
#     return risk, (times, events)

# concordance_index_metric = AccumMetric(func=c_index, to_np=True, activation=None, flatten=False)
# concordance_index_metric_negative = AccumMetric(func=c_index_negative, to_np=True, activation=None, flatten=False)

# class CombinedLoss(nn.Module):
#     def __init__(self, device, mse_weight=0.5, nll_weight=0.5, eps=1e-7):
#         super(CombinedLoss, self).__init__()
#         self.mse_weight = mse_weight
#         self.nll_weight = nll_weight
#         self.device = device
#         self.eps = eps
#         self.mse_loss = MSELossFlat()

#     def forward(self, outputs, targets):
#         risk_pred = outputs[:, 0]
#         mse_preds = outputs[:, 1:12]
#         y_reg = targets[:, :-2]
#         time = targets[:, -2].unsqueeze(-1)
#         event = targets[:, -1].unsqueeze(-1)
#         sorted_idx = time.squeeze(-1).sort(descending=True)[1]
#         sorted_events = event.squeeze(-1)[sorted_idx]
#         sorted_risk_pred = risk_pred[sorted_idx]
#         cox_loss = cox_ph_loss_sorted(sorted_risk_pred, sorted_events, self.eps)
#         mse_loss_value = self.mse_loss(mse_preds, y_reg)
#         combined_loss = self.nll_weight * cox_loss + self.mse_weight * mse_loss_value
#         return combined_loss

# def cox_ph_loss_sorted(log_h, events, eps=1e-7):
#     if events.dtype is torch.bool:
#         events = events.float()
#     events = events.view(-1)
#     log_h = log_h.view(-1)
#     gamma = log_h.max()
#     log_cumsum_h = log_h.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)
#     return -log_h.sub(log_cumsum_h).mul(events).sum().div(events.sum())

# LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
#                  "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
#                  "gfr_updated", "bmi", "is_valid"]

# label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
#                  "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
#                  "gfr_updated", "bmi"]


# DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train_oversampled.csv"

# DATASET_PATH2 = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_valid_oversampled.csv"

# MODEL_DIRECTORY = './models'
# SEED = 42

# random.seed(SEED)
# torch.manual_seed(SEED)
# torch.cuda.manual_seed_all(SEED)
# set_seed(SEED, reproducible=True)

# def nifti_to_6channel_tensor_seg(row, size, is_valid_index):
#     path, seg_path = row.nii_converted_path, row.nii_seg_path
#     nifti_data = nib.load(str(path)).get_fdata()
#     window_min, window_max = -200, 200
#     nifti_data = np.clip(nifti_data, window_min, window_max)
#     nifti_data = (nifti_data - window_min) / (window_max - window_min)
#     array_data = np.transpose(nifti_data, (2, 0, 1))

#     seg_data = nib.load(str(seg_path)).get_fdata()
#     array_seg_data = np.transpose(seg_data, (2, 0, 1))

#     if not is_valid_index and random.random() < 0.5: 
#         chosen_label = random.choice([1, 2, 3, 4])
#         label_mask = (array_seg_data == chosen_label).astype(np.float32)
#         inverted_label_mask = 1 - label_mask  
#         array_data = array_data * inverted_label_mask
#     tensor = torch.tensor(array_data.astype('float32'))
#     return tensor

# size = 512
# bs = 64
# model_name = 'efficientnet_b3'

# train_df = pd.read_csv(DATASET_PATH)
# valid_df = pd.read_csv(DATASET_PATH2)

# for column in label_columns:
#     train_df[column] = train_df[column].fillna(train_df[column].mean())
    
# for column in label_columns:
#     valid_df[column] = valid_df[column].fillna(valid_df[column].mean())

# scaler = StandardScaler()
# train_df[label_columns] = scaler.fit_transform(train_df[label_columns])
# valid_df[label_columns] = scaler.transform(valid_df[label_columns])
# train_df['is_valid'] = False 
# valid_df["is_valid"] = True

# def get_y(r):
#     y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
#     time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
#     event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
#     return torch.cat((y_reg, time, event))

# def custom_transform(row, size, is_valid):
#     array_data = nifti_to_6channel_tensor_seg(row, size, is_valid)
#     if is_valid:
#         return array_data
#     else:
#         return array_data

# class CustomDataset(Dataset):
#     def __init__(self, dataframe, label_columns, transform=None, is_valid=False):
#         self.dataframe = dataframe
#         self.label_columns = label_columns
#         self.transform = transform
#         self.is_valid = is_valid

#     def __len__(self):
#         return len(self.dataframe)

#     def __getitem__(self, idx):
#         row = self.dataframe.iloc[idx]
#         x = self._get_x(row)
#         y = self._get_y(row)
#         if self.transform:
#             x = self.transform(x)
#         return x, y

#     def _get_x(self, row):
#         return custom_transform(row, 512, self.is_valid)

#     def _get_y(self, row):
#         y_reg = torch.tensor(row[self.label_columns].astype(float).values, dtype=torch.float)
#         time = torch.tensor([row['time_years'].astype(float)], dtype=torch.float)
#         event = torch.tensor([row['event'].astype(float)], dtype=torch.float)
#         return torch.cat((y_reg, time, event))


# def load_sample(dataset, idx):
#     return dataset[idx]

# class CustomBatchDataLoader:
#     def __init__(self, dataset_one, dataset_two, batch_size=32, num_samples_dataset_one=4):
#         self.dataset_one = dataset_one
#         self.dataset_two = dataset_two
#         self.batch_size = batch_size
#         self.num_samples_dataset_one = num_samples_dataset_one
#         self.num_samples_dataset_two = batch_size - num_samples_dataset_one
#         self.total_batches = math.ceil(min(len(dataset_one) / num_samples_dataset_one, len(dataset_two) / self.num_samples_dataset_two))

#     def __iter__(self):
#         self.dataset_one_idx = 0
#         self.dataset_two_idx = 0
#         return self

#     def __next__(self):
#         if self.dataset_one_idx >= len(self.dataset_one) or self.dataset_two_idx >= len(self.dataset_two):
#             raise StopIteration

#         indices_one = list(range(self.dataset_one_idx, min(self.dataset_one_idx + self.num_samples_dataset_one, len(self.dataset_one))))
#         indices_two = list(range(self.dataset_two_idx, min(self.dataset_two_idx + self.num_samples_dataset_two, len(self.dataset_two))))

#         self.dataset_one_idx += len(indices_one)
#         self.dataset_two_idx += len(indices_two)

#         samples_one = [load_sample(self.dataset_one, idx) for idx in indices_one]
#         samples_two = [load_sample(self.dataset_two, idx) for idx in indices_two]

#         combined_samples = samples_one + samples_two
#         data, labels = zip(*combined_samples)
#         data_tensor = torch.stack(data)
#         labels_tensor = torch.stack(labels) 

#         return data_tensor, labels_tensor

#     def __len__(self):
#         return self.total_batches

# train_transform = get_train_transforms()
# valid_transform = get_valid_transforms()

# train_df_nonevent = train_df[train_df['event'] == 0]
# train_df_event = train_df[train_df['event'] == 1]

# dsets_train_nonevent = CustomDataset(dataframe=train_df_nonevent, label_columns=label_columns, transform=train_transform)
# dsets_train_event = CustomDataset(dataframe=train_df_event, label_columns=label_columns, transform=train_transform)

# valid_df_nonevent = valid_df[valid_df['event'] == 0]
# valid_df_event = valid_df[valid_df['event'] == 1]

# dsets_valid_nonevent = CustomDataset(dataframe=valid_df_nonevent, label_columns=label_columns, transform=valid_transform, is_valid=True)
# dsets_valid_event = CustomDataset(dataframe=valid_df_event, label_columns=label_columns, transform=valid_transform, is_valid=True)

# custom_loader_train = CustomBatchDataLoader(dsets_train_event, dsets_train_nonevent, batch_size=64, num_samples_dataset_one=8)
# custom_loader_valid = CustomBatchDataLoader(dsets_valid_event, dsets_valid_nonevent, batch_size=64, num_samples_dataset_one=8)

# dls = DataLoaders(custom_loader_train, custom_loader_valid)
# current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
# weights = f"retrain_{current_time}"
# wandb.init(name=f"retrain_{current_time}", project="concordance")

# callbacks = [
#     WandbCallback(log='all', log_preds=False, log_model=True),
#     SaveModelCallback(monitor='c_index', fname=weights, comp=np.greater),
#     # EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=20),
# ]

# device = 'cuda'
# custom_loss_func = CombinedLoss(device)
# model, meta = create_timm_model(model_name, n_out=len(label_columns) + 2, n_in=6)
# learn = Learner(dls, model, loss_func=custom_loss_func, metrics=[concordance_index_metric, mse], cbs=callbacks)
# learn.to_channelslast()
# learn.cuda()
# # learn.lr_find()
# learn.fine_tune(100, freeze_epochs=5)



import os
os.environ["CUDA_VISIBLE_DEVICES"] = "9"
import torch
import numpy as np
import pandas as pd
import datetime as dt
import wandb
from fastai.vision.all import *
from fastai.callback.wandb import WandbCallback
from fastai.data.block import TransformBlock
from lifelines.utils import concordance_index
from fastai.metrics import Metric
from fastai.metrics import AccumMetric
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import nibabel as nib

def get_train_transforms(mult=1.0, do_flip=True, flip_vert=True, max_rotate=10.0, 
                   min_zoom=1.0, max_zoom=1.1, max_lighting=0.2, max_warp=0.2, 
                   p_affine=0.75, p_lighting=0.75, xtra_tfms=None, size=None, 
                   mode='bilinear', pad_mode='reflection', align_corners=True, 
                   batch=False, min_scale=1.0):
    
    transform_list = []
    size=512

    if do_flip:
        if flip_vert:
            transform_list.append(transforms.RandomVerticalFlip())
        else:
            transform_list.append(transforms.RandomHorizontalFlip())

    if max_rotate > 0:
        transform_list.append(transforms.RandomRotation(degrees=max_rotate))

    # Simulating zoom with crop and resize since direct zoom isn't available in torchvision
    if min_zoom < 1.0 or max_zoom > 1.0:
        transform_list.append(transforms.RandomResizedCrop(size, scale=(min_zoom, max_zoom), ratio=(1, 1), interpolation=transforms.InterpolationMode.BILINEAR))

    # if max_lighting > 0:
    #     transform_list.append(transforms.ColorJitter(brightness=max_lighting, contrast=max_lighting, saturation=max_lighting, hue=min(max_lighting, 0.1)))

    if p_affine > 0:
        transform_list.append(transforms.RandomAffine(degrees=max_rotate, translate=(0.1, 0.1), scale=(min_zoom, max_zoom), shear=None, interpolation=transforms.InterpolationMode.BILINEAR, fill=0))

    if xtra_tfms is not None:
        transform_list.extend(xtra_tfms)

    # Always end with converting to tensor and normalizing
    # transform_list.extend([
    #     transforms.ToTensor(),
    # ])

    return transforms.Compose(transform_list)


def get_valid_transforms(size=512):
    return transforms.Compose([
        # transforms.Resize(size),
    ])

def c_index(preds, targets):
    pred, (times, events) = extract_times_events(preds, targets)
    times = np.asarray(times)
    events = np.asarray(events)
    preds = np.asarray(preds)
    return concordance_index(event_times=times, predicted_scores=pred, event_observed=events)


def c_index_negative(preds, targets):
    pred, (times, events) = extract_times_events(preds, targets)
    times = np.asarray(times)
    events = np.asarray(events)
    preds = np.asarray(preds)
    return concordance_index(event_times=times, predicted_scores=-pred, event_observed=events)


def extract_times_events(pred, yb):
    times = yb[:, -2]  
    events = yb[:, -1]
    risk = pred[:, 0]
    # print(pred.shape,yb.shape)
    return risk, (times, events)

concordance_index_metric = AccumMetric(func=c_index, to_np=True, activation=None, flatten=False)
concordance_index_metric_negative = AccumMetric(func=c_index_negative, to_np=True, activation=None, flatten=False)

class CombinedLoss(nn.Module):
    def __init__(self, device, mse_weight=0.5, nll_weight=0.5, eps=1e-7):
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.nll_weight = nll_weight
        self.device = device
        self.eps = eps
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
        mse_loss_value = self.mse_loss(mse_preds, y_reg)
        combined_loss = self.nll_weight * cox_loss + self.mse_weight * mse_loss_value
        return combined_loss

def cox_ph_loss_sorted(log_h, events, eps=1e-7):
    if events.dtype is torch.bool:
        events = events.float()
    events = events.view(-1)
    log_h = log_h.view(-1)
    gamma = log_h.max()
    log_cumsum_h = log_h.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)
    return -log_h.sub(log_cumsum_h).mul(events).sum().div(events.sum())

LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi", "is_valid"]

label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]

DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train_oversampled.csv"
DATASET_PATH2 = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_valid_oversampled.csv"

MODEL_DIRECTORY = './models'
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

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

size = 512
bs = 64
model_name = 'efficientnet_b3'

train_df = pd.read_csv(DATASET_PATH)
valid_df = pd.read_csv(DATASET_PATH2)

for column in label_columns:
    train_df[column] = train_df[column].fillna(train_df[column].mean())
    
for column in label_columns:
    valid_df[column] = valid_df[column].fillna(valid_df[column].mean())

scaler = StandardScaler()
train_df[label_columns] = scaler.fit_transform(train_df[label_columns])
valid_df[label_columns] = scaler.transform(valid_df[label_columns])
train_df['is_valid'] = False 
valid_df["is_valid"] = True

def get_y(r):
    y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
    time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
    event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
    return torch.cat((y_reg, time, event))

def custom_transform(row, size, is_valid):
    array_data = nifti_to_6channel_tensor_seg(row, size, is_valid)
    if is_valid:
        return array_data
    else:
        return array_data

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

def load_sample(dataset, idx):
    return dataset[idx]

class CustomBatchDataLoader:
    def __init__(self, dataset_one, dataset_two, batch_size=64, num_samples_dataset_one=8, num_workers=4):
        self.dataset_one = dataset_one
        self.dataset_two = dataset_two
        self.batch_size = batch_size
        self.num_samples_dataset_one = num_samples_dataset_one
        self.num_samples_dataset_two = batch_size - num_samples_dataset_one
        self.total_batches = math.ceil(min(len(dataset_one) / num_samples_dataset_one, len(dataset_two) / self.num_samples_dataset_two))
        self.num_workers = num_workers

    def __iter__(self):
        self.dataset_one_idx = 0
        self.dataset_two_idx = 0
        return self

    def __next__(self):
        if self.dataset_one_idx >= len(self.dataset_one) or self.dataset_two_idx >= len(self.dataset_two):
            raise StopIteration

        indices_one = list(range(self.dataset_one_idx, min(self.dataset_one_idx + self.num_samples_dataset_one, len(self.dataset_one))))
        indices_two = list(range(self.dataset_two_idx, min(self.dataset_two_idx + self.num_samples_dataset_two, len(self.dataset_two))))

        self.dataset_one_idx += len(indices_one)
        self.dataset_two_idx += len(indices_two)

        samples_one = [load_sample(self.dataset_one, idx) for idx in indices_one]
        samples_two = [load_sample(self.dataset_two, idx) for idx in indices_two]

        combined_samples = samples_one + samples_two
        data, labels = zip(*combined_samples)
        data_tensor = torch.stack(data)
        labels_tensor = torch.stack(labels) 

        return data_tensor, labels_tensor

    def __len__(self):
        return self.total_batches

train_transform = get_train_transforms()
valid_transform = get_valid_transforms()

train_df_nonevent = train_df[train_df['event'] == 0]
train_df_event = train_df[train_df['event'] == 1]

dsets_train_nonevent = CustomDataset(dataframe=train_df_nonevent, label_columns=label_columns, transform=train_transform)
dsets_train_event = CustomDataset(dataframe=train_df_event, label_columns=label_columns, transform=train_transform)

valid_df_nonevent = valid_df[valid_df['event'] == 0]
valid_df_event = valid_df[valid_df['event'] == 1]

dsets_valid_nonevent = CustomDataset(dataframe=valid_df_nonevent, label_columns=label_columns, transform=valid_transform, is_valid=True)
dsets_valid_event = CustomDataset(dataframe=valid_df_event, label_columns=label_columns, transform=valid_transform, is_valid=True)

custom_loader_train = CustomBatchDataLoader(dsets_train_event, dsets_train_nonevent, batch_size=64, num_samples_dataset_one=8, num_workers=20)
custom_loader_valid = CustomBatchDataLoader(dsets_valid_event, dsets_valid_nonevent, batch_size=64, num_samples_dataset_one=8, num_workers=20)

dls = DataLoaders(custom_loader_train, custom_loader_valid)
current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
weights = f"retrain_{current_time}"
wandb.init(name=f"retrain_{current_time}", project="concordance")

callbacks = [
    WandbCallback(log='all', log_preds=False, log_model=True),
    SaveModelCallback(monitor='c_index', fname=weights, comp=np.greater),
    SaveModelCallback(monitor='c_index_negative', fname="Cneg", comp=np.greater),
    # EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=20),
]

device = 'cuda'
custom_loss_func = CombinedLoss(device)
model, meta = create_timm_model(model_name, n_out=len(label_columns) + 2, n_in=6)
learn = Learner(dls, model, loss_func=custom_loss_func, metrics=[concordance_index_metric, concordance_index_metric_negative,mse], cbs=callbacks)
learn.to_channelslast()
learn.cuda()
# learn.lr_find()
learn.fine_tune(100, freeze_epochs=5)
