import os
# os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "9"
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
import nibabel as nib
import datetime as dt
import wandb
from fastai.callback.wandb import WandbCallback
wandb.require("core")

from fastai.metrics import Metric
from lifelines.utils import concordance_index

class NormalCIndex(Metric):
    def __init__(self):
        self.preds, self.targets = [], []

    def reset(self):
        self.preds, self.targets = [], []

    def accumulate(self, learn):
        preds = learn.pred
        targets = learn.yb[0]  # batch target
        self.preds.append(preds)
        self.targets.append(targets)

    @property
    def value(self):
        preds = torch.cat(self.preds)
        targets = torch.cat(self.targets)

        # Softmax → cumulative incidence → risk
        preds = torch.softmax(preds, dim=1)
        cum_risk = torch.cumsum(preds, dim=1)

        final_risk = cum_risk[:, -1]  # Risk at last bin
        times = targets[:, -2]
        events = targets[:, -1]
        return concordance_index(times.detach().cpu().numpy(), final_risk.detach().cpu().numpy(), events.detach().cpu().numpy())



def get_train_transforms(mult=1.0, do_flip=True, flip_vert=True, max_rotate=10.0, 
                         min_zoom=1.0, max_zoom=1.1, max_lighting=0.2, max_warp=0.2, 
                         p_affine=0.75, p_lighting=0.75, xtra_tfms=None, size=None, 
                         mode='bilinear', pad_mode='reflection', align_corners=True, 
                         batch=False, min_scale=1.0):
    transform_list = []
    size = 512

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

def c_index(preds, targets):
    pred, (times, events) = extract_times_events(preds, targets)
    times = np.asarray(times)
    events = np.asarray(events)
    preds = np.asarray(preds)

    return concordance_index(event_times=times, predicted_scores=pred, event_observed=events)

def c_index_metric(preds, targets):
    risk_pred, (times, events) = extract_times_events(preds, targets)
    
    times = times.cpu().numpy()
    events = events.cpu().numpy()
    risk_pred = risk_pred.detach().cpu().numpy()
    
    return concordance_index(event_times=times, predicted_scores=risk_pred, event_observed=events)

def c_index_negative(preds, targets):
    pred, (times, events) = extract_times_events(preds, targets)
    times = np.asarray(times)
    events = np.asarray(events)
    pred = np.asarray(pred)
    return concordance_index(event_times=times, predicted_scores=-pred, event_observed=events)

def extract_times_events(pred, yb):
    times = yb[:, -2]  
    events = yb[:, -1]
    risk = pred[:, 0]
    return risk, (times, events)
def cox_ph_loss_metric(preds, targets, eps=1e-7):

    # Separate predictions and target components
    log_h = preds[:, 0]  # Predicted log hazards
    time = targets[:, -2]  # Survival times
    events = targets[:, -1].float()  # Event indicators

    # Sort by descending survival times
    sorted_idx = torch.argsort(time, descending=True)
    log_h_sorted = log_h[sorted_idx]
    events_sorted = events[sorted_idx]

    # Compute the cumulative hazard
    gamma = log_h_sorted.max()
    log_cumsum_h = log_h_sorted.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)

    # Calculate the Cox PH loss
    loss = -log_h_sorted.sub(log_cumsum_h).mul(events_sorted).sum()
    loss = loss / events_sorted.sum()
    return loss.item()
concordance_index_metric = AccumMetric(func=c_index, to_np=True, activation=None, flatten=False)
concordance_index_metric_negative = AccumMetric(func=c_index_negative, to_np=True, activation=None, flatten=False)
cox_ph_loss_metric_acc = AccumMetric(func=cox_ph_loss_metric, to_np=True, activation=None, flatten=False)
def cox_ph_loss_sorted(log_h, events, eps=1e-7):
    if events.dtype is torch.bool:
        events = events.float()
    events = events.view(-1)
    log_h = log_h.view(-1)
    gamma = log_h.max()
    log_cumsum_h = log_h.sub(gamma).exp().cumsum(0).add(eps).log().add(gamma)
    return -log_h.sub(log_cumsum_h).mul(events).sum().div(events.sum())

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

# Load and preprocess data
LABEL_COLUMNS = ["STDY_AGE", "SEX",
                 # "glucose_updated", "hba1c_updated", "tg_updated", 
                 # "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 # "gfr_updated", "bmi",          
                 # "Muscle HU Mean","Muscle CSA (cm^2) Mean",	"SAT HU Mean",	"SAT CSA (cm^2) Mean",	"VAT HU Mean",	"VAT CSA (cm^2) Mean",
 "is_valid"]

label_columns = ["STDY_AGE", "SEX", 
                 # "glucose_updated", "hba1c_updated", "tg_updated", 
                 # "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 # "gfr_updated", "bmi",  
                 # "Muscle HU Mean","Muscle CSA (cm^2) Mean",	"SAT HU Mean",	"SAT CSA (cm^2) Mean",	"VAT HU Mean",	"VAT CSA (cm^2) Mean"
                ]

DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train.csv"
DATASET_PATH2 = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_valid.csv"

MODEL_DIRECTORY = './models'
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)

# Data processing functions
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
# Set binning parameters
BIN_SIZE_YEARS = 0.5   # 6 months
MAX_TIME_YEARS = 13
NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))

# Create time_bin column
train_df['time_bin'] = np.floor(train_df['time_years'] / BIN_SIZE_YEARS).astype(int)
train_df['time_bin'] = train_df['time_bin'].clip(0, NUM_BINS-1)

valid_df['time_bin'] = np.floor(valid_df['time_years'] / BIN_SIZE_YEARS).astype(int)
valid_df['time_bin'] = valid_df['time_bin'].clip(0, NUM_BINS-1)

for column in label_columns:
    train_df[column] = train_df[column].fillna(train_df[column].mean())
    
for column in label_columns:
    valid_df[column] = valid_df[column].fillna(valid_df[column].mean())
    
scaler = StandardScaler()
train_df[label_columns] = scaler.fit_transform(train_df[label_columns])
valid_df[label_columns] = scaler.transform(valid_df[label_columns])
train_df['is_valid'] = False 
valid_df["is_valid"] = True

# def get_y(r):
#     y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
#     time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
#     event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
#     return torch.cat((y_reg, time, event))

def _get_y(self, row):
    y_reg = torch.tensor(row[self.label_columns].astype(float).values, dtype=torch.float)
    time_bin = torch.tensor([row['time_bin']], dtype=torch.float)  # Use binned time
    event = torch.tensor([row['event']], dtype=torch.float)

    return torch.cat((y_reg, time_bin, event))


def custom_transform(row, size, is_valid):
    array_data = nifti_to_6channel_tensor_seg(row, size, is_valid)
    if is_valid:
        return array_data
    else:
        return array_data
def cumulative_incidence(preds):
    """Compute cumulative incidence from DeepHit outputs."""
    return torch.cumsum(preds, dim=1)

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

# class CombinedLoss(nn.Module):
#     def __init__(self, device, mse_weight=0.3, nll_weight=0.7, eps=1e-7):
#         super(CombinedLoss, self).__init__()
#         self.mse_weight = mse_weight
#         self.nll_weight = nll_weight
#         self.device = device
#         self.eps = eps
#         self.mse_loss = MSELossFlat()

#     def forward(self, outputs, targets):
#         risk_pred = outputs[:, 0]
#         mse_preds = outputs[:, 1:18]
#         y_reg = targets[:, :-2]
#         time = targets[:, -2].unsqueeze(-1)
#         event = targets[:, -1].unsqueeze(-1)
#         sorted_idx = time.squeeze(-1).sort(descending=True)[1]
#         sorted_events = event.squeeze(-1)[sorted_idx]
#         sorted_risk_pred = risk_pred[sorted_idx]
        
#         # Calculate individual losses
#         cox_loss = cox_ph_loss_sorted(sorted_risk_pred, sorted_events, self.eps)
#         mse_loss_value = self.mse_loss(mse_preds, y_reg)
        
#         # Combine the losses
#         combined_loss = self.nll_weight * cox_loss + self.mse_weight * mse_loss_value
        
#         return combined_loss
import torch
import torch.nn as nn

class DeepHitLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, gamma=0.0, num_bins=20, sigma=0.1):
        super().__init__()
        self.alpha = alpha    # weight for log-likelihood loss
        self.beta = beta      # weight for ranking loss
        self.gamma = gamma    # weight for calibration loss (optional)
        self.num_bins = num_bins
        self.sigma = sigma    # scaling for ranking loss

    def forward(self, preds, targets):
        """
        preds: [batch, num_bins] (raw logits)
        targets: [batch, features + time_bin + event]
        """
        # Separate time_bin and event
        time_bins = targets[:, -2].long()  # binned time
        events = targets[:, -1]             # 1=event, 0=censored

        # Apply softmax across time bins
        preds = torch.softmax(preds, dim=1)

        # Log-likelihood loss
        I_event = events == 1
        probs_event = preds[torch.arange(preds.size(0)), time_bins]
        loss1 = -torch.log(probs_event + 1e-7)
        loss1 = loss1[I_event].mean()

        # Censored loss
        I_censor = events == 0
        cumsum_preds = torch.cumsum(preds, dim=1)
        probs_censor = 1.0 - cumsum_preds[torch.arange(preds.size(0)), time_bins]
        loss1_censor = -torch.log(probs_censor + 1e-7)
        loss1_censor = loss1_censor[I_censor].mean()

        # Final Log-likelihood
        loss_loglik = loss1 + loss1_censor

        # Ranking loss (simplified)
        ranking_loss = self.compute_ranking_loss(preds, time_bins, events)

        # Final total loss
        total_loss = self.alpha * loss_loglik + self.beta * ranking_loss

        return total_loss

    def compute_ranking_loss(self, preds, time_bins, events):
        """Simplified pairwise ranking loss."""
        risk = torch.cumsum(preds, dim=1)[:, -1]  # final cumulative risk
        n = preds.size(0)

        loss = 0.0
        num_pairs = 0

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if events[i] == 1 and time_bins[i] < time_bins[j]:
                    num_pairs += 1
                    loss += torch.exp((risk[j] - risk[i]) / self.sigma)

        if num_pairs == 0:
            return torch.tensor(0.0, device=preds.device)
        return loss / num_pairs

    
    
    
    
import torch

def cumulative_incidence(preds):
    """Compute cumulative incidence from DeepHit outputs."""
    return torch.cumsum(preds, dim=1)

def time_dependent_c_index(preds, times, events):
    """
    Calculate time-dependent concordance index for DeepHit.
    
    Args:
        preds: Tensor [batch_size, num_bins] (predicted event probabilities after softmax)
        times: Tensor [batch_size] (true event/censoring times in bins)
        events: Tensor [batch_size] (1=event, 0=censored)

    Returns:
        concordance index (float)
    """
    preds = cumulative_incidence(preds).detach().cpu().numpy()  # cumulative risk
    times = times.detach().cpu().numpy()
    events = events.detach().cpu().numpy()
    
    n = len(times)
    num_concordant = 0
    num_comparable = 0
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (times[i] < times[j] and events[i] == 1) or (times[j] < times[i] and events[j] == 1):
                num_comparable += 1
                ti = int(min(times[i], preds.shape[1]-1))
                tj = int(min(times[j], preds.shape[1]-1))
                
                risk_i = preds[i, ti]
                risk_j = preds[j, tj]
                
                if times[i] < times[j] and risk_i > risk_j:
                    num_concordant += 1
                elif times[j] < times[i] and risk_j > risk_i:
                    num_concordant += 1

    if num_comparable == 0:
        return 0.5  # if no comparable pairs, return 0.5 (random guessing)
    
    return num_concordant / num_comparable

from fastai.metrics import Metric

class TimeDependentCIndex(Metric):
    def __init__(self):
        self.preds, self.targets = [], []
        # self.name = "time_dependent_c_index"

    def reset(self):
        self.preds, self.targets = [], []

    def accumulate(self, learn):
        preds = learn.pred
        targets = learn.yb[0]  # batch target

        self.preds.append(preds)
        self.targets.append(targets)

    @property
    def value(self):
        preds = torch.cat(self.preds)
        targets = torch.cat(self.targets)

        times = targets[:, -2]  # second last column = binned/censored times
        events = targets[:, -1] # last column = event indicator

        return time_dependent_c_index(preds, times, events)

# Setup your Learner
train_df_nonevent = train_df[train_df['event'] == 0]
train_df_event = train_df[train_df['event'] == 1]

dsets_train_nonevent = CustomDataset(dataframe=train_df_nonevent, label_columns=label_columns, transform=get_train_transforms())
dsets_train_event = CustomDataset(dataframe=train_df_event, label_columns=label_columns, transform=get_train_transforms())

valid_df_nonevent = valid_df[valid_df['event'] == 0]
valid_df_event = valid_df[valid_df['event'] == 1]

dsets_valid_nonevent = CustomDataset(dataframe=valid_df_nonevent, label_columns=label_columns, transform=get_valid_transforms(), is_valid=True)
dsets_valid_event = CustomDataset(dataframe=valid_df_event, label_columns=label_columns, transform=get_valid_transforms(), is_valid=True)

custom_train_loader = CustomBatchDataLoader(dsets_train_event, dsets_train_nonevent, batch_size=64, num_samples_dataset_one=4, num_workers=4, beta=0.5)
train_loader = DataLoader(custom_train_loader, batch_size=None, num_workers=0)

custom_valid_loader = CustomBatchDataLoader(dsets_valid_event, dsets_valid_nonevent, batch_size=64, num_samples_dataset_one=4, num_workers=4, beta=None)
valid_loader = DataLoader(custom_valid_loader, batch_size=None, num_workers=0)

dls = DataLoaders(train_loader, valid_loader)

current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
weights = f"retrain_{current_time}"
name = "experiment1"
wandb.init(name=f"{name}", project="deephit")


callbacks = [
    WandbCallback(log='all', log_preds=False, log_model=True),
    SaveModelCallback(monitor='valid_c_index', fname=f"logh_{name}", comp=np.greater),
    SaveModelCallback(monitor='valid_c_index_negative', fname=f"cneg_{name}", comp=np.greater),
    # TrainMetricsCallback()  # Log training metrics
    Recorder(train_metrics=True, valid_metrics=True)
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {device}")
# custom_loss_func = CombinedLoss(device)
custom_loss_func = DeepHitLoss(num_bins=NUM_BINS)




from torch.optim import AdamW
from functools import partial
from fastai.learner import Learner
from fastai.callback.core import OptimWrapper

def adamw_opt_func(params, lr, wd=0.01, betas=(0.9, 0.999)):
    return AdamW(params, lr=lr, weight_decay=wd, betas=betas)

opt_func = partial(OptimWrapper, opt=adamw_opt_func)
# model, meta = create_timm_model(model_name, n_out=len(label_columns) + 2, n_in=6, pretrained=True)
model, meta = create_timm_model(model_name, n_out=NUM_BINS, n_in=6, pretrained=True)

learn = Learner(
    dls,
    model,
    loss_func=DeepHitLoss(num_bins=NUM_BINS),
    opt_func=opt_func,
    metrics=[TimeDependentCIndex(),NormalCIndex()],
    cbs=[
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_time_dependent_c_index', fname=f"{name}", comp=np.greater),
        Recorder(train_metrics=True, valid_metrics=True)
    ]
)


# learn = Learner(dls, model, loss_func=custom_loss_func, metrics=[concordance_index_metric, concordance_index_metric_negative, mse,cox_ph_loss_metric], cbs=callbacks)
learn.to_channelslast()
# learn.cuda()
learn.to(device)

learn.fine_tune(100, freeze_epochs=1)