
import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
import wandb
from fastai.callback.wandb import WandbCallback
wandb.require("core")
from model import *  # <-- use joint probability model
from fastai.metrics import Metric
from lifelines.utils import concordance_index
from loss import *
from dataset import *
import torch
print("Using GPU:", torch.cuda.get_device_name(0))
# exit()

# Set global seed
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Make operations deterministic
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Optional: fastai seed utility (if using fastai)
from fastai.basics import set_seed
set_seed(SEED, reproducible=True)




DATASET_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train_event2.csv"
DATASET_PATH2 ="<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_valid_event2.csv"

MODEL_DIRECTORY = './models'
# SEED = 42

# random.seed(SEED)
# torch.manual_seed(SEED)
# torch.cuda.manual_seed_all(SEED)
# set_seed(SEED, reproducible=True)

size = 512
bs = 64
model_name = 'efficientnet_b3'

# Parameters for binning
BIN_SIZE_YEARS = 0.5   # 6 months
MAX_TIME_YEARS = 13
NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))

# Define label & event columns
label_columns = ["STDY_AGE", "SEX"]
event_time_pairs = [("event", "time_years"), ("event2", "time_years2")]
event_cols = [ev for ev, _ in event_time_pairs]
time_cols = [tm for _, tm in event_time_pairs]
time_bin_cols = [f"time_bin{i+1}" for i in range(len(event_time_pairs))]

# Load data
train_df = pd.read_csv(DATASET_PATH)
valid_df = pd.read_csv(DATASET_PATH2)

# Step 1: Find unique patients in train_df who have event2 == 1
# event2_patients = train_df[train_df['event2'] == 1]['PAT_ID'].unique()

# # Step 2: Select 3 or 4 patients (whichever is available)
# num_to_move = min(4, len(event2_patients))
# patients_to_move = event2_patients[:num_to_move]

# # Step 3: Get all rows for those patients from train_df
# rows_to_move = train_df[train_df['PAT_ID'].isin(patients_to_move)]

# # Step 4: Remove these rows from train_df
# train_df = train_df[~train_df['PAT_ID'].isin(patients_to_move)]

# # Step 5: Append to valid_df
# valid_df = pd.concat([valid_df, rows_to_move], ignore_index=True)

# Step 6: (Optional) Reset indices
train_df = train_df.reset_index(drop=True)
valid_df = valid_df.reset_index(drop=True)

# # Check result
# print(f"Moved {len(patients_to_move)} patients to validation set.")
# print("Train shape:", train_df.shape)
# print("Valid shape:", valid_df.shape)
print("Valid event2 count:", valid_df['event2'].sum())



for i, (_, time_col) in enumerate(event_time_pairs):
    train_df[time_bin_cols[i]] = np.floor(train_df[time_col] / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)
    valid_df[time_bin_cols[i]] = np.floor(valid_df[time_col] / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)

    
assert train_df["time_bin1"].min() >= 0 and train_df["time_bin1"].max() < NUM_BINS
assert train_df["time_bin2"].min() >= 0 and train_df["time_bin2"].max() < NUM_BINS



train_df['is_valid'] = False
valid_df['is_valid'] = True



# Event 1: CVD event
train_df_event1 = train_df[train_df['event'] == 1]
train_df_event2 = train_df[(train_df['event'] == 0) & (train_df['event2'] == 1)]
train_df_nonevent = train_df[(train_df['event'] == 0) & (train_df['event2'] == 0)]

valid_df_event1 = valid_df[valid_df['event'] == 1]
valid_df_event2 = valid_df[(valid_df['event'] == 0) & (valid_df['event2'] == 1)]
valid_df_nonevent = valid_df[(valid_df['event'] == 0) & (valid_df['event2'] == 0)]

# TRAIN
dsets_train_event1 = CustomMultiEventDataset(
    dataframe=train_df_event1,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_train_transforms()
)

dsets_train_event2 = CustomMultiEventDataset(
    dataframe=train_df_event2,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_train_transforms()
)

dsets_train_nonevent = CustomMultiEventDataset(
    dataframe=train_df_nonevent,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_train_transforms()
)

# VALID
dsets_valid_event1 = CustomMultiEventDataset(
    dataframe=valid_df_event1,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_valid_transforms(),
    is_valid=True
)

dsets_valid_event2 = CustomMultiEventDataset(
    dataframe=valid_df_event2,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_valid_transforms(),
    is_valid=True
)

dsets_valid_nonevent = CustomMultiEventDataset(
    dataframe=valid_df_nonevent,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_valid_transforms(),
    is_valid=True
)

train_loader = DataLoader(
    MultiEventBatchDataLoader(
        event1_dataset=dsets_train_event1,
        event2_dataset=dsets_train_event2,
        nonevent_dataset=dsets_train_nonevent,
        batch_size=50,
        num_event1=2,
        num_event2=2,
        num_workers=4,
        beta=0.4  # <-- mixup strength
    ),
    batch_size=None, num_workers=0
)

valid_loader = DataLoader(
    MultiEventBatchDataLoader(
        event1_dataset=dsets_valid_event1,
        event2_dataset=dsets_valid_event2,
        nonevent_dataset=dsets_valid_nonevent,
        batch_size=50,
        num_event1=2,
        num_event2=2,
        num_workers=4,
        beta=None  # <-- no mixup for validation
    ),
    batch_size=None, num_workers=0
)

dls = DataLoaders(train_loader, valid_loader)



# exit()
current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
# weights = f"retrain_{current_time}"
name = "experiment10" #experiment 1 saving with valid loss. exp 2 saving with avg of concordance
wandb.init(name=f"{name}", project="deephitNew")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {device}")
# custom_loss_func = CombinedLoss(device)
custom_loss_func = DeepHitJointLoss(num_bins=NUM_BINS)

def adamw_opt_func(params, lr, wd=0.01, betas=(0.9, 0.999)):
    return AdamW(params, lr=lr, weight_decay=wd, betas=betas)
loss_func = DeepHitJointLoss(alpha=0.5, beta=0.5)
opt_func = partial(OptimWrapper, opt=adamw_opt_func)

# model=DeepHitCNNJoint()
# model=DeepHitSplitEffNet()
# model=DeepHitSplitConvNeXt()

# model=DeepHitSplitEffNet()
# model=DeepHitCNNJointWithResidual()
# model=DeepHitSplitResNet()
# model=DeepHitCustomEventCNN()
# model=ResNet101Residual()
model=DeepHitCNNJointWithResidualImproved()
# model.to(device)
from fastai.callback.tracker import TrackerCallback

class SaveBestAvgMetricCallback(TrackerCallback):
    def __init__(self, monitor_names, comp=np.greater, fname='model', with_opt=False):
        # `monitor_names` is a list of metric names
        self.monitor_names = monitor_names
        self.comp = comp
        self.fname = fname
        self.with_opt = with_opt
        super().__init__(monitor=None, comp=comp)

    def before_fit(self):
        self.best_avg = None

    def after_epoch(self):
        values = []
        for name in self.monitor_names:
            val = self.recorder.metric_names.index(name)
            values.append(self.recorder.log[val])
        
        try:
            avg_metric = sum(map(float, values)) / len(values)
        except:
            return  # e.g. if metric is None or NaN

        if self.best_avg is None or self.comp(avg_metric, self.best_avg):
            self.best_avg = avg_metric
            self.learn.save(self.fname, with_opt=self.with_opt)




class SaveOnlyCallback(SaveModelCallback):
    def after_fit(self): pass
from fastai.callback import *
learn = Learner(
    dls,
    model,
    loss_func=loss_func,
    opt_func=opt_func,
    metrics=[
       TimeDependentCIndexJoint(event=0, horizon_bin=26, num_bins=26),
       TimeDependentCIndexJoint2(event=1, horizon_bin=26, num_bins=26),
    ],
    cbs=[
        # GradientClip(clip=1.0),
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveOnlyCallback(monitor='valid_loss', fname=f"{name}", comp=np.less,with_opt=False, every_epoch=False),
        
        # SaveBestAvgMetricCallback(
        #     monitor_names = [
        #     'time_dependent_c_index_joint',
        #     'time_dependent_c_index_joint2'
        #         ],
        #     fname=f"{name}", comp=np.greater, with_opt=False
        # ),
        
        # Recorder(train_metrics=True, valid_metrics=True)
    ]
)

# learn.to_channelslast()
# learn.cuda()
learn.to(device)
# learn.model.to(device)  # ✅ Use this instead

learn.fine_tune(150, freeze_epochs=5,slice(1e-5, 1e-4))


