import os
# os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
# --- Config ---
# test_csv_path = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox_new.csv"
en=str(11)   # Adjust to your actual best model path
BIN_SIZE_YEARS = 1
MAX_TIME_YEARS = 13
NUM_BINS = int(MAX_TIME_YEARS / BIN_SIZE_YEARS)

label_columns = ["STDY_AGE", "SEX"]
event_time_pairs = [("event", "time_years"), ("event2", "time_years2")]
event_cols = [ev for ev, _ in event_time_pairs]
time_cols = [tm for _, tm in event_time_pairs]
time_bin_cols = [f"time_bin{i+1}" for i in range(len(event_time_pairs))]


# ----- CONFIG -----
TEST_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox_event2.csv"
LABEL_COLS = ["STDY_AGE", "SEX"]
TIME_BIN_COLS = ["time_bin1", "time_bin2"]
EVENT_COLS = ["event", "event2"]
NUM_BINS = 13
MODEL_NAME = "efficientnet_b3"
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# MODEL_PATH = "models/experiment1.pth" # Update path to best model if needed


# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN_SIZE_YEARS = 1
MAX_TIME_YEARS = 13
NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))

 # or just "experiment2" if using learn.load

# --- Load and preprocess data ---




df = pd.read_csv(TEST_PATH)
df["time_bin1"] = np.floor(df["time_years"] / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)
df["time_bin2"] = np.floor(df["time_years2"] / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)

# --- Dataset & DataLoader ---
# custom_loader = CustomMultiEventBatchDataLoader(None,None,
#     batch_size=32,
#     num_samples_dataset_one=4,
#     num_workers=4,
#     beta=None
# )
import numpy as np

def compute_time_dependent_c_index(pred_risks, times, events):
    """
    Time-dependent concordance index as used in DeepHit.

    pred_risks: shape [N, T] — predicted risk per bin (larger = riskier)
    times: shape [N] — event times as bin index
    events: shape [N] — 1 = event occurred, 0 = censored
    """
    concordant = 0
    total = 0

    for i in range(len(times)):
        for j in range(len(times)):
            if i == j:
                continue
            ti, ei = times[i], events[i]
            tj, ej = times[j], events[j]

            if ei == 1 and tj > ti:
                ri = pred_risks[i, ti]
                rj = pred_risks[j, ti]
                if ri > rj:
                    concordant += 1
                elif ri == rj:
                    concordant += 0.5
                total += 1

    return concordant / total if total > 0 else np.nan


class SimpleBatchDataLoader:
    def __init__(self, dataset, batch_size=32):
        self.dataset = dataset
        self.batch_size = batch_size
        self.n = len(dataset)

    def __len__(self):
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        for i in range(0, self.n, self.batch_size):
            batch = [self.dataset[j] for j in range(i, min(i + self.batch_size, self.n))]
            x = torch.stack([item[0] for item in batch])
            y = torch.stack([item[1] for item in batch])
            yield {'x': x, 'y_tensor': y}

dataset = CustomMultiEventDataset(
    dataframe=df,
    label_columns=["STDY_AGE", "SEX"],
    time_bin_cols=["time_bin1", "time_bin2"],
    event_cols=["event", "event2"],
    transform=get_valid_transforms(),
    is_valid=True
)

loader = SimpleBatchDataLoader(dataset, batch_size=32)
# loader = DataLoader(dataset, batch_size=None, num_workers=0)



# model = DeepHitCNNJoint(num_bins=NUM_BINS, in_channels=6, num_events=2)
model=DeepHitCNNJoint(num_bins=13)
# model=DeepHitSplitConvNeXt()
# model=DeepHitSplitEffNetWithResNet()
model=DeepHitCNNJointWithResidual()
# model=DeepHitSplitEffNet()
# model=DeepHitSplitResNet()
model.load_state_dict(torch.load(f'models/experiment{en}.pth'))
model.to(DEVICE).eval()

# metric1 = TimeDependentCIndexJoint(event=0)
# metric2 = TimeDependentCIndexJoint2(event=1)

all_preds = []
all_targets = []

with torch.no_grad():
    for batch in loader:
        x = batch['x'].to(DEVICE)
        y = batch['y_tensor'].to(DEVICE)
        preds = model(x)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

all_preds = torch.cat(all_preds)  # [N, num_bins * 2]

all_preds = torch.softmax(all_preds, dim=2)
all_targets = torch.cat(all_targets)  # [N, 2 + num_events]

# Reshape predictions
preds_joint = all_preds.view(-1, 2, NUM_BINS)  # [N, 2, T]

# Get risks (e.g. P(event at t) or cumulative hazard)
risks_event1 = preds_joint[:, 0, :].numpy()  # [N, T]
risks_event2 = preds_joint[:, 1, :].numpy()

# Extract ground truth
true_time1 = all_targets[:, 0].numpy()
true_time2 = all_targets[:, 1].numpy()
event1 = all_targets[:, 2].numpy()
event2 = all_targets[:, 3].numpy()

true_bin1 = (true_time1 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)
true_bin2 = (true_time2 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)

c_index1 = compute_time_dependent_c_index(risks_event1, true_bin1, event1)
c_index2 = compute_time_dependent_c_index(risks_event2, true_bin2, event2)

print(f"🕒 Time-Dependent C-Index Event 1: {c_index1:.4f}")
print(f"🕒 Time-Dependent C-Index Event 2: {c_index2:.4f}")


import json

joint_probs = torch.softmax(all_preds, dim=2)  # [N, 2, T]

probs_event1 = joint_probs[:, 0, :]  # [N, T]
probs_event2 = joint_probs[:, 1, :]  # [N, T]

df["output_event1"] = probs_event1.numpy().tolist()
df["output_event2"] = probs_event2.numpy().tolist()

# Optional: convert to JSON strings for CSV safety
# df["output_event1"] = df["output_event1"].apply(json.dumps)
# df["output_event2"] = df["output_event2"].apply(json.dumps)

# Save updated DataFrame
df.to_csv(f'output_exp{en}.csv', index=False)
print(f'✅ Output saved to output_exp{en}.csv')
