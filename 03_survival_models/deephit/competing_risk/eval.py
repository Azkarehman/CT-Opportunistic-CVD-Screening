# import os
# # os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "6"
# import torch
# import numpy as np
# import pandas as pd
# import random
# import math
# from fastai.vision.all import *
# from fastai.metrics import AccumMetric
# from lifelines.utils import concordance_index
# from torchvision import transforms
# from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler

# import torch
# import torch.nn as nn
# from timm import create_model
# import torch.nn as nn

# from fastai.metrics import Metric
# from torch.optim import AdamW
# from functools import partial
# from fastai.learner import Learner
# from fastai.callback.core import OptimWrapper
# import nibabel as nib
# import datetime as dt
# import wandb
# from fastai.callback.wandb import WandbCallback
# wandb.require("core")
# from model import *  # <-- use joint probability model
# from fastai.metrics import Metric
# from lifelines.utils import concordance_index
# from loss import *
# from dataset import *
# import torch
# import numpy as np
# import pandas as pd
# import random
# import math
# from fastai.vision.all import *
# from fastai.metrics import AccumMetric
# from lifelines.utils import concordance_index
# from torchvision import transforms
# from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler

# import torch
# import torch.nn as nn
# from timm import create_model
# import torch.nn as nn

# from fastai.metrics import Metric
# from torch.optim import AdamW
# from functools import partial
# from fastai.learner import Learner
# from fastai.callback.core import OptimWrapper
# import nibabel as nib
# import datetime as dt
# # --- Config ---
# # test_csv_path = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox_new.csv"
# import pandas as pd
# import numpy as np

# # Configuration
# en='001'
# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# MAX_TIME_YEARS = 9
# BIN_SIZE_YEARS = 0.5
# NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))  # → 18

# # Define columns
# label_columns = ["STDY_AGE", "SEX"]
# event_time_pairs = [("event", "time_years"), ("event2", "time_years2")]
# event_cols = [ev for ev, _ in event_time_pairs]
# time_cols = [tm for _, tm in event_time_pairs]
# time_bin_cols = [f"time_bin{i+1}" for i in range(len(event_time_pairs))]

# # Load test set
# TEST_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox_event2.csv"
# test_df = pd.read_csv(TEST_PATH)

# # Clip time columns and create bin indices
# for i, (_, time_col) in enumerate(event_time_pairs):
#     # Clip time values above MAX_TIME_YEARS
#     test_df[time_col] = test_df[time_col].clip(upper=MAX_TIME_YEARS)
    
#     # Convert time to bin index
#     test_df[time_bin_cols[i]] = (
#         np.floor(test_df[time_col] / BIN_SIZE_YEARS)
#         .astype(int)
#         .clip(0, NUM_BINS - 1)
#     )


# print(test_df[[time_cols[0], time_bin_cols[0], time_cols[1], time_bin_cols[1]]].describe())

# import numpy as np

# def compute_time_dependent_c_index(pred_risks, times, events):
#     """
#     Time-dependent concordance index as used in DeepHit.

#     pred_risks: shape [N, T] — predicted risk per bin (larger = riskier)
#     times: shape [N] — event times as bin index
#     events: shape [N] — 1 = event occurred, 0 = censored
#     """
#     concordant = 0
#     total = 0

#     for i in range(len(times)):
#         for j in range(len(times)):
#             if i == j:
#                 continue
#             ti, ei = times[i], events[i]
#             tj, ej = times[j], events[j]

#             if ei == 1 and tj > ti:
#                 ri = pred_risks[i, ti]
#                 rj = pred_risks[j, ti]
#                 if ri > rj:
#                     concordant += 1
#                 elif ri == rj:
#                     concordant += 0.5
#                 total += 1

#     return concordant / total if total > 0 else np.nan


# class SimpleBatchDataLoader:
#     def __init__(self, dataset, batch_size=32):
#         self.dataset = dataset
#         self.batch_size = batch_size
#         self.n = len(dataset)

#     def __len__(self):
#         return math.ceil(self.n / self.batch_size)

#     def __iter__(self):
#         for i in range(0, self.n, self.batch_size):
#             batch = [self.dataset[j] for j in range(i, min(i + self.batch_size, self.n))]
#             x = torch.stack([item[0] for item in batch])
#             y = torch.stack([item[1] for item in batch])
#             yield {'x': x, 'y_tensor': y}
# df=test_df.copy()
# dataset = CustomMultiEventDataset(
#     dataframe=df,
#     label_columns=["STDY_AGE", "SEX"],
#     time_bin_cols=["time_bin1", "time_bin2"],
#     event_cols=["event", "event2"],
#     transform=get_valid_transforms(),
#     is_valid=True
# )

# loader = SimpleBatchDataLoader(dataset, batch_size=32)
# # loader = DataLoader(dataset, batch_size=None, num_workers=0)
# # model=DeepHitCNNJointWithResidual(num_bins=18)


# # model=DeepHitCNNJoint()
# # model = DeepHitCNNJoint(num_bins=NUM_BINS, in_channels=6, num_events=2)
# # model=DeepHitCNNJoint()
# # model=DeepHitSplitEffNet()
# # model=DeepHitSplitConvNeXt()
# # model=DeepHitSplitEffNetWithResNet()
# # model=DeepHitCNNJointWithResidual()
# # model=DeepHitSplitEffNet()
# # model=DeepHitSplitResNet()
# # model=DeepHitCNNJointWithResidualImproved()
# # model=DeepHitCNNJointWithResidual()

# # model=DeepHitCNNJoint(num_bins=18)
# # model=ResNet101Residual(num_bins=18)
# model=DeepHitCNNJointWithResidual(num_bins=18)
# # model=DeepHitCNNJointWithResidualImproved(num_bins=18)

# model.load_state_dict(torch.load(f'models/experiment{en}.pth',map_location=torch.device('cpu')))
# model.to(DEVICE).eval()

# # metric1 = TimeDependentCIndexJoint(event=0)
# # metric2 = TimeDependentCIndexJoint2(event=1)

# all_preds = []
# all_targets = []

# with torch.no_grad():
#     for batch in loader:
#         x = batch['x'].to(DEVICE)
#         y = batch['y_tensor'].to(DEVICE)
#         preds = model(x)
#         all_preds.append(preds.cpu())
#         all_targets.append(y.cpu())

# all_preds = torch.cat(all_preds)  # [N, num_bins * 2]


# all_preds = all_preds.view(-1, 2, NUM_BINS)
# all_preds= torch.softmax(all_preds, dim=2)  # Safer if model output wasn't softmaxed yet


# # all_preds = torch.softmax(all_preds, dim=2)
# all_targets = torch.cat(all_targets)  # [N, 2 + num_events]

# # Reshape predictions
# preds_joint = all_preds.view(-1, 2, NUM_BINS)  # [N, 2, T]

# # Get risks (e.g. P(event at t) or cumulative hazard)
# risks_event1 = preds_joint[:, 0, :].numpy()  # [N, T]
# risks_event2 = preds_joint[:, 1, :].numpy()

# # Extract ground truth
# true_time1 = all_targets[:, 0].numpy()
# true_time2 = all_targets[:, 1].numpy()
# event1 = all_targets[:, 2].numpy()
# event2 = all_targets[:, 3].numpy()

# true_bin1 = (true_time1 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)
# true_bin2 = (true_time2 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)

# c_index1 = compute_time_dependent_c_index(risks_event1, true_bin1, event1)
# c_index2 = compute_time_dependent_c_index(risks_event2, true_bin2, event2)

# print(f"🕒 Time-Dependent C-Index Event 1: {c_index1:.4f}")
# print(f"🕒 Time-Dependent C-Index Event 2: {c_index2:.4f}")


# import json



# joint_probs = torch.softmax(all_preds, dim=2)  # [N, 2, T]

# probs_event1 = joint_probs[:, 0, :]  # [N, T]
# probs_event2 = joint_probs[:, 1, :]  # [N, T]

# df["output_event1"] = probs_event1.numpy().tolist()
# df["output_event2"] = probs_event2.numpy().tolist()

# # Optional: convert to JSON strings for CSV safety
# # df["output_event1"] = df["output_event1"].apply(json.dumps)
# # df["output_event2"] = df["output_event2"].apply(json.dumps)

# # Save updated DataFrame
# df.to_csv(f'output_exp{en}.csv', index=False)
# print(f'✅ Output saved to output_exp{en}.csv')


import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"

import torch
import numpy as np
import pandas as pd
import math
from fastai.vision.all import *
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from model import *  # Import your model architecture
from dataset import *  # Import your CustomMultiEventDataset
from loss import *
import json

# Configuration
en = '003'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_TIME_YEARS = 9
BIN_SIZE_YEARS = 0.5
NUM_BINS = int(np.ceil(MAX_TIME_YEARS / BIN_SIZE_YEARS))  # 18 bins

# Time horizons for evaluation
time_horizons_years = [2, 3, 5,7,9]
time_horizons_bins = [int(h / BIN_SIZE_YEARS) for h in time_horizons_years]

# Data columns
label_columns = ["STDY_AGE", "SEX"]
event_time_pairs = [("event", "time_years"), ("event2", "time_years2")]
event_cols = [ev for ev, _ in event_time_pairs]
time_cols = [tm for _, tm in event_time_pairs]
time_bin_cols = [f"time_bin{i+1}" for i in range(len(event_time_pairs))]

# Load test data
TEST_PATH = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox_event2.csv"
df = pd.read_csv(TEST_PATH)

# Clip and bin time columns
for i, (_, time_col) in enumerate(event_time_pairs):
    df[time_col] = df[time_col].clip(upper=MAX_TIME_YEARS)
    df[time_bin_cols[i]] = (
        np.floor(df[time_col] / BIN_SIZE_YEARS)
        .astype(int)
        .clip(0, NUM_BINS - 1)
    )

# Dataset and loader
dataset = CustomMultiEventDataset(
    dataframe=df,
    label_columns=label_columns,
    time_bin_cols=time_bin_cols,
    event_cols=event_cols,
    transform=get_valid_transforms(),
    is_valid=True
)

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

loader = SimpleBatchDataLoader(dataset, batch_size=32)

# Load model
# model = DeepHitCNNJointWithResidual(num_bins=NUM_BINS)
model=ResNet101Residual(num_bins=18)
# model=DeepHitCNNJoint(num_bins=18)
model.load_state_dict(torch.load(f'models/experiment{en}.pth', map_location='cpu'))
model.to(DEVICE).eval()

# Inference loop
all_preds, all_targets = [], []
with torch.no_grad():
    for batch in loader:
        x = batch['x'].to(DEVICE)
        y = batch['y_tensor'].to(DEVICE)
        preds = model(x)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

all_preds = torch.cat(all_preds)
all_targets = torch.cat(all_targets)

# Softmax and reshape
# ... (rest of your code until predictions) ...

# ----- Extract predictions and targets -----
all_preds = all_preds.view(-1, 2, NUM_BINS)
# probs = torch.softmax(all_preds, dim=2).numpy()  # [N, 2, T]
# probs_event1 = probs[:, 0, :]
# probs_event2 = probs[:, 1, :]


logits_event1 = all_preds[:, 0, :]  # shape: [N, T]
logits_event2 = all_preds[:, 1, :]  # shape: [N, T]

probs_event1 = torch.softmax(logits_event1, dim=1).numpy()  # [N, T]
probs_event2 = torch.softmax(logits_event2, dim=1).numpy()  # [N, T]


true_time1 = all_targets[:, 0].numpy()
true_time2 = all_targets[:, 1].numpy()
event1 = all_targets[:, 2].numpy()
event2 = all_targets[:, 3].numpy()

true_bin1 = (true_time1 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)
true_bin2 = (true_time2 / BIN_SIZE_YEARS).astype(int).clip(0, NUM_BINS - 1)

# ----- DeepHit-style time-dependent concordance -----
def compute_time_dependent_c_index(pred_risks, times, events):
    concordant, total = 0, 0
    for i in range(len(times)):
        for j in range(len(times)):
            if i == j:
                continue
            ti, ei = times[i], events[i]
            tj, ej = times[j], events[j]
            if ei == 1 and tj > ti:
                ri, rj = pred_risks[i, ti], pred_risks[j, ti]
                if ri > rj: concordant += 1
                elif ri == rj: concordant += 0.5
                total += 1
    return concordant / total if total > 0 else np.nan

c_index1 = compute_time_dependent_c_index(probs_event1, true_bin1, event1)
c_index2 = compute_time_dependent_c_index(probs_event2, true_bin2, event2)

print(f"\n🕒 Global Time-Dependent C-Index Event 1: {c_index1:.4f}")
print(f"🕒 Global Time-Dependent C-Index Event 2: {c_index2:.4f}")

# ----- C-index and AUC at fixed time horizons -----
from sklearn.metrics import roc_auc_score
from lifelines.utils import concordance_index

time_horizons_years = [2, 3, 5,7,9]
time_horizons_bins = [int(t / BIN_SIZE_YEARS) for t in time_horizons_years]

def evaluate_at_horizon(probs, true_time, event, horizon_bin):
    """Evaluate C-index and AUC at a fixed time horizon (in bins)."""
    cum_risk = probs[:, :horizon_bin + 1].sum(axis=1)

    # Filter patients who had event before or after horizon
    observed = (event == 1)
    occurred_before = (true_time <= (horizon_bin * BIN_SIZE_YEARS))

    y_true = occurred_before[observed]
    y_score = cum_risk[observed]

    # Skip if all labels are same
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan

    c_index = concordance_index(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    return c_index, auc
def compute_time_dependent_c_index_at_horizon(pred_risks, times, events, horizon_bin):
    concordant = 0
    total = 0

    for i in range(len(times)):
        for j in range(len(times)):
            if i == j:
                continue
            ti, ei = times[i], events[i]
            tj, ej = times[j], events[j]

            # Both events must occur before horizon
            if ei == 1 and ej == 1 and ti < tj and tj <= horizon_bin:
                ri = pred_risks[i, ti]
                rj = pred_risks[j, ti]
                if ri > rj:
                    concordant += 1
                elif ri == rj:
                    concordant += 0.5
                total += 1

    return concordant / total if total > 0 else np.nan

print("\n📊 Evaluation at Specific Time Horizons:")
for t_years, t_bin in zip(time_horizons_years, time_horizons_bins):
    c1, a1 = evaluate_at_horizon(probs_event1, true_time1, event1, t_bin)
    c2, a2 = evaluate_at_horizon(probs_event2, true_time2, event2, t_bin)
    print(f"⏱ {t_years}-Year — C-Index Event1: {c1:.4f} | AUC: {a1:.4f} || Event2: {c2:.4f} | AUC: {a2:.4f}")
print("\n📊 Time-Dependent C-Index at Specific Time Horizons:")
for h_years, h_bin in zip(time_horizons_years, time_horizons_bins):
    td_c1 = compute_time_dependent_c_index_at_horizon(probs_event1, true_bin1, event1, h_bin)
    td_c2 = compute_time_dependent_c_index_at_horizon(probs_event2, true_bin2, event2, h_bin)
    print(f"⏱ {h_years}-Year Horizon — TD-CIndex Event1: {td_c1:.4f} | Event2: {td_c2:.4f}")
