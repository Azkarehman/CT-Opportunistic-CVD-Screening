import torch
import torch.nn as nn
from timm import create_model
import torch.nn as nn
from fastai.metrics import Metric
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


    

class TimeDependentCIndexJoint(Metric):
    def __init__(self, event=0, horizon_bin=26, num_bins=26):
        self.event = event
        self.horizon_bin = horizon_bin  # bin corresponding to time horizon (e.g., 10 = 5 years for 0.5-year bins)
        self.num_bins = num_bins
        self.preds, self.targets = [], []
        self._name = f"fixed_c_index_event{event}"

    def reset(self):
        self.preds, self.targets = [], []

    def accumulate(self, learn):
        self.preds.append(learn.pred.detach().cpu())
        self.targets.append(learn.yb[0].detach().cpu())

    @property
    def value(self):
        preds = torch.cat(self.preds)  # [B, 2, num_bins]
        targets = torch.cat(self.targets)  # [B, 4]

        if self.event == 0:
            event_time = targets[:, 0]
            event_indicator = targets[:, 2]
        else:
            event_time = targets[:, 1]
            event_indicator = targets[:, 3]

        joint_probs = torch.softmax(preds, dim=2)  # [B, 2, T]
        # risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, self.horizon_bin]
        if self.horizon_bin >= self.num_bins:
            risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, -1]
        else:
            risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, self.horizon_bin]


        return self._c_index(risk_at_horizon.numpy(), event_time.numpy(), event_indicator.numpy())

    def _c_index(self, risk, time, event):
        N = len(risk)
        concordant = 0
        permissible = 0

        for i in range(N):
            for j in range(N):
                if i == j: continue
                if (time[i] < time[j] and event[i] == 1):
                    permissible += 1
                    if risk[i] > risk[j]: concordant += 1
                    elif risk[i] == risk[j]: concordant += 0.5

        if permissible == 0: return 0.5
        return concordant / permissible


class TimeDependentCIndexJoint2(Metric):
    def __init__(self, event=0, horizon_bin=10, num_bins=26):
        self.event = event
        self.horizon_bin = horizon_bin  # bin corresponding to time horizon (e.g., 10 = 5 years for 0.5-year bins)
        self.num_bins = num_bins
        self.preds, self.targets = [], []
        self._name = f"fixed_c_index_event{event}"

    def reset(self):
        self.preds, self.targets = [], []

    def accumulate(self, learn):
        self.preds.append(learn.pred.detach().cpu())
        self.targets.append(learn.yb[0].detach().cpu())

    @property
    def value(self):
        preds = torch.cat(self.preds)  # [B, 2, num_bins]
        targets = torch.cat(self.targets)  # [B, 4]

        if self.event == 0:
            event_time = targets[:, 0]
            event_indicator = targets[:, 2]
        else:
            event_time = targets[:, 1]
            event_indicator = targets[:, 3]

        joint_probs = torch.softmax(preds, dim=2)  # [B, 2, T]
        # risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, self.horizon_bin]
        if self.horizon_bin >= self.num_bins:
            risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, -1]
        else:
            risk_at_horizon = torch.cumsum(joint_probs[:, self.event], dim=1)[:, self.horizon_bin]


        return self._c_index(risk_at_horizon.numpy(), event_time.numpy(), event_indicator.numpy())

    def _c_index(self, risk, time, event):
        N = len(risk)
        concordant = 0
        permissible = 0

        for i in range(N):
            for j in range(N):
                if i == j: continue
                if (time[i] < time[j] and event[i] == 1):
                    permissible += 1
                    if risk[i] > risk[j]: concordant += 1
                    elif risk[i] == risk[j]: concordant += 0.5

        if permissible == 0: return 0.5
        return concordant / permissible

    
    
    

def cumulative_incidence(preds):
    """Compute cumulative incidence from DeepHit outputs."""
    return torch.cumsum(preds, dim=1)



import torch
import torch.nn as nn

# class DeepHitJointLoss(nn.Module):
#     def __init__(self, alpha=1.0, beta=1.0, sigma=2.0, num_events=2, num_bins=26, debug=False):
#         super().__init__()
#         self.alpha = alpha
#         self.beta = beta
#         self.sigma = sigma
#         self.num_events = num_events
#         self.num_bins = num_bins
#         self.debug = debug

#     def forward(self, preds, targets):
#         if self.debug:
#             print(f"\n[DEBUG] preds.shape: {preds.shape}")
#             print(f"[DEBUG] targets.shape: {targets.shape}")

#         probs = torch.softmax(preds, dim=1)
#         if self.debug:
#             print(f"[DEBUG] probs.min(): {probs.min().item()}, max(): {probs.max().item()}")
#         if torch.isnan(probs).any():
#             print("[ERROR] NaN detected in softmax probs!")

#         joint = probs.view(-1, self.num_events, self.num_bins)
#         if self.debug:
#             print(f"[DEBUG] joint.shape: {joint.shape}")

#         loglik_loss = 0.0
#         ranking_loss = 0.0

#         for i in range(self.num_events):
#             time_bin = targets[:, i].long().clamp(0, self.num_bins - 1)
#             event = targets[:, i + self.num_events].float()

#             if self.debug:
#                 print(f"[DEBUG] event[{i}].sum(): {event.sum().item()}")
#                 print(f"[DEBUG] time_bin[{i}].min(): {time_bin.min().item()}, max(): {time_bin.max().item()}")

#             mask_event = event == 1
#             mask_censor = event == 0

#             prob = joint[torch.arange(len(event)), i, time_bin]
#             prob = torch.clamp(prob, min=1e-7)
#             ll_event = -torch.log(prob)
#             ll_event_mean = ll_event[mask_event].mean() if mask_event.any() else torch.tensor(0.0, device=event.device)

#             cif = torch.cumsum(joint[:, i], dim=1)
#             prob_censor = 1.0 - cif[torch.arange(len(event)), time_bin]
#             prob_censor = torch.clamp(prob_censor, min=1e-7)
#             ll_censor = -torch.log(prob_censor)
#             ll_censor_mean = ll_censor[mask_censor].mean() if mask_censor.any() else torch.tensor(0.0, device=event.device)

#             if self.debug:
#                 print(f"[DEBUG] ll_event[{i}].mean(): {ll_event_mean.item()}")
#                 print(f"[DEBUG] ll_censor[{i}].mean(): {ll_censor_mean.item()}")
#                 print(f"[DEBUG] prob_censor min: {prob_censor.min().item()}")
#                 print(f"[DEBUG] any prob_censor < 0? {(prob_censor < 0).any().item()}")

#             loglik_loss += ll_event_mean + ll_censor_mean

#             risk = cif[:, -1]
#             r_loss = self._ranking_loss(risk, time_bin, event)
#             if self.debug:
#                 print(f"[DEBUG] ranking_loss[{i}]: {r_loss.item()}")
#                 print(f"[DEBUG] likelihood_loss[{i}]: {loglik_loss.item()}")

#             ranking_loss += r_loss

#         total_loss = (self.alpha * loglik_loss + self.beta * ranking_loss) / self.num_events

#         if self.debug:
#             print(f"[DEBUG] total_loss: {total_loss.item()}")

#         return total_loss

#     def _ranking_loss(self, risk, time_bin, event):
#         n = len(risk)
#         loss = 0.0
#         pairs = 0

#         for i in range(n):
#             if event[i] != 1:
#                 continue
#             for j in range(n):
#                 if i == j: continue
#                 if time_bin[i] < time_bin[j]:
       
#                     diff = (risk[i] - risk[j]) / self.sigma

#                     # ✅ clamp to avoid overflow
#                     diff = torch.clamp(diff, min=-20, max=20)

#                     loss += torch.exp(diff)
#                     pairs += 1

#         if pairs == 0:
#             return torch.tensor(0.0, device=risk.device)
#         return loss / pairs

import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepHitJointLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, sigma=2.0, num_events=2, num_bins=26, debug=False):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
        self.num_events = num_events
        self.num_bins = num_bins
        self.debug = debug

    def forward(self, preds, targets):
        B = preds.size(0)

        probs = F.softmax(preds, dim=1)
        joint = probs.view(B, self.num_events, self.num_bins)

        loglik_loss = 0.0
        ranking_loss = 0.0

        for i in range(self.num_events):
            time_bin = targets[:, i].long().clamp(0, self.num_bins - 1)
            event = targets[:, i + self.num_events].float()

            mask_event = event == 1
            mask_censor = event == 0

            # ----- EVENT likelihood -----
            prob = joint[torch.arange(B), i, time_bin]
            prob = torch.clamp(prob, min=1e-7)
            ll_event = -torch.log(prob)
            ll_event_mean = ll_event[mask_event].mean() if mask_event.any() else torch.tensor(0.0, device=event.device)

            # ----- CENSOR likelihood -----
            cif = torch.cumsum(joint[:, i], dim=1)
            prob_censor = 1.0 - cif[torch.arange(B), time_bin]
            prob_censor = torch.clamp(prob_censor, min=1e-7)
            ll_censor = -torch.log(prob_censor)
            ll_censor = torch.clamp(ll_censor, max=10.0)  # ✅ clamp censor loss to avoid log(1e-7)
            ll_censor_mean = ll_censor[mask_censor].mean() if mask_censor.any() else torch.tensor(0.0, device=event.device)

            # ----- Risk ranking loss -----
            risk = cif[:, -1]
            r_loss = self._ranking_loss(risk, time_bin, event)

            # ----- Combine -----
            loglik_loss += ll_event_mean + ll_censor_mean
            ranking_loss += r_loss

            # ----- Debug prints -----
            if self.debug:
                print(f"\n[DEBUG] event[{i}]")
                print(f"  -> event count: {mask_event.sum().item()}  censor count: {mask_censor.sum().item()}")
                print(f"  -> ll_event_mean  = {ll_event_mean.item():.4f}")
                print(f"  -> ll_censor_mean = {ll_censor_mean.item():.4f}")
                print(f"  -> ranking_loss   = {r_loss.item():.4f}")
                print(f"  -> min censor prob = {prob_censor.min().item():.6f}")

        # Final average across events
        total_loss = (self.alpha * loglik_loss + self.beta * ranking_loss) / self.num_events

        if self.debug:
            print(f"[DEBUG] final total_loss = {total_loss.item():.4f}")

        return total_loss

    def _ranking_loss(self, risk, time_bin, event):
        n = len(risk)
        loss = 0.0
        pairs = 0

        for i in range(n):
            if event[i] != 1:
                continue
            for j in range(n):
                if i == j:
                    continue
                if time_bin[i] < time_bin[j]:
                    diff = (risk[i] - risk[j]) / self.sigma
                    diff = torch.clamp(diff, min=-20, max=20)
                    loss += torch.exp(diff)
                    pairs += 1

        return loss / pairs if pairs > 0 else torch.tensor(0.0, device=risk.device)


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class DeepHitJointLoss(nn.Module):
#     """
#     Two-event (+ censor) DeepHit loss.
#     Expects `targets` laid out as:
#         [tb_evt1 , tb_evt2 , flag_evt1 , flag_evt2]
#     where each flag is 1 = event occurred, 0 = not.
#     """
#     def __init__(self,
#                  alpha: float = 1.0,
#                  beta : float = 1.0,
#                  sigma: float = 2.0,
#                  num_events: int = 2,
#                  num_bins  : int = 26,
#                  debug: bool = True):
#         super().__init__()
#         self.E      = num_events
#         self.T      = num_bins
#         self.alpha  = alpha
#         self.beta   = beta
#         self.sigma  = sigma
#         self.debug  = debug

#     # ------------------------------------------------------------------ #
#     def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
#         B = preds.size(0)

#         # --------- unpack targets ---------
#         tb   = targets[:, :self.E].long().clamp_(0, self.T - 1)
#         ev   = targets[:, self.E:self.E*2].float()
#         cens = (ev.sum(dim=1) == 0)

#         # --------- probabilities ----------
#         probs = F.softmax(preds, dim=1)
#         joint = probs.view(B, self.E, self.T)
#         cif   = torch.cumsum(joint, dim=2)
#         surv  = 1.0 - cif.sum(dim=1)

#         # --------- neg log-likelihood ------
#         neg_ll = torch.zeros(B, device=preds.device)

#         for k in range(self.E):
#             mask_k = ev[:, k] == 1
#             if mask_k.any():
#                 neg_ll[mask_k] = -torch.log(
#                     torch.clamp(joint[mask_k, k, tb[mask_k, k]], 1e-7)
#                 )

#         if cens.any():
#             tb_c = tb[cens, 0]
#             neg_ll[cens] = -torch.log(
#                 torch.clamp(surv[cens, tb_c], 1e-7)
#             )

#         # --------- fixed 50/50 weighting -----
#         evt_loss = neg_ll[~cens].mean() if (~cens).any() else torch.tensor(0.0, device=preds.device)
#         cen_loss = neg_ll[cens].mean()  if cens.any()      else torch.tensor(0.0, device=preds.device)
#         loglik = 0.5 * evt_loss + 0.5 * cen_loss

#         # --------- ranking loss --------------
#         risk     = cif.sum(dim=1)[:, -1]
#         time_obs = tb.min(dim=1).values
#         ranking  = self._ranking_loss(risk, time_obs, ~cens)

#         # --------- debug prints --------------
#         if self.debug:
#             n_evt0 = int((ev[:, 0] == 1).sum())
#             n_evt1 = int((ev[:, 1] == 1).sum())
#             n_cens = int(cens.sum())
#             print(f"[DEBUG] batch size={B}  evt0={n_evt0}  evt1={n_evt1}  cens={n_cens}")
#             print(f"[DEBUG] evt_loss={evt_loss.item():.4f}  cen_loss={cen_loss.item():.4f}")
#             print(f"[DEBUG] loglik={loglik.item():.4f}  ranking={ranking.item():.4f}")
#             if n_evt0:
#                 print(f"[DEBUG]  mean −log p(evt0) = {neg_ll[ev[:,0]==1].mean().item():.4f}")
#             if n_evt1:
#                 print(f"[DEBUG]  mean −log p(evt1) = {neg_ll[ev[:,1]==1].mean().item():.4f}")
#             if n_cens:
#                 print(f"[DEBUG]  mean −log p(cens)  = {neg_ll[cens].mean().item():.4f}")

#         # --------- total loss ----------------
#         return self.alpha * loglik + self.beta * ranking


#         # ------------------------------------------------------------------ #
#     def _ranking_loss(self,
#                           risk    : torch.Tensor,
#                           time_bin: torch.Tensor,
#                       is_event: torch.Tensor) -> torch.Tensor:
#         """
#         Pair-wise ranking loss (DeepHit style).
#         • `risk`      – scalar risk per sample (higher = riskier)
#         • `time_bin`  – observed time-bin of each sample
#         • `is_event`  – bool, True if sample experienced an event
#         """
#         idx = is_event.bool()
#         loss, n_pairs = 0.0, 0

#         for i in torch.where(idx)[0]:
#             earlier = time_bin < time_bin[i]        # rows that lived longer
#             if earlier.any():
#                 diff  = (risk[i] - risk[earlier]) / self.sigma
#                 loss += torch.exp(torch.clamp(diff, -20, 20)).sum()
#                 n_pairs += earlier.sum().item()

#         return loss / n_pairs if n_pairs else torch.tensor(0.0, device=risk.device)

