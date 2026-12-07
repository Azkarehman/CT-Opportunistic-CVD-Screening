import numpy as np
import torch
import torch.nn as nn
import torch.autograd as autograd
    

class SmoothGrad:
    def __init__(self, model, n=1, noise_level=0.):
        self.model = model
        self.model.eval()
        
        self.n = n
        self.noise_level = noise_level
        
    @torch.enable_grad()
    def perturb(self, x, y,mask):
        '''
        x: (bsz, ch, h, w)
        y: (bsz, c) if multi-class else (bsz) 
        '''
        bsz, c, h, w = x.shape
        # print(y.shape,bsz,c,h,w)
        mean = torch.zeros(*(bsz * self.n, c, h, w), device=x.device)
        x_max = x.view(bsz, -1).max(dim=1)[0]
        x_min = x.view(bsz, -1).min(dim=1)[0]
        std = self.noise_level * (x_max - x_min)
        std = std.repeat_interleave(self.n, dim=0)[:, None, None, None]
        y = y.repeat_interleave(self.n, dim=0)
        self.model.zero_grad()
        noise = torch.normal(mean=mean, std=std)
        # print(noise.min(),noise.max())
        adv_x = x.repeat_interleave(self.n, dim=0) + noise
        adv_x.requires_grad = True
        o = self.model(adv_x)
        # if len(y.shape) == 1:
        #     o_tar = torch.gather(o, dim=1, index=y[:, None].long()).sum()
        # else:
        #     o_tar = -o[y==0].sum() + o[y==1].sum()
        #     # print("here")
        #     # o_tar=y.sum()
        o=torch.tensor(mask)*o
        o_tar = o.sum()
        adv = autograd.grad(o_tar, adv_x, grad_outputs=None, retain_graph=False)[0]
        smooth_grad = adv.reshape(bsz, self.n, c, h, w).mean(dim=1)
        #==================================================================================
        # adv = autograd.grad(o_tar, adv_x, grad_outputs=None, retain_graph=False)[0]
        # adv = adv.reshape(bsz, self.n, c, h, w)
        # # Normalize gradients for each noisy input
        # norm = torch.sqrt(torch.sum(adv ** 2, dim=[2, 3, 4], keepdim=True))
        # normalized_adv = adv / (norm + 1e-10)  # Adding a small value to avoid division by zero
        # smooth_grad = normalized_adv.mean(dim=1)
        adv_x.requires_grad = False
        #===================================================================================
        # return smooth_grad
        return np.abs(x.numpy()*smooth_grad.numpy()),o_tar