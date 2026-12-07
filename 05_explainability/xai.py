import torch
import torch.nn.functional as F
import torch as nn
import matplotlib.pyplot as plt
import numpy as np
from timm.models import create_model
from PIL import Image
class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.layer = layer
        self.gradients = None
        self.forward_hook()
    def forward_hook(self):
        def get_gradients(module, input, output):
            self.gradients = output[0].detach()
        layer =self.layer
        layer.register_forward_hook(get_gradients)
    def generate_heatmap(self, output_index, grad_output):
        gradients = self.gradients
        activations = self.activations.squeeze(0).cpu().data.numpy()
        pooled_gradients = torch.mean(gradients, dim=[1, 2]).cpu().numpy()
        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]
        heatmap = np.maximum(activations.sum(axis=0), 0)
        heatmap /= np.max(heatmap)
        return heatmap

    def forward(self, x, mask):
        self.activations = None
        def save_activation(module, input, output):
            self.activations = output[0]
        layer =self.layer
        layer.register_forward_hook(save_activation)
        output = self.model(x)
        selected_output = output * torch.tensor(mask, device=output.device)
        print(selected_output)
        
        self.model.zero_grad()
        selected_output.backward(torch.ones_like(selected_output))
        heatmap = self.generate_heatmap(mask.index(1), selected_output)
        return heatmap
    def resize_heatmap(self, heatmap, original_image):
        original_size = original_image.shape[2], original_image.shape[1]  # (Width, Height)
        heatmap_resized = resize_heatmap(heatmap, original_size)
        original_image_np = original_image.cpu().permute(1, 2, 0).numpy()
        return original_image_np,heatmap_resized
def resize_heatmap(heatmap, new_size):
    heatmap_pil = Image.fromarray(np.uint8(plt.cm.jet(heatmap)*255))
    return heatmap_pil.resize(new_size, Image.BILINEAR) 

class GuidedGradCAM:
    def __init__(self, model, grad_cam_layer, silu_layers):
        self.model = model
        self.grad_cam_layer = grad_cam_layer
        self.silu_layers = silu_layers
        self.activations = None
        self.gradients = None
        self.register_hooks()
        self.input_size=512
        self.op=None
        
    def register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output
        def backward_hook(module, grad_in, grad_out):
            if grad_in[0] is not None:
                # print(grad_in[0].min())
                clamped=(torch.clamp(grad_in[0], min=0.0),)
                # print(clamped[0].min())
                return clamped
        def grad_cam_backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]
        self.grad_cam_layer.register_backward_hook(grad_cam_backward_hook)
        self.grad_cam_layer.register_forward_hook(forward_hook)
        for layer in self.silu_layers:
            layer.register_backward_hook(backward_hook)
            
    def generate_grad_cam_heatmap(self):
        gradients = self.gradients
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3]).cpu().numpy()
        activations = self.activations.squeeze(0).cpu().data.numpy()
        if activations.shape[0] != len(pooled_gradients):
            raise ValueError(f"Mismatch in channels: activations have {activations.shape[0]} channels, but pooled_gradients have {len(pooled_gradients)} elements.")
        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]
        heatmap = np.maximum(activations.sum(axis=0), 0)
        heatmap = cv2.resize(heatmap, (self.input_size, self.input_size)) 
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
        return heatmap

    def generate_guided_gradients(self, input_image, mask):
        input_image.requires_grad_(True)
        self.model.zero_grad()
        output = self.model(input_image)
        selected_output = output * torch.tensor(mask, device=output.device)
        # print(selected_output)
        self.op=selected_output
        self.model.zero_grad()
        
        selected_output.backward(torch.ones_like(selected_output))
        
        guided_gradients = input_image.grad.cpu().data.numpy()[0]
        return guided_gradients

    def forward(self, input_image, mask):
        guided_gradients = self.generate_guided_gradients(input_image, mask)
        self.model(input_image)
        grad_cam_heatmap = self.generate_grad_cam_heatmap()
        guided_grad_cam = np.zeros_like(guided_gradients)
        # print(guided_grad_cam.shape)
        for i in range(guided_gradients.shape[0]):
            guided_grad_cam[i] = np.multiply((guided_gradients[i]), grad_cam_heatmap) #-guided_gradients.min()
        return guided_grad_cam,self.op

import cv2
from collections import OrderedDict
class GuidedBackProp:
    def __init__(self, model, silu_layers):
        self.model = model
        self.silu_layers = silu_layers
        self.register_hooks()
        self.op= None
        
    def register_hooks(self):
        def backward_hook(module, grad_in, grad_out):
            if grad_in[0] is not None:
                return (torch.clamp(grad_in[0], min=0.0),)

        for layer in self.silu_layers:
            layer.register_backward_hook(backward_hook)

    def generate_guided_gradients(self, input_image,mask):
        input_image.requires_grad_(True)
        self.model.zero_grad()
        output = self.model(input_image)
        # score = output[:, output.max(1)[-1]].sum()
        # score.backward()
        selected_output = output * torch.tensor(mask, device=output.device)
        # print(selected_output)
        # print(selected_output.shape)
        # print(output.shape)
        # print(torch.ones_like(selected_output))
        # print(selected_output)
        self.op=selected_output
        self.model.zero_grad()
        selected_output.backward(torch.ones_like(selected_output))
        guided_gradients = (input_image.grad.cpu().data.numpy()[0])
        return guided_gradients

    def forward(self, input_image,mask):
        guided_gradients = self.generate_guided_gradients(input_image,mask)
        return guided_gradients,self.op



