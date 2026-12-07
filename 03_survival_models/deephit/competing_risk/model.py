import torch
import torch.nn as nn
from timm import create_model
import torch.nn as nn


class DeepHitCNNJoint(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events

        # Load EfficientNet with intermediate features
        self.backbone = create_model(
            'efficientnet_b3', 
            pretrained=pretrained, 
            in_chans=in_channels, 
            features_only=True  # <- CRITICAL
        )

        # Get output channel size of last feature map
        self.backbone_out_channels = self.backbone.feature_info[-1]['num_chs']  # should be 1536

        # Event-specific CNN heads
        self.event1_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.event2_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Pooling and FC
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),  # ✅ Corrected
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),  # ✅ Corrected
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )


    def forward(self, x):
        feats = self.backbone(x)
        final_feat = feats[-1]  # [B, 1536, H, W]

        # Branch 1
        feat1 = self.event1_cnn(final_feat)
        pooled1 = self.gap(feat1)  # [B, 256, 1, 1]
        out1 = self.fc_joint1(pooled1)  # [B, num_bins]

        # Branch 2
        feat2 = self.event2_cnn(final_feat)
        pooled2 = self.gap(feat2)  # [B, 256, 1, 1]
        out2 = self.fc_joint2(pooled2)  # [B, num_bins]

        return torch.stack([out1, out2], dim=1)  # shape: [B, 2, num_bins]

# //////////////////////////////////////////////////////////////////////////////////////////////


import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

class DeepHitCNNJointWithResidual(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2, use_residual=True):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events
        self.use_residual = use_residual

        # EfficientNet-B3 with feature maps
        self.backbone = create_model(
            'efficientnet_b3', 
            pretrained=pretrained, 
            in_chans=in_channels, 
            features_only=True
        )

        self.backbone_out_channels = self.backbone.feature_info[-1]['num_chs']  # 1536

        if self.use_residual:
            self.input_proj_event1 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)
            self.input_proj_event2 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)

        # Event-specific CNN heads
        self.event1_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.event2_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Pooling and FC
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )
        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

    def forward(self, x):
        x_input = x  # [B, 6, H, W]

        # Backbone features
        feats = self.backbone(x)
        final_feat = feats[-1]  # [B, 1536, H', W']

        # Event 1 with residual from input
        x1 = final_feat
        if self.use_residual:
            res_input1 = self.input_proj_event1(x_input)  # [B, 1536, H, W]
            if res_input1.shape[-2:] != x1.shape[-2:]:
                if res_input1.shape[-2] > 64:  # safeguard for huge tensors
                    res_input1 = F.avg_pool2d(res_input1, kernel_size=4, stride=4)
                res_input1 = F.interpolate(res_input1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
            x1 = x1 + res_input1

        feat1 = self.event1_cnn(x1)
        pooled1 = self.gap(feat1)
        out1 = self.fc_joint1(pooled1)

        # Event 2 with residual from input
        x2 = final_feat
        if self.use_residual:
            res_input2 = self.input_proj_event2(x_input)
            if res_input2.shape[-2:] != x2.shape[-2:]:
                if res_input2.shape[-2] > 64:
                    res_input2 = F.avg_pool2d(res_input2, kernel_size=4, stride=4)
                res_input2 = F.interpolate(res_input2, size=x2.shape[-2:], mode='bilinear', align_corners=False)
            x2 = x2 + res_input2

        feat2 = self.event2_cnn(x2)
        pooled2 = self.gap(feat2)
        out2 = self.fc_joint2(pooled2)

        return torch.stack([out1, out2], dim=1)  # [B, 2, num_bins]


# //////////////////////////////////////////////////////////////////////////////////////////////



import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

class DeepHitCNNJointWithResidualImproved(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, use_residual=True, dropout=0.3):
        super().__init__()
        self.num_bins = num_bins
        self.use_residual = use_residual
        self.dropout = dropout

        # Load EfficientNet-B3 backbone
        self.backbone = create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True
        )
        self.backbone_out_channels = self.backbone.feature_info[-1]['num_chs']  # typically 1536

        # Residual projections from input
        if self.use_residual:
            self.input_proj_event1 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)
            self.input_proj_event2 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)

        # Deeper CNN heads per event
        def make_event_cnn():
            return nn.Sequential(
                nn.Conv2d(self.backbone_out_channels, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        
        self.event1_cnn = make_event_cnn()
        self.event2_cnn = make_event_cnn()

        # Global pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Fully connected heads with dropout
        def make_fc():
            return nn.Sequential(
                nn.Flatten(),
                nn.Dropout(self.dropout),
                nn.Linear(256, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(self.dropout),
                nn.Linear(256, self.num_bins)
            )

        self.fc_joint1 = make_fc()
        self.fc_joint2 = make_fc()

    def forward(self, x):
        x_input = x  # Raw input [B, 6, H, W]
        feats = self.backbone(x)
        final_feat = feats[-1]  # [B, 1536, H', W']

        # Event 1 branch
        x1 = final_feat
        if self.use_residual:
            res_input1 = self.input_proj_event1(x_input)
            if res_input1.shape[-2:] != x1.shape[-2:]:
                if res_input1.shape[-2] > 64:
                    res_input1 = F.avg_pool2d(res_input1, kernel_size=4, stride=4)
                res_input1 = F.interpolate(res_input1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
            x1 = x1 + res_input1

        x1 = self.event1_cnn(x1)
        x1 = self.gap(x1)
        out1 = self.fc_joint1(x1)

        # Event 2 branch
        x2 = final_feat
        if self.use_residual:
            res_input2 = self.input_proj_event2(x_input)
            if res_input2.shape[-2:] != x2.shape[-2:]:
                if res_input2.shape[-2] > 64:
                    res_input2 = F.avg_pool2d(res_input2, kernel_size=4, stride=4)
                res_input2 = F.interpolate(res_input2, size=x2.shape[-2:], mode='bilinear', align_corners=False)
            x2 = x2 + res_input2

        x2 = self.event2_cnn(x2)
        x2 = self.gap(x2)
        out2 = self.fc_joint2(x2)

        return torch.stack([out1, out2], dim=1)  # [B, 2, num_bins]





import torch
import torch.nn as nn
from timm import create_model

class DeepHitSplitEffNet(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events

        # Load EfficientNet-B3 with minimal extra layers
        full_model = create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True
        )

        # Use the stem
        self.stem = full_model.conv_stem
        stem_out = self.stem.out_channels
        self.bn1 = nn.BatchNorm2d(stem_out)
        self.act1 = nn.SiLU()

        # Shared: early layers
        self.shared_backbone = nn.Sequential(*full_model.blocks[:6])  # Layers 0–4

        # Event-specific: last layers
        self.event1_backbone = nn.Sequential(*full_model.blocks[6:7])  # Minimal layers for event 1
        self.event2_backbone = nn.Sequential(*full_model.blocks[6:7])  # Minimal layers for event 2

        # Use global avg pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Final output channels based on last block used
        out_channels = full_model.feature_info[-1]['num_chs']
        # block[6] = last used

        # Linear heads (no extra CNNs)
        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_channels, num_bins)
        )

        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_channels, num_bins)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.act1(x)

        x_shared = self.shared_backbone(x)

        x1 = self.event1_backbone(x_shared)
        x2 = self.event2_backbone(x_shared)

        x1 = self.gap(x1)
        x2 = self.gap(x2)

        out1 = self.fc_joint1(x1)
        out2 = self.fc_joint2(x2)

        return torch.stack([out1, out2], dim=1)


    

import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

class DeepHitSplitEffNetWithResNet(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2, use_residual=True):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events
        self.use_residual = use_residual

        # Load EfficientNet-B3 backbone
        full_model = create_model(
            'efficientnet_b3',
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True
        )

        # Split backbone
        self.shared_backbone = nn.Sequential(*full_model.blocks[:5])
        self.event1_backbone = nn.Sequential(*full_model.blocks[5:])
        self.event2_backbone = nn.Sequential(*full_model.blocks[5:])

        # Stem
        self.stem = full_model.conv_stem
        self.bn1 = nn.BatchNorm2d(self.stem.out_channels)
        self.act1 = nn.SiLU()

        # Channel sizes
        self.shared_out_channels = full_model.feature_info[4]['num_chs']  # output of block 4 (e.g., 136)
        self.backbone_out_channels = full_model.feature_info[-1]['num_chs']  # output of block 7 (e.g., 1536)

        # Skip connection setup
        # Set projection channels ONCE and reuse


        self.proj_channels = 64

        if self.use_residual:
            self.input_proj_event1 = nn.Conv2d(in_channels, self.proj_channels, kernel_size=1)
            self.input_proj_event2 = nn.Conv2d(in_channels, self.proj_channels, kernel_size=1)

            self.concat_reduce1 = nn.Conv2d(136 + self.proj_channels, 136, kernel_size=1)
            self.concat_reduce2 = nn.Conv2d(136 + self.proj_channels, 136, kernel_size=1)
        # Event-specific CNN heads
        self.event1_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.event2_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Pooling and FC heads
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )
        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

    def forward(self, x):
        x_input = x  # raw input

        # Stem + activation
        x = self.stem(x)
        x = self.bn1(x)
        x = self.act1(x)

        # Shared backbone features
        x_shared = self.shared_backbone(x)
        

        # Event 1 branch with input skip
        if self.use_residual:
            res_input1 = self.input_proj_event1(x_input)
            if res_input1.shape[-2:] != x_shared.shape[-2:]:
                res_input1 = F.interpolate(res_input1, size=x_shared.shape[-2:], mode='bilinear', align_corners=False)
            # print("x_shared:", x_shared.shape, "res_input1:", res_input1.shape)
            # exit()
            x_event1_input = torch.cat([x_shared, res_input1], dim=1)
            x_event1_input = self.concat_reduce1(x_event1_input)
        else:
            x_event1_input = x_shared


        x1 = self.event1_backbone(x_event1_input)
        x1 = self.event1_cnn(x1)
        x1 = self.gap(x1)
        out1 = self.fc_joint1(x1)

        # Event 2 branch with input skip
        if self.use_residual:
            res_input2 = self.input_proj_event2(x_input)
            if res_input2.shape[-2:] != x_shared.shape[-2:]:
                res_input2 = F.interpolate(res_input2, size=x_shared.shape[-2:], mode='bilinear', align_corners=False)
            x_event2_input = torch.cat([x_shared, res_input2], dim=1)
            x_event2_input = self.concat_reduce2(x_event2_input)
        else:
            x_event2_input = x_shared

        x2 = self.event2_backbone(x_event2_input)
        x2 = self.event2_cnn(x2)
        x2 = self.gap(x2)
        out2 = self.fc_joint2(x2)

        return torch.stack([out1, out2], dim=1)


    
    
class DeepHitSplitConvNeXt(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2, model_name='convnextv2_tiny'):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events

        model = create_model(model_name, pretrained=pretrained, in_chans=in_channels, features_only=False)

        # ConvNeXt structure (assumed):
        # model.stem → model.stages (ModuleList with 4 stages) → model.head
        # Use stem + first 2 stages as shared; last 2 as event-specific

        self.stem = model.stem
        self.shared_backbone = nn.Sequential(*model.stages[:2])  # stages 0–1
        self.event1_backbone = nn.Sequential(*model.stages[2:])  # stages 2–3
        self.event2_backbone = nn.Sequential(*model.stages[2:])  # stages 2–3

        # self.backbone_out_channels = 1024  # for convnextv2_base
        self.backbone_out_channels = 768

        # Optional additional CNN heads per event
        self.event1_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.event2_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

    def forward(self, x):
        x = self.stem(x)               # Conv stem
        x = self.shared_backbone(x)    # Shared early blocks

        x1 = self.event1_backbone(x)   # Event 1-specific
        x1 = self.event1_cnn(x1)
        x1 = self.gap(x1)
        out1 = self.fc_joint1(x1)

        x2 = self.event2_backbone(x)   # Event 2-specific
        x2 = self.event2_cnn(x2)
        x2 = self.gap(x2)
        out2 = self.fc_joint2(x2)

        return torch.stack([out1, out2], dim=1)

    
import torch
import torch.nn as nn
from timm import create_model

class DeepHitSplitResNet(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, backbone_name='resnet50'):
        super().__init__()
        self.num_bins = num_bins

        # Load ResNet model (features_only removes the classifier)
        full_model = create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=False  # we'll extract layers manually
        )

        # Extract individual layers
        self.stem = nn.Sequential(
            full_model.conv1,   # [B, 64, H/2, W/2]
            full_model.bn1,
            full_model.act1,
            full_model.maxpool  # [B, 64, H/4, W/4]
        )

        # Shared backbone: layer1, layer2, layer3
        self.shared_backbone = nn.Sequential(
            full_model.layer1,
            full_model.layer2,
            full_model.layer3
        )

        # Event-specific: layer4
        self.event1_backbone = full_model.layer4
        self.event2_backbone = full_model.layer4

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Output channels from layer4 (512 for ResNet-34)
        out_channels = full_model.fc.in_features

        # Event-specific FC heads
        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_channels, num_bins)
        )
        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_channels, num_bins)
        )

    def forward(self, x):
        x = self.stem(x)
        x_shared = self.shared_backbone(x)

        x1 = self.event1_backbone(x_shared)
        x2 = self.event2_backbone(x_shared)

        x1 = self.gap(x1)
        x2 = self.gap(x2)

        out1 = self.fc_joint1(x1)
        out2 = self.fc_joint2(x2)

        return torch.stack([out1, out2], dim=1)

    
    
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

class ResNet101Residual(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, num_events=2, use_residual=True):
        super().__init__()
        self.num_bins = num_bins
        self.num_events = num_events
        self.use_residual = use_residual

        # Load ResNet-101
        self.backbone = create_model(
            'resnet34',
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True
        )
        self.backbone_out_channels = self.backbone.feature_info[-1]['num_chs']  # Usually 2048 for ResNet-101

        if self.use_residual:
            self.input_proj_event1 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)
            self.input_proj_event2 = nn.Conv2d(in_channels, self.backbone_out_channels, kernel_size=1)

        # Event-specific CNN heads
        self.event1_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.event2_cnn = nn.Sequential(
            nn.Conv2d(self.backbone_out_channels, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc_joint1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )
        self.fc_joint2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_bins)
        )

    def forward(self, x):
        x_input = x  # [B, 6, H, W]

        feats = self.backbone(x)
        final_feat = feats[-1]  # [B, 2048, H', W']

        # Event 1
        x1 = final_feat
        if self.use_residual:
            res_input1 = self.input_proj_event1(x_input)
            if res_input1.shape[-2:] != x1.shape[-2:]:
                if res_input1.shape[-2] > 64:
                    res_input1 = F.avg_pool2d(res_input1, kernel_size=4, stride=4)
                res_input1 = F.interpolate(res_input1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
            x1 = x1 + res_input1

        feat1 = self.event1_cnn(x1)
        pooled1 = self.gap(feat1)
        out1 = self.fc_joint1(pooled1)

        # Event 2
        x2 = final_feat
        if self.use_residual:
            res_input2 = self.input_proj_event2(x_input)
            if res_input2.shape[-2:] != x2.shape[-2:]:
                if res_input2.shape[-2] > 64:
                    res_input2 = F.avg_pool2d(res_input2, kernel_size=4, stride=4)
                res_input2 = F.interpolate(res_input2, size=x2.shape[-2:], mode='bilinear', align_corners=False)
            x2 = x2 + res_input2

        feat2 = self.event2_cnn(x2)
        pooled2 = self.gap(feat2)
        out2 = self.fc_joint2(pooled2)

        return torch.stack([out1, out2], dim=1)  # [B, 2, num_bins]

    

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

class DeepHitCustomEventCNN(nn.Module):
    def __init__(self, num_bins=10, in_channels=3, pretrained=True, use_residual=True):
        super().__init__()
        self.num_bins = num_bins
        self.use_residual = use_residual

        # Load EfficientNet-B3
        full_model = create_model('efficientnet_b3', pretrained=pretrained, in_chans=in_channels, features_only=True)

        # Shallow shared backbone
        self.stem = full_model.conv_stem
        self.bn1 = nn.BatchNorm2d(self.stem.out_channels)
        self.act1 = nn.SiLU()
        self.shared_backbone = nn.Sequential(*full_model.blocks[:3])  # blocks 0–2

        self.shared_out_channels = full_model.feature_info[2]['num_chs']  # after block 2

        # Residual projection
        if use_residual:
            self.input_proj1 = nn.Conv2d(in_channels, self.shared_out_channels, kernel_size=1)
            self.input_proj2 = nn.Conv2d(in_channels, self.shared_out_channels, kernel_size=1)

        # Event-specific CNNs (deeper)
        def make_event_cnn():
            return nn.Sequential(
                nn.Conv2d(self.shared_out_channels, 512, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(256, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(128, 64, kernel_size=3, padding=1),
                nn.ReLU()
            )

        self.event1_cnn = make_event_cnn()
        self.event2_cnn = make_event_cnn()

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_bins)
        )

        self.fc2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_bins)
        )

    def forward(self, x):
        x_input = x  # [B, 6, H, W]

        # Stem + activation
        x = self.stem(x)
        x = self.bn1(x)
        x = self.act1(x)

        # Shared feature extraction
        shared_feat = self.shared_backbone(x)  # [B, C, H', W']

        # Event 1 branch
        x1 = shared_feat
        if self.use_residual:
            r1 = self.input_proj1(x_input)
            r1 = F.interpolate(r1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
            x1 = x1 + r1

        x1 = self.event1_cnn(x1)
        x1 = self.gap(x1)
        out1 = self.fc1(x1)

        # Event 2 branch
        x2 = shared_feat
        if self.use_residual:
            r2 = self.input_proj2(x_input)
            r2 = F.interpolate(r2, size=x2.shape[-2:], mode='bilinear', align_corners=False)
            x2 = x2 + r2

        x2 = self.event2_cnn(x2)
        x2 = self.gap(x2)
        out2 = self.fc2(x2)

        return torch.stack([out1, out2], dim=1)  # [B, 2, num_bins]
