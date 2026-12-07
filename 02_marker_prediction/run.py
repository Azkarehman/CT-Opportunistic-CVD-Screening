import subprocess
import sys

def run_training(model, size):
    command = [sys.executable, 'erased_seg.py', model, str(size)]
    subprocess.run(command, check=True)

     # 'resnet152',
    # 'eva02_base_patch14_448.mim_in22k_ft_in22k_in1k', param 88 mil
    # "maxvit_base_tf_512.in21k_ft_in1k" params 119
#     i tried above models to predict cholesterol but they didnt work 

models_to_run = [
    
    # , 'densenet169', 'densenet201', 
    # 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 
   
    # 'resnet152',
    # 'xception41'
    
    
#     'resnet50d',
#     'ghostnet_100',
#     'inception_resnet_v2',
#     'legacy_seresnet50',
#     'nf_regnet_b0',
#      'nf_regnet_b3',
#     'regnetx_032',
#     'res2net50_26w_4s',
#     'rexnetr_100',
#     'convnext_tiny',
    
    
    
    # 'resnet50',
   
    # 
     'efficientnet_b3'
    # 'densenet201',
     # 'resnet152',
    # 'eva02_base_patch14_448.mim_in22k_ft_in22k_in1k',
    # "maxvit_base_tf_512.in21k_ft_in1k"
    # ,'resnet151', 
    # 'densenet161',
    # 'efficientnet_b4', 'efficientnet_b5', 'efficientnet_b6', 'efficientnet_b7',
    # 'exceptionnet_xyz', 'mobilenet_v2', 'mobilenet_v3_small', 'mobilenet_v3_large',
    # 'convnext_small', 'convnext_base', 'convnext_large', 'convnext_xlarge',
    # 'inception_v3'
]
# sizes = [224, 384, 448, 512]
size=512
for model in models_to_run:
    try:
        run_training(model, size)
    except:
        pass
    
    
