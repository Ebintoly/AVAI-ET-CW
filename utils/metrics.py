import numpy as np
import torch
import lpips
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def psnr(real,new):
    return peak_signal_noise_ratio(real,np.clip(new,0,1), data_range=1.0)

def ssim(real,new):
    return structural_similarity(real.transpose(1,2,0), np.clip(new,0,1).transpose(1,2,0), channel_axis=-1, data_range=1.0)  # clip ensure values are within 0,1, channel axis tells it that colour vales are in last dimension

loss_fn_alex = lpips.LPIPS(net='alex',verbose=False) # best forward scores

def lpips_score(real,new):

    img0 = torch.from_numpy(real.copy()) * 2 - 1 # scaling from [0,1] to [-1,1]
    img1 = torch.from_numpy(np.clip(new,0,1))*2-1
    return loss_fn_alex(img0, img1).item()