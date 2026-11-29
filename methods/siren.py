import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import laplace, sobel
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.transforms import Resize, Compose, ToTensor, Normalize
import matplotlib.pyplot as plt

from skimage.metrics import peak_signal_noise_ratio



class SineLayer(nn.Module):

    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    # initialize weights uniformly
    def init_weights(self):
        # diasble gradient calculation in initialization
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                             1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                             np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):
        
        x = self.linear(input)
        x = x * self.omega_0
        x = torch.sin(x)

        return x


class Siren(nn.Module):
    """ SIREN architecture """

    def __init__(self, in_features, out_features, hidden_features=256, hidden_layers=3, outermost_linear=True,
                 first_omega_0=30, hidden_omega_0=30.):
        super().__init__()

        self.net = []
        self.net.append(SineLayer(in_features, hidden_features,
                                  is_first=True, omega_0=first_omega_0))

        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features,
                                      is_first=False, omega_0=hidden_omega_0))


        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)

            with torch.no_grad(): # weights intialization
                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                              np.sqrt(6 / hidden_features) / hidden_omega_0)

            self.net.append(final_linear)
        else:
            self.net.append(SineLayer(hidden_features, out_features,
                                      is_first=False, omega_0=hidden_omega_0))

        self.net = nn.Sequential(*self.net) # sequential wrapper of SineLayer and Linear

    def forward(self, coords):
        # coords represents the 2D pixel coordinates
        coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return output, coords


def get_mgrid(sidelen1,sidelen2, dim=2):

    if sidelen1 >= sidelen2:
        # use sidelen1 steps to generate the grid
        tensors = tuple(dim * [torch.linspace(-1, 1, steps = sidelen1)])
        mgrid = torch.stack(torch.meshgrid(*tensors), dim = -1)
        # crop it along one axis to fit sidelen2
        minor = int((sidelen1 - sidelen2)/2)
        mgrid = mgrid[:,minor:sidelen2 + minor]

    if sidelen1 < sidelen2:
        tensors = tuple(dim * [torch.linspace(-1, 1, steps = sidelen2)])
        mgrid = torch.stack(torch.meshgrid(*tensors), dim = -1)

        minor = int((sidelen2 - sidelen1)/2)
        mgrid = mgrid[minor:sidelen1 + minor,:]

    # flatten the gird
    mgrid = mgrid.reshape(-1, dim)

    return mgrid


hidden_features = 256
hidden_layers = 7  # after tuning, 3 before
first_omega_0 = 60  # after tuning. 30 before
hidden_omega_0 = 30

learn_rate = 1e-4
total_steps = 2000
save_every = 50

device = torch.device("cuda")


def siren_super_resolution(img_lr_np, factor, img_hr_np):
    torch.manual_seed(0)

    sr_siren = Siren(in_features=2, out_features=3, hidden_features=hidden_features, 
                     hidden_layers=hidden_layers, outermost_linear=True,
                     first_omega_0=first_omega_0, hidden_omega_0=hidden_omega_0).to(device)
    
    h_H, h_W  = img_hr_np.shape[1], img_hr_np.shape[2]
    l_H, l_W  = img_lr_np.shape[1], img_lr_np.shape[2]

    hr_coords = get_mgrid(h_H, h_W).to(device)
    lr_coords = get_mgrid(l_H, l_W).to(device)  #check

    lr_pixels = (torch.from_numpy(img_lr_np)*2-1).permute(1,2,0).reshape(-1,3).to(device)  #*2-1 to turn range into -1 to 1

    optim_sr = torch.optim.Adam(lr=learn_rate, params=sr_siren.parameters())

    best_psnr = -1
    best_iteration = 0
    best_out = None
    history = []


    for step in range(total_steps):
        # Model outputs pixels for LR coordinates
        model_output_lr, _ = sr_siren(lr_coords)

        # Calculate loss against LR ground truth
        loss_sr = ((model_output_lr - lr_pixels)**2).mean()

        if step % save_every == 0 or step == total_steps - 1:

            with torch.no_grad():
                # super_resolved_output, _ = sr_siren(hr_coords)
                super_resolved_output = torch.cat([sr_siren(c)[0] for c in torch.split(hr_coords, 2**18)])   # sby ai, couldnt figure out how to stop machine from runniing out of memory

            # converting to numpy and reshaping, then rearanging colour channels
            sr_img_np = super_resolved_output.cpu().view(h_H, h_W, 3).numpy()
            sr_img_np = sr_img_np.transpose(2,0,1)
            sr_img_np = np.clip((sr_img_np+1)/2 , 0, 1)  #undoing range normalisation

            psrn_gt = peak_signal_noise_ratio(img_hr_np, sr_img_np, data_range=1.0)
            history.append([step,loss_sr.item(),psrn_gt])
            if psrn_gt > best_psnr:
                best_psnr, best_iteration, best_out = psrn_gt, step, sr_img_np

            print('Step: ', step, ' Loss: ', loss_sr.item(), 'PSNR_gt: ', psrn_gt)



        optim_sr.zero_grad()
        loss_sr.backward()
        optim_sr.step()

    return best_out, sr_img_np, best_iteration, history


