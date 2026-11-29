
import numpy as np
import torch

from skimage.metrics import peak_signal_noise_ratio
from models import get_net
from models.downsampler import Downsampler
from utils.common_utils import get_noise, np_to_torch, get_params, optimize, torch_to_np



INPUT = 'noise' # 'meshgrid'
pad = 'reflection'
OPT_OVER = 'net' # 'net,input'

#training parameters
# reg_noise_std = 1./30.
reg_noise_std = 0
LR = 0.01

OPTIMIZER='adam' # 'LBFGS'
show_every = 100
exp_weight=0.99

num_iter = 2000 #500
input_depth = 32  #3 # would prefer higher but lab machines keep running out of memory
figsize = 4
# random_noise = False
save_every = 50

dtype = torch.cuda.FloatTensor

def dip_super_resolution(img_lr_np, factor, img_hr_np):
    torch.manual_seed(0)

    #Network structure
    net = get_net(input_depth, 'skip', pad,
                skip_n33d=[20,32,64,128,128], #so that it fits into memory on lab machines
                skip_n33u=[20,32,64,128,128],
                skip_n11=4,
                num_scales=5,
                upsample_mode='bilinear').type(dtype)


        
    net_input = get_noise(input_depth, INPUT, (img_hr_np.shape[1], img_hr_np.shape[2])).type(dtype).detach()

    # Shrinking
    downsampler = Downsampler(n_planes=3, factor=factor, kernel_type='lanczos2', phase=0.5, preserve_size=True).type(dtype)

    # Loss
    mse = torch.nn.MSELoss().type(dtype)
    img_lr_torch = np_to_torch(img_lr_np).type(dtype)  #target is small picture



    #Training
    net_input_saved = net_input.detach().clone()
    noise = net_input.detach().clone()
    out_avg = None
    last_net = None
    psrn_noisy_last = 0

    best_psnr = -1
    best_iteration = 0
    best_out = None
    history = []

    i = 0
    def closure():

        nonlocal i, out_avg, psrn_noisy_last, last_net, net_input, best_psnr, best_iteration, best_out

        if reg_noise_std > 0:
            net_input = net_input_saved + (noise.normal_() * reg_noise_std)

        out = net(net_input)
        out_LR = downsampler(out) # shrinks the output large picture to be able to compare

        # Smoothing
        if out_avg is None:
            out_avg = out.detach()
        else:
            out_avg = out_avg * exp_weight + out.detach() * (1 - exp_weight)

        total_loss = mse(out_LR, img_lr_torch)  # comparing shrunk output with original small picture
        total_loss.backward()

        #evaluation with psrn
        # psrn_noisy = peak_signal_noise_ratio(img_lr_np, out_LR.detach().cpu().numpy()[0], data_range=1.0)

        # Saving how well every 50th iteration does and saving best
        if i % save_every == 0  or i == num_iter - 1:
            psrn_gt_sm = peak_signal_noise_ratio(img_hr_np, out_avg.detach().cpu().numpy()[0], data_range=1.0)
            history.append([i,total_loss.item(),psrn_gt_sm])
            if psrn_gt_sm > best_psnr:
                best_psnr, best_iteration,best_out = psrn_gt_sm, i, out_avg.detach().clone()
            print('Iteration: ', i, ' Loss: ', total_loss.item(), 'PSNR_gt_sm: ', psrn_gt_sm)
        # if  PLOT and i % 10 == 0:
        #     print ('Iteration: ', i, ' Loss: ', total_loss.item(), ' PSRN_gt: ', psrn_gt, ' PSNR_gt_sm: ', psrn_gt_sm)
        # #print ('Iteration %05d    Loss %f   PSRN_gt: %f PSNR_gt_sm: %f' % (i, total_loss.item(), psrn_gt, psrn_gt_sm), '\r', end='')
        # if  PLOT and i % show_every == 0:
        #     #out_np = torch_to_np(out)
        #     plot_image_grid([np.clip(img_np, 0, 1),
        #                     np.clip(torch_to_np(out_avg), 0, 1)], factor=figsize, nrow=2)



        # # Backtracking
        # if i % show_every:
        #     if psrn_noisy - psrn_noisy_last < -5:
        #         print('Falling back to previous checkpoint.')

        #         for new_param, net_param in zip(last_net, net.parameters()):
        #             net_param.data.copy_(new_param.cuda())

        #         return total_loss*0
        #     else:
        #         last_net = [x.detach().cpu() for x in net.parameters()]
        #         psrn_noisy_last = psrn_noisy

        i += 1

        return total_loss

    p = get_params(OPT_OVER, net, net_input)
    optimize(OPTIMIZER, p, closure, LR, num_iter)

    best = np.clip(torch_to_np(best_out), 0, 1)
    final = np.clip(torch_to_np(out_avg), 0, 1)

    return best, final, best_iteration, history
