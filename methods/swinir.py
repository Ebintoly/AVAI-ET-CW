
import torch
from models.network_swinir import SwinIR


device = torch.device("cuda")

# x16 to hr is done by x18 then x2 or vice versa to be decided




def load_swinir(scale):

    model = SwinIR(upscale=scale, in_chans=3, img_size=48, window_size=8,
                img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv')

    # loading pretrained network weights

    pretrained_model = torch.load(f"models/swinir_weights/001_classicalSR_DIV2K_s48w8_SwinIR-M_x{scale}.pth")
    model.load_state_dict(pretrained_model['params'], strict=True)

    return model.eval().to(device)

networks = {2: load_swinir(2), 8: load_swinir(8)}


def swinir_super_resolution(img_lr_np, factor, img_hr_np):
    if factor == 8:
        scales = [8]
    else:
        scales = [2,8]   # to achieve x16 do both, x2 then x8 was found to be better by a very small margin.
        

    img = torch.from_numpy(img_lr_np).float().unsqueeze(0).to(device)

    with torch.no_grad():
        for scale in scales:
            img =networks[scale](img).clamp(0,1)
    output = img[0].cpu().numpy()
    return output, output, "", []