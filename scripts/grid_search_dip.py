import itertools
import os
import pandas as pd
import methods.dip as dip
from utils.data import load_image
from utils.metrics import psnr

# grid search to somwhat tune DIP method

LRS = [0.005, 0.01, 0.02]
REG_NOISE_STD = [0, 1./30., 1./20.]
EXP_WHEIGHTS = [0.95, 0.99, 0.995]
INPUT_DEPTHS = [16, 32]  # 64 kept running out of memory

IMAGE_ID = "0835"
dip.num_iter = 2000
OUTPUT = "results/grid_search_dip.csv"

SIZE = 256

img = load_image(IMAGE_ID)

hr = img["hr"]
lr = img["lrx8"]


for LR, reg_noise_std, exp_weight, input_depth in itertools.product(LRS,REG_NOISE_STD, EXP_WHEIGHTS, INPUT_DEPTHS):
    dip.LR = LR
    dip.reg_noise_std = reg_noise_std
    dip.exp_weight = exp_weight
    dip.input_depth = input_depth

    best, final, best_iteration, history = dip.dip_super_resolution(lr, 8, hr)

    row = {"LR": LR, "reg_noise_std": reg_noise_std, "exp_weight": exp_weight, "input_depth": input_depth, "best_psnr": psnr(hr, best), "final_psnr": psnr(hr, final), "best_iteration": best_iteration}
    pd.DataFrame([row]).to_csv(OUTPUT, mode="a", header= not os.path.exists(OUTPUT), index=False)


# 10 best paramameter combos
df = pd.read_csv(OUTPUT)
print(df.sort_values("best_psnr", ascending=False).head(10))

