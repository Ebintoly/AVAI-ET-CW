import itertools
import os
import pandas as pd
import methods.siren as siren
from utils.data import load_image
from utils.metrics import psnr

# grid search to somwhat tune siren method

LRS = [1e-4, 5e-4, 1e-3]
FIRST_OMEGAS = [10,20,30,60]
HIDEEN_LAYERS = [3,5,7]


# LRS = [1e-4]
# FIRST_OMEGAS = [30,60]    # used for final tuning with more total steps
# HIDEEN_LAYERS = [7]

IMAGE_ID = "0835"
siren.total_steps = 2000
OUTPUT = "results/grid_search_siren.csv"


img = load_image(IMAGE_ID)

hr = img["hr"]
lr = img["lrx8"]


for learn_rate, firt_omega, hidden_layer in itertools.product(LRS,FIRST_OMEGAS, HIDEEN_LAYERS):
    siren.learn_rate = learn_rate
    siren.first_omega_0 = firt_omega
    siren.hidden_layers = hidden_layer

    best, final, best_iteration, history = siren.siren_super_resolution(lr, 8, hr)

    row = {"LR": learn_rate, "first_omega_0": firt_omega, "hidden_layers": hidden_layer, "best_psnr": psnr(hr, best), "final_psnr": psnr(hr, final), "best_iteration": best_iteration}
    pd.DataFrame([row]).to_csv(OUTPUT, mode="a", header= not os.path.exists(OUTPUT), index=False)


# 10 best paramameter combos
df = pd.read_csv(OUTPUT)
print(df.sort_values("best_psnr", ascending=False).head(10))

