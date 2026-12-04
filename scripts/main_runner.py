
import sys
import os
import pandas as pd

from utils.data import load_image
from utils.common_utils import np_to_pil
from utils.noise import add_noise
from utils.sr_utils import get_baselines
from utils.metrics import psnr, ssim, lpips_score

import methods.dip as dip
import methods.bicubic_baseline as bicubic_baseline
import methods.siren as siren
import methods.swinir as swinir


START, END = int(sys.argv[1]), int(sys.argv[2])


# IMG_IDS = list(range(START,END+1))
IMG_IDS = [f"{i:04d}" for i in range(START, END + 1)]   # AI produced

SIGMAS = [0,5,10,25,50] # added noise levels

CONDITIONS = [(8,sigma) for sigma in SIGMAS] + [(16,0)] # Creates combinations of scale 8 with each noise level, plus scale 16 with zero added noise

# 3 methods plus baseline
METHODS = {
    "bicubic_baseline" : bicubic_baseline.bicubic_super_resolution,
    "dip" : dip.dip_super_resolution,
    "siren" : siren.siren_super_resolution,
    "swinir" : swinir.swinir_super_resolution
}


# File structure 

# results/
#   scores/
#       imageid_method.csv    one row per condition, including best and final metrics which are the same for baseline
#   history/
#       imageid_method.csv
#   images/
#       imageid/
#           HR.png
#           x8_s0/       scale then noise sigma level
#               LR_enlarged.png       LR image blown up for comparison using nearest
#               bicubic_baseline_best.png   not really best or final and duplicate images but code simpler
#               bicubic_baseline_final.png
#               method_best.png
#               method_final.png
#               

os.makedirs("results/scores", exist_ok=True)
os.makedirs("results/history", exist_ok=True)    


for image_id in IMG_IDS:
    img = load_image(image_id)
    hr = img["hr"]
    os.makedirs(f"results/images/{image_id}", exist_ok=True)
    np_to_pil(hr).save(f"results/images/{image_id}/HR.png")

    for name, method in METHODS.items():  # for every method
        scores_file = f"results/scores/{image_id}_{name}.csv"
        if os.path.exists(scores_file):
            print(f"{image_id} {name} already exists")
            continue
        scores = []
        history_rows = []

        for scale, sigma in CONDITIONS:
            lr = add_noise(img[f"lrx{scale}"], sigma)     #adds noise to the low res image
            folder = f"results/images/{image_id}/x{scale}_s{sigma}"
            os.makedirs(folder, exist_ok=True)
            enlarged_LR = get_baselines(np_to_pil(lr), np_to_pil(hr))[2]  # returns an enlarged image of lr to the same size as hr, only for comparison
            np_to_pil(enlarged_LR).save(f"{folder}/LR_enlarged.png")

            best, final, best_iteration, history = method(lr, scale, hr)

            row = {"image_id": image_id, 
                   "method":name,
                   "scale": scale,
                   "sigma": sigma,
                   "best_iteration": best_iteration,

                   "psnr_best": psnr(hr, best),
                   "ssim_best": ssim(hr, best),
                   "lpips_best": lpips_score(hr, best),

                   "psnr_final": psnr(hr, final),
                   "ssim_final": ssim(hr, final),
                   "lpips_final": lpips_score(hr, final)
                   }

            scores.append(row)
            print(row)

            # saving best and final images created
            np_to_pil(best).save(f"{folder}/{name}_best.png")
            np_to_pil(final).save(f"{folder}/{name}_final.png")

            # saving history of iterations,  as [iteration, loss, psnr] for every scale and condition
            for iteration, loss, psnr_ in history:
                history_rows.append([scale, sigma, iteration, loss, psnr_])

        #Saving done last in case it messes up midway
        pd.DataFrame(history_rows, columns=["scale", "sigma", "iteration", "loss", "psnr"]).to_csv(f"results/history/{image_id}_{name}.csv", index=False)
        pd.DataFrame(scores).to_csv(scores_file, index=False)

        print("Saved " + scores_file)






