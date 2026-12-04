# AVAI-ET-CW

## Run from this folder

RUN:

    python -m scripts.main_runner 801 820


Runs all 4 methods, on all all conditions.


Grid searches (on image 0835):

    python -m scripts.grid_search_dip
    python -m scripts.grid_search_siren


All outputs in results folder, image is skipped if score file exisits for it.

Add more images to data folder if you want, but there are 20 of the validation ones in there
