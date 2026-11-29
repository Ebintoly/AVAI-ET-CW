import numpy as np
from utils.denoising_utils import get_noisy_image



def add_noise(img, sigma):
    if sigma == 0:
        return img.copy()
    np.random.seed(0) # so the added noise stays the same every run for repeatability adn comparison
    return get_noisy_image(img, sigma/255)[1] # returns np version only