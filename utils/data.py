import os
from PIL import Image

from utils.common_utils import get_image, pil_to_np

HR_DIR = "data/DIV2K_valid_HR"
LRx8_DIR = "data/DIV2K_valid_LR_x8"
# IMG_IDS = 

def shrink_by_2(img):
    return img.resize((img.width // 2, img.height // 2), Image.BICUBIC)

def find_images(folder):
    image_ids = []
    for filename in os.listdir(folder):
        image_ids.append(filename[:4])

    print(image_ids)
    return image_ids


def load_image(image_id):
    hr = get_image(str(HR_DIR+"/"+image_id+".png"),-1)[0].convert("RGB")
    lrx8 = get_image(str(LRx8_DIR +"/"+image_id+"x8.png"),-1)[0].convert("RGB")
    lrx16 = shrink_by_2(lrx8)   # needed for checking downscaling impact

    # cropping to make sure its divisible by 32 and keeps only top left of image to make sure its HxW ratios matches properly with smaller images
    # 

    new_size = (lrx16.size[0] - lrx16.size[0]%2,
                lrx16.size[1] - lrx16.size[1]%2)

    bbox_hr = [0, 0, 16 * new_size[0], 16 * new_size[1]]  # keeps top left and makes hr size is 16 times larger than lrx16
    bbox_lrx8 = [0, 0, 2 * new_size[0], 2 * new_size[1]]  # double size of lrx16
    bbox_lrx16 = [0, 0, new_size[0], new_size[1]]   

    return {"id" : image_id,
            "hr" : pil_to_np(hr.crop(bbox_hr)),
            "lrx8" : pil_to_np(lrx8.crop(bbox_lrx8)),
            "lrx16" : pil_to_np(lrx16.crop(bbox_lrx16))}

# find_images(LRx8_DIR)

# for image in find_images(HR_DIR):
#     img = load_image(image)
#     print(image, img["hr"].shape, img["lrx8"].shape, img["lrx16"].shape)
