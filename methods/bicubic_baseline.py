

from utils.sr_utils import get_baselines
from utils.common_utils import np_to_pil


def bicubic_super_resolution(lr, factor, hr):
    output = get_baselines(np_to_pil(lr), np_to_pil(hr))[0]
    return output, output, "", []   # no iterations or history so best is same as final