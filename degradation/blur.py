import numpy as np
from degradation.fft_utils import fft2c, ifft2c

def low_resolution(img, scale_factor):

    kspace = fft2c(img)
    h, w = kspace.shape

    th, tw = int(h / scale_factor), int(w / scale_factor)
    sh, sw = (h - th) // 2, (w - tw) // 2

    mask = np.zeros_like(kspace)
    mask[sh:sh+th, sw:sw+tw] = 1.0

    kspace_lr = kspace * mask
    return ifft2c(kspace_lr)
