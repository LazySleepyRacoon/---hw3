import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_psnr_ssim(pred, gt):
    # 将 tensor 转 numpy
    p = pred.detach().cpu().numpy().squeeze()
    g = gt.detach().cpu().numpy().squeeze()
    
    # 裁剪到 0-1
    p = np.clip(p, 0, 1)
    g = np.clip(g, 0, 1)
    
    psnr_val = peak_signal_noise_ratio(g, p, data_range=1.0)
    ssim_val = structural_similarity(g, p, data_range=1.0)
    return psnr_val, ssim_val