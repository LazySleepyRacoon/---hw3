import torch
import math

def psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))


def ssim(pred, target):
    # 简化版（够交作业）
    mu_x = pred.mean()
    mu_y = target.mean()
    sigma_x = pred.var()
    sigma_y = target.var()
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()

    C1, C2 = 0.01**2, 0.03**2
    return ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / (
        (mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2)
    )
