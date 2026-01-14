import os
import random
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset

from degradation.blur import low_resolution
from degradation.noise import add_rician_noise
from degradation.joint import joint_degradation
from degradation.fft_utils import ifft2c


class MRIDataset(Dataset):
    def __init__(self, root_dir, mode="train"):
        self.files = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.endswith(".h5")
        ]
        self.mode = mode

    def __len__(self):
        return len(self.files)

    def load_gt(self, path):
        with h5py.File(path, "r") as hf:
            kspace = hf["kspace"][()]
        slice_idx = kspace.shape[0] // 2
        img = ifft2c(kspace[slice_idx])
        img /= (np.abs(img).max() + 1e-8)
        return img

    def __getitem__(self, idx):
        gt = self.load_gt(self.files[idx])

        # 随机采样退化参数
        scale = random.uniform(2.0, 4.0)
        sigma = random.uniform(0.03, 0.07)

        scenario = random.choice(["blur", "noise", "joint"])

        if scenario == "blur":
            degraded = low_resolution(gt, scale)
        elif scenario == "noise":
            degraded = add_rician_noise(gt, sigma)
        else:
            degraded = joint_degradation(gt, scale, sigma)

        # 只用 magnitude
        gt = np.abs(gt)
        degraded = np.abs(degraded)

        # [1, H, W]
        return (
            torch.tensor(degraded, dtype=torch.float32).unsqueeze(0),
            torch.tensor(gt, dtype=torch.float32).unsqueeze(0),
            torch.tensor(scale, dtype=torch.float32)
        )
