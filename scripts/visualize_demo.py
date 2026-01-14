import matplotlib.pyplot as plt
import numpy as np

from datasets.mri_dataset import load_complex_slice
from degradation.blur import low_resolution
from degradation.noise import add_rician_noise
from degradation.joint import joint_degradation

h5_path = "data/train/xxx.h5"

img_gt = load_complex_slice(h5_path)
img_lr = low_resolution(img_gt, scale_factor=4.0)
img_noise = add_rician_noise(img_gt, sigma=0.07)
img_joint = joint_degradation(img_gt, 4.0, 0.07)

vmax = np.percentile(np.abs(img_gt), 99)

plt.figure(figsize=(10, 8))
for i, (img, title) in enumerate([
    (img_gt, "GT"),
    (img_lr, "Blur"),
    (img_noise, "Noise"),
    (img_joint, "Blur + Noise")
]):
    plt.subplot(2, 2, i+1)
    plt.imshow(np.abs(img), cmap="gray", vmin=0, vmax=vmax)
    plt.title(title)
    plt.axis("off")

plt.show()
