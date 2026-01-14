import torch
from datasets.mri_dataset import MRIDataset
from models.unet import UNet
from utils.metrics import psnr, ssim

device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet().to(device)
model.load_state_dict(torch.load("unet_baseline.pth"))
model.eval()

test_set = MRIDataset("data/val")
psnr_all, ssim_all = [], []

with torch.no_grad():
    for x, y, _ in test_set:
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)

        pred = model(x)
        psnr_all.append(psnr(pred, y).item())
        ssim_all.append(ssim(pred, y).item())

print("PSNR:", sum(psnr_all) / len(psnr_all))
print("SSIM:", sum(ssim_all) / len(ssim_all))
