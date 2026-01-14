import sys
import os
import torch
import numpy as np
from torch.utils.data import DataLoader

# --- 绝对路径注入 ---
curr_file = os.path.abspath(__file__)
curr_dir = os.path.dirname(curr_file)
project_root = os.path.dirname(curr_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.mri_dataset import MRIDataset
from models.unet import AdaptiveUNet
from utils.metrics import calculate_psnr_ssim

# --- 配置 ---
VAL_DIR = os.path.join(project_root, 'data', 'val')
MODEL_PATH = os.path.join(project_root, 'checkpoints', 'latest_model.pth')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def test():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 找不到模型: {MODEL_PATH}")
        return

    # 1. 加载模型
    print(f"Loading Model: {MODEL_PATH}")
    model = AdaptiveUNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # 2. 加载测试数据 (限制 100 张即可)
    try:
        test_set = MRIDataset(VAL_DIR, mode='test', specific_scenario='C', limit=100)
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    except Exception as e:
        print(f"❌ 测试数据加载失败: {e}")
        return

    print("🚀 开始测试 Scenario C (Mixed)...")
    
    psnr_list = []
    ssim_list = []
    
    with torch.no_grad():
        for i, (deg, gt, s) in enumerate(test_loader):
            deg, gt, s = deg.to(DEVICE), gt.to(DEVICE), s.to(DEVICE)
            
            out = model(deg, s)
            
            p, s_metric = calculate_psnr_ssim(out, gt)
            psnr_list.append(p)
            ssim_list.append(s_metric)
            
            if i % 20 == 0: print(f"Processing {i}...")

    print("="*30)
    print(f"Final Results (Scenario C):")
    print(f"Average PSNR: {np.mean(psnr_list):.4f} dB")
    print(f"Average SSIM: {np.mean(ssim_list):.4f}")
    print("="*30)

if __name__ == "__main__":
    test()