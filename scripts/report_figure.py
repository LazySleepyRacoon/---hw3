import sys
import os
import torch
import matplotlib.pyplot as plt
import numpy as np

# --- 路径设置 ---
curr_file = os.path.abspath(__file__)
curr_dir = os.path.dirname(curr_file)
project_root = os.path.dirname(curr_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.mri_dataset import MRIDataset
from models.unet import AdaptiveUNet

# --- 配置 ---
VAL_DIR = os.path.join(project_root, 'data', 'val')
MODEL_PATH = os.path.join(project_root, 'checkpoints', 'latest_model.pth')
SAVE_DIR = os.path.join(project_root, 'report_assets') # 图片保存到这
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def get_sample(scenario):
    # 每个场景只取一张图
    ds = MRIDataset(VAL_DIR, mode='test', specific_scenario=scenario, limit=10)
    # 取第 3 张图 (避开开头可能有的黑边)
    deg, gt, s = ds[3] 
    return deg.unsqueeze(0), gt.unsqueeze(0), s.unsqueeze(0)

def main():
    print("正在生成报告素材...")
    model = AdaptiveUNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # 创建一个 3行 3列 的大图
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    scenarios = ['A', 'B', 'C']
    titles = ['Blurry (Low Res)', 'Noisy (Rician)', 'Mixed (A+B)']

    with torch.no_grad():
        for i, scn in enumerate(scenarios):
            deg, gt, s = get_sample(scn)
            deg, gt, s = deg.to(DEVICE), gt.to(DEVICE), s.to(DEVICE)
            
            # 推理
            out = model(deg, s)
            
            # 转 Numpy
            d_img = deg.squeeze().cpu().numpy()
            o_img = out.squeeze().cpu().numpy()
            g_img = gt.squeeze().cpu().numpy()
            
            # 绘制 Input
            axes[i, 0].imshow(d_img, cmap='gray')
            axes[i, 0].set_ylabel(f'Scenario {scn}', fontsize=14, fontweight='bold')
            if i == 0: axes[i, 0].set_title('Degraded Input', fontsize=14)
            axes[i, 0].set_xticks([])
            axes[i, 0].set_yticks([])

            # 绘制 Output
            axes[i, 1].imshow(o_img, cmap='gray')
            if i == 0: axes[i, 1].set_title('Our Restoration', fontsize=14)
            axes[i, 1].set_xticks([])
            axes[i, 1].set_yticks([])

            # 绘制 GT
            axes[i, 2].imshow(g_img, cmap='gray')
            if i == 0: axes[i, 2].set_title('Ground Truth', fontsize=14)
            axes[i, 2].set_xticks([])
            axes[i, 2].set_yticks([])

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, 'qualitative_results.png')
    plt.savefig(save_path, dpi=300)
    print(f"✅ 图片已生成: {save_path}")

if __name__ == "__main__":
    main()