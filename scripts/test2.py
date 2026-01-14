import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# --- 路径注入 ---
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
RESULT_DIR = os.path.join(project_root, 'results') # 图片保存路径
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def save_sample_images(deg, out, gt, scenario, index):
    """保存对比图用于写报告"""
    if not os.path.exists(RESULT_DIR):
        os.makedirs(RESULT_DIR)
        
    # 转 Numpy
    d = deg.squeeze().cpu().numpy()
    o = out.squeeze().cpu().numpy()
    g = gt.squeeze().cpu().numpy()
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.title(f"Input (Scenario {scenario})")
    plt.imshow(d, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Model Output")
    plt.imshow(o, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("Ground Truth")
    plt.imshow(g, cmap='gray')
    plt.axis('off')
    
    save_path = os.path.join(RESULT_DIR, f"scenario_{scenario}_sample_{index}.png")
    plt.savefig(save_path)
    plt.close()

def evaluate_scenario(model, scenario_name):
    print(f"\n🚀 正在测试 Scenario {scenario_name} ...")
    
    try:
        # 限制测试 50 张，节省时间
        test_set = MRIDataset(VAL_DIR, mode='test', specific_scenario=scenario_name, limit=50)
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return 0, 0

    psnr_list, ssim_list = [], []
    
    with torch.no_grad():
        for i, (deg, gt, s) in enumerate(test_loader):
            deg, gt, s = deg.to(DEVICE), gt.to(DEVICE), s.to(DEVICE)
            
            out = model(deg, s)
            
            p, s_metric = calculate_psnr_ssim(out, gt)
            psnr_list.append(p)
            ssim_list.append(s_metric)
            
            # 每个场景保存前 3 张图用于检查
            if i < 3:
                save_sample_images(deg, out, gt, scenario_name, i)

    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    print(f"✅ Scenario {scenario_name} Result -> PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f}")
    return avg_psnr, avg_ssim

def test():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 找不到模型: {MODEL_PATH}")
        return

    print(f"Loading Model: {MODEL_PATH}")
    model = AdaptiveUNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print("="*40)
    # 分别测试 A, B, C
    psnr_a, ssim_a = evaluate_scenario(model, 'A') # Blurry
    psnr_b, ssim_b = evaluate_scenario(model, 'B') # Noisy
    psnr_c, ssim_c = evaluate_scenario(model, 'C') # Mixed
    print("="*40)
    
    print("\n📄 [最终成绩单] 请填入报告:")
    print(f"Scenario A (Blurry): PSNR={psnr_a:.2f}, SSIM={ssim_a:.4f}")
    print(f"Scenario B (Noisy) : PSNR={psnr_b:.2f}, SSIM={ssim_b:.4f}")
    print(f"Scenario C (Mixed) : PSNR={psnr_c:.2f}, SSIM={ssim_c:.4f}")
    print(f"\n🖼️  图片已保存到: {RESULT_DIR}")

if __name__ == "__main__":
    test()