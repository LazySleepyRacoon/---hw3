import sys
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- 绝对路径注入 ---
curr_file = os.path.abspath(__file__)
curr_dir = os.path.dirname(curr_file)
project_root = os.path.dirname(curr_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.mri_dataset import MRIDataset
from models.unet import AdaptiveUNet

# --- 配置 ---
# 指向包含大量 .h5 的文件夹
TRAIN_DIR = os.path.join(project_root, 'data', 'train') 
CHECKPOINT_DIR = os.path.join(project_root, 'checkpoints')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 8
LR = 1e-4
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train():
    print(f"Project Root: {project_root}")
    print(f"Training Data Dir: {TRAIN_DIR}")

    # 1. 加载数据
    try:
        # limit=2000 表示只用前 2000 个文件训练，节省时间
        train_set = MRIDataset(TRAIN_DIR, mode='train', limit=2000) 
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    # 2. 模型
    model = AdaptiveUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.L1Loss()

    print(f"🚀 开始训练 (Device: {DEVICE})...")
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for deg, gt, s in loop:
            deg, gt, s = deg.to(DEVICE), gt.to(DEVICE), s.to(DEVICE)
            
            optimizer.zero_grad()
            out = model(deg, s)
            loss = criterion(out, gt)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        # 保存
        save_name = f"model_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, save_name))
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "latest_model.pth"))
        
        print(f"✅ Epoch {epoch+1} Saved. Avg Loss: {epoch_loss / len(train_loader):.5f}")

if __name__ == "__main__":
    train()