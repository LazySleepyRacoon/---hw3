import torch
from torch.utils.data import Dataset
import numpy as np
import h5py
import os
import glob
from degradation.physics import DegradationSimulator

class MRIDataset(Dataset):
    def __init__(self, root_dir, mode='train', specific_scenario=None, crop_size=256, limit=None):
        self.mode = mode
        self.scenario = specific_scenario
        self.crop_size = crop_size
        self.simulator = DegradationSimulator()
        
        # 扫描文件
        self.file_list = sorted(glob.glob(os.path.join(root_dir, "*.h5")))
        if len(self.file_list) == 0:
            raise FileNotFoundError(f"❌ 在 {root_dir} 没找到 .h5 文件")
            
        if limit is not None and limit > 0:
            self.file_list = self.file_list[:limit]
            
        print(f"[Dataset] 加载 {len(self.file_list)} 个文件 (Mode: {mode})")

    def _center_crop(self, img):
        if len(img.shape) == 2:
            h, w = img.shape
        else:
            h, w = img.shape[-2], img.shape[-1]
            
        th, tw = self.crop_size, self.crop_size
        if h < th or w < tw: return img 
            
        i = (h - th) // 2
        j = (w - tw) // 2
        
        if len(img.shape) == 2:
            return img[i:i+th, j:j+tw]
        else:
            return img[..., i:i+th, j:j+tw]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        
        try:
            with h5py.File(file_path, 'r') as f:
                # 优先级：先找 reconstruction_esc (图像)，再找 kspace
                keys = list(f.keys())
                target_key = None
                
                # 强制优先读取图像数据
                for k in ['reconstruction_esc', 'reconstruction_rss', 'image']:
                    if k in keys:
                        target_key = k
                        break
                
                # 如果只有 kspace，那也没办法，只能报错跳过
                # 因为 kspace 不是图像，直接当图像处理就是马赛克
                if target_key is None:
                    # 返回一个黑图，跳过这个坏数据
                    img = torch.zeros((self.crop_size, self.crop_size))
                else:
                    dataset = f[target_key]
                    # 随机取切片
                    if self.mode == 'train':
                        slice_idx = np.random.randint(0, len(dataset))
                    else:
                        slice_idx = len(dataset) // 2
                    img = torch.from_numpy(dataset[slice_idx])

        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            img = torch.zeros((self.crop_size, self.crop_size))

        # 裁剪
        img = self._center_crop(img)
        
        # 兼容性处理
        if not torch.is_complex(img):
            if img.shape[-1] == 2:
                img = torch.view_as_complex(img)
            else:
                # 只有 magnitude，当做实部
                img = torch.complex(img, torch.zeros_like(img))

        # 退化
        if self.mode == 'train':
            scn = np.random.choice(['A', 'B', 'C'])
        else:
            scn = self.scenario if self.scenario else 'C'

        deg, gt, s_val = self.simulator.degrade(img, scn)
        s_tensor = torch.tensor([s_val], dtype=torch.float32)

        return deg.float(), gt.float(), s_tensor