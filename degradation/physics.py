import torch
import numpy as np

class DegradationSimulator:
    def __init__(self):
        pass

    def apply_kspace_truncation(self, complex_tensor, scale_factor):
        # 确保是复数
        if not torch.is_complex(complex_tensor):
             if complex_tensor.shape[-1] == 2:
                complex_tensor = torch.view_as_complex(complex_tensor)
        
        # 1. FFT
        k_space = torch.fft.fft2(complex_tensor)
        k_space = torch.fft.fftshift(k_space)

        H, W = k_space.shape
        # 限制裁剪比例，防止 s 太大导致图像只有几个像素
        scale_factor = min(scale_factor, 8.0) 
        
        h_crop = int(H // scale_factor)
        w_crop = int(W // scale_factor)
        
        # 确保至少保留 32x32 的中心区域，防止全黑
        h_crop = max(h_crop, 32)
        w_crop = max(w_crop, 32)

        start_h = (H - h_crop) // 2
        start_w = (W - w_crop) // 2
        
        mask = torch.zeros_like(k_space)
        mask[start_h:start_h+h_crop, start_w:start_w+w_crop] = 1.0
        
        k_masked = k_space * mask
        k_back = torch.fft.ifftshift(k_masked)
        img_blur = torch.fft.ifft2(k_back)
        return img_blur

    def apply_rician_noise(self, complex_tensor, sigma_val):
        # 莱斯噪声
        noise_r = torch.randn_like(complex_tensor.real) * sigma_val
        noise_i = torch.randn_like(complex_tensor.imag) * sigma_val
        noisy_complex = torch.complex(complex_tensor.real + noise_r, 
                                      complex_tensor.imag + noise_i)
        return noisy_complex

    def degrade(self, complex_img, scenario, s_val=None, sigma_val=None):
        if s_val is None: s_val = np.random.uniform(2.0, 4.0)
        if sigma_val is None: sigma_val = np.random.uniform(0.03, 0.07)

        # 1. 确保输入是复数
        if torch.is_complex(complex_img):
            gt_complex = complex_img
        else:
            if complex_img.shape[-1] == 2:
                gt_complex = torch.view_as_complex(complex_img)
            else:
                gt_complex = torch.complex(complex_img, torch.zeros_like(complex_img))

        # 2. 【关键修复】强制归一化复数图像
        # 如果不除以 max，噪声水平 sigma=0.05 就没有意义
        mag = torch.abs(gt_complex)
        max_val = mag.max()
        if max_val > 1e-6: # 防止除以0
            gt_complex = gt_complex / max_val
            
        # Ground Truth Magnitude (也已经是 0-1 了)
        gt_mag = torch.abs(gt_complex)

        # 3. 开始退化
        current = gt_complex.clone()

        if scenario in ['A', 'C']:
            current = self.apply_kspace_truncation(current, s_val)
        
        if scenario in ['B', 'C']:
            current = self.apply_rician_noise(current, sigma_val)

        # 4. 输出
        deg_mag = torch.abs(current)
        
        # 再次归一化 input，确保输入网络的数据稳定在 0-1
        if deg_mag.max() > 1e-6:
            deg_mag = deg_mag / deg_mag.max()
            
        return deg_mag.unsqueeze(0), gt_mag.unsqueeze(0), s_val