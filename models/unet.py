import torch
import torch.nn as nn

class AdaptiveBlock(nn.Module):
    def __init__(self, features):
        super(AdaptiveBlock, self).__init__()
        # 将 scale 映射为通道权重
        self.scale_mlp = nn.Sequential(
            nn.Linear(1, features // 2),
            nn.ReLU(),
            nn.Linear(features // 2, features),
            nn.Sigmoid()
        )

    def forward(self, x, s_factor):
        w = self.scale_mlp(s_factor).unsqueeze(-1).unsqueeze(-1)
        return x * w + x

class AdaptiveUNet(nn.Module):
    def __init__(self):
        super(AdaptiveUNet, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(1, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck_conv = nn.Conv2d(256, 512, 3, padding=1)
        self.adaptive_layer = AdaptiveBlock(512)
        
        # Decoder
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        self.final = nn.Conv2d(64, 1, 1)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, s_factor):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        
        b = self.bottleneck_conv(self.pool(e3))
        b = self.adaptive_layer(b, s_factor) # 注入 s
        
        d3 = self.up3(b)
        if d3.shape != e3.shape: d3 = torch.nn.functional.interpolate(d3, size=e3.shape[2:])
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        if d2.shape != e2.shape: d2 = torch.nn.functional.interpolate(d2, size=e2.shape[2:])
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        if d1.shape != e1.shape: d1 = torch.nn.functional.interpolate(d1, size=e1.shape[2:])
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        out = self.final(d1)
        return x + out