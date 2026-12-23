"""SOEP forward modules from notebook/a1-soep-10classe.ipynb; required to load its checkpoints."""
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv
import ultralytics.nn.modules.block as ul_block
import ultralytics.nn.tasks as ul_tasks

class SPDConv(nn.Module):
    """Space-to-depth (không mất thông tin) rồi 1x1: (B,C,2H,2W) -> (B,c2,H,W)."""
    def __init__(self, c1, c2):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k=1, s=1)
    def forward(self, x):
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], dim=1)
        return self.conv(x)

class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=8):
        super().__init__()
        mip = max(16, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, oup, 1)
        self.conv_w = nn.Conv2d(mip, oup, 1)
    def forward(self, x):
        _, _, h, w = x.size()
        x_h = F.adaptive_avg_pool2d(x, (h, 1))
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w.permute(0, 1, 3, 2)).sigmoid()
        return x * a_h * a_w

class HighFreqDetailBranch(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AvgPool2d(3, 1, 1)
        self.dw_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False), nn.BatchNorm2d(channels), nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels))
        self.alpha = nn.Parameter(torch.tensor(0.15))
    def forward(self, x):
        return x + self.alpha * self.dw_conv(x - self.pool(x))

class SOEPFusion(nn.Module):
    """Thay layer 19 của RT-DETR-L (Conv 512->256 nhận P3). Nhận [P3 (layer 3), P2 (layer 1)].
       out = P3_proj(P3) + gamma * Fuse([P3_proj(P3), Enhance(Down(P2))]);  gamma khởi tạo 0 => bước đầu y hệt baseline."""
    def __init__(self, p3_proj, c_p2=128, c_out=256, use_spd=True, use_coordatt=True, use_hf=True):
        super().__init__()
        self.p3_proj = p3_proj                                    
        self.p2_down = SPDConv(c_p2, c_out) if use_spd else Conv(c_p2, c_out, 3, 2)
        self.hf = HighFreqDetailBranch(c_out) if use_hf else nn.Identity()
        self.att = CoordAtt(c_out, c_out) if use_coordatt else nn.Identity()
        self.fuse = Conv(c_out * 2, c_out, 1, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, xs):
        p3, p2 = xs[0], xs[1]
        p3f = self.p3_proj(p3)
        p2f = self.p2_down(p2)
        if p2f.shape[-2:] != p3f.shape[-2:]:
            p2f = F.interpolate(p2f, size=p3f.shape[-2:], mode='bilinear', align_corners=False)
        p2f = self.att(self.hf(p2f))
        return p3f + self.gamma * self.fuse(torch.cat([p3f, p2f], dim=1))

for _c in (SPDConv, CoordAtt, HighFreqDetailBranch, SOEPFusion):
    _c.__module__ = 'ultralytics.nn.modules.block'
    setattr(ul_block, _c.__name__, _c); setattr(ul_tasks, _c.__name__, _c)
