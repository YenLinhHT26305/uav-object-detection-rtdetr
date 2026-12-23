"""A1 classes copied verbatim from a1-soep-10classe.ipynb; no SPD, no loss patch."""
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv
import ultralytics.nn.modules.block as ul_block
import ultralytics.nn.tasks as ul_tasks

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
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.alpha = nn.Parameter(torch.tensor(0.15))

    def forward(self, x):
        return x + self.alpha * self.dw_conv(x - self.pool(x))

class SOEPFusion(nn.Module):
    """Layer 19 fusion: P3 projection + gated enhancement from P2."""
    def __init__(self, p3_proj, c_p2=128, c_out=256,
                 use_spd=False, use_coordatt=True, use_hf=True):
        super().__init__()
        self.p3_proj = p3_proj
        # A1: SPDConv OFF -> standard Conv 3x3, stride 2
        self.p2_down = Conv(c_p2, c_out, 3, 2) if not use_spd else None
        if use_spd:
            raise ValueError("A1 phải use_spd=False.")
        self.hf = HighFreqDetailBranch(c_out) if use_hf else nn.Identity()
        self.att = CoordAtt(c_out, c_out) if use_coordatt else nn.Identity()
        self.fuse = Conv(c_out * 2, c_out, 1, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, xs):
        p3, p2 = xs[0], xs[1]
        p3f = self.p3_proj(p3)
        p2f = self.p2_down(p2)
        if p2f.shape[-2:] != p3f.shape[-2:]:
            p2f = F.interpolate(p2f, size=p3f.shape[-2:], mode="bilinear", align_corners=False)
        p2f = self.att(self.hf(p2f))
        return p3f + self.gamma * self.fuse(torch.cat([p3f, p2f], dim=1))

for _cls in (CoordAtt, HighFreqDetailBranch, SOEPFusion):
    _cls.__module__ = "ultralytics.nn.modules.block"
    setattr(ul_block, _cls.__name__, _cls)
    setattr(ul_tasks, _cls.__name__, _cls)
