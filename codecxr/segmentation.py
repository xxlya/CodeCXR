"""Compact anatomical segmentation models for heart and bilateral lung outlines."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_OUTLINE_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "fast_outline.pt"


def _conv_block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FastOutline(nn.Module):
    """520K-parameter U-Net operating on 128x128 grayscale inputs for CPU inference."""

    def __init__(self, c=(12, 24, 48, 72, 96)):
        super().__init__()
        self.e0 = _conv_block(1, c[0])
        self.down = nn.ModuleList(_conv_block(a, b, 2) for a, b in zip(c, c[1:]))
        self.up = nn.ModuleList(_conv_block(a + b, b) for a, b in zip(c[:0:-1], c[-2::-1]))
        self.head = nn.Conv2d(c[0], 3, 1)

    def forward(self, x):
        skips = [self.e0(x)]
        for down in self.down:
            skips.append(down(skips[-1]))
        y = skips.pop()
        for up in self.up:
            y = up(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), skips.pop()], 1))
        return self.head(y)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
            if stride != 1 or cin != cout
            else nn.Identity()
        )

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class LiteSegUNet(nn.Module):
    """3.5M-parameter residual U-Net operating on 256x256 2-channel inputs."""

    def __init__(self):
        super().__init__()
        self.stem = ResBlock(2, 24)
        self.e1 = ResBlock(24, 48, stride=2)
        self.e2 = ResBlock(48, 88, stride=2)
        self.e3 = ResBlock(88, 144, stride=2)
        self.e4 = ResBlock(144, 192, stride=2)
        self.mid = nn.Sequential(
            ResBlock(192, 224, dilation=2),
            ResBlock(224, 192, dilation=1),
        )
        self.u3 = ResBlock(192 + 144, 112)
        self.u2 = ResBlock(112 + 88, 64)
        self.u1 = ResBlock(64 + 48, 40)
        self.u0 = ResBlock(40 + 24, 24)
        self.head = nn.Conv2d(24, 3, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        b = self.mid(self.e4(s3))
        d3 = self.u3(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), s3], 1))
        d2 = self.u2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), s2], 1))
        d1 = self.u1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), s1], 1))
        d0 = self.u0(torch.cat([F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False), s0], 1))
        return self.head(d0)


def shrink_to_128(x_u8):
    """Area-pool a (B, H, W) uint8 tensor down to (B, 1, 128, 128) float32."""
    x = x_u8.float().unsqueeze(1)
    if x.shape[-1] == 128:
        return x
    return F.avg_pool2d(x, x.shape[-1] // 128)


def normalize_center_crop(x):
    """Normalize intensity using central thoracic quantiles so border markers do not shift contrast."""
    q = torch.quantile(
        x[:, :, 16:112, 16:112].flatten(1),
        torch.tensor([0.1, 0.5, 0.9], device=x.device),
        dim=1,
    )
    q10, q50, q90 = q[:, :, None, None, None]
    return ((x - q50) / (q90 - q10).clamp_min(15.0)).clamp(-2.5, 2.5)


def preprocess_liteseg(x_u8):
    """Build 2-channel 256x256 input (global center-crop quantile + 31x31 local contrast)."""
    x = x_u8.float().unsqueeze(1)
    if x.shape[-1] == 512:
        x = F.avg_pool2d(x, 2, 2)
    core = x[:, :, 32:224, 32:224].flatten(2)
    q10 = torch.quantile(core, 0.10, dim=2).unsqueeze(-1).unsqueeze(-1)
    q50 = torch.quantile(core, 0.50, dim=2).unsqueeze(-1).unsqueeze(-1)
    q90 = torch.quantile(core, 0.90, dim=2).unsqueeze(-1).unsqueeze(-1)
    c0 = torch.clamp((x - q50) / torch.clamp(q90 - q10, min=15.0), -2.5, 2.5)
    mu = F.avg_pool2d(c0, 31, stride=1, padding=15, count_include_pad=False)
    mu2 = F.avg_pool2d(c0 * c0, 31, stride=1, padding=15, count_include_pad=False)
    sd = torch.sqrt(torch.clamp(mu2 - mu * mu, min=1e-4) + 0.04)
    c1 = torch.clamp((c0 - mu) / sd, -2.5, 2.5)
    return torch.cat([c0, c1], dim=1)


def logits_to_bitmask(logits):
    """Upsample 3-channel logits to 256x256 and pack into uint8 bitmasks with consistent left/right order."""
    prob = F.interpolate(logits.float(), size=(256, 256), mode="bilinear", align_corners=False).sigmoid()
    cols = torch.arange(256, dtype=torch.float32, device=prob.device)
    mass = prob[:, 1:].sum((2, 3))
    centers = (prob[:, 1:].sum(2) * cols).sum(2) / mass.clamp_min(1e-5)
    swap = (centers[:, 0] > centers[:, 1])[:, None, None]
    heart, left, right = (prob >= 0.5).to(torch.uint8).unbind(1)
    return heart | (torch.where(swap, right, left) << 1) | (torch.where(swap, left, right) << 2)


def soft_dice_bce(logits, targets):
    """Combined binary cross-entropy and soft Dice loss for multi-label segmentation."""
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    p = logits.sigmoid()
    inter = (p * targets).sum((2, 3))
    denom = p.sum((2, 3)) + targets.sum((2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return 0.5 * bce + 0.5 * dice.mean()


def mask_dice(a, b):
    """Mean Dice score across heart, left lung, and right lung bitmask channels."""
    return float(
        np.mean(
            [
                2 * ((a & k) & (b & k) > 0).sum() / max(((a & k) > 0).sum() + ((b & k) > 0).sum(), 1)
                for k in (1, 2, 4)
            ]
        )
    )


def load_outline_model(checkpoint_path=None, device="cpu"):
    """Load the distilled FastOutline segmentation network."""
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_OUTLINE_CKPT
    net = FastOutline()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(device)


@torch.inference_mode()
def segment_images(images, net, batch_size=128, device=None):
    """Run FastOutline over a batch of (N, 512, 512) uint8 images and return (N, 256, 256) bitmasks."""
    net.eval()
    dev = device or next(net.parameters()).device
    outputs = []
    for i in range(0, len(images), batch_size):
        batch = torch.as_tensor(np.asarray(images[i : i + batch_size]), device=dev)
        logits = net(normalize_center_crop(shrink_to_128(batch)))
        outputs.append(logits_to_bitmask(logits).cpu().numpy())
    return np.concatenate(outputs, axis=0)
