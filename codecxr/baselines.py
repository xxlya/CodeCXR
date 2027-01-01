"""Random-initialization ResNet-18 baselines used for comparison benchmarks."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .data import view_stratified_auc


class OpacityResNet18(nn.Module):
    """Multi-scale dense opacity ResNet-18 initialized from random weights."""

    def __init__(self):
        super().__init__()
        encoder = resnet18(weights=None)
        self.back = nn.Sequential(*list(encoder.children())[:-2])
        self.deep = nn.Sequential(
            nn.Conv2d(512, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.mid = nn.Sequential(
            nn.Conv2d(256, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(192, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(96, 1, 1),
        )

    def forward(self, x):
        mid = None
        for idx, layer in enumerate(self.back):
            x = layer(x)
            if idx == 6:
                mid = self.mid(x)
        deep = F.interpolate(self.deep(x), scale_factor=2, mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([mid, deep], dim=1))


def normalize_cxr(x_u8):
    """Per-image zero-mean unit-variance standardization clipped to [-3.5, 3.5]."""
    x = x_u8.float().unsqueeze(1) / 255.0
    var, mean = torch.var_mean(x, dim=(2, 3), keepdim=True, correction=0)
    return ((x - mean) / var.clamp_min(0.001).sqrt()).clamp(-3.5, 3.5)


def augment_cxr(x, target_grid):
    """Random horizontal flip, small affine transform, and brightness/contrast jitter."""
    n = len(x)
    dev = x.device
    rand = lambda m: (2.0 * torch.rand(n, device=dev) - 1.0) * m
    scale = 1.0 + rand(0.102)
    angle = rand(0.134)
    c, s = scale * angle.cos(), scale * angle.sin()
    flip = torch.where(rand(1.0) > 0.0, 1.0, -1.0)
    mat = torch.stack([c * flip, -s, rand(0.075), s * flip, c, rand(0.075)], dim=1).reshape(n, 2, 3)

    def warp(tensor, pad_mode):
        grid = F.affine_grid(mat, tensor.shape, align_corners=False)
        return F.grid_sample(tensor, grid, padding_mode=pad_mode, align_corners=False)

    x_aug = warp(x, "border") * (1.0 + rand(0.20))[:, None, None, None] + rand(0.15)[:, None, None, None]
    return x_aug, warp(target_grid, "zeros")


def forward_opacity(net, x_norm, input_size=256):
    """Run OpacityResNet18 at 256px or 512px and return a 32x32 logit map."""
    device_type = x_norm.device.type
    with torch.autocast(device_type, dtype=torch.bfloat16, enabled=(device_type == "cuda")):
        inp = F.avg_pool2d(x_norm, 2) if input_size == 256 else x_norm
        inp = inp.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        out = net(inp).float()
    if input_size == 256:
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
    return out


@torch.inference_mode()
def predict_opacity(net, x_u8, input_size=256, batch_size=64, flip_tta=True):
    """Predict image-level scores from 3x3 pooled peak probability over the 32x32 map."""
    net.eval()
    maps = []
    for part in x_u8.split(batch_size):
        v = normalize_cxr(part)
        p = forward_opacity(net, v, input_size=input_size).sigmoid()
        if flip_tta:
            p = 0.5 * (p + forward_opacity(net, v.flip(3), input_size=input_size).sigmoid().flip(3))
        maps.append(p.squeeze(1).cpu().numpy().astype(np.float32))
    stacked = np.concatenate(maps, axis=0)
    return (
        np.lib.stride_tricks.sliding_window_view(stacked, (3, 3), axis=(1, 2))
        .mean((-1, -2))
        .max((1, 2))
    )


def train_opacity_resnet(x, target_grid, train_idx, epochs, x_val, y_val, ap_val, seed, input_size=256):
    """Train OpacityResNet18 from random weights and pick the best checkpoint on validation."""
    torch.manual_seed(seed)
    device = x.device
    net = OpacityResNet18().to(device=device, memory_format=torch.channels_last)
    tr = torch.as_tensor(train_idx, device=device)
    batch = min(48, max(16, len(tr) // 4))
    chunks = (len(tr) + batch - 1) // batch
    opt = torch.optim.AdamW(
        [
            {"params": net.back.parameters()},
            {"params": [p for k, p in net.named_parameters() if not k.startswith("back.")]},
        ],
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.0012, 0.002], epochs=epochs, steps_per_epoch=chunks, pct_start=0.15
    )
    pos_weight = torch.tensor(8.0, device=device)
    checkpoints = {epochs // 2, round(epochs * 0.75), epochs}
    val_scores = {}
    best_score = -np.inf
    best_state = None

    for epoch in range(1, epochs + 1):
        net.train()
        order = tr[torch.randperm(len(tr), device=device)]
        for idx in order.tensor_split(chunks):
            im, mask = augment_cxr(normalize_cxr(x[idx]), target_grid[idx])
            opt.zero_grad(set_to_none=True)
            raw = forward_opacity(net, im, input_size=input_size)
            pixel_loss = F.binary_cross_entropy_with_logits(raw, mask, pos_weight=pos_weight)
            peak = F.avg_pool2d(raw.sigmoid(), 3, 1).flatten(1).amax(1).clamp(1e-6, 1.0 - 1e-6)
            study_loss = F.binary_cross_entropy(peak, mask.flatten(1).amax(1))
            (pixel_loss + 0.35 * study_loss).backward()
            opt.step()
            sched.step()

        if epoch in checkpoints:
            score = view_stratified_auc(y_val, ap_val, predict_opacity(net, x_val, input_size=input_size))
            val_scores[str(epoch)] = score
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    return net, val_scores
