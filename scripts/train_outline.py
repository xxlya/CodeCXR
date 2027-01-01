"""Train the compact 128x128 FastOutline heart-and-lung segmentation network.

Combines Wingspan anatomical contours with teacher masks on RSNA training images
using random geometric, photometric, and background augmentations.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.data import read_csv_rows, split_indices
from codecxr.segmentation import (
    FastOutline,
    mask_dice,
    normalize_center_crop,
    segment_images,
    shrink_to_128,
    soft_dice_bce,
)


def augment_outline_batch(x, y):
    """Apply geometric, intensity, background-inversion, and corner-square augmentations."""
    n, dev = len(x), x.device
    rand = lambda m: (2.0 * torch.rand(n, device=dev) - 1.0) * m
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None, None], y.flip(-1)[:, [0, 2, 1]], y)
    ang, sc = rand(0.14), 1.0 + rand(0.12)
    theta = torch.stack(
        [
            torch.stack([ang.cos() / sc, -ang.sin() / sc, rand(0.07)], dim=1),
            torch.stack([ang.sin() / sc, ang.cos() / sc, rand(0.07)], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, align_corners=False)
    x = (x * (1.0 + rand(0.18))[:, None, None, None] + rand(20.0)[:, None, None, None]).clamp(0, 255)

    outside = F.max_pool2d(y.sum(1, keepdim=True), 5, 1, 2) < 0.5
    u = torch.rand(n, 1, 1, 1, device=dev)
    grey = torch.rand(n, 1, 1, 1, device=dev) * 255.0 + torch.randn_like(x) * 15.0
    bg = torch.where(u < 0.2, 255.0 - x, torch.where(u < 0.35, 0.3 * x + 0.7 * grey, x))
    x = torch.where(outside, bg, x)

    yy, xx = torch.meshgrid(
        torch.arange(128, device=dev), torch.arange(128, device=dev), indexing="ij"
    )
    cy = (torch.rand(n, device=dev) < 0.5) * 112.0 + rand(10.0)
    cx = (torch.rand(n, device=dev) < 0.5) * 112.0 + rand(10.0)
    size = 4.0 + 12.0 * torch.rand(n, device=dev)
    square = (
        ((yy[None] - cy[:, None, None]).abs() < size[:, None, None])
        & ((xx[None] - cx[:, None, None]).abs() < size[:, None, None])
        & (torch.rand(n, device=dev) < 0.5)[:, None, None]
    )
    return torch.where(square[:, None] & outside, 255.0, x), y


def main():
    parser = argparse.ArgumentParser(description="Train FastOutline segmentation model.")
    parser.add_argument("--cohort-csv", required=True, help="RSNA cohort CSV with split column.")
    parser.add_argument("--rsna-images", required=True, help="RSNA (N, 512, 512) uint8 .npy file.")
    parser.add_argument("--teacher-masks", required=True, help="Teacher (N, 256, 256) bitmask .npy.")
    parser.add_argument("--wingspan-dir", required=True, help="Directory with images.npy, masks.npy.")
    parser.add_argument("--wingspan-folds", required=True, help="CSV with fold column for Wingspan.")
    parser.add_argument("--out-ckpt", default="outputs/fast_outline.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    rows = read_csv_rows(args.cohort_csv)
    images = np.load(args.rsna_images, mmap_mode="r")
    teacher = np.load(args.teacher_masks, mmap_mode="r")
    ti, vi = split_indices(rows, "train"), split_indices(rows, "val")

    xs, ys = [], []
    for part in np.array_split(ti, max(1, len(ti) // 512)):
        xs.append(shrink_to_128(torch.as_tensor(images[part], device=device)))
        m = torch.as_tensor(teacher[part], device=device)
        ys.append(F.avg_pool2d(torch.stack([(m & k > 0).float() for k in (1, 2, 4)], dim=1), 2))
    x_tr, y_tr = torch.cat(xs), torch.cat(ys)

    with Path(args.wingspan_folds).open() as fp:
        folds = np.array([int(r["fold"]) for r in csv.DictReader(fp)])
    wing_dir = Path(args.wingspan_dir)
    wing_img = np.load(wing_dir / "images.npy")
    wing_mask = torch.as_tensor(np.load(wing_dir / "masks.npy")).float()
    cx = [
        (wing_mask[:, k].sum(1) * torch.arange(wing_mask.shape[-1], dtype=torch.float32)).sum(1)
        / wing_mask[:, k].sum((1, 2)).clamp_min(1.0)
        for k in (1, 2)
    ]
    swap = cx[0] > cx[1]
    wing_mask[swap] = wing_mask[swap][:, [0, 2, 1]]

    wx = shrink_to_128(torch.as_tensor(wing_img[folds != 0], device=device))
    wy = F.avg_pool2d(wing_mask[folds != 0], 4).to(device)
    held_mask = (F.avg_pool2d(wing_mask[folds == 0], 2) >= 0.5).numpy().astype(np.uint8)
    held_bits = held_mask[:, 0] | (held_mask[:, 1] << 1) | (held_mask[:, 2] << 2)
    val_imgs = images[vi[:1000]]

    net = FastOutline().to(device)
    steps = len(x_tr) // args.batch_size
    opt = torch.optim.AdamW(net.parameters(), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=args.epochs * steps)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, info, t0 = -1.0, {}, time.monotonic()

    for ep in range(args.epochs):
        net.train()
        order = torch.randperm(len(x_tr), device=device)
        for idx in order[: steps * args.batch_size].split(args.batch_size):
            w_idx = torch.randint(len(wx), (16,), device=device)
            a, b = augment_outline_batch(
                torch.cat([x_tr[idx], wx[w_idx]]),
                torch.cat([y_tr[idx], wy[w_idx]]),
            )
            loss = soft_dice_bce(net(normalize_center_crop(a)), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        if ep % 2 == 1 or ep == args.epochs - 1:
            val_dice = mask_dice(segment_images(val_imgs, net, device=device), teacher[vi[:1000]])
            if val_dice > best:
                best = val_dice
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out_ckpt)
                wing_dice = mask_dice(
                    segment_images(wing_img[folds == 0], net, device=device), held_bits
                )
                info = {
                    "epoch": ep + 1,
                    "params": sum(p.numel() for p in net.parameters()),
                    "val_dice_vs_teacher": val_dice,
                    "wingspan_heldout_dice": wing_dice,
                }
            print(ep + 1, round(val_dice, 4), info, f"{time.monotonic() - t0:.1f}s", flush=True)

    out_ckpt.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
