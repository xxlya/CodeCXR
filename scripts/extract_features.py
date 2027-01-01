"""Batch-extract CodeCXR anatomical outlines and image features to compressed .npz files."""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.features import extract_features
from codecxr.segmentation import load_outline_model, segment_images


def _extract_chunk(task):
    img_path, mask_path, lo, hi, core_only, with_multidisease = task
    cv2.setNumThreads(1)
    imgs = np.load(img_path, mmap_mode="r")
    masks = np.load(mask_path, mmap_mode="r")
    rows = [
        extract_features(imgs[i], masks[i], core_only=core_only, with_multidisease=with_multidisease)
        for i in range(lo, hi)
    ]
    return tuple(np.stack(col, axis=0) for col in zip(*rows))


def main():
    parser = argparse.ArgumentParser(description="Extract outlines and CodeCXR features.")
    parser.add_argument("--images", required=True, help="Input (N, 512, 512) uint8 .npy file.")
    parser.add_argument("--out", required=True, help="Output .npz feature cache path.")
    parser.add_argument("--masks", help="Optional precomputed (N, 256, 256) bitmask .npy file.")
    parser.add_argument("--save-masks", help="Optional path to save computed bitmasks.")
    parser.add_argument("--outline-ckpt", help="Optional FastOutline checkpoint path.")
    parser.add_argument("--device", default="cuda", help="Device for outline segmentation.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--with-multidisease", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    img_path = Path(args.images)
    imgs = np.load(img_path, mmap_mode="r")
    n = len(imgs)

    if args.masks:
        mask_path = Path(args.masks)
    else:
        net = load_outline_model(args.outline_ckpt, device=args.device)
        masks = segment_images(imgs, net, device=args.device)
        mask_path = Path(args.save_masks or Path(args.out).with_suffix(".masks.npy"))
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(mask_path, masks)

    tasks = [
        (str(img_path), str(mask_path), i, min(i + 128, n), args.core_only, args.with_multidisease)
        for i in range(0, n, 128)
    ]
    with Pool(args.workers) as pool:
        chunks = pool.map(_extract_chunk, tasks)

    cols = [np.concatenate(parts, axis=0) for parts in zip(*chunks)]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.with_multidisease:
        g, p, v, md = cols
        np.savez(out_path, g=g, p=p, v=v, md=md)
    else:
        g, p, v = cols
        np.savez(out_path, g=g, p=p, v=v)

    print(
        f"Extracted {n} images -> {out_path} "
        f"(missing: {int(np.isnan(g[:, 0]).sum())}, elapsed: {time.monotonic() - t0:.2f}s)"
    )


if __name__ == "__main__":
    main()
