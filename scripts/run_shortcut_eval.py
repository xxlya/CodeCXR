"""Shortcut evaluation suite: corner-marker experiment, background inversion, and image-width analysis."""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.baselines import augment_cxr, normalize_cxr
from codecxr.classifier import feature_terms, fit_linear_head, load_classifier, predict
from codecxr.data import (
    cohort_labels,
    exact_auc,
    invert_exterior,
    nested_patient_subsets,
    read_csv_rows,
    split_indices,
    view_stratified_auc,
    width_matched_concordance,
)
from codecxr.features import GLOBAL_FEATURES, extract_features
from codecxr.segmentation import load_outline_model, segment_images


def add_corner_square(images):
    marked = images.copy()
    marked[:, 12:44, 12:44] = 255
    return marked


def _extract_core(pair):
    cv2.setNumThreads(1)
    return extract_features(pair[0], pair[1], core_only=True)[0]


def measure_global(images, seg_net, pool, device):
    masks = segment_images(images, seg_net, device=device)
    return np.stack(pool.map(_extract_core, zip(images, masks), chunksize=64))


def _prep_256(x_norm):
    return F.avg_pool2d(x_norm, 2).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def fit_image_cnn(images, y, seed, epochs, device):
    torch.manual_seed(seed)
    net = resnet18(weights=None)
    net.fc = nn.Linear(512, 1)
    net = net.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.01)
    n = len(images)
    steps = max(1, n // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * steps, pct_start=0.15)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    for ep in range(epochs):
        net.train()
        for idx in np.array_split(np.random.default_rng(seed + ep).permutation(n), steps):
            x_norm = normalize_cxr(torch.as_tensor(images[idx], device=device))
            im, _ = augment_cxr(x_norm, torch.zeros(len(idx), 1, 32, 32, device=device))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = net(_prep_256(im))[:, 0]
            F.binary_cross_entropy_with_logits(logits.float(), yt[idx]).backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.inference_mode()
def run_image_cnn(net, images, device, return_embeddings=False):
    body = nn.Sequential(*list(net.children())[:-2])
    logits, embs = [], []
    for i in range(0, len(images), 128):
        x_norm = normalize_cxr(torch.as_tensor(images[i : i + 128], device=device))
        h = body(_prep_256(x_norm)).mean((2, 3))
        embs.append(h.cpu().numpy())
        logits.append(net.fc(h)[:, 0].cpu().numpy())
    if return_embeddings:
        return np.concatenate(logits), np.concatenate(embs)
    return np.concatenate(logits)


def score_linear(head, g):
    return feature_terms(head, g).sum(axis=1) + head["bias"]


def run_marker_experiment(cohort_csv, rsna_images_path, seg_net, pool, out_dir, device, seeds=(137, 138, 139)):
    rows = read_csv_rows(cohort_csv)
    images = np.load(rsna_images_path, mmap_mode="r")
    ti, ei = split_indices(rows, "train"), split_indices(rows, "test")
    train_rows = [rows[i] for i in ti]
    ye, ap = cohort_labels([rows[i] for i in ei])
    test_clean = np.array(images[ei])
    test_marked = add_corner_square(test_clean)

    gt = measure_global(test_clean, seg_net, pool, device)
    gm = measure_global(test_marked, seg_net, pool, device)
    # Compare both models on the same images in every marker condition.
    paired = np.isfinite(gt).any(axis=1) & np.isfinite(gm).any(axis=1)
    u = np.random.default_rng(0).random(len(ye))
    conditions = {
        "same": u < np.where(ye, 0.9, 0.1),
        "none": np.zeros(len(ye), dtype=bool),
        "reversed": u < np.where(ye, 0.1, 0.9),
    }

    results = []
    for seed in seeds:
        sel = ti[nested_patient_subsets(train_rows, fracs=(0.1,), seed=seed)[0.1]]
        y, _ = cohort_labels([rows[i] for i in sel])
        x_clean = np.array(images[sel])
        on = np.random.default_rng(seed).random(len(y)) < np.where(y, 0.9, 0.1)
        x_marked = np.where(on[:, None, None], add_corner_square(x_clean), x_clean)
        for train_cond, x_tr in (("clean", x_clean), ("marked", x_marked)):
            net = fit_image_cnn(x_tr, y, seed, epochs=14, device=device)
            if seed == seeds[0]:
                torch.save(net.state_dict(), out_dir / f"shortcut_cnn_{train_cond}.pt")
            cnn_clean, cnn_marked = run_image_cnn(net, test_clean, device), run_image_cnn(net, test_marked, device)
            head = fit_linear_head(measure_global(x_tr, seg_net, pool, device), y, GLOBAL_FEATURES)
            code_clean, code_marked = score_linear(head, gt), score_linear(head, gm)

            for cond_name, has_mark in conditions.items():
                for model_name, s0, s1 in (("cnn", cnn_clean, cnn_marked), ("codecxr", code_clean, code_marked)):
                    results.append(
                        {
                            "seed": seed,
                            "train": train_cond,
                            "test": cond_name,
                            "model": model_name,
                            "n_total": len(ye),
                            "n_paired": int(paired.sum()),
                            "auc": view_stratified_auc(ye[paired], ap[paired], np.where(has_mark, s1, s0)[paired]),
                        }
                    )
    return results


def run_background_inversion(images, seg_net, model, device):
    """Compare score stability under exterior pixel inversion with fixed vs recomputed masks."""
    s_orig, s_fixed, s_reseg = [], [], []
    for start in range(0, len(images), 24):
        src = np.array(images[start : start + 24])
        mask = segment_images(src, seg_net, device=device)
        inv = invert_exterior(src, mask)
        mask_new = segment_images(inv, seg_net, device=device)
        for arr, m, target in ((src, mask, s_orig), (inv, mask, s_fixed), (inv, mask_new, s_reseg)):
            rows = [extract_features(im, bm, core_only=True) for im, bm in zip(arr, m)]
            data = tuple(np.stack(col, axis=0) for col in zip(*rows))
            target.append(predict(model, data))

    a, b, c = [np.concatenate(v) for v in (s_orig, s_fixed, s_reseg)]

    def summarize(u, v):
        paired = np.isfinite(u) & np.isfinite(v)
        total = len(u)
        u, v = u[paired], v[paired]
        sig_u = 1.0 / (1.0 + np.exp(-u))
        sig_v = 1.0 / (1.0 + np.exp(-v))
        dp = np.abs(sig_u - sig_v)
        return {
            "n_total": total,
            "n": len(u),
            "max_abs_logit": float(np.abs(u - v).max()) if len(u) else None,
            "prob_over_005": int((dp > 0.05).sum()),
        }

    return {"fixed_masks": summarize(a, b), "resegmented": summarize(a, c)}


def _side_crop(images, keep_ratio):
    margin = int(round(512 * (1.0 - keep_ratio) / 2))
    if margin == 0:
        return images
    interp = cv2.INTER_AREA if keep_ratio >= 1.0 else cv2.INTER_LINEAR
    return np.stack([cv2.resize(im[:, margin : 512 - margin], (512, 512), interpolation=interp) for im in images])


def run_width_experiment(kermany_images_path, manifest_path, seg_net, pool, clean_cnn_ckpt, device):
    x = np.load(kermany_images_path)
    manifest = json.loads(Path(manifest_path).read_text())
    y = np.array([int(m["label"]) == 1 for m in manifest], dtype=bool)
    shapes = np.array([cv2.imread(m["path"], cv2.IMREAD_GRAYSCALE).shape for m in manifest])
    widths = shapes[:, 1]
    ratios = (1.0, 0.95, 0.9, 0.85, 0.8)
    cropped = {r: _side_crop(x, r) for r in ratios}
    feats = {r: measure_global(v, seg_net, pool, device) for r, v in cropped.items()}

    zc = {r: np.zeros(len(y)) for r in ratios}
    zr = {r: np.zeros(len(y)) for r in ratios}
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(x, y)):
        net = fit_image_cnn(x[tr], y[tr], seed=fold, epochs=30, device=device)
        head = fit_linear_head(feats[1.0][tr], y[tr], GLOBAL_FEATURES)
        for r in ratios:
            zc[r][te] = run_image_cnn(net, cropped[r][te], device)
            zr[r][te] = score_linear(head, feats[r][te])

    keep = np.isfinite(zr[1.0])
    normals = ~y & np.logical_and.reduce([np.isfinite(zr[r]) for r in ratios])
    out = {
        "n_total": len(y),
        "n_paired": int(keep.sum()),
        "n_normals_all_crops": int(normals.sum()),
        "cv_auc": {
            "cnn": exact_auc(y[keep], zc[1.0][keep]),
            "codecxr": exact_auc(y[keep], zr[1.0][keep]),
            "width_only": exact_auc(y[keep], -widths[keep]),
        },
        "cv_width_matched": {
            "cnn": width_matched_concordance(zc[1.0][keep], y[keep], widths[keep])[0],
            "codecxr": width_matched_concordance(zr[1.0][keep], y[keep], widths[keep])[0],
        },
        "flagged_normals": {
            m: {str(r): float(np.mean(z[r][normals] > 0.0)) if normals.any() else None for r in ratios}
            for m, z in (("cnn", zc), ("codecxr", zr))
        },
    }

    if clean_cnn_ckpt and Path(clean_cnn_ckpt).exists():
        net = resnet18(weights=None)
        net.fc = nn.Linear(512, 1)
        net.load_state_dict(torch.load(clean_cnn_ckpt, map_location="cpu", weights_only=True))
        _, h = run_image_cnn(net.to(device).eval(), x, device, return_embeddings=True)
        g = feats[1.0]
        g = np.where(np.isfinite(g), g, np.nanmedian(g, axis=0))
        out["width_probe_normals_spearman"] = {}
        for name, mat in (("cnn", h), ("codecxr", g)):
            norm = (mat - mat[~y].mean(axis=0)) / (mat[~y].std(axis=0) + 1e-6)
            pred = cross_val_predict(RidgeCV(np.logspace(0, 5, 11)), norm[~y], np.log(widths[~y]), cv=10)
            out["width_probe_normals_spearman"][name] = float(spearmanr(pred, widths[~y]).statistic)
    return out


def main():
    parser = argparse.ArgumentParser(description="Run CodeCXR shortcut evaluation suite.")
    parser.add_argument("--cohort-csv", required=True)
    parser.add_argument("--rsna-images", required=True)
    parser.add_argument("--kermany-images", help="Optional Kermany (N, 512, 512) uint8 .npy.")
    parser.add_argument("--kermany-manifest", help="Optional Kermany manifest.json with label and path.")
    parser.add_argument("--outline-ckpt", help="Optional FastOutline checkpoint path.")
    parser.add_argument("--classifier-json", help="Optional CodeCXR classifier JSON path.")
    parser.add_argument("--out-dir", default="outputs/shortcut")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_net = load_outline_model(args.outline_ckpt, device=device)

    with Pool(args.workers) as pool:
        marker_res = run_marker_experiment(args.cohort_csv, args.rsna_images, seg_net, pool, out_dir, device)
        (out_dir / "shortcut_marker.json").write_text(json.dumps(marker_res, indent=2) + "\n")
        print("Saved marker experiment results.", flush=True)

        if args.kermany_images:
            k_imgs = np.load(args.kermany_images)
            model = load_classifier(args.classifier_json)
            bg_res = run_background_inversion(k_imgs, seg_net, model, device)
            (out_dir / "background_inversion.json").write_text(json.dumps(bg_res, indent=2) + "\n")
            print("Background inversion:", json.dumps(bg_res), flush=True)

        if args.kermany_images and args.kermany_manifest:
            w_res = run_width_experiment(
                args.kermany_images,
                args.kermany_manifest,
                seg_net,
                pool,
                out_dir / "shortcut_cnn_clean.pt",
                device,
            )
            (out_dir / "shortcut_width.json").write_text(json.dumps(w_res, indent=2) + "\n")
            print("Width experiment:", json.dumps(w_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
