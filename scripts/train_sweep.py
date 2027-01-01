"""Paired training-share sweep comparing CodeCXR and random-init ResNet-18 (0.1% to 100%)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.baselines import predict_opacity, train_opacity_resnet
from codecxr.classifier import fit_candidates, predict, save_classifier
from codecxr.data import (
    DEFAULT_FRACS,
    EPOCHS_BY_FRAC,
    LOW_DATA_FRACS,
    LOW_DATA_SEEDS,
    box_grid_16,
    box_grid_32,
    cohort_labels,
    nested_patient_subsets,
    read_csv_rows,
    run_key,
    select_best_candidate,
    split_indices,
    view_stratified_auc,
    write_csv_rows,
)


def build_schedule(include_tiny=True):
    fracs = (0.001,) + DEFAULT_FRACS if include_tiny else DEFAULT_FRACS
    low = LOW_DATA_FRACS if include_tiny else DEFAULT_FRACS[:4]
    runs = [(137, f) for f in fracs] + [
        (seed, f) for f in low for seed in LOW_DATA_SEEDS if seed != 137
    ]
    return runs


def main():
    parser = argparse.ArgumentParser(description="Run CodeCXR and ResNet-18 training-share sweep.")
    parser.add_argument("--cohort-csv", required=True)
    parser.add_argument("--features-npz", required=True, help="Extracted RSNA features .npz.")
    parser.add_argument("--rsna-images", help="RSNA (N, 512, 512) uint8 .npy (required for CNN).")
    parser.add_argument("--out-dir", default="outputs/sweep")
    parser.add_argument("--models", nargs="+", default=["codecxr", "resnet256"], choices=["codecxr", "resnet256", "resnet512"])
    parser.add_argument("--include-tiny", action="store_true", help="Include 0.1% (9-patient) regime.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv_rows(args.cohort_csv)
    ti, vi, ei = [split_indices(rows, k) for k in ("train", "val", "test")]
    train_rows = [rows[i] for i in ti]
    y_tr, _ = cohort_labels(train_rows)
    y_val, ap_val = cohort_labels([rows[i] for i in vi])
    y_test, ap_test = cohort_labels([rows[i] for i in ei])

    runs = build_schedule(include_tiny=args.include_tiny)
    summary_rows = []

    if "codecxr" in args.models:
        with np.load(args.features_npz) as d:
            data = (d["g"], d["p"], d["v"])
        # Use one common validation cohort for every feature-set candidate.
        val_ok = np.isfinite(data[0][vi]).any(axis=1)
        val_data = tuple(a[vi[val_ok]] for a in data)
        test_data = tuple(a[ei] for a in data)
        box16 = np.stack([box_grid_16(r["boxes"]) for r in train_rows])

        for seed, frac in runs:
            sel = nested_patient_subsets(train_rows, fracs=(frac,), seed=seed, min_patients=1)[frac]
            tr_data = tuple(a[ti[sel]] for a in data)
            candidates = fit_candidates(tr_data, y_tr[sel], box16[sel], seed=seed)
            val_aucs = {
                name: view_stratified_auc(y_val[val_ok], ap_val[val_ok], predict(m, val_data))
                for name, m in candidates.items()
            }
            winner = select_best_candidate(val_aucs)
            best_model = candidates[winner]
            test_scores = predict(best_model, test_data)
            test_ok = np.isfinite(test_data[0]).any(axis=1)
            test_auc = view_stratified_auc(y_test[test_ok], ap_test[test_ok], test_scores[test_ok])

            key = run_key(seed, frac)
            save_classifier(best_model, out_dir / f"codecxr_{key}.json")
            np.savez_compressed(out_dir / f"codecxr_{key}.npz", test=test_scores)
            rec = {
                "method": "codecxr",
                "val_rejected": int((~val_ok).sum()),
                "test_rejected": int((~test_ok).sum()),
                "test_total": len(ei),
                "seed": seed,
                "frac": frac,
                "winner": winner,
                "val_auc": val_aucs[winner],
                "test_auc": test_auc,
            }
            summary_rows.append(rec)
            print(rec, flush=True)

    for cnn_name, size in (("resnet256", 256), ("resnet512", 512)):
        if cnn_name not in args.models:
            continue
        if not args.rsna_images:
            raise ValueError("--rsna-images is required to train ResNet baselines")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_all = torch.from_numpy(np.load(args.rsna_images, mmap_mode="c")).to(device)
        target32 = np.zeros((len(rows), 1, 32, 32), dtype=np.float32)
        for i in ti:
            target32[i, 0] = box_grid_32(rows[i]["boxes"])
        target32 = torch.as_tensor(target32, device=device)
        x_val = x_all[torch.as_tensor(vi, device=device)]
        x_test = x_all[torch.as_tensor(ei, device=device)]

        for seed, frac in runs:
            sel = nested_patient_subsets(train_rows, fracs=(frac,), seed=seed, min_patients=1)[frac]
            net, val_aucs = train_opacity_resnet(
                x_all,
                target32,
                ti[sel],
                EPOCHS_BY_FRAC[frac],
                x_val,
                y_val,
                ap_val,
                seed=1237 + seed - 137,
                input_size=size,
            )
            winner = select_best_candidate(val_aucs)
            test_scores = predict_opacity(net, x_test, input_size=size)
            test_auc = view_stratified_auc(y_test, ap_test, test_scores)

            key = run_key(seed, frac)
            if seed == 137 and frac == 1.0:
                torch.save(net.state_dict(), out_dir / f"{cnn_name}_full.pt")
            np.savez_compressed(out_dir / f"{cnn_name}_{key}.npz", test=test_scores)
            rec = {
                "method": cnn_name,
                "val_rejected": 0,
                "test_rejected": 0,
                "test_total": len(ei),
                "seed": seed,
                "frac": frac,
                "winner": winner,
                "val_auc": val_aucs[winner],
                "test_auc": test_auc,
            }
            summary_rows.append(rec)
            print(rec, flush=True)

    if summary_rows:
        write_csv_rows(out_dir / "sweep_summary.csv", summary_rows)
        (out_dir / "sweep_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
