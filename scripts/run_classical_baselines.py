"""Classical tabular and pixel baselines on the same paired RSNA subsets as CodeCXR."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.data import (
    DEFAULT_FRACS,
    LOW_DATA_FRACS,
    LOW_DATA_SEEDS,
    cohort_labels,
    nested_patient_subsets,
    read_csv_rows,
    run_key,
    select_best_candidate,
    split_indices,
    view_stratified_auc,
    write_csv_rows,
)

LR_FEATURES = [
    lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
    for c in (0.01, 0.2, 1.0)
]
LR_PIXELS = [
    lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
    for c in (1e-4, 1e-3, 1e-2)
]
TREES = [
    lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=5, random_state=0)
    for d in (2, 3, 5)
]
FORESTS = [
    lambda m=m: RandomForestClassifier(500, min_samples_leaf=m, n_jobs=8, random_state=0)
    for m in (3, 10, 30)
]
BOOSTING = [
    lambda a=a: HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=a[0],
        max_leaf_nodes=a[1],
        min_samples_leaf=10,
        l2_regularization=5.0,
        early_stopping=False,
        random_state=0,
    )
    for a in ((60, 4), (150, 8), (300, 16))
]

METHODS = {
    ("features", "logistic"): LR_FEATURES,
    ("features", "tree"): TREES,
    ("features", "forest"): FORESTS,
    ("features", "boosting"): BOOSTING,
    ("pixels", "logistic"): LR_PIXELS,
    ("pixels", "forest"): FORESTS,
    ("pixels", "boosting"): BOOSTING,
}


def thumbnail_32(image):
    """Standardized 32x32 grayscale thumbnail vector."""
    thumb = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (thumb - thumb.mean()) / max(float(thumb.std()), 1.0)


def impute_median(X, reference):
    return np.where(np.isfinite(X), X, np.nanmedian(reference, axis=0))


def main():
    parser = argparse.ArgumentParser(description="Run classical ML baselines or export PySR inputs.")
    parser.add_argument("--cohort-csv", required=True)
    parser.add_argument("--features-npz", required=True)
    parser.add_argument("--rsna-images", help="RSNA (N, 512, 512) uint8 .npy for pixel baselines.")
    parser.add_argument("--out-csv", default="outputs/classical_baselines.csv")
    parser.add_argument("--export-symbolic", help="Export .npz bundle for run_symbolic.py and exit.")
    parser.add_argument("--include-tiny", action="store_true")
    args = parser.parse_args()

    rows = read_csv_rows(args.cohort_csv)
    ti, vi, ei = [split_indices(rows, k) for k in ("train", "val", "test")]
    train_rows = [rows[i] for i in ti]
    y, ap = cohort_labels(rows)

    with np.load(args.features_npz) as d:
        feats = d["g"]

    fracs = (0.001,) + DEFAULT_FRACS if args.include_tiny else DEFAULT_FRACS
    low = LOW_DATA_FRACS if args.include_tiny else DEFAULT_FRACS[:4]
    runs = [(137, f) for f in fracs] + [
        (seed, f) for f in low for seed in LOW_DATA_SEEDS if seed != 137
    ]

    if args.export_symbolic:
        bundle = {
            "X": feats[ti],
            "y": y[ti],
            "val": feats[vi],
            "test": feats[ei],
            "yv": y[vi],
            "av": ap[vi],
            "ye": y[ei],
            "ae": ap[ei],
        }
        for seed, frac in runs:
            sel = nested_patient_subsets(train_rows, fracs=(frac,), seed=seed, min_patients=1)[frac]
            bundle["sel_" + run_key(seed, frac)] = sel
        out_path = Path(args.export_symbolic)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **bundle)
        print(f"Exported symbolic regression inputs -> {out_path}")
        return

    px = None
    if args.rsna_images:
        images = np.load(args.rsna_images, mmap_mode="r")
        px = np.stack([thumbnail_32(im) for im in images], axis=0)

    records = []
    for seed, frac in runs:
        sel = ti[nested_patient_subsets(train_rows, fracs=(frac,), seed=seed, min_patients=1)[frac]]
        for (kind, name), settings in METHODS.items():
            if kind == "pixels" and px is None:
                continue
            X = feats if kind == "features" else px
            ref = X[sel]
            t0 = time.monotonic()
            fitted = {
                i: make().fit(impute_median(ref, ref), y[sel])
                for i, make in enumerate(settings)
            }
            val_aucs = {
                i: view_stratified_auc(y[vi], ap[vi], m.predict_proba(impute_median(X[vi], ref))[:, 1])
                for i, m in fitted.items()
            }
            best = select_best_candidate(val_aucs)
            test_auc = view_stratified_auc(
                y[ei], ap[ei], fitted[best].predict_proba(impute_median(X[ei], ref))[:, 1]
            )
            rec = {
                "seed": seed,
                "frac": frac,
                "input": kind,
                "method": name,
                "setting": best,
                "val_auc": val_aucs[best],
                "test_auc": test_auc,
            }
            records.append(rec)
            print(rec, f"{time.monotonic() - t0:.1f}s", flush=True)

    write_csv_rows(args.out_csv, records)


if __name__ == "__main__":
    main()
