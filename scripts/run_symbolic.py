"""Symbolic regression (PySR) baseline over the ten standardized CodeCXR features."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pysr import PySRRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.data import select_best_candidate, view_stratified_auc

SHORT_NAMES = [
    "perihilar",
    "bilateral",
    "basal",
    "asymmetry",
    "heart_border",
    "basal_rim",
    "mid_vs_apex",
    "bilateral_vs_apex",
    "homogeneity",
    "basal_vs_apex",
]


def main():
    parser = argparse.ArgumentParser(description="Run PySR symbolic regression on exported subsets.")
    parser.add_argument("--inputs-npz", required=True, help="Bundle from run_classical_baselines.py --export-symbolic.")
    parser.add_argument("--out-dir", default="outputs/symbolic")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.inputs_npz)
    keys = sorted(k for k in d.files if k.startswith("sel_"))

    for key in keys[args.shard :: args.num_shards]:
        out_path = out_dir / f"symbolic_{key[4:]}.json"
        if out_path.exists():
            continue
        X, y = d["X"][d[key]], d["y"][d[key]]
        med = np.nanmedian(X, axis=0)
        fill = lambda arr: np.where(np.isfinite(arr), arr, med)
        mu, sd = fill(X).mean(axis=0), np.maximum(fill(X).std(axis=0), 1e-6)
        std = lambda arr: ((fill(arr) - mu) / sd).astype(np.float32)

        take = np.arange(len(X))
        if len(X) > 4000:
            take = np.random.default_rng(137).choice(len(X), 4000, replace=False)

        model = PySRRegressor(
            niterations=60,
            populations=16,
            population_size=40,
            maxsize=20,
            binary_operators=["+", "-", "*", "max", "min"],
            unary_operators=[],
            elementwise_loss="LogitMarginLoss()",
            parsimony=0.0005,
            parallelism="serial",
            deterministic=True,
            random_state=0,
            progress=False,
            verbosity=0,
            temp_equation_file=True,
        ).fit(std(X[take]), np.where(y[take], 1.0, -1.0), variable_names=SHORT_NAMES)

        eq = model.equations_
        candidates = {c: int(eq[eq.complexity <= c].loss.idxmin()) for c in (7, 13, 20)}
        val_aucs = {
            c: view_stratified_auc(d["yv"], d["av"], model.predict(std(d["val"]), index=idx))
            for c, idx in candidates.items()
        }
        best_c = select_best_candidate(val_aucs)
        test_scores = model.predict(std(d["test"]), index=candidates[best_c])
        seed_str, frac_str = key[4:].split("_")
        record = {
            "seed": int(seed_str),
            "frac": float(frac_str),
            "method": "symbolic",
            "complexity_cap": best_c,
            "val_auc": val_aucs[best_c],
            "test_auc": view_stratified_auc(d["ye"], d["ae"], test_scores),
            "formula": str(eq.equation[candidates[best_c]]),
        }
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(record, flush=True)


if __name__ == "__main__":
    main()
