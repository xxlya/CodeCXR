"""Dataset cohort utilities, patient-grouped nested splits, and evaluation metrics."""

import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_FRACS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.00)
LOW_DATA_FRACS = (0.001, 0.005, 0.01, 0.02, 0.05)
LOW_DATA_SEEDS = (137, 138, 139, 140, 141)
EPOCHS_BY_FRAC = {
    0.001: 36,
    0.005: 36,
    0.01: 36,
    0.02: 28,
    0.05: 20,
    0.10: 14,
    0.25: 10,
    1.00: 8,
}


def read_csv_rows(path):
    """Load a CSV file into a list of dictionaries."""
    with Path(path).open() as fp:
        return list(csv.DictReader(fp))


def write_csv_rows(path, records):
    """Write a non-empty list of dictionaries to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def split_indices(rows, split):
    """Return row indices belonging to a given split ('train', 'val', or 'test')."""
    return np.array([i for i, r in enumerate(rows) if r["split"] == split], dtype=int)


def cohort_labels(rows):
    """Return boolean pneumonia labels and AP view indicators."""
    y = np.array([r["positive"] == "1" for r in rows], dtype=bool)
    is_ap = np.array([r["view"] == "AP" for r in rows], dtype=bool)
    return y, is_ap


def exact_auc(y, scores):
    """Compute exact Mann-Whitney / ROC AUC with average ranks for ties."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    mask = np.isfinite(scores)
    y, scores = y[mask], scores[mask]
    pos, neg = y, ~y
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def view_stratified_auc(y, is_ap, scores):
    """Average ROC AUC computed separately on AP and PA views."""
    if not np.isfinite(scores).all() or len(y) != len(scores):
        raise ValueError("All samples must have finite scores")
    return float(np.mean([exact_auc(y[m], scores[m]) for m in (is_ap, ~is_ap)]))


def select_best_candidate(validation_scores):
    """Return the candidate key with the highest validation score."""
    if not np.isfinite(list(validation_scores.values())).all():
        raise ValueError("Validation scores must be finite")
    return max(validation_scores, key=validation_scores.get)


def run_key(seed, frac):
    """Format a canonical run identifier from seed and training fraction."""
    return f"{seed}_{frac:g}"


def nested_patient_subsets(train_rows, fracs=DEFAULT_FRACS, seed=137, min_patients=1):
    """Build nested, patient-grouped, view- and label-stratified training subsets."""
    by_patient = {}
    for i, row in enumerate(train_rows):
        pid = row["patient"]
        if pid not in by_patient:
            by_patient[pid] = {"indices": [], "pos": 0, "ap": 0}
        by_patient[pid]["indices"].append(i)
        by_patient[pid]["pos"] |= int(row["positive"])
        by_patient[pid]["ap"] |= int(row["view"] == "AP")

    rng = np.random.default_rng(seed)
    ordered_patients = []
    for stratum in ((1, 1), (1, 0), (0, 1), (0, 0)):
        pids = sorted(p for p, d in by_patient.items() if (d["pos"], d["ap"]) == stratum)
        perm = rng.permutation(len(pids))
        for rank, idx in enumerate(perm):
            ordered_patients.append((rank / max(len(pids), 1), pids[idx]))
    ordered_patients.sort(key=lambda item: item[0])

    total_patients = len(ordered_patients)
    subsets = {}
    for frac in fracs:
        if frac >= 1.0:
            sel = np.arange(len(train_rows), dtype=int)
        else:
            k_patients = max(min_patients, int(round(frac * total_patients)))
            chosen = {pid for _, pid in ordered_patients[:k_patients]}
            sel = np.array(
                [i for i, r in enumerate(train_rows) if r["patient"] in chosen],
                dtype=int,
            )
        subsets[frac] = sel
    return subsets


def box_grid_32(boxes_json):
    """Rasterize 1024px bounding boxes onto a 32x32 target grid."""
    rects = json.loads(boxes_json)
    grid = np.zeros((32, 32), dtype=bool)
    centers = np.arange(32) * 32 + 16
    for left, top, right, bottom in rects:
        grid |= ((centers >= left) & (centers <= right))[None, :] & (
            (centers >= top) & (centers <= bottom)
        )[:, None]
    return grid


def box_grid_16(boxes_json):
    """Rasterize 1024px bounding boxes onto a 16x16 grid aligned with local lung patches."""
    rects = json.loads(boxes_json)
    grid = np.zeros((16, 16), dtype=bool)
    if not rects:
        return grid
    for row in range(16):
        cy = (row * 16 + 8) * 4.0
        for col in range(16):
            cx = (col * 16 + 8) * 4.0
            if any(l <= cx <= r and t <= cy <= b for l, t, r, b in rects):
                grid[row, col] = True
    return grid


def width_matched_concordance(scores, y, widths, max_rel_diff=0.05):
    """Pairwise ranking accuracy restricted to positive-negative pairs of similar width."""
    pos_idx, neg_idx = np.flatnonzero(y), np.flatnonzero(~y)
    scale = int(round((1.0 + max_rel_diff) * 100))
    matched = 100 * np.maximum(widths[pos_idx, None], widths[None, neg_idx]) <= (
        scale * np.minimum(widths[pos_idx, None], widths[None, neg_idx])
    )
    diffs = scores[pos_idx, None] - scores[None, neg_idx]
    return float(((diffs > 0) + 0.5 * (diffs == 0))[matched].mean()), int(matched.sum())


def invert_exterior(images, bitmasks):
    """Invert pixel intensities strictly outside the 256x256 heart+lung bitmask."""
    inside = (bitmasks != 0).repeat(2, axis=1).repeat(2, axis=2)
    return np.where(inside, images, 255 - images)
