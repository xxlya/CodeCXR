"""Nonnegative L2-regularized linear classifier with exact per-feature attribution."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .features import GLOBAL_FEATURES, LOCAL_FEATURES, SUMMARY_FEATURES, validate_feature_names

DEFAULT_CLASSIFIER_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "codecxr_full.json"

CANDIDATE_FEATURE_SETS = {
    "Core6": GLOBAL_FEATURES[:6],
    "Signs10": GLOBAL_FEATURES,
    "Local13": GLOBAL_FEATURES + SUMMARY_FEATURES,
}


class FeatureExtractionError(ValueError):
    """No usable anatomical measurements are available for this image."""


def fit_linear_head(X, y, names, nonnegative=True, l2=5.0):
    """Fit a standardized L2-regularized logistic head with optional nonnegativity constraints."""
    if tuple(names) != LOCAL_FEATURES:
        validate_feature_names(names)
    if X.shape[1] != len(names):
        raise ValueError(f"Expected {len(names)} feature columns, got {X.shape[1]}")

    median = np.nanmedian(X, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Each feature requires at least one finite training value")

    Z = np.where(np.isfinite(X), X, median).astype(float)
    center = Z.mean(axis=0)
    scale = np.maximum(Z.std(axis=0), 1e-6)
    Z = (Z - center) / scale
    y = y.astype(float)

    def objective(w):
        logits = Z @ w[1:] + w[0]
        error = expit(logits) - y
        loss = np.sum(np.logaddexp(0.0, logits) - y * logits) + 0.5 * l2 * (w[1:] @ w[1:])
        grad = np.r_[error.sum(), Z.T @ error + l2 * w[1:]]
        return loss, grad

    bounds = [(None, None)] + [(0.0 if nonnegative else None, None)] * len(names)
    result = minimize(
        objective,
        np.zeros(len(names) + 1),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return {
        "names": list(names),
        "median": median.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": result.x[1:].tolist(),
        "bias": float(result.x[0]),
    }


def feature_terms(fit, X):
    """Impute individual gaps only. A failed row must never become a median case."""
    finite = np.isfinite(X)
    fill = np.where(finite.any(axis=-1, keepdims=True), fit["median"], np.nan)
    values = np.where(finite, X, fill)
    return ((values - fit["center"]) / fit["scale"]) * fit["weights"]


def score_local_grid(local_head, p, valid):
    """Score valid cells on the 16x16 lung grid and compute summary statistics."""
    if tuple(local_head["names"]) != LOCAL_FEATURES or p.shape[-1] != len(LOCAL_FEATURES):
        raise ValueError("Local feature tensor does not match LOCAL_FEATURES")
    raw = feature_terms(local_head, p).sum(-1) + local_head["bias"]
    scores = np.where(valid, raw, -np.inf).reshape(len(valid), -1)
    top3 = np.partition(scores, -3, axis=1)[:, -3:]
    peak = top3.max(axis=1)
    top3_mean = top3.mean(axis=1)
    med = np.full(len(valid), np.nan, dtype=np.float64)
    for i in range(len(valid)):
        fin = scores[i][np.isfinite(scores[i])]
        if fin.size >= 3:
            med[i] = float(np.median(fin))
    concentration = peak - med
    summary = np.column_stack(
        (
            np.where(np.isfinite(peak), peak, np.nan),
            np.where(np.isfinite(top3_mean), top3_mean, np.nan),
            np.where(np.isfinite(concentration), concentration, np.nan),
        )
    )
    return summary, scores


def assemble_features(model, data):
    """Build the feature matrix expected by model['head']."""
    g, p, valid = data[:3]
    names = tuple(model["head"]["names"])
    validate_feature_names(names)
    if names not in CANDIDATE_FEATURE_SETS.values() or g.shape[1] != len(GLOBAL_FEATURES):
        raise ValueError("Feature schema mismatch")
    if names == CANDIDATE_FEATURE_SETS["Local13"]:
        summary, _ = score_local_grid(model["local"], p, valid)
        # Local summaries cannot rescue a failed global extraction.
        summary[~np.isfinite(g).any(axis=1)] = np.nan
        return np.column_stack((g, summary))
    return g[:, : len(names)]


def predict(model, data):
    """Return one logit per input, with NaN for failed extractions."""
    X = assemble_features(model, data)
    return feature_terms(model["head"], X).sum(axis=1) + model["head"]["bias"]


def predict_proba(model, data):
    """Return sigmoid scores, preserving NaN for failed extractions."""
    return expit(predict(model, data))


def explain(model, data):
    """Return the exact additive logit breakdown for the first sample in data."""
    X = assemble_features(model, data)
    head = model["head"]
    if not np.isfinite(X[0]).any():
        raise FeatureExtractionError(
            "No valid anatomical features. Check the input image, lung masks and contrast."
        )
    contrib = feature_terms(head, X[:1])[0]
    logit = float(head["bias"] + contrib.sum())
    out = {
        "bias": float(head["bias"]),
        "logit": logit,
        "probability": float(expit(logit)),
        "contributions": [
            {
                "feature": name,
                "value": float(val) if np.isfinite(val) else None,
                "imputed": bool(not np.isfinite(val)),
                "weight": float(w),
                "logit": float(c),
            }
            for name, val, w, c in zip(head["names"], X[0], head["weights"], contrib)
        ],
    }
    if model.get("local"):
        _, scores = score_local_grid(model["local"], data[1], data[2])
        out["top_cells"] = []
        for idx in scores[0].argsort()[::-1][:3]:
            if np.isfinite(scores[0, idx]):
                row, col = divmod(int(idx), 16)
                out["top_cells"].append(
                    {
                        "row": row,
                        "col": col,
                        "local_logit": float(scores[0, idx]),
                        "local_bias": float(model["local"]["bias"]),
                        "contributions": dict(
                            zip(LOCAL_FEATURES, feature_terms(model["local"], data[1][0, row, col]).tolist())
                        ),
                    }
                )
    return out


def fit_candidates(data, y, box_grids, seed=137):
    """Fit Core6, Signs10, and Local13 candidate models on one training split."""
    g, p, valid = data
    X_local = p[valid]
    y_local = box_grids[valid]
    pos = np.flatnonzero(y_local)
    neg = np.flatnonzero(~y_local)
    n_neg = min(len(neg), max(4000, 6 * len(pos)))
    take = np.r_[pos, np.random.default_rng(seed).choice(neg, n_neg, replace=False)]
    patch_head = fit_linear_head(X_local[take], y_local[take], LOCAL_FEATURES, nonnegative=True, l2=10.0)
    summary, _ = score_local_grid(patch_head, p, valid)
    Z = np.column_stack((g, summary))

    models = {}
    for name, cols in CANDIDATE_FEATURE_SETS.items():
        models[name] = {
            "head": fit_linear_head(Z[:, : len(cols)], y, cols, nonnegative=True, l2=5.0),
            "local": patch_head if cols == GLOBAL_FEATURES + SUMMARY_FEATURES else None,
        }
    return models


def load_classifier(path=None):
    """Load a saved CodeCXR JSON classifier."""
    target = Path(path) if path else DEFAULT_CLASSIFIER_PATH
    model = json.loads(target.read_text())
    # Only the label changed. Old checkpoints use the identical sixth column.
    names = model["head"]["names"]
    if len(names) > 5 and names[5] == "diaphragm_border_loss":
        names[5] = "basal_rim_density"
    return model


def save_classifier(model, path):
    """Save a CodeCXR classifier dictionary to JSON."""
    Path(path).write_text(json.dumps(model, indent=2) + "\n")
