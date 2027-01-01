"""CodeCXR: Interpretable chest X-ray classification with explicit anatomical features."""

from .classifier import CANDIDATE_FEATURE_SETS, FeatureExtractionError, explain, fit_linear_head, predict
from .features import GLOBAL_FEATURES, LOCAL_FEATURES, SUMMARY_FEATURES, extract_features
from .pipeline import CodeCXRPredictor
from .segmentation import FastOutline, LiteSegUNet, load_outline_model

__all__ = [
    "CANDIDATE_FEATURE_SETS",
    "CodeCXRPredictor",
    "FastOutline",
    "FeatureExtractionError",
    "GLOBAL_FEATURES",
    "LOCAL_FEATURES",
    "LiteSegUNet",
    "SUMMARY_FEATURES",
    "explain",
    "extract_features",
    "fit_linear_head",
    "load_outline_model",
    "predict",
]
