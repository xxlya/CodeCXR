"""End-to-end CodeCXR inference wrapper: grayscale image -> outlines -> features -> explanation."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
import torch

from .classifier import explain, load_classifier, predict
from .features import extract_features
from .segmentation import load_outline_model, segment_images


def prepare_image(image):
    """Convert an image array or file path into a 512x512 uint8 grayscale array."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        arr = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise FileNotFoundError(f"Could not read image: {image}")
    else:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.shape != (512, 512):
        interp = cv2.INTER_AREA if min(arr.shape) >= 512 else cv2.INTER_LINEAR
        arr = cv2.resize(arr, (512, 512), interpolation=interp)
    return arr.astype(np.uint8, copy=False)


class CodeCXRPredictor:
    """Self-contained predictor combining FastOutline, explicit feature extraction, and linear scoring."""

    def __init__(self, outline_ckpt=None, classifier_path=None, device="cpu", *, feature_workers=0):
        """Optionally reuse CPU workers for feature extraction. Zero keeps it serial."""
        if not isinstance(feature_workers, int) or feature_workers < 0:
            raise ValueError("feature_workers must be a nonnegative integer")
        self.device = torch.device(device)
        self.outline_net = load_outline_model(outline_ckpt, device=self.device)
        self.model = load_classifier(classifier_path)
        self.core_only = self.model.get("local") is None
        self._pool = ThreadPoolExecutor(feature_workers) if feature_workers else None

    def close(self):
        """Release feature workers. Subsequent calls use serial extraction."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _extract_one(self, image, mask):
        return extract_features(image, mask, core_only=self.core_only, executor=self._pool)

    def segment(self, images):
        arr = np.asarray(images)
        if arr.ndim == 2:
            arr = arr[None]
        return segment_images(arr, self.outline_net, device=self.device)

    def predict_one(self, image):
        """Return a score and breakdown, or raise FeatureExtractionError on extraction failure."""
        img = prepare_image(image)
        bits = self.segment(img[None])[0]
        g, p, valid = self._extract_one(img, bits)
        data = (g[None], p[None], valid[None])
        result = explain(self.model, data)
        result["bitmask"] = bits
        return result

    def predict_batch(self, images):
        """Return logits in input order. NaN marks an image that could not be scored."""
        if (
            isinstance(images, np.ndarray)
            and images.dtype == np.uint8
            and images.ndim == 3
            and images.shape[1:] == (512, 512)
            and images.flags.c_contiguous
            and images.flags.writeable
        ):
            imgs = images
        else:
            imgs = np.stack([prepare_image(im) for im in images], axis=0)
        masks = self.segment(imgs)
        if self._pool is not None and len(imgs) > 1:
            # Map preserves order. Never submit nested jobs to the same pool.
            extract = partial(extract_features, core_only=self.core_only)
            rows = self._pool.map(extract, imgs, masks)
        else:
            rows = map(self._extract_one, imgs, masks)
        data = tuple(np.stack(col, axis=0) for col in zip(*rows))
        return predict(self.model, data)
