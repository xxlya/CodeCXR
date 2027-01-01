"""Unit tests for CodeCXR feature extraction, invariance, linear scoring, and pipeline."""

import unittest

import numpy as np
import torch

from codecxr import (
    CodeCXRPredictor,
    FastOutline,
    GLOBAL_FEATURES,
    LOCAL_FEATURES,
    LiteSegUNet,
    explain,
    extract_features,
    fit_linear_head,
    predict,
)
from codecxr.classifier import assemble_features, load_classifier
from codecxr.data import exact_auc, invert_exterior, nested_patient_subsets, select_best_candidate
from codecxr.features import MULTIDISEASE_FEATURES, validate_feature_names


class CodeCXRTests(unittest.TestCase):
    def _synthetic_chest(self, seed=731):
        rng = np.random.default_rng(seed)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[30:206, 32:113] = 2
        mask[30:206, 137:216] = 4
        mask[99:189, 113:137] = 1
        img = rng.integers(30, 150, (512, 512), dtype=np.uint8)
        img[198:378, 226:274] = 212
        return img, mask

    def test_exterior_invariance(self):
        img, mask = self._synthetic_chest()
        inverted = invert_exterior(img[None], mask[None])[0]
        feat_orig = extract_features(img, mask, with_multidisease=True)
        feat_inv = extract_features(inverted, mask, with_multidisease=True)
        self.assertTrue(feat_orig[2].any())
        for a, b in zip(feat_orig, feat_inv):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            feat_orig[0], extract_features(img, mask, core_only=True)[0]
        )

    def test_feature_schema_validation(self):
        validate_feature_names(GLOBAL_FEATURES)
        validate_feature_names(GLOBAL_FEATURES + MULTIDISEASE_FEATURES, allow_multidisease=True)
        for bad_name in ("width", "height", "filename", "site", "view", "pixel_spacing"):
            with self.assertRaises(ValueError):
                validate_feature_names(GLOBAL_FEATURES + (bad_name,))
        with self.assertRaises(ValueError):
            extract_features(np.zeros((256, 256), np.uint8), np.zeros((256, 256), np.uint8))

    def test_nonnegative_head_and_exact_explanation(self):
        rng = np.random.default_rng(42)
        g = rng.normal(size=(60, len(GLOBAL_FEATURES)))
        y = (g[:, 1] + 0.5 * g[:, 3]) > 0
        head = fit_linear_head(g, y, GLOBAL_FEATURES, nonnegative=True)
        self.assertGreaterEqual(min(head["weights"]), 0.0)

        model = {"head": head, "local": None}
        g[0, :] = np.nan
        for row in (g[:1], g[1:2]):
            data = (row, None, None)
            exp_dict = explain(model, data)
            self.assertAlmostEqual(
                float(predict(model, data)[0]),
                exp_dict["bias"] + sum(c["logit"] for c in exp_dict["contributions"]),
                places=6,
            )
            self.assertEqual(exp_dict["contributions"][0]["imputed"], bool(np.isnan(row[0, 0])))

        head["names"][0] = "unknown_column"
        with self.assertRaises(ValueError):
            assemble_features(model, (g, None, None))

    def test_segmentation_models_and_checkpoint(self):
        fast = FastOutline()
        lite = LiteSegUNet()
        self.assertLess(sum(p.numel() for p in fast.parameters()), 600_000)
        self.assertLess(sum(p.numel() for p in lite.parameters()), 4_000_000)
        with torch.no_grad():
            out = fast(torch.zeros(1, 1, 128, 128))
            self.assertEqual(tuple(out.shape), (1, 3, 128, 128))

        predictor = CodeCXRPredictor(device="cpu")
        img, _ = self._synthetic_chest()
        res = predictor.predict_one(img)
        self.assertIn("probability", res)
        self.assertEqual(len(res["contributions"]), len(GLOBAL_FEATURES))
        self.assertAlmostEqual(
            res["logit"],
            res["bias"] + sum(c["logit"] for c in res["contributions"]),
            places=6,
        )

    def test_saved_classifier_schema(self):
        model = load_classifier()
        rng = np.random.default_rng(137)
        data = (
            rng.random((1, len(GLOBAL_FEATURES))),
            rng.random((1, 16, 16, len(LOCAL_FEATURES))),
            np.ones((1, 16, 16), bool),
        )
        e = explain(model, data)
        self.assertAlmostEqual(float(predict(model, data)[0]), e["logit"], places=6)

    def test_metrics_and_nested_splits(self):
        self.assertEqual(select_best_candidate({"a": 0.71, "b": 0.71}), "a")
        self.assertEqual(select_best_candidate({"a": 0.71, "b": 0.75}), "b")
        self.assertAlmostEqual(exact_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        rows = [
            {"patient": f"p{i}", "positive": str(i % 2), "view": "AP" if i % 3 else "PA"}
            for i in range(40)
        ]
        splits = nested_patient_subsets(rows, fracs=(0.1, 0.25, 0.5, 1.0), seed=137)
        self.assertTrue(set(splits[0.1]).issubset(set(splits[0.25])))
        self.assertTrue(set(splits[0.25]).issubset(set(splits[0.5])))
        self.assertEqual(len(splits[1.0]), 40)


if __name__ == "__main__":
    unittest.main()
