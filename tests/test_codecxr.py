"""Unit tests for CodeCXR feature extraction, invariance, linear scoring, and pipeline."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from codecxr import (
    CodeCXRPredictor,
    FastOutline,
    FeatureExtractionError,
    GLOBAL_FEATURES,
    LOCAL_FEATURES,
    SUMMARY_FEATURES,
    LiteSegUNet,
    explain,
    extract_features,
    fit_linear_head,
    predict,
)
from codecxr.classifier import assemble_features, load_classifier, predict_proba
from codecxr.data import exact_auc, invert_exterior, nested_patient_subsets, select_best_candidate
from codecxr.features import MULTIDISEASE_FEATURES, heart_border_loss, masked_blur, validate_feature_names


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

    def test_heart_strips_at_image_edges(self):
        # Only two real pixels per lung. Clipping must not duplicate the outer pixel.
        heart = np.zeros((256, 256), bool)
        heart[20:60, 2:-2] = True
        left = np.zeros_like(heart)
        left[20:60, :2] = True
        right = left[:, ::-1]
        x = heart.astype(np.float32)
        x[:, 0], x[:, -1] = 0.5, 0.75
        with patch("codecxr.features.masked_blur", return_value=x):
            self.assertEqual(heart_border_loss(x, heart, (left, right)), 0.375)
            # Thin heart rows force the fallback to the neighboring lung pixels.
            heart[:, 6:] = False
            self.assertEqual(heart_border_loss(x, heart, (left, right)), 0.5)

    def test_parallel_features_match_serial(self):
        image, mask = self._synthetic_chest()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for bits in (mask, mask & 6, np.zeros_like(mask)):
                expected = extract_features(image, bits, with_multidisease=True)
                actual = extract_features(image, bits, with_multidisease=True, executor=pool)
                for a, b in zip(expected, actual):
                    np.testing.assert_array_equal(a, b)

    def test_parallel_predictor_preserves_order_explanations_and_abstentions(self):
        img, mask = self._synthetic_chest()
        other, _ = self._synthetic_chest(seed=12)
        images = np.stack([img, np.zeros_like(img), other])
        masks = np.stack([mask, mask, mask])
        with self.assertRaises(ValueError):
            CodeCXRPredictor(feature_workers=-1)
        # A single worker also exercises the no-nested-submission path.
        with CodeCXRPredictor(feature_workers=1) as predictor:
            with patch.object(predictor, "segment", return_value=masks):
                actual = predictor.predict_batch(images)
            with patch.object(predictor, "segment", return_value=mask[None]):
                single = predictor.predict_batch(images[:1])
                result = predictor.predict_one(img)
                with self.assertRaises(FeatureExtractionError):
                    predictor.predict_one(images[1])
        with patch.object(predictor, "segment", return_value=masks):
            expected = predictor.predict_batch(list(images))
        with patch.object(predictor, "segment", return_value=mask[None]):
            serial = predictor.predict_one(img)
        self.assertTrue(np.isnan(actual[1]))
        self.assertNotEqual(actual[0], actual[2])
        np.testing.assert_array_equal(actual, expected)
        self.assertAlmostEqual(single[0], expected[0], places=5)
        self.assertEqual(result["contributions"], serial["contributions"])

    def test_nonnegative_head_and_exact_explanation(self):
        rng = np.random.default_rng(42)
        g = rng.normal(size=(60, len(GLOBAL_FEATURES)))
        y = (g[:, 1] + 0.5 * g[:, 3]) > 0
        head = fit_linear_head(g, y, GLOBAL_FEATURES, nonnegative=True)
        self.assertGreaterEqual(min(head["weights"]), 0.0)

        model = {"head": head, "local": None}
        g[0, 0] = np.nan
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

    def test_basal_rim_is_in_lung_brightness(self):
        _, mask = self._synthetic_chest()
        # Use constant air/heart references and a brighter band on the lung side.
        pixels = np.full(mask.shape, 30, np.uint8)
        pixels[mask == 1] = 210

        def measure():
            img = pixels.repeat(2, axis=0).repeat(2, axis=1)
            return extract_features(img, mask, core_only=True)[0]

        rim = GLOBAL_FEATURES.index("basal_rim_density")
        base = GLOBAL_FEATURES.index("basal_density")
        before = measure()
        pixels[197:206, 32:113] = 165
        bright = measure()
        self.assertGreater(bright[rim], before[rim] + 0.5)
        # The smoothed strip also affects the wider base. Verify each statistic
        # against its own known rectangular region, independent of erosion.
        calibrated = (pixels.astype(np.float32) - 30) / 180
        rf = masked_blur(calibrated, (mask > 1).astype(np.float32), 1.0, 3.2)
        self.assertAlmostEqual(bright[rim], np.percentile(rf[197:206, 32:113], 70), places=6)
        self.assertAlmostEqual(bright[base], np.percentile(rf[144:206, 32:113], 75), places=6)
        pixels[206:215, 32:113] = 255
        np.testing.assert_array_equal(measure(), bright)

    def test_failed_rows_abstain_before_scoring(self):
        model = load_classifier()
        g = np.array([model["head"]["median"]] * 4)
        g[0] = np.nan
        g[2] = np.inf
        g[3, 4] = np.nan
        data = (g, None, None)
        for score in (predict, predict_proba):
            values = score(model, data)
            np.testing.assert_array_equal(np.isnan(values), [True, False, True, False])
            self.assertEqual(values[1], values[3])
        with self.assertRaises(FeatureExtractionError):
            explain(model, data)
        self.assertTrue(explain(model, (g[3:], None, None))["contributions"][4]["imputed"])

    def test_local_summaries_cannot_rescue_failed_extraction(self):
        def head(names):
            return dict(
                names=names, median=[1.0] * len(names), center=[0.0] * len(names),
                scale=[1.0] * len(names), weights=[1.0] * len(names), bias=0.0,
            )

        model = {"head": head(GLOBAL_FEATURES + SUMMARY_FEATURES), "local": head(LOCAL_FEATURES)}
        data = (np.full((1, 10), np.nan), np.ones((1, 16, 16, 7)), np.ones((1, 16, 16), bool))
        self.assertTrue(np.isnan(predict(model, data)[0]))
        with self.assertRaises(FeatureExtractionError):
            explain(model, data)

    def test_batch_keeps_failed_positions_and_single_refuses_blank(self):
        predictor = CodeCXRPredictor(device="cpu")
        img, mask = self._synthetic_chest()
        blank = np.zeros_like(img)
        with self.assertRaises(FeatureExtractionError):
            predictor.predict_one(blank)
        masks = np.stack([mask, np.zeros_like(mask), mask])
        with patch.object(predictor, "segment", return_value=masks):
            scores = predictor.predict_batch([img, img, blank])
        self.assertTrue(np.isfinite(scores[0]))
        self.assertTrue(np.isnan(scores[1:]).all())
        with patch.object(predictor, "segment", return_value=masks[1:2]):
            with self.assertRaises(FeatureExtractionError):
                predictor.predict_one(img)

    def test_legacy_checkpoint_renames_only_the_rim_column(self):
        model = load_classifier()
        self.assertEqual(model["head"]["names"][5], "basal_rim_density")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.json"
            path.write_text(json.dumps(model).replace("basal_rim_density", "diaphragm_border_loss"))
            self.assertEqual(load_classifier(path), model)

    def test_segmentation_models_and_checkpoint(self):
        fast = FastOutline()
        lite = LiteSegUNet()
        self.assertLess(sum(p.numel() for p in fast.parameters()), 600_000)
        self.assertLess(sum(p.numel() for p in lite.parameters()), 4_000_000)
        with torch.no_grad():
            out = fast(torch.zeros(1, 1, 128, 128))
            self.assertEqual(tuple(out.shape), (1, 3, 128, 128))

        predictor = CodeCXRPredictor(device="cpu")
        img, mask = self._synthetic_chest()
        # Random synthetic pixels do not guarantee a usable learned segmentation.
        with patch.object(predictor, "segment", return_value=mask[None]):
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
