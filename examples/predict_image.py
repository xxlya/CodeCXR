"""Run CodeCXR inference on a single chest X-ray image and print its feature breakdown.

Usage:
    python examples/predict_image.py path/to/chest_xray.png
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr import CodeCXRPredictor, FeatureExtractionError


def main():
    parser = argparse.ArgumentParser(description="Score a chest X-ray image with CodeCXR.")
    parser.add_argument("image", help="Path to a grayscale or RGB chest X-ray image (PNG/JPG).")
    parser.add_argument("--device", default="cpu", help="Torch device ('cpu' or 'cuda').")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    args = parser.parse_args()

    predictor = CodeCXRPredictor(device=args.device)
    try:
        result = predictor.predict_one(args.image)
    except FeatureExtractionError as exc:
        if args.json:
            print(json.dumps({"error": "feature_extraction_failed", "message": str(exc)}))
        else:
            print(f"No prediction: {exc}", file=sys.stderr)
        return 2
    result.pop("bitmask", None)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Probability: {result['probability']:.4f}  (logit: {result['logit']:+.4f}, bias: {result['bias']:+.4f})")
    print("-" * 68)
    print(f"{'Feature':28s} {'Value':>10s} {'Weight':>10s} {'Logit':>10s}")
    print("-" * 68)
    for item in sorted(result["contributions"], key=lambda x: abs(x["logit"]), reverse=True):
        val = "imputed" if item["imputed"] else f"{item['value']:.4f}"
        print(f"{item['feature']:28s} {val:>10s} {item['weight']:10.4f} {item['logit']:+10.4f}")


if __name__ == "__main__":
    sys.exit(main())
