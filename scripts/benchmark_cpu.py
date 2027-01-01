"""Single-image CPU latency benchmark comparing CodeCXR and ResNet-18 (256px and 512px)."""

import argparse
import os
import platform
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codecxr.baselines import OpacityResNet18, normalize_cxr
from codecxr.classifier import load_classifier, predict
from codecxr.data import write_csv_rows
from codecxr.features import extract_features
from codecxr.segmentation import load_outline_model, logits_to_bitmask, normalize_center_crop, shrink_to_128


def prepare_cpu_net(net, example, freeze=False):
    net = net.eval().to(memory_format=torch.channels_last)
    if not freeze:
        return net
    with torch.inference_mode(False), torch.no_grad():
        return torch.jit.optimize_for_inference(torch.jit.freeze(torch.jit.trace(net, example)))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Benchmark single-image CPU inference latency.")
    parser.add_argument("--images", required=True, help="Input (N, 512, 512) uint8 .npy file.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--outline-ckpt", help="Optional FastOutline checkpoint path.")
    parser.add_argument("--classifier-json", help="Optional CodeCXR classifier JSON path.")
    parser.add_argument("--out-csv", default="outputs/cpu_latency.csv")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)

    arr = np.load(args.images, mmap_mode="r")
    total = min(len(arr), args.num_images + args.warmup)
    pick = np.random.default_rng(137).choice(len(arr), total, replace=False)
    images = np.array(arr[pick])

    model = load_classifier(args.classifier_json)
    core_only = model.get("local") is None

    fast_net = prepare_cpu_net(
        load_outline_model(args.outline_ckpt, device="cpu"),
        torch.zeros(1, 1, 128, 128).contiguous(memory_format=torch.channels_last),
        freeze=True,
    )
    cnn256 = prepare_cpu_net(
        OpacityResNet18(),
        torch.zeros(1, 3, 256, 256).contiguous(memory_format=torch.channels_last),
        freeze=True,
    )
    cnn512 = prepare_cpu_net(
        OpacityResNet18(),
        torch.zeros(1, 3, 512, 512).contiguous(memory_format=torch.channels_last),
        freeze=True,
    )

    stage_times = []

    def run_codecxr(x):
        t0 = time.perf_counter_ns()
        inp = normalize_center_crop(shrink_to_128(torch.from_numpy(x)))
        bits = logits_to_bitmask(fast_net(inp.contiguous(memory_format=torch.channels_last))).numpy()
        t1 = time.perf_counter_ns()
        g, p, v = extract_features(x[0], bits[0], core_only=core_only)
        t2 = time.perf_counter_ns()
        z = predict(model, (g[None], p[None], v[None]))
        t3 = time.perf_counter_ns()
        stage_times.append([(b - a) / 1e6 for a, b in ((t0, t1), (t1, t2), (t2, t3))])
        return float(z[0])

    def run_resnet(x, net, half):
        inp = normalize_cxr(torch.from_numpy(x))
        if half:
            inp = F.avg_pool2d(inp, 2)
        inp = inp.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        p = net(inp).sigmoid()
        if half:
            p = F.interpolate(p, scale_factor=2, mode="bilinear", align_corners=False)
        return float(F.avg_pool2d(p, 3, 1).amax())

    methods = {
        "codecxr": run_codecxr,
        "resnet18_256": lambda x: run_resnet(x, cnn256, True),
        "resnet18_512": lambda x: run_resnet(x, cnn512, False),
    }
    times = {k: [] for k in methods}
    rng = np.random.default_rng(723)

    for i in range(total):
        x = images[i : i + 1]
        for name in rng.permutation(list(methods)):
            t0 = time.perf_counter_ns()
            methods[name](x)
            dt = (time.perf_counter_ns() - t0) / 1e6
            if i >= args.warmup:
                times[name].append(dt)

    records = [
        {
            "threads": args.threads,
            "method": name,
            "n": len(vals),
            "median_ms": float(np.median(vals)),
            "p95_ms": float(np.percentile(vals, 95)),
            "images_per_sec": float(1000.0 / np.mean(vals)),
        }
        for name, vals in times.items()
    ]
    med_stages = np.median(np.array(stage_times[args.warmup :]), axis=0)
    for stage_name, ms in zip(("outline", "features", "score"), med_stages):
        records.append(
            {
                "threads": args.threads,
                "method": f"codecxr:{stage_name}",
                "n": len(times["codecxr"]),
                "median_ms": float(ms),
                "p95_ms": "",
                "images_per_sec": "",
            }
        )

    write_csv_rows(args.out_csv, records)
    print(f"CPU: {platform.processor()} | PyTorch {torch.__version__} | threads={args.threads}")
    for rec in records:
        print(rec)


if __name__ == "__main__":
    main()
