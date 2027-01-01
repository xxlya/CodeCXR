"""Compare CPU latency and throughput on the same in-memory RSNA test images."""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.benchmark_cpu import prepare_cpu_net
from codecxr import CodeCXRPredictor
from codecxr.baselines import OpacityResNet18, forward_opacity, normalize_cxr
from codecxr.data import read_csv_rows, split_indices, write_csv_rows


@torch.inference_mode()
def measure(methods, images, warmup, batch_size, threads, workers):
    rng = np.random.default_rng(723)
    times = {name: [] for name in methods}
    scored = dict.fromkeys(methods, 0)
    # Keep warm-up and measured images disjoint, including a short warm-up batch.
    for phase, samples in enumerate((images[:warmup], images[warmup:])):
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            outputs = {}
            for name in rng.permutation(list(methods)):
                t0 = time.perf_counter_ns()
                result = methods[name](batch)
                elapsed = (time.perf_counter_ns() - t0) * 1e-6
                outputs[name] = result
                if phase:
                    times[name].append(elapsed)
                    scored[name] += int(np.isfinite(result).sum())
            if "parallel" in outputs:
                np.testing.assert_array_equal(outputs["serial"], outputs["parallel"])

    count = len(images) - warmup
    for name, values in times.items():
        yield dict(
            threads=threads, batch=batch_size, method=name,
            workers=workers if name == "parallel" else 0,
            inputs=count, scored=scored[name],
            median_batch_ms=round(float(np.median(values)), 3),
            p95_batch_ms=round(float(np.percentile(values, 95)), 3),
            inputs_per_second=round(count * 1000 / sum(values), 2),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="uint8 [N,512,512] .npy in cohort order")
    parser.add_argument("--cohort-csv", required=True)
    parser.add_argument("--resnet-ckpt", required=True, help="Trained 256px OpacityResNet18 state dict")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--feature-workers", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--freeze", action="store_true", help="Apply TorchScript inference optimizations to both nets.")
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    workers = args.threads if args.feature_workers is None else args.feature_workers
    if args.threads < 1 or not 0 <= workers <= args.threads:
        parser.error("Choose 0 <= feature workers <= threads and at least one thread.")
    if min(args.batch_size, args.num_images, args.warmup) < 1 or args.num_images % args.batch_size:
        parser.error("Use positive sizes and a measured count divisible by batch size.")
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) != args.threads:
        parser.error("Use taskset to pin the process to exactly --threads CPUs.")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    arr = np.load(args.images, mmap_mode="r")
    rows = read_csv_rows(args.cohort_csv)
    if arr.dtype != np.uint8 or arr.shape != (len(rows), 512, 512):
        parser.error("Expected one 512x512 uint8 image per cohort row.")
    test = split_indices(rows, "test")
    pick = np.random.default_rng(137).choice(test, args.num_images + args.warmup, replace=False)
    images = arr[pick]

    cnn = OpacityResNet18()
    cnn.load_state_dict(torch.load(args.resnet_ckpt, map_location="cpu", weights_only=True))
    example = torch.zeros(1, 3, 256, 256).contiguous(memory_format=torch.channels_last)
    cnn = prepare_cpu_net(cnn, example, args.freeze)

    def resnet(batch):
        p = forward_opacity(cnn, normalize_cxr(torch.from_numpy(batch)), 256).sigmoid()
        return F.avg_pool2d(p, 3, 1).flatten(1).amax(1).numpy()

    with CodeCXRPredictor() as serial, CodeCXRPredictor(feature_workers=workers) as parallel:
        serial.outline_net = prepare_cpu_net(serial.outline_net, torch.zeros(1, 1, 128, 128), args.freeze)
        parallel.outline_net = serial.outline_net
        methods = {"serial": serial.predict_batch, "resnet18_256": resnet}
        if workers and args.threads > 1:
            methods["parallel"] = parallel.predict_batch
        records = []
        for size in sorted({1, args.batch_size}):
            for row in measure(methods, images, args.warmup, size, args.threads, workers):
                row["backend"] = "frozen" if args.freeze else "eager"
                print(row, flush=True)
                records.append(row)
        write_csv_rows(args.out_csv, records)


if __name__ == "__main__":
    main()
