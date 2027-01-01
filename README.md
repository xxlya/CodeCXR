# CodeCXR

**[Noncommercial use only](LICENSE)** · Applies to the code, documentation, and model weights.

**An interpretable chest X-ray classifier built with explicit anatomical image features and nonnegative linear scoring.**

[Essay (English)](https://xxlya.github.io/essays/chest-xray-as-code/en.html) · [Essay (Chinese)](https://xxlya.github.io/essays/chest-xray-as-code/)

CodeCXR separates development from inference. During development, a coding LLM iterates on readable Python feature functions from error cases, with candidate versions selected on a validation set. At inference time, no LLM is invoked: a compact 520K-parameter U-Net (`FastOutline`) segments the heart and bilateral lungs, all pixels outside those contours are zeroed, brightness is calibrated using in-lung air and heart medians, ten radiological image features are computed deterministically, and a nonnegative L2-regularized linear classifier produces both a score and an exact per-feature logit breakdown.

---

## Architecture

1. **Anatomical outline segmentation (`codecxr/segmentation.py`)**
   - `FastOutline`: 520K-parameter U-Net on 128×128 grayscale inputs, trained on Wingspan anatomical contours and teacher masks without pneumonia labels (Dice 0.954 on 45 held-out Wingspan radiographs).
   - `LiteSegUNet`: 3.5M-parameter residual U-Net on 256×256 2-channel inputs.
2. **Explicit in-mask image features (`codecxr/features.py`)**
   - Pixels outside `(heart | left_lung | right_lung)` are masked to zero before any filtering or intensity normalization.
   - Anisotropic normalized convolution (`sigma_x=1.0, sigma_y=3.2`) suppresses horizontal rib edges strictly inside lung parenchyma.
   - Computes 10 global radiological features (plus an optional 16×16 local patch grid and 6 multi-disease anatomical ratios):
     - **Regional density**: `perihilar_density`, `bilateral_density`, `basal_density`, `diaphragm_border_loss`
     - **Relative zonal contrast**: `mid_vs_apex_excess`, `bilateral_vs_apex_excess`, `basal_vs_apex_excess`
     - **Structure and texture**: `asymmetry`, `heart_border_loss`, `airspace_homogenization`
3. **Nonnegative linear scoring & exact attribution (`codecxr/classifier.py`)**
   - Features are oriented so higher values correspond to higher suspicion of opacity, and linear weights are constrained to be nonnegative (`L-BFGS-B`).
   - On full RSNA training data, 6 of the 10 features carry nonzero weight, and every prediction decomposes exactly into `bias + sum(feature_terms)`.

---

## Key Results

### Few-Label Performance (RSNA Test Set, View-Stratified AUROC)

| Training share | CodeCXR | ResNet-18 (256px) | Logistic (10 features) | Random Forest (10 features) | GBDT (10 features) |
|---|---:|---:|---:|---:|---:|
| 0% (equal weights) | **0.719** | — | — | — | — |
| 0.1% (9 patients) | **0.723** | 0.647 | 0.708 | 0.689 | 0.653 |
| 0.5% (46 patients) | **0.736** | 0.699 | 0.735 | 0.730 | 0.699 |
| 1% (93 patients) | 0.739 | 0.710 | **0.743** | 0.741 | 0.722 |
| 2% | **0.741** | 0.730 | — | — | — |
| 5% | 0.749 | **0.761** | — | — | — |
| 100% | 0.752 | **0.833** | — | — | 0.780 |

### Controlled Corner-Marker Shortcut Test (RSNA Test Set, 3-Run Mean AUROC)

A white 32×32 square is placed in the top-left corner of 90% of positive and 10% of negative training radiographs:

| Test-time marker association | CNN (ResNet-18) | CodeCXR |
|---|---:|---:|
| Same as training | 0.937 | 0.751 |
| No marker | 0.720 | 0.750 |
| Reversed | 0.155 | 0.750 |

### Single-Core CPU Inference Latency (Intel i9-11900, PyTorch 2.9, FP32)

| Pipeline | Median Latency / Image |
|---|---:|
| **CodeCXR (end-to-end)** | **18.6 ms** |
| CodeCXR (cached features re-scoring) | 0.02 ms |
| ResNet-18 (256×256) | 39.8 ms |
| ResNet-18 (512×512) | 143.0 ms |

---

## Quickstart

```bash
pip install -r requirements.txt
```

### 1. Run end-to-end inference on a chest X-ray image

Pre-fitted weights (`checkpoints/fast_outline.pt` and `checkpoints/codecxr_full.json`) are included:

```bash
python examples/predict_image.py path/to/chest_xray.png
```

Python API:

```python
from codecxr import CodeCXRPredictor

predictor = CodeCXRPredictor(device="cpu")
result = predictor.predict_one("path/to/chest_xray.png")
print(result["probability"], result["contributions"])
```

### 2. Verify standalone scoring arithmetic (Python 3 standard library only)

```bash
python examples/score_example.py
```

### 3. Run unit tests

```bash
python -m unittest discover -s tests -v
```

---

## Reproducing Experiments

All scripts accept dataset paths via CLI flags so you can point them to local copies of the RSNA Pneumonia Detection Challenge, Wingspan, and Kermany datasets:

```bash
# 1. Train the distilled 128x128 outline segmenter
python scripts/train_outline.py \
  --cohort-csv data/rsna_cohort.csv \
  --rsna-images data/rsna_images512.npy \
  --teacher-masks cache/rsna_liteseg256.npy \
  --wingspan-dir data/wingspan \
  --wingspan-folds data/wingspan_folds.csv \
  --out-ckpt outputs/fast_outline.pt

# 2. Extract outlines and features
python scripts/extract_features.py \
  --images data/rsna_images512.npy \
  --out cache/rsna_features.npz

# 3. Run the paired training-share sweep (CodeCXR vs ResNet-18)
python scripts/train_sweep.py \
  --cohort-csv data/rsna_cohort.csv \
  --features-npz cache/rsna_features.npz \
  --rsna-images data/rsna_images512.npy \
  --include-tiny

# 4. Run classical baselines and export inputs for PySR symbolic regression
python scripts/run_classical_baselines.py \
  --cohort-csv data/rsna_cohort.csv \
  --features-npz cache/rsna_features.npz \
  --rsna-images data/rsna_images512.npy \
  --include-tiny

# 5. Run the corner-marker, background-inversion, and width shortcut suite
python scripts/run_shortcut_eval.py \
  --cohort-csv data/rsna_cohort.csv \
  --rsna-images data/rsna_images512.npy \
  --kermany-images data/kermany_images512.npy \
  --kermany-manifest data/kermany_manifest.json

# 6. Benchmark single-core and multi-core CPU inference latency
python scripts/benchmark_cpu.py --images data/rsna_images512.npy --threads 1
python scripts/benchmark_cpu.py --images data/rsna_images512.npy --threads 8
```

---

## Clinical Guidelines & Literature Basis

Each image feature in `codecxr/features.py` corresponds to established thoracic radiology criteria and literature:

| Feature group | Clinical / radiological basis | Key reference |
|---|---|---|
| Regional density & airspace homogenization | Consolidation defined as homogeneous increase in parenchymal attenuation obscuring vascular and airway margins | Bankier et al., *Radiology* 2024 ([doi:10.1148/radiol.232558](https://doi.org/10.1148/radiol.232558)); Hansell et al., *Radiology* 2008 |
| Perihilar, basal & focal opacity criteria | Standardized chest radiograph pneumonia criteria and diagnostic imaging guidelines | Metlay et al., *AJRCCM* 2019 ([doi:10.1164/rccm.201908-1581ST](https://doi.org/10.1164/rccm.201908-1581ST)); ACR 2024 Update ([doi:10.1016/j.jacr.2025.02.014](https://doi.org/10.1016/j.jacr.2025.02.014)); Cherian et al. (WHO), *Bull WHO* 2005; Shih et al., *Radiology: AI* 2019 ([doi:10.1148/ryai.2019180041](https://doi.org/10.1148/ryai.2019180041)) |
| Heart & diaphragm border loss | Felson's silhouette sign: effacement of cardiac or diaphragmatic borders by adjacent airspace opacity | Felson & Felson, *Radiology* 1950 ([doi:10.1148/55.3.363](https://doi.org/10.1148/55.3.363)) |
| Left–right asymmetry | Mirror-registered contralateral comparison to cancel symmetric anatomy and isolate unilateral opacity | Li et al., *Medical Physics* 2000 ([doi:10.1118/1.598856](https://doi.org/10.1118/1.598856)) |
| Shortcut learning evaluation | Hospital/device markers and acquisition cues in chest radiograph classifiers | Zech et al., *PLOS Medicine* 2018 ([doi:10.1371/journal.pmed.1002683](https://doi.org/10.1371/journal.pmed.1002683)); DeGrave et al., *Nature Machine Intelligence* 2021 ([doi:10.1038/s42256-021-00338-7](https://doi.org/10.1038/s42256-021-00338-7)) |

---

## License

The [CodeCXR Noncommercial License 1.0](LICENSE) permits noncommercial use,
modification, and redistribution of the code, documentation, and included
checkpoints. Commercial use requires a separate written license from the
copyright holder. Third-party datasets and dependencies retain their own terms.
