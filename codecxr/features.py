"""Explicit anatomical image features computed strictly inside heart and lung contours."""

from math import atan2, degrees, hypot

import cv2
import numpy as np

GLOBAL_FEATURES = (
    "perihilar_density",
    "bilateral_density",
    "basal_density",
    "asymmetry",
    "heart_border_loss",
    "basal_rim_density",
    "mid_vs_apex_excess",
    "bilateral_vs_apex_excess",
    "airspace_homogenization",
    "basal_vs_apex_excess",
)

LOCAL_FEATURES = (
    "density",
    "contrast_to_apex",
    "contralateral_diff",
    "local_homogenization",
    "local_texture",
    "heart_adj_opacity",
    "basal_opacity",
)

SUMMARY_FEATURES = (
    "peak_local_logit",
    "top3_local_logit",
    "local_concentration",
)

ALLOWED_FEATURES = GLOBAL_FEATURES + SUMMARY_FEATURES

MULTIDISEASE_FEATURES = (
    "anat_ctr",
    "heart_height_ratio",
    "cp_blunting",
    "basal_meniscus_smooth",
    "lung_height_asym",
    "bilateral_batwing",
)

MULTIDISEASE_ALLOWED = GLOBAL_FEATURES + MULTIDISEASE_FEATURES


def validate_feature_names(names, allow_multidisease=False):
    """Ensure every feature name is unique and belongs to the registered feature set."""
    pool = MULTIDISEASE_ALLOWED if allow_multidisease else ALLOWED_FEATURES
    unknown = [n for n in names if n not in pool]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"Unsupported or duplicate feature names: {unknown or list(names)}")


def masked_blur(image, mask_f, sigma_x, sigma_y=None):
    """Normalized Gaussian convolution restricted to mask_f."""
    if sigma_y is None:
        sigma_y = sigma_x
    num = cv2.GaussianBlur(image * mask_f, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    den = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    return np.where(mask_f > 0.5, num / np.maximum(den, 1e-5), 0.0).astype(np.float32)


def largest_connected_component(mask_bool):
    """Return the largest 8-connected component and its pixel area."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if n_labels <= 1:
        return np.zeros_like(mask_bool, dtype=bool), 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[best, cv2.CC_STAT_AREA])
    return (labels == best), area


def costophrenic_angle(mask_bool, side):
    """Compute the costophrenic contour angle (in degrees) from a lung mask."""
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return np.nan
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    if len(contour) < 20:
        return np.nan
    u = contour[:, 0] if side == 0 else (255.0 - contour[:, 0])
    idx = int(np.argmax(contour[:, 1] - 0.65 * u))
    seq = np.roll(contour, -idx, axis=0)
    dists = np.linalg.norm(seq - seq[0], axis=1)
    far = np.flatnonzero(dists >= 16.0)
    if len(far) < 2:
        return np.nan
    v0 = seq[0]
    vec1, vec2 = seq[far[0]] - v0, seq[far[-1]] - v0
    cross = float(vec1[0] * vec2[1] - vec1[1] * vec2[0])
    if min(hypot(*vec1), hypot(*vec2)) < 1.0 or abs(cross) < 1e-6:
        return np.nan
    return float(degrees(atan2(abs(cross), float(vec1 @ vec2))))


def mirror_registered_asymmetry(rf, lungs, boxes):
    """Project both lungs onto a shared 48x36 mirror-registered grid and measure difference."""
    canv_v, canv_m = [], []
    for j, (mask, (x0, y0, w, h)) in enumerate(zip(lungs, boxes)):
        sub_m = mask[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        sub_v = rf[y0 : y0 + h, x0 : x0 + w] * sub_m
        if j == 1:
            sub_m = sub_m[:, ::-1]
            sub_v = sub_v[:, ::-1]
        num = cv2.resize(sub_v, (36, 48), interpolation=cv2.INTER_AREA)
        den = cv2.resize(sub_m, (36, 48), interpolation=cv2.INTER_AREA)
        canv_v.append(num / np.maximum(den, 1e-5))
        canv_m.append(den >= 0.45)
    both = canv_m[0] & canv_m[1]
    if both.sum() < 30:
        return np.nan, canv_v, canv_m
    diff = np.abs(canv_v[0][both] - canv_v[1][both])
    asym = float(0.5 * np.percentile(diff, 85) + 0.5 * diff.mean())
    return asym, canv_v, canv_m


def heart_border_loss(x_cal, heart, lungs):
    """Measure cardiac-border silhouette loss along the middle 70% of both heart borders."""
    if heart.sum() < 150:
        return np.nan
    card_lung = heart | lungs[0] | lungs[1]
    sm = masked_blur(x_cal, card_lung.astype(np.float32), 1.5, 1.5)
    occupied = np.flatnonzero(heart.any(axis=1))
    start, stop = int(occupied[0]), int(occupied[-1]) + 1
    margin = round(0.15 * (stop - start))
    rows = np.arange(start + margin, max(start + margin + 1, stop - margin))
    rows = rows[np.count_nonzero(heart[rows], axis=1) >= 6]
    width = heart.shape[1]
    left = heart[rows].argmax(axis=1)
    right = width - 1 - heart[rows, ::-1].argmax(axis=1)

    def strip_mean(mask, edge, offsets):
        # Gather the same strips as the row-wise calculation. Exclude clipped
        # columns before summing so pixels at image edges are never duplicated.
        cols = edge[:, None] + np.arange(*offsets)
        inside = (cols >= 0) & (cols < width)
        cols = cols.clip(0, width - 1)
        keep = inside & mask[rows[:, None], cols]
        count = keep.sum(axis=1)
        total = np.where(keep, sm[rows[:, None], cols], 0.0).sum(axis=1)
        return total / np.maximum(count, 1).astype(np.float32), count >= 2

    losses = []
    for edge, lung, h_offsets, l_offsets in (
        (left, lungs[0], (0, 5), (-6, 0)),
        (right, lungs[1], (-4, 1), (1, 7)),
    ):
        h, h_valid = strip_mean(heart, edge, h_offsets)
        l, l_valid = strip_mean(lung, edge, l_offsets)
        steps = (h - l)[h_valid & l_valid]
        if steps.size >= 5:
            losses.append(1.0 - float(np.percentile(steps.astype(float), 60)))
    if not losses:
        near = cv2.dilate(heart.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        bvals = sm[near & (lungs[0] | lungs[1])]
        return float(np.percentile(bvals, 65)) if bvals.size >= 10 else np.nan
    return float(max(losses))


def _texture_map(rf, m):
    rf_narrow = masked_blur(rf, m, 2.2, 2.2)
    rf_broad = masked_blur(rf, m, 8.0, 8.0)
    dog = np.maximum(rf_narrow - rf_broad, 0.0)
    return (
        dog
        * np.clip((rf - 0.10) / 0.30, 0.0, 1.0)
        * np.clip((1.18 - rf) / 0.35, 0.0, 1.0)
    ).astype(np.float32)


def extract_features(image, bits, core_only=False, with_multidisease=False, *, executor=None):
    """Extract global (10-D) and optional 16x16 local (7-D) features from a 512x512 X-ray.

    An all-NaN global vector signals failed extraction. Individual missing
    measurements on otherwise usable images may still be imputed.

    Parameters
    ----------
    image : np.ndarray
        Grayscale uint8 image of shape (512, 512).
    bits : np.ndarray
        Anatomical bitmask of shape (256, 256), uint8:
        bit 0 = heart, bit 1 = image-left lung, bit 2 = image-right lung.
    core_only : bool
        If True, skip computing the 16x16 local patch tensor.
    with_multidisease : bool
        If True, also return the 6 scale-invariant multi-disease features.
    executor : concurrent.futures.ThreadPoolExecutor, optional
        Reusable workers for independent measurements within one image.
        Call from outside the pool. Leave unset when parallelizing across images.
    """
    if (
        image.dtype != np.uint8
        or image.shape != (512, 512)
        or bits.shape != (256, 256)
        or bits.dtype != np.uint8
    ):
        raise ValueError("Expected uint8 image (512, 512) and uint8 bitmask (256, 256)")

    im_raw = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    heart, area_h = largest_connected_component((bits & 1) != 0)
    raw_lungs = [largest_connected_component((bits & k) != 0)[0] for k in (2, 4)]
    lungs = [m & ~heart for m in raw_lungs]
    for j in (0, 1):
        if lungs[j].sum() < 150 and raw_lungs[j].sum() >= 250:
            lungs[j] = raw_lungs[j]
    lung = lungs[0] | lungs[1]
    card_lung = heart | lung

    # Mask out all pixels outside the heart and lungs before any intensity processing.
    im = np.where(card_lung, im_raw, 0.0).astype(np.float32)

    fail_g = np.full(len(GLOBAL_FEATURES), np.nan, np.float32)
    fail_l = np.zeros((16, 16, len(LOCAL_FEATURES)), np.float32)
    fail_v = np.zeros((16, 16), bool)
    fail_m = np.full(len(MULTIDISEASE_FEATURES), np.nan, np.float32)

    if min(m.sum() for m in lungs) < 200:
        return (fail_g, fail_l, fail_v, fail_m) if with_multidisease else (fail_g, fail_l, fail_v)

    air = float(np.percentile(im[lung], 10))
    ref = float(np.median(im[heart])) if area_h >= 150 else float(np.percentile(im[lung], 97))
    if ref - air < 15.0:
        return (fail_g, fail_l, fail_v, fail_m) if with_multidisease else (fail_g, fail_l, fail_v)

    x = np.where(card_lung, np.clip((im - air) / (ref - air), -0.4, 1.5), 0.0).astype(np.float32)
    m = lung.astype(np.float32)

    # The heart strips use calibrated pixels, independently of lung smoothing.
    heart_job = executor.submit(heart_border_loss, x, heart, lungs) if executor else None
    # Anisotropic smoothing inside lung parenchyma suppresses horizontal rib edges.
    rf = masked_blur(x, m, sigma_x=1.0, sigma_y=3.2)

    texture_job = executor.submit(_texture_map, rf, m) if executor else None
    boxes = [cv2.boundingRect(mask.astype(np.uint8)) for mask in lungs]
    peri, base, rim_density, upper = [], [], [], []
    for j, (mask, (x0, y0, w, h)) in enumerate(zip(lungs, boxes)):
        mid = y0 + int(0.25 * h)
        stop = y0 + int(0.75 * h)
        sl = slice(x0 + w // 2, x0 + w) if j == 0 else slice(x0, x0 + w // 2)
        vals = rf[mid:stop, sl][mask[mid:stop, sl]]
        lo = y0 + int(0.65 * h)
        lower = rf[lo : y0 + h, x0 : x0 + w][mask[lo : y0 + h, x0 : x0 + w]]
        if min(vals.size, lower.size) < 10:
            if executor is not None:
                heart_job.result()
                texture_job.result()
            return (fail_g, fail_l, fail_v, fail_m) if with_multidisease else (fail_g, fail_l, fail_v)
        peri.append(float(np.percentile(vals, 75)))
        base.append(float(np.percentile(lower, 75)))

        # Lung-side brightness only: the 10x1 erosion looks up to nine rows down.
        # No subdiaphragmatic pixels are sampled, so this cannot measure contrast.
        inner = mask[lo : y0 + h, x0 : x0 + w] & ~cv2.erode(
            mask.astype(np.uint8), np.ones((10, 1), np.uint8), anchor=(0, 0)
        )[lo : y0 + h, x0 : x0 + w].astype(bool)
        if inner.any():
            rim_density.append(float(np.percentile(rf[lo : y0 + h, x0 : x0 + w][inner], 70)))

        y_up = y0 + max(8, int(round(0.38 * h)))
        up_m = mask[y0:y_up, x0 : x0 + w]
        if up_m.sum() >= 15:
            upper.append(float(np.percentile(rf[y0:y_up, x0 : x0 + w][up_m], 80)))
        else:
            upper.append(float(np.percentile(rf[mask], 75)))

    asym, canv_v, canv_m = mirror_registered_asymmetry(rf, lungs, boxes)
    hb_loss = heart_job.result() if heart_job else heart_border_loss(x, heart, lungs)
    patchy_map = texture_job.result() if texture_job else _texture_map(rf, m)

    g = np.array(
        [
            max(peri),
            min(peri),
            max(base),
            asym,
            hb_loss,
            max(rim_density, default=np.nan),
            max(peri[0] - upper[0], peri[1] - upper[1]),
            0.5 * (peri[0] + peri[1]) - 0.5 * (upper[0] + upper[1]),
            -float(np.percentile(patchy_map[lung], 90)),
            max(base[0] - upper[0], base[1] - upper[1]),
        ],
        np.float32,
    )

    md = None
    if with_multidisease:
        tx_l = min(boxes[0][0], boxes[1][0])
        tx_r = max(boxes[0][0] + boxes[0][2], boxes[1][0] + boxes[1][2])
        thorax_w = max(tx_r - tx_l, 1)
        max_lh = max(boxes[0][3], boxes[1][3], 1)
        if area_h >= 150:
            _, _, hw, hh = cv2.boundingRect(heart.astype(np.uint8))
            anat_ctr = float(hw / thorax_w)
            heart_h_ratio = float(hh / max_lh)
        else:
            anat_ctr = np.nan
            heart_h_ratio = np.nan
        cp_angs = [costophrenic_angle(raw_lungs[j], j) for j in (0, 1)]
        valid_cp = [a for a in cp_angs if np.isfinite(a)]
        cp_blunt = float(max(valid_cp)) if valid_cp else np.nan
        smooth_vals = []
        for mask, (x0, y0, w, h) in zip(lungs, boxes):
            lo = y0 + int(0.70 * h)
            lm = mask[lo : y0 + h, x0 : x0 + w]
            if lm.sum() >= 15:
                d_lo = float(np.percentile(rf[lo : y0 + h, x0 : x0 + w][lm], 75))
                t_lo = float(np.percentile(patchy_map[lo : y0 + h, x0 : x0 + w][lm], 80))
                smooth_vals.append(d_lo / (0.12 + t_lo))
        meniscus = max(smooth_vals) if smooth_vals else np.nan
        lh_asym = float(abs(boxes[0][3] - boxes[1][3]) / max_lh)
        batwing = float(min(peri) - 0.4 * abs(peri[0] - peri[1]))
        md = np.array([anat_ctr, heart_h_ratio, cp_blunt, meniscus, lh_asym, batwing], np.float32)

    if core_only:
        return (g, fail_l, fail_v, md) if with_multidisease else (g, fail_l, fail_v)

    contra_diff_map = np.zeros((256, 256), np.float32)
    for j, (mask, (x0, y0, w, h)) in enumerate(zip(lungs, boxes)):
        opp = canv_v[1 - j]
        if j == 1:
            opp = opp[:, ::-1]
        opp_resized = cv2.resize(opp, (w, h), interpolation=cv2.INTER_LINEAR)
        sub_m = mask[y0 : y0 + h, x0 : x0 + w]
        contra_diff_map[y0 : y0 + h, x0 : x0 + w][sub_m] = np.maximum(
            rf[y0 : y0 + h, x0 : x0 + w][sub_m] - opp_resized[sub_m], 0.0
        )

    if area_h >= 150:
        h_near = cv2.dilate(heart.astype(np.uint8), np.ones((33, 33), np.uint8)).astype(np.float32)
    else:
        h_near = np.zeros((256, 256), np.float32)

    basal_w = np.zeros((256, 256), np.float32)
    for mask, (x0, y0, w, h) in zip(lungs, boxes):
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        basal_w[y0 : y0 + h, x0 : x0 + w] = np.where(
            mask[y0 : y0 + h, x0 : x0 + w], np.clip((yy - 0.45) / 0.55, 0.0, 1.0), 0.0
        )

    def cells(a):
        return cv2.resize(a, (16, 16), interpolation=cv2.INTER_AREA)

    coverage = cells(m)
    valid = (coverage >= 0.45) & lung[8::16, 8::16]

    def avg(a):
        return cells(a * m) / np.maximum(coverage, 0.01)

    upper_ref = 0.5 * (upper[0] + upper[1])
    density = avg(rf)
    local = np.stack(
        [
            density,
            np.maximum(density - upper_ref, 0.0),
            avg(contra_diff_map),
            -avg(patchy_map),
            np.sqrt(np.maximum(avg(rf * rf) - density * density, 0.0)),
            avg(rf * h_near),
            avg(rf * basal_w),
        ],
        -1,
    ).astype(np.float32)
    return (g, local, valid, md) if with_multidisease else (g, local, valid)


def feature_regions(image, bits):
    """Return pixel masks and intensity maps showing where each active feature reads."""
    im = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    heart, area_h = largest_connected_component((bits & 1) != 0)
    lungs = [largest_connected_component((bits & k) != 0)[0] & ~heart for k in (2, 4)]
    lung = lungs[0] | lungs[1]
    inside = heart | lung
    im = np.where(inside, im, 0.0).astype(np.float32)
    air = float(np.percentile(im[lung], 10))
    ref = float(np.median(im[heart])) if area_h >= 150 else float(np.percentile(im[lung], 97))
    x = np.where(inside, np.clip((im - air) / max(ref - air, 1e-5), -0.4, 1.5), 0.0).astype(np.float32)
    m = lung.astype(np.float32)
    rf = masked_blur(x, m, sigma_x=1.0, sigma_y=3.2)
    boxes = [cv2.boundingRect(k.astype(np.uint8)) for k in lungs]
    peri, upper, pv, uv = [], [], [], []
    for j, (k, (x0, y0, w, h)) in enumerate(zip(lungs, boxes)):
        p = np.zeros_like(k)
        sl = slice(x0 + w // 2, x0 + w) if j == 0 else slice(x0, x0 + w // 2)
        p[y0 + int(0.25 * h) : y0 + int(0.75 * h), sl] = True
        u = np.zeros_like(k)
        u[y0 : y0 + max(8, int(round(0.38 * h))), x0 : x0 + w] = True
        peri.append(p & k)
        upper.append(u & k)
        pv.append(float(np.percentile(rf[p & k], 75)))
        uv.append(float(np.percentile(rf[u & k], 80)))
    hi, far = int(np.argmax(pv)), int(np.argmax(np.array(pv) - np.array(uv)))
    _, canvas, cm = mirror_registered_asymmetry(rf, lungs, boxes)
    diff = np.abs(canvas[0] - canvas[1]) * (cm[0] & cm[1])
    asym = np.zeros((256, 256), np.float32)
    for j, (k, (x0, y0, w, h)) in enumerate(zip(lungs, boxes)):
        d = diff[:, ::-1] if j else diff
        asym[y0 : y0 + h, x0 : x0 + w] += (
            cv2.resize(d.astype(np.float32), (w, h)) * k[y0 : y0 + h, x0 : x0 + w]
        )
    border = np.zeros((256, 256), bool)
    ys = np.nonzero(heart)[0]
    if ys.size:
        a, b = int(ys.min()), int(ys.max()) + 1
        for y in range(a + round(0.15 * (b - a)), b - round(0.15 * (b - a))):
            q = np.flatnonzero(heart[y])
            if len(q) < 6:
                continue
            for lo, hi_, k in ((q[0] - 6, q[0] + 5, lungs[0]), (q[-1] - 4, q[-1] + 7, lungs[1])):
                border[y, max(lo, 0) : hi_] |= (heart | k)[y, max(lo, 0) : hi_]
    dog = np.maximum(masked_blur(rf, m, 2.2, 2.2) - masked_blur(rf, m, 8.0, 8.0), 0.0)
    return {
        "heart": heart,
        "lungs": lungs,
        "perihilar_density": peri[hi],
        "bilateral_density": peri[1 - hi],
        "mid_vs_apex_excess": (peri[far], upper[far]),
        "asymmetry": asym,
        "heart_border_loss": border,
        "airspace_homogenization": dog,
    }
