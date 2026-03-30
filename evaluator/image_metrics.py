from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .deps import Image, cv2, np

def _extract_grid_cell_feature(
    gray: "np.ndarray",
    col: int,
    row: int,
    grid_cols: int,
    grid_rows: int,
    *,
    size: int = 40,
) -> Optional["np.ndarray"]:
    """Extract a normalized grayscale+edge feature vector for one grid cell."""
    if cv2 is None or np is None or gray is None:
        return None

    h, w = gray.shape[:2]
    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))
    x0 = int(round((int(col) - 1) * w / float(cols)))
    y0 = int(round((int(row) - 1) * h / float(rows)))
    x1 = int(round(int(col) * w / float(cols)))
    y1 = int(round(int(row) * h / float(rows)))
    if x1 <= x0 or y1 <= y0:
        return None

    pad_x = max(1, int((x1 - x0) * 0.08))
    pad_y = max(1, int((y1 - y0) * 0.08))
    x0 = max(0, x0 + pad_x)
    y0 = max(0, y0 + pad_y)
    x1 = min(w, x1 - pad_x)
    y1 = min(h, y1 - pad_y)
    if x1 <= x0 or y1 <= y0:
        return None

    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return None

    try:
        patch = cv2.resize(patch, (int(size), int(size)), interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (3, 3), 0)
        patch = cv2.equalizeHist(patch)
        edges = cv2.Canny(patch, 48, 144)
        feat = np.concatenate(
            [patch.astype(np.float32).reshape(-1), edges.astype(np.float32).reshape(-1)],
            axis=0,
        )
        feat -= float(feat.mean())
        norm = float(np.linalg.norm(feat))
        if norm <= 1e-6:
            return None
        feat /= norm
        return feat.astype(np.float32)
    except Exception:
        return None


def compute_gi_option_oddness_scores(
    image_path: str,
    grid_cols: int,
    grid_rows: int,
    coord_options: Dict[str, List[Tuple[int, int]]],
    *,
    swap_xy: bool = False,
) -> Dict[str, object]:
    """Estimate which GI candidate is most visually odd using cell-level feature distances."""
    if cv2 is None or np is None:
        return {}

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {}

    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))
    cell_features: Dict[Tuple[int, int], "np.ndarray"] = {}
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            feat = _extract_grid_cell_feature(gray, col, row, cols, rows)
            if feat is not None:
                cell_features[(col, row)] = feat

    if len(cell_features) < max(6, min(cols * rows // 2, 12)):
        return {}

    raw_scores: Dict[str, float] = {}
    per_option: Dict[str, Dict[str, object]] = {}
    for letter in ("A", "B", "C"):
        coords = coord_options.get(letter) or []
        if not coords:
            continue
        a, b = coords[0]
        col, row = (b, a) if swap_xy else (a, b)
        feat = cell_features.get((int(col), int(row)))
        if feat is None:
            continue

        dists = []
        for (other_col, other_row), other_feat in cell_features.items():
            if other_col == int(col) and other_row == int(row):
                continue
            dist = float(np.linalg.norm(feat - other_feat))
            if math.isfinite(dist):
                dists.append(dist)
        if not dists:
            continue

        dists.sort()
        k = max(4, min(10, len(dists) // 5 if len(dists) >= 5 else len(dists)))
        nearest_mean = float(sum(dists[:k]) / float(max(1, k)))
        overall_mean = float(sum(dists) / float(len(dists)))
        score = 0.7 * nearest_mean + 0.3 * overall_mean
        raw_scores[letter] = score
        per_option[letter] = {
            "coords": [int(a), int(b)],
            "mapped_cell": [int(col), int(row)],
            "nearest_mean": nearest_mean,
            "overall_mean": overall_mean,
            "score": score,
        }

    if not raw_scores:
        return {}

    ordered = sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    best_letter, best_raw = ordered[0]
    second_raw = ordered[1][1] if len(ordered) > 1 else best_raw
    low = min(raw_scores.values())
    high = max(raw_scores.values())
    if high - low <= 1e-6:
        norm_scores = {k: 0.5 for k in raw_scores}
    else:
        norm_scores = {k: float((v - low) / float(high - low)) for k, v in raw_scores.items()}

    ordered_norm = sorted(norm_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    best_norm = ordered_norm[0][1]
    second_norm = ordered_norm[1][1] if len(ordered_norm) > 1 else 0.0

    return {
        "raw_scores": raw_scores,
        "norm_scores": norm_scores,
        "best_letter": best_letter,
        "best_raw": best_raw,
        "margin_raw": float(best_raw - second_raw),
        "margin": float(best_norm - second_norm),
        "per_option": per_option,
    }


def _extract_crop_feature(image_path: str, *, size: int = 56) -> Optional["np.ndarray"]:
    """Extract a normalized grayscale+edge feature for a crop image."""
    if Image is None or np is None:
        return None
    try:
        with Image.open(image_path) as source:
            gray = source.convert("L").resize((int(size), int(size)))
    except Exception:
        return None

    arr = np.array(gray, dtype=np.float32)
    if arr.size <= 0:
        return None

    if cv2 is not None:
        try:
            arr_eq = cv2.equalizeHist(arr.astype(np.uint8)).astype(np.float32)
            edges = cv2.Canny(arr_eq.astype(np.uint8), 48, 144).astype(np.float32)
        except Exception:
            arr_eq = arr
            edges = arr
    else:
        arr_eq = arr
        edges = arr

    feat = np.concatenate([arr_eq.reshape(-1), edges.reshape(-1)], axis=0)
    feat -= float(feat.mean())
    norm = float(np.linalg.norm(feat))
    if norm <= 1e-6:
        return None
    feat /= norm
    return feat.astype(np.float32)


def compute_gi_crop_pair_similarity(
    crop_paths: Dict[str, str],
) -> Dict[str, object]:
    """Estimate GI odd-one-out from candidate crop similarities only."""
    if np is None:
        return {}

    feats: Dict[str, "np.ndarray"] = {}
    for letter, path in (crop_paths or {}).items():
        feat = _extract_crop_feature(path)
        if feat is not None:
            feats[str(letter)] = feat

    if len(feats) < 3 or any(letter not in feats for letter in ("A", "B", "C")):
        return {}

    pairs = {
        "AB": float(np.linalg.norm(feats["A"] - feats["B"])),
        "AC": float(np.linalg.norm(feats["A"] - feats["C"])),
        "BC": float(np.linalg.norm(feats["B"] - feats["C"])),
    }
    ordered = sorted(pairs.items(), key=lambda kv: (kv[1], kv[0]))
    best_pair, best_dist = ordered[0]
    second_dist = ordered[1][1] if len(ordered) > 1 else best_dist
    odd_letter = {"AB": "C", "AC": "B", "BC": "A"}[best_pair]
    margin = float(second_dist - best_dist)

    return {
        "pair_distances": pairs,
        "best_pair": best_pair,
        "odd_letter": odd_letter,
        "best_distance": float(best_dist),
        "margin": margin,
    }

def sample_grayscale_mean(
    image_path: str,
    point: Dict,
    patch_ratio: float = 0.03,
) -> Optional[float]:
    """Sample local grayscale mean around a normalized/pixel point."""
    if Image is None:
        return None
    if point is None:
        return None
    x = point.get("x")
    y = point.get("y")
    if x is None or y is None:
        return None
    try:
        x_val = float(x)
        y_val = float(y)
    except (TypeError, ValueError):
        return None

    image = Image.open(image_path).convert("L")
    w, h = image.size
    if 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0:
        px = int(round(x_val * (w - 1)))
        py = int(round(y_val * (h - 1)))
    else:
        px = int(round(x_val))
        py = int(round(y_val))

    if w <= 0 or h <= 0:
        return None
    px = max(0, min(w - 1, px))
    py = max(0, min(h - 1, py))

    radius = max(2, int(min(w, h) * patch_ratio))
    x0 = max(0, px - radius)
    y0 = max(0, py - radius)
    x1 = min(w, px + radius + 1)
    y1 = min(h, py + radius + 1)
    crop = image.crop((x0, y0, x1, y1))
    hist = crop.histogram()
    total = sum(hist)
    if total <= 0:
        return None
    weighted = sum(i * v for i, v in enumerate(hist))
    return float(weighted) / float(total)


def sample_rgb_mean(
    image_path: str,
    point: Dict,
    patch_ratio: float = 0.03,
) -> Optional[Tuple[float, float, float]]:
    """Sample local RGB mean around a normalized/pixel point."""
    if Image is None:
        return None
    if point is None:
        return None
    x = point.get("x")
    y = point.get("y")
    if x is None or y is None:
        return None
    try:
        x_val = float(x)
        y_val = float(y)
    except (TypeError, ValueError):
        return None

    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    if 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0:
        px = int(round(x_val * (w - 1)))
        py = int(round(y_val * (h - 1)))
    else:
        px = int(round(x_val))
        py = int(round(y_val))

    if w <= 0 or h <= 0:
        return None
    px = max(0, min(w - 1, px))
    py = max(0, min(h - 1, py))

    radius = max(2, int(min(w, h) * patch_ratio))
    x0 = max(0, px - radius)
    y0 = max(0, py - radius)
    x1 = min(w, px + radius + 1)
    y1 = min(h, py + radius + 1)
    crop = image.crop((x0, y0, x1, y1))
    hist = crop.histogram()
    if not hist:
        return None
    total_pixels = max(1, crop.size[0] * crop.size[1])
    r_hist = hist[0:256]
    g_hist = hist[256:512]
    b_hist = hist[512:768]
    r_mean = sum(i * v for i, v in enumerate(r_hist)) / float(total_pixels)
    g_mean = sum(i * v for i, v in enumerate(g_hist)) / float(total_pixels)
    b_mean = sum(i * v for i, v in enumerate(b_hist)) / float(total_pixels)
    return (r_mean, g_mean, b_mean)


def sample_rgb_mean_multi(
    image_path: str,
    points: List[Dict],
    patch_ratio: float = 0.02,
) -> Optional[Tuple[float, float, float]]:
    """Average RGB mean across multiple points (robust against a bad single point)."""
    vals = []
    for p in points or []:
        v = sample_rgb_mean(image_path, p, patch_ratio=patch_ratio)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    r = sum(v[0] for v in vals) / float(len(vals))
    g = sum(v[1] for v in vals) / float(len(vals))
    b = sum(v[2] for v in vals) / float(len(vals))
    return (r, g, b)


def sample_grayscale_mean_multi(
    image_path: str,
    points: List[Dict],
    patch_ratio: float = 0.02,
) -> Optional[float]:
    """Average grayscale mean across multiple points."""
    vals = []
    for p in points or []:
        v = sample_grayscale_mean(image_path, p, patch_ratio=patch_ratio)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return sum(vals) / float(len(vals))
