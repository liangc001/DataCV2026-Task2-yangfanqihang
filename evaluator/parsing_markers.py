from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .deps import Image

def extract_first_int(value) -> Optional[int]:
    """Extract an integer value from scalar/string fields."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if float(value).is_integer():
            return int(value)
        return int(round(value))
    if isinstance(value, str):
        match = re.search(r"-?\d+", value)
        if match:
            return int(match.group(0))
    return None


def parse_landmark_points(obj: Dict) -> List[Dict]:
    """Parse x/y landmark arrays from model JSON output."""
    candidates = []
    for key in ("points", "landmarks", "tips", "fingertips", "toe_tips"):
        value = obj.get(key)
        if isinstance(value, list):
            candidates.extend(value)

    points = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        if "x" in item and "y" in item:
            points.append({"x": item["x"], "y": item["y"]})
    return points


def _parse_int_list(value) -> List[int]:
    """Parse a list of ints from JSON-like fields or strings."""
    if value is None:
        return []
    if isinstance(value, list):
        out = []
        for v in value:
            iv = extract_first_int(v)
            if iv is not None:
                out.append(int(iv))
        return out
    if isinstance(value, (int, float)) and float(value).is_integer():
        return [int(value)]
    if isinstance(value, str):
        return [int(x) for x in re.findall(r"\d+", value)]
    return []


def parse_selected_markers(obj: Dict, max_marker: int) -> List[int]:
    """Parse selected marker indices (1..max_marker) from model output."""
    if not isinstance(obj, dict):
        return []
    for key in (
        "selected",
        "selected_markers",
        "markers",
        "marker_ids",
        "ids",
        "indices",
        "selected_indices",
    ):
        if key not in obj:
            continue
        raw = _parse_int_list(obj.get(key))
        cleaned = []
        seen = set()
        for iv in raw:
            if 1 <= iv <= int(max_marker) and iv not in seen:
                cleaned.append(iv)
                seen.add(iv)
        if cleaned:
            return cleaned
    return []


def filter_normalized_points(points: List[Dict], *, min_v: float = 0.0, max_v: float = 1.0) -> List[Dict]:
    """Keep only points with normalized 0..1 x/y floats (drops pixel-coordinate hallucinations)."""
    cleaned: List[Dict] = []
    for p in points or []:
        if not isinstance(p, dict) or "x" not in p or "y" not in p:
            continue
        try:
            x = float(p.get("x"))
            y = float(p.get("y"))
        except (TypeError, ValueError):
            continue
        if min_v <= x <= max_v and min_v <= y <= max_v:
            cleaned.append({"x": x, "y": y})
    return cleaned


def deduplicate_points(points: List[Dict], image_path: str, min_dist_px: int = 8) -> List[Dict]:
    """Normalize points to pixel coordinates and remove near-duplicate marks."""
    if not points:
        return []
    if Image is None:
        return points

    image = Image.open(image_path)
    w, h = image.size
    unique: List[Tuple[int, int]] = []

    for point in points:
        x = point.get("x")
        y = point.get("y")
        if x is None or y is None:
            continue
        try:
            x_val = float(x)
            y_val = float(y)
        except (TypeError, ValueError):
            continue

        if 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0:
            px = int(round(x_val * (w - 1)))
            py = int(round(y_val * (h - 1)))
        else:
            px = int(round(x_val))
            py = int(round(y_val))

        px = max(0, min(w - 1, px))
        py = max(0, min(h - 1, py))

        duplicated = False
        for ux, uy in unique:
            if (px - ux) * (px - ux) + (py - uy) * (py - uy) <= min_dist_px * min_dist_px:
                duplicated = True
                break
        if not duplicated:
            unique.append((px, py))

    if w <= 1 or h <= 1:
        return [{"x": px, "y": py} for px, py in unique]
    return [{"x": px / (w - 1), "y": py / (h - 1)} for px, py in unique]


def parse_labeled_points(obj: Dict) -> List[Dict]:
    """Parse generic labeled points from model JSON output."""
    candidates = []
    for key in (
        "points",
        "labeled_points",
        "ab_points",
        "anchors",
        "candidates",
        "suspicious_points",
    ):
        value = obj.get(key)
        if isinstance(value, list):
            candidates.extend(value)

    points = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        if "x" not in item or "y" not in item:
            continue
        label = str(
            item.get("label")
            or item.get("name")
            or item.get("id")
            or item.get("tag")
            or ""
        ).strip()
        points.append({"x": item["x"], "y": item["y"], "label": label})
    return points


def parse_bool_value(value) -> Optional[bool]:
    """Parse boolean-like values from model output fields."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "y", "1"}:
            return True
        if text in {"false", "no", "n", "0"}:
            return False
    return None


def parse_float_value(value) -> Optional[float]:
    """Parse float-like values from model output fields."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match:
            try:
                return float(match.group(0))
            except (TypeError, ValueError):
                return None
    return None


def extract_int_list(value) -> List[int]:
    """Extract a list of integers from list/scalar/string fields."""
    if value is None:
        return []
    out: List[int] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            iv = extract_first_int(item)
            if iv is not None:
                out.append(int(iv))
    elif isinstance(value, str):
        out.extend(int(m.group(0)) for m in re.finditer(r"-?\d+", value))
    else:
        iv = extract_first_int(value)
        if iv is not None:
            out.append(int(iv))
    # Dedup while preserving order.
    seen = set()
    deduped = []
    for v in out:
        if v in seen:
            continue
        seen.add(v)
        deduped.append(v)
    return deduped
