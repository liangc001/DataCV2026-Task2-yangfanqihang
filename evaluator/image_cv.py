from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .deps import Image, ImageFilter, RESAMPLING_LANCZOS, cv2, np
from .image_overlay import _make_side_by_side


def _extract_foreground_mask(img):
    """Build a coarse foreground mask for hand/foot-centric scenes."""
    if cv2 is None or np is None or img is None:
        return None

    h, w = img.shape[:2]
    if h <= 1 or w <= 1:
        return None

    mask = None
    try:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        skin = cv2.medianBlur(skin, 5)
        kernel = np.ones((5, 5), np.uint8)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
        if float(cv2.countNonZero(skin)) / float(max(1, w * h)) > 0.03:
            mask = skin
    except Exception:
        mask = None

    if mask is not None:
        return mask

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel, iterations=2)


def _extract_foreground_contours(
    img,
    *,
    min_area_frac: float = 0.01,
    max_contours: int = 3,
):
    """Extract up to N plausible foreground contours, sorted by area."""
    if cv2 is None or np is None or img is None:
        return []

    h, w = img.shape[:2]
    if h <= 1 or w <= 1:
        return []

    mask = _extract_foreground_mask(img)
    if mask is None:
        return []

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []

    min_area = float(min_area_frac) * float(w * h)
    ranked = []
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        ranked.append((area, cnt))
    if not ranked:
        return []

    ranked.sort(key=lambda item: item[0], reverse=True)
    largest = float(ranked[0][0])
    contours = []
    for area, cnt in ranked:
        if len(contours) >= int(max_contours):
            break
        if len(contours) >= 1 and area < max(min_area, largest * 0.12):
            continue
        contours.append(cnt)
    return contours


def _extract_primary_foreground_contour(
    img,
    *,
    min_area_frac: float = 0.01,
):
    """Extract the dominant foreground contour for hand/foot-centric crops."""
    contours = _extract_foreground_contours(
        img,
        min_area_frac=min_area_frac,
        max_contours=1,
    )
    if not contours:
        return None
    return contours[0]


def _split_bbox_by_mask_projection(
    mask,
    bbox: Tuple[int, int, int, int],
    *,
    pad_frac: float = 0.12,
) -> List[Tuple[int, int, int, int]]:
    """Split a wide foreground bbox into two object crops using mask projection valleys."""
    if cv2 is None or np is None or mask is None:
        return []
    x0, y0, x1, y1 = bbox
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = mask[y0:y1, x0:x1]
    if crop is None or crop.size == 0:
        return []

    h, w = crop.shape[:2]
    if w < max(24, int(1.25 * h)):
        return []

    proj = np.sum(crop > 0, axis=0).astype(np.float32)
    if proj.size < 16 or float(np.max(proj)) <= 0.0:
        return []
    kernel_w = max(5, int(round(float(w) * 0.06)))
    if kernel_w % 2 == 0:
        kernel_w += 1
    kernel = np.ones((kernel_w,), dtype=np.float32) / float(kernel_w)
    smooth = np.convolve(proj, kernel, mode="same")
    left_bound = max(2, int(round(float(w) * 0.20)))
    right_bound = min(w - 2, int(round(float(w) * 0.80)))
    if right_bound - left_bound < 6:
        return []
    split_rel = int(np.argmin(smooth[left_bound:right_bound])) + left_bound
    valley = float(smooth[split_rel])
    peak = float(np.max(smooth))
    if peak <= 0.0 or valley > peak * 0.52:
        return []

    left = crop[:, :split_rel]
    right = crop[:, split_rel:]
    if float(np.sum(left > 0)) <= 0 or float(np.sum(right > 0)) <= 0:
        return []

    def _bbox_for(binary, offset_x: int) -> Optional[Tuple[int, int, int, int]]:
        ys, xs = np.where(binary > 0)
        if ys.size == 0 or xs.size == 0:
            return None
        bx0 = int(np.min(xs)) + offset_x
        bx1 = int(np.max(xs)) + 1 + offset_x
        by0 = int(np.min(ys))
        by1 = int(np.max(ys)) + 1
        bw = bx1 - bx0
        bh = by1 - by0
        if bw < 6 or bh < 6:
            return None
        eff_pad = float(min(0.06, max(0.02, pad_frac * 0.35)))
        pad_x = max(4, int(round(float(bw) * eff_pad)))
        pad_y = max(4, int(round(float(bh) * eff_pad)))
        out = (
            max(0, x0 + bx0 - pad_x),
            max(0, y0 + by0 - pad_y),
            min(mask.shape[1], x0 + bx1 + pad_x),
            min(mask.shape[0], y0 + by1 + pad_y),
        )
        return out

    left_box = _bbox_for(left, 0)
    right_box = _bbox_for(right, split_rel)
    if left_box is None or right_box is None:
        return []
    split_x = x0 + split_rel
    left_box = (
        left_box[0],
        left_box[1],
        min(left_box[2], split_x + 4),
        left_box[3],
    )
    right_box = (
        max(right_box[0], split_x - 4),
        right_box[1],
        right_box[2],
        right_box[3],
    )
    if left_box[2] - left_box[0] < 0.14 * w or right_box[2] - right_box[0] < 0.14 * w:
        return []
    return [left_box, right_box]


def detect_primary_foreground_bbox(
    image_path: str,
    *,
    downscale_max: int = 960,
    pad_frac: float = 0.18,
) -> Optional[Tuple[float, float, float, float]]:
    """Detect a normalized bbox around the dominant foreground object."""
    if cv2 is None or np is None:
        return None
    img = cv2.imread(image_path)
    if img is None:
        return None

    h0, w0 = img.shape[:2]
    scale = 1.0
    if max(h0, w0) > int(downscale_max):
        scale = float(downscale_max) / float(max(h0, w0))
        img = cv2.resize(
            img,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    cnt = _extract_primary_foreground_contour(img)
    if cnt is None:
        return None

    x, y, w, h = cv2.boundingRect(cnt)
    pad_x = max(8, int(round(float(w) * float(max(0.04, pad_frac)))))
    pad_y = max(8, int(round(float(h) * float(max(0.04, pad_frac)))))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(img.shape[1], x + w + pad_x)
    y1 = min(img.shape[0], y + h + pad_y)

    if scale != 1.0:
        inv = 1.0 / float(scale)
        x0 = int(round(x0 * inv))
        y0 = int(round(y0 * inv))
        x1 = int(round(x1 * inv))
        y1 = int(round(y1 * inv))

    x0 = max(0, min(w0 - 1, x0))
    y0 = max(0, min(h0 - 1, y0))
    x1 = max(x0 + 1, min(w0, x1))
    y1 = max(y0 + 1, min(h0, y1))
    return (
        x0 / float(max(1, w0 - 1)),
        y0 / float(max(1, h0 - 1)),
        x1 / float(max(1, w0 - 1)),
        y1 / float(max(1, h0 - 1)),
    )


def detect_foreground_bboxes(
    image_path: str,
    *,
    downscale_max: int = 960,
    pad_frac: float = 0.16,
    min_area_frac: float = 0.01,
    max_contours: int = 3,
    allow_projection_split: bool = False,
) -> List[Tuple[float, float, float, float]]:
    """Detect normalized bounding boxes for up to N foreground objects."""
    if cv2 is None or np is None:
        return []
    img = cv2.imread(image_path)
    if img is None:
        return []

    h0, w0 = img.shape[:2]
    scale = 1.0
    if max(h0, w0) > int(downscale_max):
        scale = float(downscale_max) / float(max(h0, w0))
        img = cv2.resize(
            img,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    contours = _extract_foreground_contours(
        img,
        min_area_frac=min_area_frac,
        max_contours=max_contours,
    )
    if not contours:
        return []

    pixel_boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        pad_x = max(8, int(round(float(w) * float(max(0.04, pad_frac)))))
        pad_y = max(8, int(round(float(h) * float(max(0.04, pad_frac)))))
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(img.shape[1], x + w + pad_x)
        y1 = min(img.shape[0], y + h + pad_y)
        pixel_boxes.append((x0, y0, x1, y1))

    if allow_projection_split and len(pixel_boxes) == 1:
        mask = _extract_foreground_mask(img)
        split_boxes = _split_bbox_by_mask_projection(
            mask,
            pixel_boxes[0],
            pad_frac=pad_frac,
        )
        if len(split_boxes) >= 2:
            pixel_boxes = split_boxes[: max(2, int(max_contours))]

    boxes: List[Tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in pixel_boxes:
        if scale != 1.0:
            inv = 1.0 / float(scale)
            x0 = int(round(x0 * inv))
            y0 = int(round(y0 * inv))
            x1 = int(round(x1 * inv))
            y1 = int(round(y1 * inv))

        x0 = max(0, min(w0 - 1, x0))
        y0 = max(0, min(h0 - 1, y0))
        x1 = max(x0 + 1, min(w0, x1))
        y1 = max(y0 + 1, min(h0, y1))
        boxes.append(
            (
                x0 / float(max(1, w0 - 1)),
                y0 / float(max(1, h0 - 1)),
                x1 / float(max(1, w0 - 1)),
                y1 / float(max(1, h0 - 1)),
            )
        )
    boxes.sort(key=lambda box: (box[0], box[1], box[2], box[3]))
    return boxes


def propose_tip_candidates_cv(
    image_path: str,
    max_candidates: int = 18,
    downscale_max: int = 720,
) -> List[Dict]:
    """Propose fingertip/toe-tip candidate points using OpenCV geometry.

    This tool proposes points only; it does NOT decide the final count/answer.
    Returns normalized points: [{"x": <0-1>, "y": <0-1>}, ...]
    """
    if cv2 is None or np is None:
        return []
    try:
        max_candidates = int(
            os.getenv("ILLUSION_BUSTER_COUNT_CV_MAX_CANDIDATES", str(max_candidates))
        )
    except ValueError:
        max_candidates = int(max_candidates)
    max_candidates = max(6, min(64, int(max_candidates)))
    try:
        downscale_max = int(
            os.getenv("ILLUSION_BUSTER_COUNT_CV_DOWNSCALE_MAX", str(downscale_max))
        )
    except ValueError:
        downscale_max = int(downscale_max)
    downscale_max = max(240, int(downscale_max))
    try:
        min_sep_frac = float(os.getenv("ILLUSION_BUSTER_COUNT_CV_MIN_SEP_FRAC", "0.032"))
    except ValueError:
        min_sep_frac = 0.032
    min_sep_frac = max(0.008, min(0.08, float(min_sep_frac)))
    try:
        max_contours = int(os.getenv("ILLUSION_BUSTER_COUNT_CV_MAX_CONTOURS", "1"))
    except ValueError:
        max_contours = 3
    max_contours = max(1, min(4, int(max_contours)))
    img = cv2.imread(image_path)
    if img is None:
        return []

    h0, w0 = img.shape[:2]
    if max(h0, w0) > downscale_max:
        scale = downscale_max / float(max(h0, w0))
        img = cv2.resize(
            img,
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = img.shape[:2]

    contours = _extract_foreground_contours(
        img,
        min_area_frac=0.004,
        max_contours=max_contours,
    )
    if not contours:
        return []
    max_area = max(float(cv2.contourArea(cnt)) for cnt in contours)
    pool: List[Tuple[float, float, float]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area <= 1.0:
            continue

        hull = cv2.convexHull(cnt, returnPoints=True)
        if hull is None or len(hull) < 4:
            continue
        hull_pts = hull.reshape(-1, 2).astype(np.float32)

        M = cv2.moments(cnt)
        if M.get("m00", 0) > 0:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = float(np.mean(hull_pts[:, 0]))
            cy = float(np.mean(hull_pts[:, 1]))

        contour_weight = 1.0 + 0.35 * float(np.sqrt(max(1e-6, area / max_area)))
        radial = np.sqrt((hull_pts[:, 0] - cx) ** 2 + (hull_pts[:, 1] - cy) ** 2)
        for idx in np.argsort(-radial).tolist():
            x, y = float(hull_pts[idx, 0]), float(hull_pts[idx, 1])
            pool.append((float(radial[idx]) * contour_weight, x, y))

        # Add high-curvature contour corners to improve fingertip recall on silhouettes/cartoons.
        try:
            contour = cnt.reshape(-1, 2).astype(np.float32)
            if contour.shape[0] >= 40:
                step = max(2, int(round(contour.shape[0] / 80.0)))
                for i in range(0, contour.shape[0], step):
                    p = contour[i]
                    p_prev = contour[(i - step) % contour.shape[0]]
                    p_next = contour[(i + step) % contour.shape[0]]
                    v1 = p_prev - p
                    v2 = p_next - p
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 < 1e-3 or n2 < 1e-3:
                        continue
                    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    score = 1.0 - cos
                    if score < 0.35:
                        continue
                    radial_score = float(np.sqrt((float(p[0]) - cx) ** 2 + (float(p[1]) - cy) ** 2))
                    pool.append(
                        (
                            (score * float(min(w, h)) * 0.8 + radial_score * 0.35) * contour_weight,
                            float(p[0]),
                            float(p[1]),
                        )
                    )
        except Exception:
            pass

    pool.sort(key=lambda item: item[0], reverse=True)
    picked: List[Tuple[float, float]] = []
    min_sep = max(8.0, float(min_sep_frac) * float(min(w, h)))
    for _, x, y in pool:
        ok = True
        for px, py in picked:
            if (x - px) ** 2 + (y - py) ** 2 < (min_sep ** 2):
                ok = False
                break
        if not ok:
            continue
        picked.append((x, y))
        if len(picked) >= int(max_candidates):
            break

    out = []
    for x, y in picked:
        out.append({"x": x / float(max(1, w - 1)), "y": y / float(max(1, h - 1))})
    return out


def generate_zoom_comparison(image_path: str, output_path: str) -> str:
    """Generate original-vs-center-zoom panel for fine-grained counting."""
    original = Image.open(image_path).convert("RGB")
    w, h = original.size

    x0, y0 = w // 4, h // 4
    x1, y1 = w - x0, h - y0
    center_crop = original.crop((x0, y0, x1, y1)).resize((w, h), RESAMPLING_LANCZOS)

    return _make_side_by_side(
        original,
        center_crop,
        "Original",
        "Center Zoom (2x)",
        output_path,
    )


def generate_center_zoom_image(image_path: str, output_path: str, zoom: float = 2.0) -> str:
    """Generate a single center-zoom image (same output size as source).

    Unlike generate_zoom_comparison, this returns only the zoomed view (not a side-by-side panel),
    which avoids coordinate ambiguity for marker-based tasks.
    """
    original = Image.open(image_path).convert("RGB")
    w, h = original.size
    zoom = float(zoom) if zoom and zoom > 0 else 2.0
    # For zoom=2, crop the central 50% and upscale back.
    frac = max(0.10, min(0.95, 1.0 / zoom))
    crop_w = int(round(w * frac))
    crop_h = int(round(h * frac))
    x0 = max(0, (w - crop_w) // 2)
    y0 = max(0, (h - crop_h) // 2)
    x1 = min(w, x0 + crop_w)
    y1 = min(h, y0 + crop_h)
    center_crop = original.crop((x0, y0, x1, y1)).resize((w, h), RESAMPLING_LANCZOS)
    center_crop.save(output_path)
    return output_path


def generate_foreground_zoom_image(
    image_path: str,
    output_path: str,
    pad_frac: float = 0.18,
) -> str:
    """Generate a zoomed crop centered on the dominant foreground object."""
    original = Image.open(image_path).convert("RGB")
    w, h = original.size
    bbox = detect_primary_foreground_bbox(image_path, pad_frac=pad_frac)
    if bbox is None:
        return generate_center_zoom_image(image_path, output_path, zoom=2.0)

    x0 = max(0, min(w - 1, int(round(float(bbox[0]) * max(1, w - 1)))))
    y0 = max(0, min(h - 1, int(round(float(bbox[1]) * max(1, h - 1)))))
    x1 = max(x0 + 1, min(w, int(round(float(bbox[2]) * max(1, w - 1)))))
    y1 = max(y0 + 1, min(h, int(round(float(bbox[3]) * max(1, h - 1)))))
    crop = original.crop((x0, y0, x1, y1)).resize((w, h), RESAMPLING_LANCZOS)
    crop.save(output_path)
    return output_path


def generate_defocus_comparison(image_path: str, output_path: str) -> str:
    """Generate original-vs-defocus panel to suppress local texture distractions."""
    original = Image.open(image_path).convert("RGB")
    w, h = original.size
    low = original.resize((max(1, w // 3), max(1, h // 3)), RESAMPLING_LANCZOS)
    defocus = low.resize((w, h), RESAMPLING_LANCZOS).filter(ImageFilter.GaussianBlur(radius=1.4))
    return _make_side_by_side(
        original,
        defocus,
        "Original",
        "Defocus View",
        output_path,
    )


def generate_myopia_view(
    image_path: str,
    output_path: str,
    scale: float = 0.33,
    blur_radius: float = 1.4,
) -> str:
    """Simulate near-sighted defocus: downsample -> upsample -> mild blur."""
    original = Image.open(image_path).convert("RGB")
    w, h = original.size
    sw = max(1, int(w * max(0.05, min(scale, 1.0))))
    sh = max(1, int(h * max(0.05, min(scale, 1.0))))
    low = original.resize((sw, sh), RESAMPLING_LANCZOS)
    restored = low.resize((w, h), RESAMPLING_LANCZOS)
    if blur_radius > 0:
        restored = restored.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    restored.save(output_path)
    return output_path


def generate_hue_map_image(image_path: str, output_path: str) -> str:
    """Generate hue-channel map to separate color families in illusion plates."""
    hsv = Image.open(image_path).convert("HSV")
    hue = hsv.split()[0]
    hue_rgb = hue.convert("RGB")
    hue_rgb.save(output_path)
    return output_path


def generate_color_cluster_mask_image(
    image_path: str,
    output_path: str,
    *,
    invert: bool = False,
) -> str:
    """Generate a binary chromatic-cluster mask for hidden-text plates."""
    if cv2 is None or np is None:
        original = Image.open(image_path).convert("L").convert("RGB")
        original.save(output_path)
        return output_path

    img = cv2.imread(image_path)
    if img is None:
        original = Image.open(image_path).convert("L").convert("RGB")
        original.save(output_path)
        return output_path

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    ab = lab[:, :, 1:3].reshape((-1, 2)).astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        0.5,
    )
    try:
        _compactness, labels, _centers = cv2.kmeans(
            ab,
            2,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
    except Exception:
        original = Image.open(image_path).convert("L").convert("RGB")
        original.save(output_path)
        return output_path

    labels = labels.reshape((h, w))
    counts = [int(np.sum(labels == k)) for k in range(2)]
    chosen = int(np.argmin(counts))
    if invert:
        chosen = 1 - chosen
    mask = np.where(labels == chosen, 255, 0).astype(np.uint8)
    mask = cv2.medianBlur(mask, 5)
    rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).save(output_path)
    return output_path
