from __future__ import annotations

import os
from typing import Dict, List, Tuple

from .deps import Image, ImageDraw, ImageFont, RESAMPLING_LANCZOS
from .image_overlay import _make_side_by_side

def create_side_by_side_panel(
    left_image_path: str,
    right_image_path: str,
    output_path: str,
    left_label: str = "Left",
    right_label: str = "Right",
) -> str:
    """Concatenate two images for joint model inspection."""
    left = Image.open(left_image_path).convert("RGB")
    right = Image.open(right_image_path).convert("RGB")
    return _make_side_by_side(left, right, left_label, right_label, output_path)


def create_vertical_panel(
    top_image_path: str,
    bottom_image_path: str,
    output_path: str,
    top_label: str = "Top",
    bottom_label: str = "Bottom",
) -> str:
    """Stack two images vertically with labels (used for multi-view counting)."""
    top = Image.open(top_image_path).convert("RGB")
    bottom = Image.open(bottom_image_path).convert("RGB")

    # Resize to same width for clean stacking.
    target_w = max(top.width, bottom.width)

    def _resize_to_w(img: Image.Image, w: int) -> Image.Image:
        if img.width == w:
            return img
        h = max(1, int(round(img.height * (w / float(max(1, img.width))))))
        return img.resize((w, h), RESAMPLING_LANCZOS)

    top_r = _resize_to_w(top, target_w)
    bottom_r = _resize_to_w(bottom, target_w)

    pad = 12
    title_h = 26
    canvas = Image.new(
        "RGB",
        (target_w + pad * 2, top_r.height + bottom_r.height + pad * 3 + title_h * 2),
        (18, 18, 18),
    )
    draw = ImageDraw.Draw(canvas)

    x = pad
    y = pad + title_h
    draw.text((x, pad), top_label, fill=(230, 230, 230))
    canvas.paste(top_r, (x, y))

    y2 = y + top_r.height + pad + title_h
    draw.text((x, y + top_r.height + pad), bottom_label, fill=(230, 230, 230))
    canvas.paste(bottom_r, (x, y2))

    canvas.save(output_path)
    return output_path


def _load_marker_font(size_px: int) -> Optional["ImageFont.ImageFont"]:
    if ImageFont is None:
        return None
    try:
        # Common on Linux; fallback below if missing.
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=size_px)
    except Exception:
        try:
            return ImageFont.load_default()
        except Exception:
            return None


def draw_count_markers(
    image_path: str,
    points: List[Dict],
    output_path: str,
) -> str:
    """Draw indexed markers on predicted fingertip/toe-tip points."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    radius = max(5, int(min(w, h) * 0.015))
    font = _load_marker_font(max(12, int(radius * 1.6)))

    for idx, point in enumerate(points, start=1):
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
            px = int(x_val * (w - 1))
            py = int(y_val * (h - 1))
        else:
            px = int(round(x_val))
            py = int(round(y_val))

        px = max(0, min(w - 1, px))
        py = max(0, min(h - 1, py))

        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=(255, 230, 0),
            outline=(255, 40, 40),
            width=2,
        )
        label = str(idx)
        tx = px + radius + 1
        ty = py - radius - 2
        # Improve readability: draw dark background box behind number.
        try:
            bbox = draw.textbbox((tx, ty), label, font=font)
            draw.rectangle(bbox, fill=(0, 0, 0))
            draw.text((tx, ty), label, fill=(255, 255, 255), font=font)
        except Exception:
            draw.text((tx, ty), label, fill=(255, 255, 255))

    image.save(output_path)
    return output_path


def draw_labeled_points(
    image_path: str,
    labeled_points: List[Dict],
    output_path: str,
) -> str:
    """Draw user-defined labeled points (e.g., A/B or candidate ids) on an image."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    radius = max(6, int(min(w, h) * 0.018))

    for item in labeled_points:
        x = item.get("x")
        y = item.get("y")
        label = str(item.get("label", "")).strip() or "P"
        color = item.get("color", (255, 220, 60))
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

        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=color,
            outline=(255, 40, 40),
            width=2,
        )
        draw.text((px + radius + 1, py - radius - 1), label, fill=(255, 255, 255))

    image.save(output_path)
    return output_path


def create_center_crop(
    image_path: str,
    x: float,
    y: float,
    output_path: str,
    crop_size_px: int = 200,
) -> Optional[str]:
    """Create a square crop centered at (x,y). x/y may be normalized [0,1] or pixel."""
    if Image is None:
        return None
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    try:
        x_val = float(x)
        y_val = float(y)
    except (TypeError, ValueError):
        return None

    if 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0:
        cx = int(round(x_val * (w - 1)))
        cy = int(round(y_val * (h - 1)))
    else:
        cx = int(round(x_val))
        cy = int(round(y_val))

    half = max(24, int(crop_size_px // 2))
    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(w, cx + half)
    y1 = min(h, cy + half)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = img.crop((x0, y0, x1, y1))
    crop.save(output_path)
    return output_path


def create_labeled_patch_grid_panel(
    image_path: str,
    top_points: List[Dict],
    bottom_points: List[Dict],
    output_path: str,
    *,
    top_label: str = "A patches",
    bottom_label: str = "B patches",
    crop_size_px: int = 120,
    target_patch_px: int = 128,
) -> Optional[str]:
    """Create a 2-row patch panel from labeled points on the same source image."""
    if Image is None:
        return None

    points_top = list(top_points or [])
    points_bottom = list(bottom_points or [])
    if not points_top or not points_bottom:
        return None

    source = Image.open(image_path).convert("RGB")

    def _make_crop(point: Dict, fallback_label: str) -> Optional[Tuple["Image.Image", str]]:
        x = point.get("x")
        y = point.get("y")
        if x is None or y is None:
            return None
        try:
            x_val = float(x)
            y_val = float(y)
        except (TypeError, ValueError):
            return None

        w, h = source.size
        if 0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0:
            cx = int(round(x_val * (w - 1)))
            cy = int(round(y_val * (h - 1)))
        else:
            cx = int(round(x_val))
            cy = int(round(y_val))
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))

        half = max(24, int(crop_size_px // 2))
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, cx + half)
        y1 = min(h, cy + half)
        if x1 <= x0 or y1 <= y0:
            return None

        crop = source.crop((x0, y0, x1, y1))
        crop = crop.resize((target_patch_px, target_patch_px), RESAMPLING_LANCZOS)
        label = str(point.get("label", "")).strip() or fallback_label
        return crop, label

    def _collect(points: List[Dict], prefix: str) -> List[Tuple["Image.Image", str]]:
        out = []
        for idx, point in enumerate(points, start=1):
            item = _make_crop(point, f"{prefix}{idx}")
            if item is not None:
                out.append(item)
        return out

    top_crops = _collect(points_top, "A")
    bottom_crops = _collect(points_bottom, "B")
    if not top_crops or not bottom_crops:
        return None

    cols = max(len(top_crops), len(bottom_crops))
    pad = 10
    title_h = 24
    row_h = target_patch_px + title_h
    total_w = cols * target_patch_px + (cols + 1) * pad
    total_h = row_h * 2 + pad * 3
    canvas = Image.new("RGB", (total_w, total_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    def _paste_row(items: List[Tuple["Image.Image", str]], row_idx: int, row_title: str) -> None:
        base_y = pad + row_idx * (row_h + pad)
        draw.text((pad, base_y), row_title, fill=(240, 240, 240))
        for col_idx, (crop, label) in enumerate(items):
            x = pad + col_idx * (target_patch_px + pad)
            y = base_y + title_h
            canvas.paste(crop, (x, y))
            draw.text((x + 2, y + 2), label, fill=(255, 255, 255))

    _paste_row(top_crops, 0, top_label)
    _paste_row(bottom_crops, 1, bottom_label)
    canvas.save(output_path)
    return output_path


def draw_labeled_cells(
    image_path: str,
    labeled_cells: List[Dict],
    output_path: str,
) -> str:
    """Draw labeled cell bounding boxes (for grid/candidate localization)."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    line_w = max(2, int(min(w, h) * 0.006))

    for item in labeled_cells:
        label = str(item.get("label", "")).strip() or "C"
        color = item.get("color", (255, 220, 60))
        x0 = item.get("x0")
        y0 = item.get("y0")
        x1 = item.get("x1")
        y1 = item.get("y1")
        if None in (x0, y0, x1, y1):
            continue
        try:
            x0v = float(x0)
            y0v = float(y0)
            x1v = float(x1)
            y1v = float(y1)
        except (TypeError, ValueError):
            continue

        if 0.0 <= x0v <= 1.0 and 0.0 <= x1v <= 1.0 and 0.0 <= y0v <= 1.0 and 0.0 <= y1v <= 1.0:
            px0 = int(round(x0v * (w - 1)))
            py0 = int(round(y0v * (h - 1)))
            px1 = int(round(x1v * (w - 1)))
            py1 = int(round(y1v * (h - 1)))
        else:
            px0 = int(round(x0v))
            py0 = int(round(y0v))
            px1 = int(round(x1v))
            py1 = int(round(y1v))

        px0 = max(0, min(w - 1, px0))
        px1 = max(0, min(w - 1, px1))
        py0 = max(0, min(h - 1, py0))
        py1 = max(0, min(h - 1, py1))
        if px1 <= px0:
            px1 = min(w - 1, px0 + 1)
        if py1 <= py0:
            py1 = min(h - 1, py0 + 1)

        draw.rectangle((px0, py0, px1, py1), outline=color, width=line_w)
        draw.text((px0 + 2, max(0, py0 - 12)), label, fill=(255, 255, 255))

    image.save(output_path)
    return output_path


def create_cell_context_crop(
    image_path: str,
    x_idx: int,
    y_idx: int,
    grid_cols: int,
    grid_rows: int,
    output_path: str,
    pad_cells: int = 1,
) -> str:
    """Crop local cell neighborhood and highlight the center cell."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))

    cell_w = w / float(cols)
    cell_h = h / float(rows)
    cx0 = max(0, int((x_idx - 1 - pad_cells) * cell_w))
    cy0 = max(0, int((y_idx - 1 - pad_cells) * cell_h))
    cx1 = min(w, int((x_idx + pad_cells) * cell_w))
    cy1 = min(h, int((y_idx + pad_cells) * cell_h))

    rx0 = int((x_idx - 1) * cell_w)
    ry0 = int((y_idx - 1) * cell_h)
    rx1 = int(x_idx * cell_w)
    ry1 = int(y_idx * cell_h)
    draw.rectangle((rx0, ry0, rx1, ry1), outline=(255, 90, 90), width=max(2, int(min(w, h) * 0.006)))

    crop = image.crop((cx0, cy0, cx1, cy1))
    crop.save(output_path)
    return output_path


def create_cell_focus_crop(
    image_path: str,
    x_idx: int,
    y_idx: int,
    grid_cols: int,
    grid_rows: int,
    output_path: str,
    *,
    pad_frac: float = 0.10,
) -> str:
    """Crop a candidate cell with outward context so the full symbol remains visible."""
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))
    cell_w = w / float(cols)
    cell_h = h / float(rows)
    center_x = (float(int(x_idx)) - 0.5) * cell_w
    center_y = (float(int(y_idx)) - 0.5) * cell_h
    half = 0.5 * max(cell_w, cell_h) * float(1.0 + max(0.10, pad_frac) * 2.2)
    half = max(8.0, half)
    x0 = max(0, int(round(center_x - half)))
    y0 = max(0, int(round(center_y - half)))
    x1 = min(w, int(round(center_x + half)))
    y1 = min(h, int(round(center_y + half)))
    if x1 <= x0 or y1 <= y0:
        x0 = max(0, int(round((float(int(x_idx)) - 1.0) * cell_w)))
        y0 = max(0, int(round((float(int(y_idx)) - 1.0) * cell_h)))
        x1 = min(w, int(round(float(int(x_idx)) * cell_w)))
        y1 = min(h, int(round(float(int(y_idx)) * cell_h)))
    crop = image.crop((x0, y0, x1, y1))
    crop.save(output_path)
    return output_path


def create_labeled_triplet_panel(
    image_paths: List[str],
    labels: List[str],
    output_path: str,
) -> Optional[str]:
    """Create a horizontal 3-panel comparison image with labels."""
    if Image is None or len(image_paths) != len(labels) or not image_paths:
        return None
    images = [Image.open(p).convert("RGB") for p in image_paths]
    # Use the largest crop height to avoid shrinking everything (GI crops can be tiny).
    target_h = max(im.height for im in images)
    target_h = min(target_h, 520)
    resized = []
    for im in images:
        w = max(1, int(im.width * (target_h / float(max(1, im.height)))))
        resized.append(im.resize((w, target_h), RESAMPLING_LANCZOS))

    pad = 10
    title_h = 24
    total_w = sum(im.width for im in resized) + pad * (len(resized) + 1)
    canvas = Image.new("RGB", (total_w, target_h + title_h + pad * 2), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    x = pad
    y = pad + title_h
    for im, label in zip(resized, labels):
        canvas.paste(im, (x, y))
        draw.text((x, pad), label, fill=(240, 240, 240))
        x += im.width + pad
    canvas.save(output_path)
    return output_path


def create_labeled_grid_panel(
    image_paths: List[str],
    labels: List[str],
    output_path: str,
    *,
    cols: int = 2,
    target_cell_w: int = 320,
    target_cell_h: int = 260,
) -> Optional[str]:
    """Create a labeled grid panel from multiple images."""
    if Image is None or not image_paths or len(image_paths) != len(labels):
        return None

    try:
        images = [Image.open(path).convert("RGB") for path in image_paths]
    except Exception:
        return None

    cols = max(1, int(cols))
    rows = max(1, int((len(images) + cols - 1) / float(cols)))
    pad = 10
    title_h = 24
    cell_w = max(120, int(target_cell_w))
    cell_h = max(120, int(target_cell_h))
    canvas_w = cols * (cell_w + pad) + pad
    canvas_h = rows * (cell_h + title_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    for idx, (image, label) in enumerate(zip(images, labels)):
        row = idx // cols
        col = idx % cols
        base_x = pad + col * (cell_w + pad)
        base_y = pad + row * (cell_h + title_h + pad)
        draw.text((base_x, base_y), str(label), fill=(240, 240, 240))

        scale = min(
            cell_w / float(max(1, image.width)),
            cell_h / float(max(1, image.height)),
        )
        new_w = max(1, int(round(image.width * scale)))
        new_h = max(1, int(round(image.height * scale)))
        resized = image.resize((new_w, new_h), RESAMPLING_LANCZOS)
        px = base_x + (cell_w - new_w) // 2
        py = base_y + title_h + (cell_h - new_h) // 2
        canvas.paste(resized, (px, py))

    canvas.save(output_path)
    return output_path
