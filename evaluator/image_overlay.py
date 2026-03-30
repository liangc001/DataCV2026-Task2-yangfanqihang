from __future__ import annotations

from .deps import Image, ImageDraw, ImageFilter, ImageOps, RESAMPLING_LANCZOS

def _make_side_by_side(
    left: Image.Image,
    right: Image.Image,
    left_label: str,
    right_label: str,
    output_path: str,
) -> str:
    """Compose two equally sized panels with simple labels."""
    left = left.convert("RGB")
    right = right.convert("RGB").resize(left.size, RESAMPLING_LANCZOS)

    w, h = left.size
    pad = 12
    title_h = 28

    canvas = Image.new("RGB", (w * 2 + pad * 3, h + title_h + pad * 2), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    x1 = pad
    x2 = w + pad * 2
    y = pad + title_h

    canvas.paste(left, (x1, y))
    canvas.paste(right, (x2, y))

    draw.text((x1, pad), left_label, fill=(230, 230, 230))
    draw.text((x2, pad), right_label, fill=(230, 230, 230))

    canvas.save(output_path)
    return output_path


def apply_grid_overlay(image_path: str, output_path: str, cells: int = 10) -> str:
    """Overlay transparent coordinate grid for geometric and gestalt analysis."""
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for i in range(cells + 1):
        x = round(i * width / cells)
        color = (255, 80, 80, 130) if i % 2 == 0 else (90, 150, 255, 130)
        draw.line([(x, 0), (x, height)], fill=color, width=1)

    for j in range(cells + 1):
        y = round(j * height / cells)
        color = (90, 150, 255, 130) if j % 2 == 0 else (255, 80, 80, 130)
        draw.line([(0, y), (width, y)], fill=color, width=1)

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i in range(cells):
        x = round((i + 0.05) * width / cells)
        draw.text((x, 2), letters[i % len(letters)], fill=(255, 230, 120, 220))

    for j in range(cells):
        y = round((j + 0.05) * height / cells)
        draw.text((2, y), str(j + 1), fill=(255, 230, 120, 220))

    merged = Image.alpha_composite(image, overlay).convert("RGB")
    merged.save(output_path)
    return output_path


def apply_grid_overlay_rect(image_path: str, output_path: str, cols: int, rows: int) -> str:
    """Overlay transparent coordinate grid with independent cols/rows (for GI coordinate puzzles)."""
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size
    cols = max(1, int(cols))
    rows = max(1, int(rows))

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for i in range(cols + 1):
        x = round(i * width / cols)
        color = (255, 80, 80, 130) if i % 2 == 0 else (90, 150, 255, 130)
        draw.line([(x, 0), (x, height)], fill=color, width=1)

    for j in range(rows + 1):
        y = round(j * height / rows)
        color = (90, 150, 255, 130) if j % 2 == 0 else (255, 80, 80, 130)
        draw.line([(0, y), (width, y)], fill=color, width=1)

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i in range(cols):
        x = round((i + 0.05) * width / cols)
        draw.text((x, 2), letters[i % len(letters)], fill=(255, 230, 120, 220))

    for j in range(rows):
        y = round((j + 0.05) * height / rows)
        draw.text((2, y), str(j + 1), fill=(255, 230, 120, 220))

    merged = Image.alpha_composite(image, overlay).convert("RGB")
    merged.save(output_path)
    return output_path


def generate_grayscale_comparison(image_path: str, output_path: str) -> str:
    """Generate original-vs-grayscale side-by-side panel for color illusions."""
    original = Image.open(image_path).convert("RGB")
    grayscale = ImageOps.grayscale(original).convert("RGB")
    return _make_side_by_side(
        original,
        grayscale,
        "Original",
        "Grayscale Reference",
        output_path,
    )


def generate_grayscale_image(image_path: str, output_path: str) -> str:
    """Generate a single grayscale image (same size as source)."""
    original = Image.open(image_path).convert("RGB")
    grayscale = ImageOps.grayscale(original).convert("RGB")
    grayscale.save(output_path)
    return output_path


def generate_edge_comparison(image_path: str, output_path: str) -> str:
    """Generate original-vs-edge side-by-side panel for anomaly checks."""
    original = Image.open(image_path).convert("RGB")
    edges = ImageOps.grayscale(original).filter(ImageFilter.FIND_EDGES)
    edges = ImageOps.autocontrast(edges).convert("RGB")
    return _make_side_by_side(original, edges, "Original", "Edge Map", output_path)


def generate_edge_image(image_path: str, output_path: str) -> str:
    """Generate a single edge-map image (same size as source)."""
    original = Image.open(image_path).convert("RGB")
    edges = ImageOps.grayscale(original).filter(ImageFilter.FIND_EDGES)
    edges = ImageOps.autocontrast(edges).convert("RGB")
    edges.save(output_path)
    return output_path
