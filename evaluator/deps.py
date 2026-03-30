#!/usr/bin/env python3
from __future__ import annotations

try:
    import requests
except ImportError:  # pragma: no cover - runtime dependency fallback
    requests = None

try:  # Optional: improves counting via geometric candidate proposal
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
except ImportError:  # pragma: no cover - runtime dependency fallback
    Image = None
    ImageDraw = None
    ImageFilter = None
    ImageOps = None
    ImageFont = None
else:
    try:  # Optional: improves marker number legibility
        from PIL import ImageFont
    except Exception:  # pragma: no cover
        ImageFont = None

if Image is not None:
    RESAMPLING_LANCZOS = (
        Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
    )
else:
    RESAMPLING_LANCZOS = None
