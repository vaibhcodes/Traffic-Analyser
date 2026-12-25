"""Image preprocessing for Indian number plate crops.

Enhancements (denoise, CLAHE, sharpening) are OFF by default and should only be
enabled if evaluation shows they help on real Indian CCTV footage.

Two-line aspect ratio threshold defaults to 0.38 so 200x100 mm stacked plates (0.50)
are treated as two-line and 500x120 mm plates (0.24) are treated as single-line.

Indian plate color categories:
  - PRIVATE:     white background, black text
  - COMMERCIAL:  yellow background, black text
  - TEMP:        yellow background, red text
  - TRADE_CERT:  red background, white text
  - EV:          green background, white/yellow text
  - RENTAL:      black background, yellow text
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_plate_crop(
    crop: np.ndarray,
    target_height: int = 64,
    apply_denoise: bool = False,
    apply_clahe: bool = False,
    apply_sharpen: bool = False,
) -> np.ndarray:
    """Optionally enhance a CCTV plate crop for OCR (enhancements off by default)."""
    if crop is None or crop.size == 0:
        return crop

    img = crop.copy()
    h, w = img.shape[:2]

    # 1. Upscale tiny CCTV crops when shorter than target_height
    if h < target_height and h > 0:
        scale = max(1.0, target_height / float(h))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 2. Optional edge-preserving denoising
    if apply_denoise:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)

    # 3. Optional CLAHE on luminance channel
    if apply_clahe and img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 4. Optional unsharp masking
    if apply_sharpen:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
        img = cv2.addWeighted(img, 1.45, blurred, -0.45, 0)

    return img


def is_two_line_plate(crop: np.ndarray, aspect_ratio_threshold: float = 0.38) -> bool:
    """Detect stacked two-line Indian plates (e.g. 200x100 mm -> h/w 0.50 vs 500x120 mm -> 0.24)."""
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if w <= 0:
        return False
    return (h / float(w)) >= aspect_ratio_threshold


def split_two_line_plate(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a stacked Indian plate into (top_line, bottom_line) using horizontal ink projection."""
    h, _w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = sobel_x.mean(axis=1)

    y_start = max(1, int(h * 0.38))
    y_end = min(h - 1, int(h * 0.62))
    if y_end <= y_start:
        split_y = h // 2
    else:
        split_y = y_start + int(np.argmin(row_energy[y_start:y_end]))

    pad = max(1, int(h * 0.04))
    top = crop[: min(h, split_y + pad), :]
    bottom = crop[max(0, split_y - pad) :, :]
    return top, bottom


def classify_indian_plate_color(crop: np.ndarray) -> str:
    """Classify Indian plate background category from HSV color statistics.

    Returns one of: 'PRIVATE', 'COMMERCIAL', 'TEMP', 'TRADE_CERT', 'EV', 'RENTAL'.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return "PRIVATE"

    h, w = crop.shape[:2]
    y1, y2 = int(h * 0.15), int(h * 0.85)
    x1, x2 = int(w * 0.18), int(w * 0.85)
    roi = crop[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else crop

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    yellow_ratio = float(np.mean((hue >= 15) & (hue <= 38) & (sat >= 80) & (val >= 90)))
    green_ratio = float(np.mean((hue >= 40) & (hue <= 90) & (sat >= 65) & (val >= 55)))
    red_ratio = float(np.mean(((hue <= 12) | (hue >= 165)) & (sat >= 100) & (val >= 80)))
    dark_ratio = float(np.mean(val < 70))

    # Yellow background with red text -> Temporary registration (TEMP)
    if yellow_ratio > 0.25 and red_ratio > 0.08:
        return "TEMP"
    # Yellow background without red text -> Commercial (black text)
    if yellow_ratio > 0.28:
        return "COMMERCIAL"
    # Red background with white text -> Trade certificate (TRADE_CERT)
    if red_ratio > 0.28:
        return "TRADE_CERT"
    if green_ratio > 0.25:
        return "EV"
    if dark_ratio > 0.62:
        return "RENTAL"
    return "PRIVATE"


def estimate_sharpness(crop: np.ndarray) -> float:
    """Estimate focus sharpness via Laplacian variance (higher = sharper)."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
