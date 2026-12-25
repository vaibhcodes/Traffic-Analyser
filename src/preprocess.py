"""Image preprocessing tailored for blurry CCTV Indian number plate crops.

Includes:
  - Edge-preserving bilateral denoising
  - Adaptive upscaling to a target height for OCR
  - CLAHE contrast enhancement for glare / night CCTV
  - Unsharp mask sharpening for motion / focus blur
  - Two-line (stacked) Indian plate detector & splitter (for bikes, autos, trucks)
  - Plate background color classifier (White=Private, Yellow=Commercial, Green=EV, Black=Rental)
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_plate_crop(
    crop: np.ndarray,
    target_height: int = 64,
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    apply_sharpen: bool = True,
) -> np.ndarray:
    """Enhance a blurry CCTV plate crop for OCR without destroying thin strokes."""
    if crop is None or crop.size == 0:
        return crop

    img = crop.copy()
    h, w = img.shape[:2]

    # 1. Upscale tiny CCTV crops before sharpening
    if h < target_height and h > 0:
        scale = max(1.0, target_height / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 2. Edge-preserving denoising to reduce MPEG/CCTV block noise
    if apply_denoise:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)

    # 3. CLAHE on luminance channel for shadows / headlight glare
    if apply_clahe and img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 4. Gentle unsharp masking to sharpen character edges
    if apply_sharpen:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
        img = cv2.addWeighted(img, 1.45, blurred, -0.45, 0)

    return img


def is_two_line_plate(crop: np.ndarray, aspect_ratio_threshold: float = 0.58) -> bool:
    """Detect stacked two-line Indian plates (motorcycles, auto-rickshaws, trucks)."""
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if w <= 0:
        return False
    return (h / float(w)) >= aspect_ratio_threshold


def split_two_line_plate(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a stacked Indian plate into (top_line, bottom_line) using horizontal ink projection."""
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    # Search for the lowest-edge row near the vertical midpoint (38% .. 62% of height)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = sobel_x.mean(axis=1)

    y_start = max(1, int(h * 0.38))
    y_end = min(h - 1, int(h * 0.62))
    if y_end <= y_start:
        split_y = h // 2
    else:
        split_y = y_start + int(np.argmin(row_energy[y_start:y_end]))

    # Add a slight overlap so descenders/ascenders aren't clipped
    pad = max(1, int(h * 0.04))
    top = crop[: min(h, split_y + pad), :]
    bottom = crop[max(0, split_y - pad) :, :]
    return top, bottom


def classify_indian_plate_color(crop: np.ndarray) -> str:
    """Classify Indian plate background category from HSV color statistics.

    Returns one of: 'PRIVATE' (white), 'COMMERCIAL' (yellow), 'EV' (green), 'RENTAL' (black), 'TEMP' (red).
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return "PRIVATE"

    # Focus on central area to avoid border/vehicle paint contamination
    h, w = crop.shape[:2]
    y1, y2 = int(h * 0.15), int(h * 0.85)
    x1, x2 = int(w * 0.18), int(w * 0.85)
    roi = crop[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else crop

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Yellow commercial plates (H: 15..38, high S, bright V)
    yellow_ratio = float(np.mean((hue >= 15) & (hue <= 38) & (sat >= 80) & (val >= 90)))
    # Green EV plates (H: 40..90, medium-high S)
    green_ratio = float(np.mean((hue >= 40) & (hue <= 90) & (sat >= 65) & (val >= 55)))
    # Red temporary plates (H: 0..12 or 165..180, high S)
    red_ratio = float(np.mean(((hue <= 12) | (hue >= 165)) & (sat >= 100) & (val >= 80)))
    # Dark/black rental plates (low median V)
    dark_ratio = float(np.mean(val < 70))

    if yellow_ratio > 0.28:
        return "COMMERCIAL"
    if green_ratio > 0.25:
        return "EV"
    if red_ratio > 0.28:
        return "TEMP"
    if dark_ratio > 0.62:
        return "RENTAL"
    return "PRIVATE"


def estimate_sharpness(crop: np.ndarray) -> float:
    """Estimate focus sharpness via Laplacian variance (higher = sharper)."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
