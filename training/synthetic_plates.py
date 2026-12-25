"""Synthetic Indian Number Plate Generator — STRICTLY FOR TRAINING ONLY.

Generates realistic Indian plates covering:
  - All 36 valid State/UT RTO codes + legacy codes
  - Delhi 1- and 2-digit district formats (e.g. DL 3 CAB 1234, DL 01 AB 1234)
  - Bharat Series (BH) format (e.g. 22 BH 1234 AA)
  - One-line (500x120 aspect) and two-line (200x100 aspect) layouts
  - Plate colors: white (PRIVATE), yellow (COMMERCIAL), green (EV), black (RENTAL)
  - CCTV damages: motion/defocus blur, perspective warp, night darkening, glare, JPEG artifacts
"""

from __future__ import annotations

import random

import cv2
import numpy as np

from src.indian_plates import INDIAN_STATE_CODES

# Valid Indian series letters exclude I and O
SERIES_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ"
STATE_LIST = sorted(INDIAN_STATE_CODES)

# (bg_bgr, text_bgr, category_name)
PLATE_COLOR_STYLES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "PRIVATE": ((242, 244, 246), (18, 18, 18)),      # white bg, black text
    "COMMERCIAL": ((30, 210, 245), (18, 18, 18)),    # yellow bg, black text
    "EV": ((65, 165, 45), (248, 248, 248)),          # green bg, white text
    "RENTAL": ((28, 28, 28), (35, 215, 245)),        # black bg, yellow text
}

IND_BLUE = (180, 75, 15)


def sample_indian_plate_text(
    rng: random.Random,
    *,
    state_code: str | None = None,
    plate_format: str | None = None,
) -> tuple[str, str, str]:
    """Return (clean_plate_text, line1_text, line2_text) for a random valid Indian plate."""
    fmt = plate_format or rng.choices(
        ["STANDARD", "DELHI", "BH"],
        weights=[0.74, 0.16, 0.10],
        k=1,
    )[0]

    if fmt == "BH":
        yy = f"{rng.randint(21, 26):02d}"
        num = f"{rng.randint(0, 9999):04d}"
        suf = "".join(rng.choice(SERIES_ALPHABET) for _ in range(rng.choice([1, 2])))
        return f"{yy}BH{num}{suf}", f"{yy} BH", f"{num} {suf}"

    if fmt == "DELHI" or state_code == "DL":
        dist = str(rng.randint(1, 9)) if rng.random() < 0.5 else f"{rng.randint(1, 13):02d}"
        series = "".join(rng.choice(SERIES_ALPHABET) for _ in range(rng.choice([1, 2, 3])))
        num = f"{rng.randint(1, 9999):04d}"
        return f"DL{dist}{series}{num}", f"DL {dist} {series}", num

    st = state_code or rng.choice(STATE_LIST)
    dist = f"{rng.randint(1, 99):02d}"
    series = "".join(rng.choice(SERIES_ALPHABET) for _ in range(rng.choice([1, 2, 3])))
    num = f"{rng.randint(1, 9999):04d}"
    return f"{st}{dist}{series}{num}", f"{st} {dist}", f"{series} {num}"


def _apply_cctv_damages(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic CCTV distortions: perspective, blur, night, glare, JPEG damage."""
    out = img.copy()
    h, w = out.shape[:2]

    # 1. Perspective warp
    if rng.random() < 0.70:
        dx = w * rng.uniform(0.02, 0.08)
        dy = h * rng.uniform(0.03, 0.12)
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32([
            [rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - 1 - rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - 1 - rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
            [rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
        ])
        mat = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 2. Motion blur
    if rng.random() < 0.55:
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.75:
            kernel[k // 2, :] = 1.0 / k
        else:
            np.fill_diagonal(kernel, 1.0 / k)
        out = cv2.filter2D(out, -1, kernel)

    # 3. Gaussian defocus blur
    if rng.random() < 0.50:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.5, 1.5))

    # 4. Night / low-light darkening + sensor noise
    if rng.random() < 0.40:
        factor = rng.uniform(0.35, 0.65)
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 8.0, out.shape)
        out = np.clip(out.astype(np.float32) * factor + noise, 0, 255).astype(np.uint8)

    # 5. Headlight / sun glare spot
    if rng.random() < 0.35:
        gx = rng.randint(int(w * 0.15), int(w * 0.85))
        gy = rng.randint(int(h * 0.15), int(h * 0.85))
        radius = rng.randint(max(8, h // 4), max(16, int(h * 0.7)))
        yy, xx = np.ogrid[:h, :w]
        dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
        glow = np.exp(-dist2 / float(2 * (radius**2))).astype(np.float32)
        strength = rng.uniform(70.0, 150.0)
        out = np.clip(out.astype(np.float32) + glow[:, :, None] * strength, 0, 255).astype(np.uint8)

    # 6. JPEG compression damage
    if rng.random() < 0.65:
        q = rng.randint(25, 65)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def generate_synthetic_plate(
    rng: random.Random,
    *,
    split: str = "train",
    state_code: str | None = None,
    plate_format: str | None = None,
    category: str | None = None,
    two_line: bool | None = None,
    apply_damages: bool = True,
) -> tuple[np.ndarray, str, dict[str, str]]:
    """Generate a single synthetic Indian plate crop (TRAINING ONLY).

    Raises ValueError if called with any split other than 'train'.
    """
    if split != "train":
        raise ValueError(
            f"Synthetic plates are strictly for TRAINING ONLY (got split='{split}'). "
            "Never evaluate or validate on synthetic plates."
        )

    cat = category or rng.choice(list(PLATE_COLOR_STYLES))
    bg_color, fg_color = PLATE_COLOR_STYLES[cat]
    is_two = rng.random() < 0.35 if two_line is None else two_line
    text, line1, line2 = sample_indian_plate_text(
        rng,
        state_code=state_code,
        plate_format=plate_format,
    )

    if is_two:
        h, w = 120, 240  # h/w = 0.50 (matches 200x100 mm Indian two-line plate)
        img = np.full((h, w, 3), bg_color, dtype=np.uint8)
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (40, 40, 40), 2)
        img[:, :28] = IND_BLUE
        cv2.putText(img, "IND", (2, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, line1, (38, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.05, fg_color, 3, cv2.LINE_AA)
        cv2.putText(img, line2, (38, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.05, fg_color, 3, cv2.LINE_AA)
    else:
        h, w = 96, 400  # h/w = 0.24 (matches 500x120 mm Indian single-line plate)
        img = np.full((h, w, 3), bg_color, dtype=np.uint8)
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (40, 40, 40), 2)
        img[:, :36] = IND_BLUE
        cv2.putText(img, "IND", (4, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        spaced = f"{line1} {line2}"
        cv2.putText(img, spaced, (44, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.02, fg_color, 3, cv2.LINE_AA)

    if apply_damages:
        img = _apply_cctv_damages(img, rng)

    meta = {
        "plate_text": text,
        "plate_category": cat,
        "one_or_two_line": "two" if is_two else "one",
        "source": "synthetic_train_only",
    }
    return img, text, meta
