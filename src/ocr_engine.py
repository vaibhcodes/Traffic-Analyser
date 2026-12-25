"""Modular OCR Engine for Indian Number Plates.

Supports:
  1. Custom fine-tuned PaddleOCR PP-OCRv5 mobile recognition model (recommended)
     pointing to `models/indian_plate_rec/` (inference.json, inference.pdiparams, inference.yml).
  2. EasyOCR fallback (PyTorch-based) if installed.
  3. Graceful 'unavailable' mode so video detection/tracking/dashboard can still run cleanly
     on environments where OCR packages aren't installed yet.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np

from .preprocess import enhance_plate_crop, is_two_line_plate, split_two_line_plate

logger = logging.getLogger(__name__)


class PlateOCREngine:
    """Unified OCR wrapper handling single-line & stacked two-line Indian plates."""

    def __init__(
        self,
        backend: str = "auto",
        paddle_rec_model_dir: str = "models/indian_plate_rec",
        paddle_lang: str = "en",
        use_gpu: bool = False,
        target_height: int = 64,
        apply_denoise: bool = True,
        apply_clahe: bool = True,
        apply_sharpen: bool = True,
        split_two_line: bool = True,
        two_line_aspect_ratio: float = 0.58,
    ) -> None:
        self.requested_backend = backend.lower()
        self.paddle_rec_model_dir = paddle_rec_model_dir
        self.paddle_lang = paddle_lang
        self.use_gpu = use_gpu
        self.target_height = target_height
        self.apply_denoise = apply_denoise
        self.apply_clahe = apply_clahe
        self.apply_sharpen = apply_sharpen
        self.split_two_line = split_two_line
        self.two_line_aspect_ratio = two_line_aspect_ratio

        self.backend_name: str = "none"
        self.engine_label: str = "NO OCR BACKEND"
        self._paddle = None
        self._easyocr = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "none":
            self.backend_name = "none"
            self.engine_label = "OCR DISABLED"
            return

        if self.requested_backend in ("auto", "paddleocr"):
            if self._try_init_paddleocr():
                return
            if self.requested_backend == "paddleocr":
                logger.warning("PaddleOCR requested but not available.")

        if self.requested_backend in ("auto", "easyocr"):
            if self._try_init_easyocr():
                return
            if self.requested_backend == "easyocr":
                logger.warning("EasyOCR requested but not available.")

        self.backend_name = "none"
        self.engine_label = "DETECTION ONLY"
        logger.warning(
            "No OCR backend (paddleocr / easyocr) installed. "
            "Install PaddleOCR or EasyOCR to enable text recognition."
        )

    def _try_init_paddleocr(self) -> bool:
        try:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import TextRecognition, PaddleOCR  # type: ignore

            model_dir = Path(self.paddle_rec_model_dir)
            has_custom = model_dir.exists() and any(
                (model_dir / f).exists()
                for f in ("inference.pdiparams", "inference.json", "inference.pdmodel")
            )
            if has_custom:
                self._paddle = ("rec", TextRecognition(model_dir=str(model_dir)))
                self.backend_name = "paddleocr_custom"
                self.engine_label = "CUSTOM INDIAN OCR"
                logger.info("Loaded custom PaddleOCR recognition model from %s", model_dir)
            else:
                self._paddle = ("full", PaddleOCR(lang=self.paddle_lang, use_textline_orientation=False))
                self.backend_name = "paddleocr_base"
                self.engine_label = "PADDLEOCR BASE"
                logger.info("Loaded base PaddleOCR (%s) model.", self.paddle_lang)
            return True
        except Exception as exc:
            logger.debug("PaddleOCR init skipped: %s", exc)
            self._paddle = None
            return False

    def _try_init_easyocr(self) -> bool:
        try:
            import easyocr  # type: ignore

            self._easyocr = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
            self.backend_name = "easyocr"
            self.engine_label = "EASYOCR FALLBACK"
            logger.info("Loaded EasyOCR fallback reader.")
            return True
        except Exception as exc:
            logger.debug("EasyOCR init skipped: %s", exc)
            self._easyocr = None
            return False

    def _read_single(self, img: np.ndarray) -> tuple[str, float]:
        if self.backend_name.startswith("paddleocr") and self._paddle is not None:
            mode, model = self._paddle
            try:
                if mode == "rec":
                    res = model.predict(input=img)
                    if res:
                        item = res[0]
                        if isinstance(item, dict):
                            txt = str(item.get("rec_text", ""))
                            score = float(item.get("rec_score", 0.0))
                            return self._clean(txt), score
                else:
                    res = model.predict(img)
                    texts: list[str] = []
                    scores: list[float] = []
                    if res:
                        first = res[0]
                        if isinstance(first, dict):
                            texts = [str(t) for t in first.get("rec_texts", [])]
                            scores = [float(s) for s in first.get("rec_scores", [])]
                    if texts:
                        joined = "".join(self._clean(t) for t in texts)
                        avg_s = sum(scores) / max(len(scores), 1)
                        return joined, avg_s
            except Exception as exc:
                logger.debug("PaddleOCR read failed: %s", exc)
            return "", 0.0

        if self.backend_name == "easyocr" and self._easyocr is not None:
            try:
                res = self._easyocr.readtext(
                    img,
                    detail=1,
                    paragraph=False,
                    allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                )
                if not res:
                    return "", 0.0
                # Sort left-to-right (top-to-bottom for multi-line)
                res_sorted = sorted(res, key=lambda r: (int(r[0][0][1] // 18), r[0][0][0]))
                texts = [self._clean(str(r[1])) for r in res_sorted if r[1]]
                confs = [float(r[2]) for r in res_sorted if r[1]]
                return "".join(texts), (sum(confs) / max(len(confs), 1)) if confs else 0.0
            except Exception as exc:
                logger.debug("EasyOCR read failed: %s", exc)
            return "", 0.0

        return "", 0.0

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def read_plate(self, crop: np.ndarray) -> tuple[str, float]:
        """Enhance crop and read Indian plate text (handling single & stacked two-line plates)."""
        if crop is None or crop.size == 0 or self.backend_name == "none":
            return "", 0.0

        enhanced = enhance_plate_crop(
            crop,
            target_height=self.target_height,
            apply_denoise=self.apply_denoise,
            apply_clahe=self.apply_clahe,
            apply_sharpen=self.apply_sharpen,
        )

        # Whole-crop read
        best_text, best_conf = self._read_single(enhanced)

        # For tall stacked Indian plates (two-wheelers, auto-rickshaws, trucks), try top+bottom split
        if self.split_two_line and is_two_line_plate(crop, self.two_line_aspect_ratio):
            top, bottom = split_two_line_plate(enhanced)
            t_txt, t_conf = self._read_single(top)
            b_txt, b_conf = self._read_single(bottom)
            if t_txt and b_txt:
                merged = t_txt + b_txt
                merged_conf = (t_conf + b_conf) / 2.0
                if len(merged) >= len(best_text) and merged_conf >= best_conf * 0.85:
                    return merged, merged_conf

        return best_text, best_conf
