"""Modular OCR Engine for Indian Number Plates.

Fail-fast rules:
  - Loads PaddleOCR recognition via TextRecognition(model_name=<cfg>, model_dir=<cfg>).
  - Never silently falls back to another backend or model. Raises the real exception
    unless `allow_fallback=True` and `fallback_backend` are explicitly configured.
  - Prints the active backend and model name on startup.
"""

from __future__ import annotations

import logging
import os
import re

import numpy as np

from .preprocess import enhance_plate_crop, is_two_line_plate, split_two_line_plate

logger = logging.getLogger(__name__)


class PlateOCREngine:
    """Unified OCR wrapper handling single-line & stacked two-line Indian plates."""

    def __init__(
        self,
        backend: str = "paddleocr",
        paddle_model_name: str | None = "PP-OCRv5_mobile_rec",
        paddle_rec_model_dir: str | None = "models/indian_plate_rec",
        allow_fallback: bool = False,
        fallback_backend: str | None = None,
        use_gpu: bool = False,
        target_height: int = 64,
        apply_denoise: bool = False,
        apply_clahe: bool = False,
        apply_sharpen: bool = False,
        split_two_line: bool = True,
        two_line_aspect_ratio: float = 0.38,
    ) -> None:
        self.requested_backend = backend.lower()
        self.paddle_model_name = paddle_model_name
        self.paddle_rec_model_dir = paddle_rec_model_dir
        self.allow_fallback = allow_fallback
        self.fallback_backend = fallback_backend.lower() if fallback_backend else None
        self.use_gpu = use_gpu
        self.target_height = target_height
        self.apply_denoise = apply_denoise
        self.apply_clahe = apply_clahe
        self.apply_sharpen = apply_sharpen
        self.split_two_line = split_two_line
        self.two_line_aspect_ratio = two_line_aspect_ratio

        self.backend_name: str = "none"
        self.model_label: str = "none"
        self.engine_label: str = "OCR DISABLED"
        self._paddle = None
        self._easyocr = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "none":
            self.backend_name = "none"
            self.model_label = "disabled"
            self.engine_label = "OCR DISABLED"
            print(f"[OCR] backend={self.backend_name} model={self.model_label}")
            return

        primary_err: Exception | None = None
        try:
            self._load_specific_backend(self.requested_backend)
            print(f"[OCR] backend={self.backend_name} model={self.model_label}")
            return
        except Exception as exc:
            primary_err = exc
            if not (self.allow_fallback and self.fallback_backend):
                raise

        logger.warning(
            "Configured OCR backend '%s' failed (%s); using explicitly configured fallback '%s'.",
            self.requested_backend,
            primary_err,
            self.fallback_backend,
        )
        self._load_specific_backend(self.fallback_backend)
        print(f"[OCR] backend={self.backend_name} model={self.model_label} (explicit fallback)")

    def _load_specific_backend(self, name: str) -> None:
        if name == "paddleocr":
            self._init_paddleocr()
        elif name == "easyocr":
            self._init_easyocr()
        else:
            raise ValueError(f"Unsupported OCR backend: '{name}'. Expected 'paddleocr', 'easyocr', or 'none'.")

    def _init_paddleocr(self) -> None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextRecognition  # type: ignore

        kwargs: dict[str, str] = {}
        if self.paddle_model_name:
            kwargs["model_name"] = self.paddle_model_name
        if self.paddle_rec_model_dir:
            kwargs["model_dir"] = self.paddle_rec_model_dir

        self._paddle = TextRecognition(**kwargs)
        self.backend_name = "paddleocr"
        self.model_label = str(self.paddle_model_name or self.paddle_rec_model_dir or "default")
        self.engine_label = f"PADDLEOCR ({self.model_label})"
        logger.info("Loaded PaddleOCR TextRecognition: %s", kwargs)

    def _init_easyocr(self) -> None:
        import easyocr  # type: ignore

        self._easyocr = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
        self.backend_name = "easyocr"
        self.model_label = "en"
        self.engine_label = "EASYOCR (en)"
        logger.info("Loaded EasyOCR reader (lang=en, gpu=%s).", self.use_gpu)

    def _read_single(self, img: np.ndarray) -> tuple[str, float]:
        if self.backend_name == "paddleocr" and self._paddle is not None:
            res = self._paddle.predict(input=img)
            if res:
                item = res[0]
                if isinstance(item, dict):
                    txt = str(item.get("rec_text", ""))
                    score = float(item.get("rec_score", 0.0))
                    return self._clean(txt), score
            return "", 0.0

        if self.backend_name == "easyocr" and self._easyocr is not None:
            res = self._easyocr.readtext(
                img,
                detail=1,
                paragraph=False,
                allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            )
            if not res:
                return "", 0.0
            res_sorted = sorted(res, key=lambda r: (int(r[0][0][1] // 18), r[0][0][0]))
            texts = [self._clean(str(r[1])) for r in res_sorted if r[1]]
            confs = [float(r[2]) for r in res_sorted if r[1]]
            return "".join(texts), (sum(confs) / max(len(confs), 1)) if confs else 0.0

        return "", 0.0

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def read_plate(self, crop: np.ndarray, *, plate_class: str | None = None) -> tuple[str, float]:
        """Enhance crop and read Indian plate text.

        Two-line routing uses the plate detector class (`plate_two_line` / `plate_one_line`)
        when provided; aspect ratio is only used if `plate_class` is None.
        """
        if crop is None or crop.size == 0 or self.backend_name == "none":
            return "", 0.0

        enhanced = enhance_plate_crop(
            crop,
            target_height=self.target_height,
            apply_denoise=self.apply_denoise,
            apply_clahe=self.apply_clahe,
            apply_sharpen=self.apply_sharpen,
        )

        if plate_class == "plate_two_line":
            run_two_line = True
        elif plate_class == "plate_one_line":
            run_two_line = False
        else:
            run_two_line = self.split_two_line and is_two_line_plate(crop, self.two_line_aspect_ratio)

        if run_two_line and self.split_two_line:
            top, bottom = split_two_line_plate(enhanced)
            t_txt, t_conf = self._read_single(top)
            b_txt, b_conf = self._read_single(bottom)
            if t_txt and b_txt:
                merged = t_txt + b_txt
                merged_conf = (t_conf + b_conf) / 2.0
                if plate_class == "plate_two_line":
                    return merged, merged_conf
                best_text, best_conf = self._read_single(enhanced)
                if len(merged) >= len(best_text) and merged_conf >= best_conf * 0.85:
                    return merged, merged_conf
                return best_text, best_conf

        return self._read_single(enhanced)
