"""Unit tests for OCR model selection, layer-load auditing, ablations & PR threshold choice."""

from __future__ import annotations

import pytest

from eval.ocr_experiments import (
    OCRRunResult,
    choose_lock_threshold_from_pr,
    evaluate_preprocessing_ablation,
    parse_loaded_layers_log,
    select_ocr_model,
)


def test_parse_loaded_layers_log_detects_head_reset() -> None:
    log = (
        "[INFO] load pretrain successful from /kaggle/working/pretrained/PP-OCRv5.pdparams\n"
        "[WARN] Shape does not match for head.ctc_head.fc.weight: skipped\n"
        "[WARN] Shape does not match for head.ctc_head.fc.bias: skipped\n"
    )
    audit = parse_loaded_layers_log(log)
    assert audit["loaded_ok"] is True
    assert audit["skipped_count"] == 2
    assert audit["head_reset_detected"] is True


def test_select_ocr_model_uses_accuracy_and_latency() -> None:
    runs = [
        OCRRunResult("PP-OCRv5_mobile_rec", 0.78, 0.06, cpu_ms=25.0, gpu_ms=5.0),
        OCRRunResult("en_PP-OCRv5_mobile_rec", 0.84, 0.04, cpu_ms=22.0, gpu_ms=4.5),
        OCRRunResult("PP-OCRv6_small_rec", 0.85, 0.04, cpu_ms=95.0, gpu_ms=9.0),  # too slow on CPU
    ]
    best_cpu = select_ocr_model(runs, use_gpu=False, max_latency_ms=50.0)
    assert best_cpu is not None and best_cpu.model_name == "en_PP-OCRv5_mobile_rec"

    best_gpu = select_ocr_model(runs, use_gpu=True, max_latency_ms=20.0)
    assert best_gpu is not None and best_gpu.model_name == "en_PP-OCRv5_mobile_rec"


def test_preprocessing_ablation_keeps_only_helpful_steps() -> None:
    res = evaluate_preprocessing_ablation(
        baseline_val_acc=0.820,
        variant_accs={
            "denoise": 0.815,
            "clahe": 0.834,
            "sharpen": 0.821,  # below min_gain=0.002
        },
        min_gain=0.002,
    )
    assert res["kept"] == ["clahe"]
    assert res["dropped"] == ["denoise", "sharpen"]


def test_choose_lock_threshold_targets_precision_95() -> None:
    confs = [0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]
    # First 19 correct -> at th=0.25 precision = 19/19=1.0; at th=0.20 precision=19/20=0.95!
    correct = [True] * 19 + [False]
    res = choose_lock_threshold_from_pr(confs, correct, target_precision=0.95)
    assert res["target_met"] is True
    assert res["precision"] >= 0.95
    assert res["recall"] == pytest.approx(1.0)
    assert res["threshold"] == pytest.approx(0.20)
