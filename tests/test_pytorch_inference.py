"""Shared image processing and PyTorch baseline inference tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import benchmark, inference, utils


# ============================================================================
# CPU Unit Tests (Backend-independent preprocessing, postprocessing, CLI, metrics)
# ============================================================================


@pytest.mark.cpu
def test_shared_preprocess_and_postprocess_do_not_import_torch() -> None:
    """Shared preprocessing and postprocessing must execute without importing PyTorch."""
    code = (
        "import sys, numpy as np; "
        "from src import inference; "
        "img = np.full((360, 640, 3), 128, dtype=np.uint8); "
        "tensor, meta = inference.preprocess_array(img); "
        "raw = np.zeros((1, 84, 8400), dtype=np.float32); "
        "dets = inference.postprocess_predictions(raw, meta); "
        "assert tensor.shape == (1, 3, 640, 640); "
        "assert dets == []; "
        "assert 'torch' not in sys.modules, 'torch was unexpectedly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr or proc.stdout}"


@pytest.mark.cpu
def test_image_loading_and_validation_with_spaces(tmp_path: Path) -> None:
    """Image loader must decode valid images in spaced paths and reject invalid files."""
    spaced_dir = tmp_path / "Input Folder With Spaces"
    spaced_dir.mkdir(parents=True)

    valid_img = np.zeros((120, 200, 3), dtype=np.uint8)
    valid_img[:, :, 2] = 255  # Pure red in BGR
    valid_path = spaced_dir / "valid sample.jpg"
    inference.save_image_bgr(valid_img, valid_path)

    collected = inference.collect_image_paths(spaced_dir)
    assert collected == [valid_path.resolve()]

    loaded = inference.load_image_bgr(valid_path)
    assert loaded.shape == (120, 200, 3)
    assert loaded.dtype == np.uint8

    empty_path = spaced_dir / "empty.jpg"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        inference.load_image_bgr(empty_path)

    corrupt_path = spaced_dir / "corrupt.png"
    corrupt_path.write_bytes(b"not_an_image_payload")
    with pytest.raises(ValueError, match="failed to decode"):
        inference.load_image_bgr(corrupt_path)

    unsupported_path = spaced_dir / "notes.txt"
    unsupported_path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image extension"):
        inference.collect_image_paths(unsupported_path)

    with pytest.raises(FileNotFoundError):
        inference.load_image_bgr(spaced_dir / "missing.jpg")

    # Missing explicit --weights must return CLI code 2 without downloading/exporting into spaced_dir
    assert inference.main(["--backend", "pytorch", "--weights", str(spaced_dir / "missing.pt"), "--source", str(valid_path)]) == 2
    assert not (spaced_dir / "yolov8n.pt").exists()
    assert inference.main(["--backend", "onnx", "--weights", str(spaced_dir / "missing.onnx"), "--source", str(valid_path)]) == 2
    assert not (spaced_dir / "missing.onnx").exists()


@pytest.mark.cpu
@pytest.mark.parametrize(
    "orig_shape",
    [
        (360, 640, 3),  # Landscape 16:9
        (640, 480, 3),  # Portrait 3:4
        (333, 501, 3),  # Odd dimensions testing 0.5-pixel border rounding
        (640, 640, 3),  # Already square target resolution
    ],
)
def test_letterbox_resizing_and_padding_geometry(orig_shape: tuple[int, int, int]) -> None:
    """Letterbox resizing must produce exact 640x640 output and record accurate padding."""
    img = np.full(orig_shape, 200, dtype=np.uint8)
    padded, meta = inference.letterbox_image(img, target_size=(640, 640))

    assert padded.shape == (640, 640, 3)
    assert meta.pad_top + meta.unpad_height + meta.pad_bottom == 640
    assert meta.pad_left + meta.unpad_width + meta.pad_right == 640
    assert meta.scale_ratio == pytest.approx(min(640 / orig_shape[0], 640 / orig_shape[1]))

    if meta.pad_top > 0:
        assert tuple(int(v) for v in padded[0, 320]) == (114, 114, 114)
    if meta.pad_left > 0:
        assert tuple(int(v) for v in padded[320, 0]) == (114, 114, 114)


@pytest.mark.cpu
def test_preprocess_normalization_rgb_order_and_shape() -> None:
    """Preprocessing must output contiguous (1, 3, 640, 640) RGB float32 in [0, 1]."""
    img_bgr = np.zeros((640, 640, 3), dtype=np.uint8)
    img_bgr[:, :, 0] = 0    # Blue = 0
    img_bgr[:, :, 1] = 102  # Green = 102 -> 0.4
    img_bgr[:, :, 2] = 255  # Red = 255 -> 1.0

    tensor, meta = inference.preprocess_array(img_bgr, target_size=(640, 640))
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    # Verify BGR -> RGB channel conversion
    assert float(tensor[0, 0, 100, 100]) == pytest.approx(1.0, abs=1e-6)
    assert float(tensor[0, 1, 100, 100]) == pytest.approx(102.0 / 255.0, abs=1e-6)
    assert float(tensor[0, 2, 100, 100]) == pytest.approx(0.0, abs=1e-6)
    assert meta.scale_ratio == pytest.approx(1.0)


@pytest.mark.cpu
def test_bounding_box_coordinate_restoration_and_clipping() -> None:
    """Boxes in 640x640 letterbox coordinates must restore and clip accurately to original image size."""
    orig_img = np.zeros((480, 800, 3), dtype=np.uint8)
    _, meta = inference.letterbox_image(orig_img, target_size=(640, 640))
    # scale_ratio = 640 / 800 = 0.8; unpad = (640, 384); pad_left = 0, pad_top = 48
    orig_box = np.array([100.0, 50.0, 400.0, 300.0], dtype=np.float32)
    lb_box = np.array(
        [
            orig_box[0] * meta.scale_ratio + meta.pad_left,
            orig_box[1] * meta.scale_ratio + meta.pad_top,
            orig_box[2] * meta.scale_ratio + meta.pad_left,
            orig_box[3] * meta.scale_ratio + meta.pad_top,
        ],
        dtype=np.float32,
    )
    out_of_bounds_lb = np.array([[-50.0, -20.0, 900.0, 900.0]], dtype=np.float32)

    restored = inference.restore_and_clip_boxes(np.vstack([lb_box, out_of_bounds_lb]), meta)
    np.testing.assert_allclose(restored[0], orig_box, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(restored[1], np.array([0.0, 0.0, 800.0, 480.0], dtype=np.float32))


@pytest.mark.cpu
def test_postprocessing_empty_filtering_and_class_aware_nms() -> None:
    """Postprocessing must handle empty outputs, confidence filtering, and class-aware NMS."""
    _, meta = inference.letterbox_image(np.zeros((640, 640, 3), dtype=np.uint8), target_size=(640, 640))

    # 1. Empty detections when all class scores <= conf_threshold
    empty_raw = np.zeros((1, 84, 8400), dtype=np.float32)
    empty_raw[0, 4:, :] = 0.10
    assert inference.postprocess_predictions(empty_raw, meta, conf_threshold=0.25) == []

    # 2. Overlapping same-class boxes suppressed; overlapping different-class box preserved
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    # Anchor 0: class 0 ("person") conf 0.90 at (cx=200, cy=200, w=100, h=100)
    raw[0, :4, 0] = [200.0, 200.0, 100.0, 100.0]
    raw[0, 4 + 0, 0] = 0.90
    # Anchor 1: class 0 ("person") conf 0.65 heavily overlapping Anchor 0 -> must be suppressed
    raw[0, :4, 1] = [202.0, 202.0, 100.0, 100.0]
    raw[0, 4 + 0, 1] = 0.65
    # Anchor 2: class 2 ("car") conf 0.80 at the exact same location -> different class, must be KEPT
    raw[0, :4, 2] = [200.0, 200.0, 100.0, 100.0]
    raw[0, 4 + 2, 2] = 0.80
    # Anchor 3: below threshold conf 0.20 -> must be filtered
    raw[0, :4, 3] = [500.0, 500.0, 60.0, 60.0]
    raw[0, 4 + 5, 3] = 0.20

    dets = inference.postprocess_predictions(raw, meta, conf_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 2
    assert dets[0].class_name == "person" and dets[0].confidence == pytest.approx(0.90, abs=1e-5)
    assert dets[1].class_name == "car" and dets[1].confidence == pytest.approx(0.80, abs=1e-5)
    assert dets[0].bbox_xyxy == pytest.approx([150.0, 150.0, 250.0, 250.0], abs=1e-3)


@pytest.mark.cpu
def test_raw_output_and_threshold_error_handling() -> None:
    """Invalid raw tensor shapes, NaNs, and out-of-range thresholds must raise ValueError."""
    _, meta = inference.letterbox_image(np.zeros((640, 640, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="3D"):
        inference.validate_raw_output(np.zeros((84, 8400), dtype=np.float32))
    with pytest.raises(ValueError, match="channels"):
        inference.validate_raw_output(np.zeros((1, 85, 8400), dtype=np.float32))

    nan_raw = np.zeros((1, 84, 8400), dtype=np.float32)
    nan_raw[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        inference.validate_raw_output(nan_raw)

    valid_raw = np.zeros((1, 84, 8400), dtype=np.float32)
    with pytest.raises(ValueError, match="conf_threshold"):
        inference.postprocess_predictions(valid_raw, meta, conf_threshold=0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        inference.postprocess_predictions(valid_raw, meta, iou_threshold=1.5)


@pytest.mark.cpu
def test_benchmark_metric_calculations() -> None:
    """Latency percentile and FPS metric calculations must be exact."""
    samples = [float(i) for i in range(1, 101)]  # 1.0 .. 100.0 ms
    stats = benchmark.compute_latency_stats(samples)
    assert stats["count"] == 100
    assert stats["mean_ms"] == pytest.approx(50.5)
    assert stats["median_ms"] == pytest.approx(50.5)
    assert stats["min_ms"] == pytest.approx(1.0)
    assert stats["max_ms"] == pytest.approx(100.0)
    assert stats["p95_ms"] == pytest.approx(np.percentile(samples, 95), abs=1e-4)
    assert stats["p99_ms"] == pytest.approx(np.percentile(samples, 99), abs=1e-4)

    assert benchmark.compute_fps_from_mean_ms(20.0, batch_size=1) == pytest.approx(50.0)

    with pytest.raises(ValueError):
        benchmark.compute_latency_stats([])
    with pytest.raises(ValueError):
        benchmark.compute_fps_from_mean_ms(0.0)


@pytest.mark.cpu
def test_run_pipeline_bat_cli_validation_and_unimplemented_stages() -> None:
    """run_pipeline.bat must support --help and reject unimplemented stages with exit code 2."""
    bat_path = utils.get_repo_root() / "run_pipeline.bat"
    assert bat_path.is_file()

    help_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--help"],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--stage" in help_proc.stdout

    unimpl_stage = "unsupported"
    unimpl_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--stage", unimpl_stage],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert unimpl_proc.returncode == 2
    assert "Unknown pipeline stage" in (unimpl_proc.stdout + unimpl_proc.stderr)

    results_root = utils.get_repo_root() / "results"
    runs_before = set(results_root.glob("run_*"))

    missing_src_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--stage", "baseline", "--source", "D:\\Nonexistent Dir With Spaces"],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert missing_src_proc.returncode == 2
    assert "does not exist" in (missing_src_proc.stdout + missing_src_proc.stderr)

    missing_onnx_src_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--stage", "onnx", "--source", "D:\\Nonexistent Dir With Spaces"],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert missing_onnx_src_proc.returncode == 2
    assert "does not exist" in (missing_onnx_src_proc.stdout + missing_onnx_src_proc.stderr)

    invalid_iters_proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--stage", "baseline", "--iterations", "0"],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert invalid_iters_proc.returncode == 2
    assert set(results_root.glob("run_*")) == runs_before, "Failed CLI validation leaked an empty run_* directory!"


# ============================================================================
# GPU Integration Tests (PyTorch FP32 Baseline on NVIDIA Quadro P1000)
# ============================================================================


@pytest.mark.gpu
def test_official_model_and_dataset_artifacts_verified() -> None:
    """Verify official yolov8n.pt checkpoint and COCO128 dataset exist with valid metadata."""
    model_info = inference.ensure_yolov8n_weights()
    weights_path = Path(model_info["weights_path"])
    assert weights_path.is_file()
    assert model_info["file_size_bytes"] > 5_000_000
    assert len(model_info["sha256"]) == 64

    ds_info = inference.ensure_coco128_dataset()
    images_dir = Path(ds_info["images_dir"])
    assert images_dir.is_dir()
    assert ds_info["image_count"] >= 128


@pytest.mark.gpu
def test_pytorch_gpu_inference_and_ultralytics_consistency() -> None:
    """Verify PyTorch FP32 GPU inference, checkpoint immutability, and Ultralytics consistency."""
    model_info = inference.ensure_yolov8n_weights()
    ds_info = inference.ensure_coco128_dataset()
    weights_path = Path(model_info["weights_path"])
    sha_before = utils.compute_sha256(weights_path)

    backend = inference.PyTorchBackend(weights_path=weights_path, device="cuda:0", input_size=(640, 640), precision="fp32")
    try:
        load_ms = backend.load()
        assert load_ms > 0.0
        assert backend.device.type == "cuda"

        samples_dir = Path(ds_info["samples_dir"])
        bus_img = samples_dir / "bus.jpg"
        coco_imgs = inference.collect_image_paths(Path(ds_info["images_dir"]))[:4]
        eval_imgs = ([bus_img] if bus_img.is_file() else []) + coco_imgs

        orig_bgr, dets, raw_out = backend.predict_image(eval_imgs[0])
        assert raw_out.shape == (1, 84, 8400)
        assert raw_out.dtype == np.float32
        assert orig_bgr.ndim == 3
        if bus_img.is_file() and eval_imgs[0] == bus_img:
            detected_classes = {d.class_name for d in dets}
            assert "bus" in detected_classes and "person" in detected_classes

        consistency = inference.validate_against_ultralytics(backend, eval_imgs)
        assert consistency["passed"], f"Ultralytics consistency mismatch: {json.dumps(consistency, indent=2)}"
        assert consistency["exact_count_matches"] == len(eval_imgs)
        assert consistency["exact_class_matches"] == len(eval_imgs)
        assert consistency["max_conf_abs_diff"] <= 1e-4
        assert consistency["min_matched_box_iou"] >= 0.999
    finally:
        backend.close()

    sha_after = utils.compute_sha256(weights_path)
    assert sha_after == sha_before, "Pretrained checkpoint on disk was modified!"


@pytest.mark.gpu
def test_run_pipeline_bat_end_to_end_with_spaced_source(tmp_path: Path) -> None:
    """Verify run_pipeline.bat executes baseline stage on a path containing spaces and writes artifacts."""
    ds_info = inference.ensure_coco128_dataset()
    src_images = inference.collect_image_paths(Path(ds_info["images_dir"]))[:2]

    spaced_input = tmp_path / "Custom Source With Spaces"
    spaced_results = tmp_path / "Results With Spaces"
    spaced_input.mkdir(parents=True)
    for img_p in src_images:
        shutil.copy2(img_p, spaced_input / img_p.name)

    bat_path = utils.get_repo_root() / "run_pipeline.bat"
    proc = subprocess.run(
        [
            "cmd.exe",
            "/c",
            str(bat_path),
            "--stage",
            "baseline",
            "--source",
            str(spaced_input),
            "--warmup",
            "2",
            "--iterations",
            "4",
            "--sample-count",
            "2",
            "--results-dir",
            str(spaced_results),
        ],
        cwd=str(utils.get_repo_root()),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"run_pipeline.bat failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    run_dirs = [p for p in spaced_results.iterdir() if p.is_dir() and p.name.startswith("run_")]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    for expected_file in ("benchmark.csv", "benchmark.json", "predictions.json", "environment.json", "summary.md", "run.log"):
        assert (run_dir / expected_file).is_file(), f"Missing output artifact: {expected_file}"

    samples_saved = list((run_dir / "inference_samples").glob("*.jpg"))
    assert len(samples_saved) == 2
