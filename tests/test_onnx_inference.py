"""ONNX export, validation and GPU inference tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from src import benchmark, export_onnx, inference, utils


def _build_minimal_synthetic_yolo_onnx(
    path: Path,
    opset: int = 12,
    dynamic_batch: bool = False,
    out_channels: int = 84,
) -> None:
    """Create a tiny valid ONNX graph matching `(1, 3, 640, 640) -> (1, out_channels, 8400)`."""
    batch_dim: int | str = "batch" if dynamic_batch else 1
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch_dim, 3, 640, 640])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [batch_dim, out_channels, 8400])

    zero_const = helper.make_tensor(
        "const_out",
        TensorProto.FLOAT,
        [1, out_channels, 8400],
        np.zeros((1, out_channels, 8400), dtype=np.float32).flatten().tolist(),
    )
    # Reduce input to a tiny scalar zero contribution so graph connects input -> output cleanly
    red = helper.make_node("ReduceMean", inputs=["images"], outputs=["inp_mean"], keepdims=1)
    mul_zero = helper.make_tensor("zero_scale", TensorProto.FLOAT, [1], [0.0])
    scaled = helper.make_node("Mul", inputs=["inp_mean", "zero_scale"], outputs=["zero_term"])
    reshaped_shape = helper.make_tensor("target_shape", TensorProto.INT64, [3], [1, 1, 1])
    reshaped = helper.make_node("Reshape", inputs=["zero_term", "target_shape"], outputs=["zero_3d"])
    add = helper.make_node("Add", inputs=["zero_3d", "const_out"], outputs=["output0"])

    graph = helper.make_graph(
        nodes=[red, scaled, reshaped, add],
        name="SyntheticYoloContractCheck",
        inputs=[inp],
        outputs=[out],
        initializer=[zero_const, mul_zero, reshaped_shape],
    )
    model = helper.make_model(
        graph,
        producer_name="test_onnx_inference",
        ir_version=8,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    onnx.save(model, str(path))


# ============================================================================
# CPU Unit Tests
# ============================================================================


@pytest.mark.cpu
def test_export_onnx_cli_help_and_invalid_args(capsys: pytest.CaptureFixture[str]) -> None:
    """export_onnx CLI must expose --help and reject unsupported opset/batch configurations."""
    with pytest.raises(SystemExit) as exc_info:
        export_onnx.build_arg_parser().parse_args(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--opset" in captured.out
    assert "--validate-only" in captured.out

    assert export_onnx.main(["--batch-size", "4"]) == 2
    assert export_onnx.main(["--opset", "11"]) == 2


@pytest.mark.cpu
def test_onnx_structural_validator_valid_and_invalid_files(tmp_path: Path) -> None:
    """Structural validator must pass valid static Opset-12 models and reject corrupt/dynamic ones."""
    valid_onnx = tmp_path / "valid_static.onnx"
    _build_minimal_synthetic_yolo_onnx(valid_onnx, opset=12, dynamic_batch=False, out_channels=84)
    report = export_onnx.validate_onnx_model(valid_onnx)
    assert report["primary_opset"] == 12
    assert report["input"]["shape"] == [1, 3, 640, 640]
    assert report["output"]["shape"] == [1, 84, 8400]
    assert report["static_shape_consistent"] is True

    # Missing file
    with pytest.raises(FileNotFoundError):
        export_onnx.validate_onnx_model(tmp_path / "does_not_exist.onnx")

    # Truncated / corrupt file
    corrupt_onnx = tmp_path / "corrupt.onnx"
    corrupt_onnx.write_bytes(b"corrupt_protobuf_bytes" * 100)
    with pytest.raises(ValueError, match="structural check failed"):
        export_onnx.validate_onnx_model(corrupt_onnx)

    # Dynamic batch rejected
    dyn_onnx = tmp_path / "dynamic_batch.onnx"
    _build_minimal_synthetic_yolo_onnx(dyn_onnx, opset=12, dynamic_batch=True, out_channels=84)
    with pytest.raises(ValueError, match="Dynamic dimensions detected"):
        export_onnx.validate_onnx_model(dyn_onnx)

    # Wrong channel count rejected
    bad_ch_onnx = tmp_path / "wrong_channels.onnx"
    _build_minimal_synthetic_yolo_onnx(bad_ch_onnx, opset=12, dynamic_batch=False, out_channels=85)
    with pytest.raises(ValueError, match="Output tensor shape mismatch"):
        export_onnx.validate_onnx_model(bad_ch_onnx)


@pytest.mark.cpu
def test_class_aware_detection_matching_order_independence() -> None:
    """Class-aware detection matching must pair same-class boxes regardless of list order."""
    ref = [
        inference.Detection(bbox_xyxy=[10.0, 10.0, 100.0, 100.0], confidence=0.80, class_id=0, class_name="person"),
        inference.Detection(bbox_xyxy=[200.0, 200.0, 300.0, 300.0], confidence=0.799, class_id=0, class_name="person"),
        inference.Detection(bbox_xyxy=[10.0, 10.0, 100.0, 100.0], confidence=0.92, class_id=2, class_name="car"),
    ]
    # Reversed order with tiny sub-pixel / confidence perturbation
    cand = [
        inference.Detection(bbox_xyxy=[200.1, 200.0, 300.0, 300.1], confidence=0.801, class_id=0, class_name="person"),
        inference.Detection(bbox_xyxy=[10.0, 10.0, 100.0, 100.0], confidence=0.9199, class_id=2, class_name="car"),
        inference.Detection(bbox_xyxy=[10.0, 10.1, 99.9, 100.0], confidence=0.798, class_id=0, class_name="person"),
    ]
    res = inference.match_detections_class_aware(ref, cand, iou_match_threshold=0.50)
    assert res["count_equal"] is True
    assert res["class_multiset_equal"] is True
    assert res["matched_count"] == 3
    assert res["unmatched_reference"] == []
    assert res["unmatched_candidate"] == []
    assert all(p["iou"] > 0.99 for p in res["matched_pairs"])

    # Different class at identical box must NOT match
    mismatch_cls = [
        inference.Detection(bbox_xyxy=[10.0, 10.0, 100.0, 100.0], confidence=0.90, class_id=5, class_name="bus")
    ]
    res_diff = inference.match_detections_class_aware([ref[0]], mismatch_cls)
    assert res_diff["matched_count"] == 0
    assert len(res_diff["unmatched_reference"]) == 1
    assert len(res_diff["unmatched_candidate"]) == 1


@pytest.mark.cpu
def test_relative_change_and_speedup_calculations() -> None:
    """Benchmark speedup and regression math must report both improvements and increases honestly."""
    imp = benchmark.compute_relative_change(25.0, 20.0)
    assert imp["delta"] == pytest.approx(-5.0)
    assert imp["percent_change"] == pytest.approx(-20.0)
    assert imp["speedup_ratio"] == pytest.approx(1.25)

    reg = benchmark.compute_relative_change(6.25, 12.50)
    assert reg["delta"] == pytest.approx(6.25)
    assert reg["percent_change"] == pytest.approx(100.0)
    assert reg["speedup_ratio"] == pytest.approx(0.5)


@pytest.mark.cpu
def test_run_pipeline_bat_stage_routing() -> None:
    """The launcher must accept available stages and reject unknown stages with exit code 2."""
    for st in ("baseline", "export", "onnx", "tensorrt", "benchmark", "all"):
        assert benchmark.validate_stage_selection(st) == st

    with pytest.raises(ValueError, match="Unknown pipeline stage"):
        benchmark.validate_stage_selection("unsupported")

    bat_path = utils.get_repo_root() / "run_pipeline.bat"
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--stage", "unsupported"],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 2
    assert "Unknown pipeline stage" in (proc.stdout + proc.stderr)


# ============================================================================
# GPU Integration Tests (NVIDIA Quadro P1000, Compute Capability 6.1)
# ============================================================================


@pytest.mark.gpu
def test_yolov8n_onnx_export_checksum_preservation_and_reuse() -> None:
    """Exported yolov8n.onnx must pass full validation, preserve yolov8n.pt SHA-256, and reuse cleanly."""
    pt_info = inference.ensure_yolov8n_weights()
    pt_path = Path(pt_info["weights_path"])
    pt_sha_before = utils.compute_sha256(pt_path)

    rec1 = export_onnx.export_yolov8n_to_onnx(weights_path=pt_path, force=False)
    onnx_path = Path(rec1["onnx_path"])
    assert onnx_path.is_file()
    assert utils.compute_sha256(pt_path) == pt_sha_before

    sv = rec1["structural_validation"]
    assert sv["primary_opset"] == 12
    assert sv["input"]["name"] == "images" and sv["input"]["shape"] == [1, 3, 640, 640]
    assert sv["output"]["name"] == "output0" and sv["output"]["shape"] == [1, 84, 8400]
    assert sv["static_shape_consistent"] is True
    assert sv["embedded_nms_present"] is False
    assert sv["tensorrt_8_6_parser_ready"] is True

    onnx_sha_1 = utils.compute_sha256(onnx_path)
    rec2 = export_onnx.export_yolov8n_to_onnx(weights_path=pt_path, force=False)
    assert rec2["reused_existing"] is True
    assert utils.compute_sha256(onnx_path) == onnx_sha_1


@pytest.mark.gpu
def test_onnx_worker_strict_pytorch_absence_iobinding_and_cleanup() -> None:
    """ONNX Runtime worker must execute on CUDA with IOBinding, clean up buffers, and never import PyTorch."""
    export_onnx.export_yolov8n_to_onnx(force=False)
    code = (
        "import sys, json, numpy as np; "
        "from pathlib import Path; "
        "from src import inference; "
        "assert 'torch' not in sys.modules and 'torchvision' not in sys.modules; "
        "b = inference.OnnxRuntimeBackend(Path('models/yolov8n.onnx'), device='cuda:0', execution_mode='iobinding'); "
        "b.load(); "
        "ptr_in_1, ptr_out_1 = b._d_input, b._d_output; "
        "dup_err = False\n"
        "try:\n"
        "    b.load()\n"
        "except RuntimeError:\n"
        "    dup_err = True\n"
        "assert dup_err, 'Double load() did not raise RuntimeError'; "
        "x = np.random.RandomState(42).rand(1, 3, 640, 640).astype(np.float32); "
        "y1 = b.infer_raw(x, copy_output=True); "
        "y2 = b.infer_raw(x, copy_output=True); "
        "assert b._d_input == ptr_in_1 and b._d_output == ptr_out_1, 'GPU buffers were not reused'; "
        "assert y1.shape == (1, 84, 8400) and np.allclose(y1, y2, rtol=1e-6, atol=1e-6); "
        "prof = b.profile_gpu_execution(x); "
        "assert prof['passed'] and prof['cuda_executed_nodes_count'] > 0; "
        "assert prof['unintended_cpu_compute_fallback_nodes'] == []; "
        "b.close(); "
        "assert b._d_input is None and b._d_output is None and b._h_input_ptr is None and b.session is None; "
        "assert 'torch' not in sys.modules and 'torchvision' not in sys.modules; "
        "print(json.dumps(prof))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated ONNX worker failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.gpu
def test_onnx_vs_pytorch_numerical_and_detection_consistency() -> None:
    """Isolated ONNX Runtime GPU outputs must match PyTorch FP32 baseline across consecutive images."""
    rec = export_onnx.export_yolov8n_to_onnx(force=False)
    ds = inference.ensure_coco128_dataset()
    samples_dir = Path(ds["samples_dir"])
    sample_imgs = [p for p in sorted(samples_dir.glob("*.jpg"))]
    coco_imgs = inference.collect_image_paths(Path(ds["images_dir"]))[:15]
    eval_imgs = sample_imgs + coco_imgs

    report = benchmark.run_isolated_numerical_validation(
        pt_weights=Path(rec["source_checkpoint_path"]),
        onnx_weights=Path(rec["onnx_path"]),
        image_paths=eval_imgs,
        device="cuda:0",
        imgsz=640,
    )
    assert report["onnx_worker_pytorch_absent"] is True
    assert report["iobinding_vs_standard_max_abs_diff"] == 0.0
    assert report["raw_tensor_metrics"]["max_abs_error"] < 1e-2
    assert report["raw_tensor_metrics"]["mean_abs_error"] < 1e-4
    assert report["detection_consistency"]["matched_box_iou_min"] >= 0.99


@pytest.mark.gpu
def test_run_pipeline_bat_onnx_stage_with_spaced_source(tmp_path: Path) -> None:
    """The ONNX stage must accept paths with spaces and generate reports and charts."""
    ds = inference.ensure_coco128_dataset()
    imgs = inference.collect_image_paths(Path(ds["images_dir"]))[:2]

    spaced_src = tmp_path / "ONNX Spaced Images"
    spaced_out = tmp_path / "ONNX Spaced Results"
    spaced_src.mkdir(parents=True)
    for p in imgs:
        shutil.copy2(p, spaced_src / p.name)

    bat_path = utils.get_repo_root() / "run_pipeline.bat"
    proc = subprocess.run(
        [
            "cmd.exe",
            "/c",
            str(bat_path),
            "--stage",
            "onnx",
            "--source",
            str(spaced_src),
            "--warmup",
            "2",
            "--iterations",
            "3",
            "--repeats",
            "1",
            "--sample-count",
            "2",
            "--results-dir",
            str(spaced_out),
        ],
        cwd=str(utils.get_repo_root()),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"run_pipeline.bat --stage onnx failed:\n{proc.stdout}\n{proc.stderr}"

    run_dirs = [p for p in spaced_out.iterdir() if p.is_dir() and p.name.startswith("run_")]
    assert len(run_dirs) == 1
    rd = run_dirs[0]

    expected_files = (
        "benchmark.csv",
        "benchmark.json",
        "comparison.csv",
        "comparison.json",
        "predictions.json",
        "numerical_validation.json",
        "environment.json",
        "summary.md",
        "run.log",
    )
    for fname in expected_files:
        assert (rd / fname).is_file(), f"Missing ONNX output file: {fname}"

    expected_charts = (
        "latency_comparison.png",
        "fps_comparison.png",
        "gpu_memory_comparison.png",
        "host_ram_comparison.png",
        "model_size_comparison.png",
    )
    for cname in expected_charts:
        assert (rd / "charts" / cname).is_file(), f"Missing chart: {cname}"
