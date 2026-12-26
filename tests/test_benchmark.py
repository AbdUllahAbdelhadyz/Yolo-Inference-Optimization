"""Regression tests for rotation, timing boundaries, comparisons and reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess

import pytest

from src import benchmark, comparison, inference, reports, utils


def worker(kind: str, offset: int = 0) -> dict:
    """Small deterministic measurements for pooling and comparison tests."""
    return {
        "worker_kind": kind,
        "samples_ms": {
            "gpu_inference": [] if kind == "onnx_standard" else [4 + offset, 6 + offset],
            "combined_h2d_compute_d2h": [6 + offset, 8 + offset],
            "end_to_end": [8 + offset, 12 + offset],
            "end_to_end_with_disk_read": [10 + offset, 14 + offset],
        },
        "model_size_bytes": 1048576, "model_load_ms": 100,
        "memory": {
            "process_ram_mb": {"rss_peak_during_benchmark_mb": 200 + offset},
            "device_gpu_vram_mb": {
                "baseline_used_before_load_mb": 600,
                "observed_peak_used_mb": 700 + offset,
                "incremental_peak_delta_mb": 100 + offset,
            },
        },
    }


@pytest.mark.cpu
def test_worker_rotation_balances_position() -> None:
    orders = [comparison.execution_order(i) for i in range(4)]
    for row in orders + list(zip(*orders)):
        assert set(row) == set(inference.BACKENDS)
    assert comparison.execution_order(4) == orders[0]


@pytest.mark.cpu
def test_pooled_samples_and_repeat_variability() -> None:
    result = comparison.aggregate([worker("pytorch"), worker("pytorch", 4)])
    stage = result["latency"]["end_to_end"]
    assert stage["count"] == 4
    assert stage["repeat_means_ms"] == [10, 14]
    assert stage["repeat_mean_std_ms"] == 2
    assert stage["p95_ms"] == pytest.approx(15.4)
    assert result["core_fps"] == pytest.approx(1000 / 12)
    assert result["combined_images_s"] == pytest.approx(1000 / 9)
    assert result["peak_ram_mib"] == 204
    assert result["incremental_vram_mib"] == 102
    with pytest.raises(ValueError):
        comparison.aggregate([worker("pytorch"), worker("tensorrt")])


@pytest.mark.cpu
def test_standard_combined_time_is_never_forward_time() -> None:
    result = comparison.aggregate([worker("onnx_standard")])
    assert result["forward_images_s"] is None
    assert "gpu_inference" not in result["latency"]
    assert result["combined_images_s"] == pytest.approx(1000 / 7)


@pytest.mark.cpu
def test_report_artifacts_and_signed_changes(tmp_path: Path) -> None:
    """Check CSV and JSON agree, including regression signs and missing forward timing."""
    results = {kind: comparison.aggregate([worker(kind, 2 if kind == "pytorch" else 0)])
               for kind in inference.BACKENDS}
    scores = {
        "dataset": "Fixture", "images": 2,
        "backends": {k: {metric: 0.4 if k == "tensorrt" else 0.5 for metric in reports.METRICS}
                     for k in inference.BACKENDS},
    }
    files = {
        "benchmark": {"configuration": {"repeats": 1, "warmup": 0, "iterations": 2,
                                         "confidence": 0.25, "iou": 0.45}},
        "profiling_summary": {"layer_count": 1, "layers": [{"name": "conv", "averageMs": 0.5}]},
        "environment": {"gpu": {"name": "Fixture GPU", "driver_version": "test"}},
    }
    for name, data in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    reports.write_reports(tmp_path, results, scores)
    changes = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert changes[0]["forward_speedup"] is None
    assert changes[2]["map50_95_delta_pp"] == pytest.approx(-10)
    assert changes[2]["core_speedup"] == pytest.approx(1.2)
    assert changes[3]["reference"] == "onnx_iobinding" and changes[3]["candidate"] == "tensorrt"
    with (tmp_path / "benchmark.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["gpu_inference_mean_ms"] == ""
    assert len(list((tmp_path / "charts").glob("*.png"))) == 9
    assert (tmp_path / "summary.md").is_file()
    from matplotlib import pyplot as plt

    assert not plt.get_fignums()


@pytest.mark.cpu
@pytest.mark.parametrize("stage", ["benchmark", "all"])
def test_batch_rejects_short_comparisons(stage: str) -> None:
    root = utils.get_repo_root()
    proc = subprocess.run(
        ["cmd.exe", "/c", str(root / "run_pipeline.bat"), "--stage", stage, "--repeats", "2"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 2
    assert "at least 3 repeats" in proc.stdout + proc.stderr


@pytest.mark.gpu
def test_tensorrt_timing_worker_reuses_engine_and_releases_files() -> None:
    root = utils.get_repo_root()
    engine = root / "models" / "yolov8n.engine"
    benchmark.prepare_models(False, utils.configure_logging())
    before = (engine.stat().st_mtime_ns, utils.compute_sha256(engine))
    cache = root / ".venv" / "cache"
    temp_before = set(cache.glob("bench_worker_*"))
    image = Path(inference.ensure_coco128_dataset()["samples_dir"]) / "bus.jpg"
    result = benchmark._spawn_benchmark_subprocess({
        "worker_kind": "tensorrt", "model_path": str(engine), "image_paths": [str(image)],
        "device": "cuda:0", "imgsz": 640, "conf_threshold": 0.25, "iou_threshold": 0.45,
        "max_detections": 300, "warmup_iterations": 2, "measured_iterations": 3, "repeats": 1,
    })
    assert (engine.stat().st_mtime_ns, utils.compute_sha256(engine)) == before
    assert set(cache.glob("bench_worker_*")) == temp_before
    assert result["pytorch_imported_in_worker"] is False
    assert result["telemetry_samples"][0]["compute_capability"] == "6.1"
    sample = result["samples_ms"]
    for i, combined in enumerate(sample["combined_h2d_compute_d2h"]):
        assert combined == pytest.approx(sum(sample[s][i] for s in (
            "host_to_device", "gpu_inference", "device_to_host",
        )))
        assert sample["end_to_end"][i] <= sample["end_to_end_with_disk_read"][i]
