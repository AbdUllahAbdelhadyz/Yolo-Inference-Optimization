"""Local engine integrity, native CUDA execution and YOLOv8n parity tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src import benchmark, build_tensorrt as builder, inference, utils


@pytest.mark.cpu
def test_tensorrt_cli_contract(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject invalid options before loading a backend or downloading artifacts."""
    with pytest.raises(SystemExit) as exc:
        builder.main(["--help"])
    assert exc.value.code == 0
    assert "--rebuild-engine" in capsys.readouterr().out
    assert inference.main(["--backend", "tensorrt", "--weights", "external.engine"]) == 2
    assert benchmark.main(["--stage", "tensorrt", "--batch-size", "2"]) == 2
    assert benchmark.main(["--stage", "tensorrt", "--conf", "0"]) == 2
    assert benchmark.main(["--stage", "onnx", "--rebuild-engine"]) == 2


@pytest.mark.cpu
def test_tensorrt_rejects_unsupported_inputs() -> None:
    """Prevent accidental CPU fallback, implicit precision changes or dynamic shapes."""
    with pytest.raises(ValueError, match="cuda:0"):
        inference.TensorRTBackend(device="cpu")
    with pytest.raises(ValueError, match="fp32"):
        inference.TensorRTBackend(precision="fp16")
    with pytest.raises(ValueError, match="640"):
        inference.TensorRTBackend(input_size=(320, 320))
    unloaded = inference.TensorRTBackend()
    with pytest.raises(RuntimeError, match="load"):
        unloaded.forward_raw()
    with pytest.raises(RuntimeError, match="load"):
        unloaded.device_to_host()


@pytest.mark.cpu
def test_verify_local_engine_before_deserialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A matching sidecar alone cannot authorize a copied, stale or damaged plan."""
    for key in ("ENGINE", "METADATA", "RECEIPT"):
        monkeypatch.setattr(builder, key, tmp_path / key)
    plan = b"test fixture"
    spec = {"gpu": "Quadro P1000", "source_onnx_sha256": "original"}
    record = {
        "engine_sha256": hashlib.sha256(plan).hexdigest(),
        "size_bytes": len(plan),
        "configuration": spec,
    }
    builder.ENGINE.write_bytes(plan)
    builder.METADATA.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt missing"):
        builder.verified_engine(spec)
    builder.RECEIPT.write_text(utils.compute_sha256(builder.METADATA), encoding="ascii")
    assert builder.verified_engine(spec) == (plan, record)
    for field in spec:
        with pytest.raises(ValueError, match="Stale"):
            builder.verified_engine({**spec, field: "changed"})
    builder.ENGINE.write_bytes(plan[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        builder.verified_engine(spec)
    builder.ENGINE.write_bytes(plan[::-1])
    with pytest.raises(ValueError, match="checksum"):
        builder.verified_engine(spec)
    builder.METADATA.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Untrusted"):
        builder.verified_engine(spec)


@pytest.mark.cpu
def test_tensorrt_cuda_error_propagation() -> None:
    """A failed CUDA allocation must stop inference and identify the failing call."""
    def allocation() -> tuple[int, int]:
        return 2, 0

    with pytest.raises(RuntimeError, match="allocation failed"):
        builder.cuda_call(allocation)


@pytest.mark.gpu
def test_tensorrt_pipeline_with_spaces_and_pytorch_parity(tmp_path: Path) -> None:
    """Validate the real batch route, isolated native inference and saved predictions."""
    source = tmp_path / "Input Images"
    source.mkdir()
    samples = Path(inference.ensure_coco128_dataset()["samples_dir"])
    for name in ("bus.jpg", "zidane.jpg"):
        (source / name).write_bytes((samples / name).read_bytes())
    out = tmp_path / "TensorRT Results"
    root = utils.get_repo_root()
    proc = subprocess.run(
        ["cmd.exe", "/c", str(root / "run_pipeline.bat"), "--stage", "tensorrt",
         "--source", str(source), "--results-dir", str(out)],
        cwd=root, text=True, capture_output=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    run, = out.glob("run_*")
    report = json.loads((run / "numerical_validation.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["tensorrt_worker_pytorch_absent"]
    assert report["images_evaluated"] == 2
    assert report["detection_consistency"]["total_matched_pairs"] > 0
    assert report["detection_consistency"]["matched_box_iou_min"] >= 0.99
    assert len(list((run / "inference_samples").glob("*.jpg"))) == 2
    for name in ("environment.json", "predictions.json", "run.log", "summary.md"):
        assert (run / name).stat().st_size > 0


@pytest.mark.gpu
def test_tensorrt_reuse_stream_and_cleanup() -> None:
    """Check the native runtime in a fresh interpreter without PyTorch or ORT."""
    code = """
import sys
from pathlib import Path
import numpy as np
from src import build_tensorrt as builder, inference

stamp = builder.ENGINE.stat().st_mtime_ns if builder.ENGINE.exists() else None
record = builder.build_engine()
if stamp is not None:
    assert builder.ENGINE.stat().st_mtime_ns == stamp
assert record["configuration"]["precision"] == "fp32"
backend = inference.TensorRTBackend()
try:
    assert backend.load() > 0
    pointers = dict(backend._device)
    host_ptrs = [buf.ctypes.data for buf in backend._host.values()]
    image = Path("data/samples/bus.jpg")
    _, boxes, first = backend.predict_image(image)
    assert {"bus", "person"} <= {box.class_name for box in boxes}
    assert first.dtype == np.float32 and first.shape == (1, 84, 8400)
    _, _, other = backend.predict_image(Path("data/samples/zidane.jpg"))
    assert not np.array_equal(first, other)
    _, _, repeated = backend.predict_image(image)
    np.testing.assert_array_equal(first, repeated)
    assert pointers == backend._device
    assert host_ptrs == [buf.ctypes.data for buf in backend._host.values()]
    assert "torch" not in sys.modules and "onnxruntime" not in sys.modules
finally:
    backend.close()
    backend.close()
assert not backend._host and not backend._device
assert backend.context is None and backend.engine is None and backend._stream is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=utils.get_repo_root(),
        text=True, capture_output=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
