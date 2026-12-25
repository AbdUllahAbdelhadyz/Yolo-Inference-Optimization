"""Build and verify the local YOLOv8n FP32 engine for the Quadro P1000."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any

from src import export_onnx, utils

MODELS = utils.get_repo_root() / "models"
ONNX = MODELS / "yolov8n.onnx"
ENGINE = MODELS / "yolov8n.engine"
METADATA = MODELS / "yolov8n_engine_metadata.json"
# Trust the local environment independently of any files copied into models/.
RECEIPT = Path(sys.prefix) / "cache" / "yolov8n_engine.sha256"
CHECKPOINT_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
WORKSPACE_MIB = 512
REBUILD = "Run run_pipeline.bat --stage tensorrt --rebuild-engine on the target GPU."


def cuda_call(function: Any, *args: Any) -> Any:
    """Check cuda-python status codes and return the result of a CUDA call."""
    status, *values = function(*args)
    if int(status):
        raise RuntimeError(
            f"{function.__name__} failed ({status}). Check CUDA 11.8 and free GPU memory."
        )
    if len(values) == 1:
        return values[0]
    return values


def runtime_environment() -> tuple[Any, Any, dict[str, Any]]:
    """Initialize GPU 0 and collect compatibility fields without loading PyTorch."""
    utils.register_process_dll_directories()
    try:
        import tensorrt as trt
        from cuda.bindings import runtime as cuda
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"TensorRT or CUDA DLL load failed. Check setup.bat. {exc}") from exc

    cuda_call(cuda.cudaSetDevice, 0)
    gpu = utils.query_nvidia_smi()
    runtime = cuda_call(cuda.cudaRuntimeGetVersion)
    if (not gpu or gpu["index"] != 0 or "Quadro P1000" not in gpu["name"]
            or gpu["compute_capability"] != "6.1"):
        raise RuntimeError("Expected GPU 0 with compute capability 6.1. Check nvidia-smi.")
    if trt.__version__ != "8.6.1" or runtime != 11080:
        raise RuntimeError("Restore TensorRT 8.6.1 and CUDA Runtime 11.8 using setup.bat.")
    return trt, cuda, {
        "gpu": gpu["name"],
        "compute_capability": gpu["compute_capability"],
        "driver_version": gpu["driver_version"],
        "cuda_runtime": runtime,
        "cuda_driver_api": cuda_call(cuda.cudaDriverGetVersion),
        "tensorrt_version": trt.__version__,
    }


def engine_spec(environment: dict[str, Any]) -> dict[str, Any]:
    """Bind the local plan to the verified checkpoint, export and runtime."""
    pt = ONNX.with_suffix(".pt")
    sidecar = ONNX.with_name("yolov8n_onnx_metadata.json")
    if not all(p.is_file() for p in (pt, ONNX, sidecar)):
        raise ValueError("Missing YOLOv8n artifacts. Run run_pipeline.bat --stage export.")
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid ONNX metadata. Run run_pipeline.bat --stage export --force-export.") from exc
    digest = utils.compute_sha256(ONNX)
    if (not isinstance(info, dict) or info.get("onnx_sha256") != digest
            or info.get("source_checkpoint_sha256") != CHECKPOINT_SHA256
            or utils.compute_sha256(pt) != CHECKPOINT_SHA256):
        raise ValueError("Source hashes differ. Verify official yolov8n.pt and re-export with --force-export.")
    return {
        **environment,
        "model": "Ultralytics YOLOv8n v8.2.0",
        "source_checkpoint_sha256": CHECKPOINT_SHA256,
        "source_onnx_sha256": digest,
        "opset": 12,
        "input_shape": export_onnx.EXPECTED_INPUT_SHAPE,
        "output_shape": export_onnx.EXPECTED_OUTPUT_SHAPE,
        "precision": "fp32",
        "batch_size": 1,
        "workspace_mib": WORKSPACE_MIB,
    }


def verified_engine(spec: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Only return bytes matching this environment's locally recorded build."""
    if not all(p.is_file() for p in (ENGINE, METADATA, RECEIPT)):
        raise ValueError(f"Engine, metadata or local build receipt missing. {REBUILD}")
    encoded = METADATA.read_bytes()
    if hashlib.sha256(encoded).hexdigest().encode() != RECEIPT.read_bytes().strip():
        raise ValueError(f"Untrusted engine metadata. {REBUILD}")
    record = json.loads(encoded)
    if record["configuration"] != spec:
        raise ValueError(f"Stale TensorRT engine. Source or runtime changed. {REBUILD}")
    if ENGINE.stat().st_size != record["size_bytes"]:
        raise ValueError(f"Truncated or replaced engine. {REBUILD}")
    plan = ENGINE.read_bytes()
    if hashlib.sha256(plan).hexdigest() != record["engine_sha256"]:
        raise ValueError(f"Engine checksum mismatch. {REBUILD}")
    return plan, record


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build_engine(rebuild: bool = False) -> dict[str, Any]:
    """Validate and reuse a local engine or build a new static FP32 plan."""
    log = utils.configure_logging()
    trt, cuda, environment = runtime_environment()
    spec = engine_spec(environment)
    if (ENGINE.exists() or METADATA.exists()) and not rebuild:
        _, record = verified_engine(spec)
        log.info("Reusing verified local engine %s", ENGINE)
        return record

    graph = export_onnx.validate_onnx_model(ONNX)
    if (graph["input"]["name"], graph["output"]["name"]) != ("images", "output0"):
        raise ValueError("Unexpected ONNX I/O names. Re-export the official YOLOv8n checkpoint.")
    free, _ = cuda_call(cuda.cudaMemGetInfo)
    if free < (WORKSPACE_MIB + 256) * 1024**2:
        raise RuntimeError("Insufficient free VRAM for builder workspace and weights. Close GPU applications.")
    utils.ensure_free_disk_space(MODELS, required_mb=100)
    log.info("Building static FP32 YOLOv8n on %s with %d MiB workspace", spec["gpu"], WORKSPACE_MIB)
    start = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    source = ONNX.read_bytes()
    if hashlib.sha256(source).hexdigest() != spec["source_onnx_sha256"]:
        raise ValueError("ONNX changed during build. Verify the export and retry.")
    if not parser.parse(source):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse ONNX. Check the opset 12 export. {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_MIB * 1024**2)
    for flag in (trt.BuilderFlag.FP16, trt.BuilderFlag.INT8, trt.BuilderFlag.TF32):
        config.clear_flag(flag)
    serialized = builder.build_serialized_network(network, config)
    if not serialized:
        raise RuntimeError("Engine build failed. Check TensorRT diagnostics and free GPU memory.")
    plan = bytes(serialized)
    record = {
        "configuration": spec,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "build_seconds": round(time.perf_counter() - start, 3),
        "size_bytes": len(plan),
        "engine_sha256": hashlib.sha256(plan).hexdigest(),
    }
    encoded = json.dumps(record, indent=2).encode()
    _atomic_write(ENGINE, plan)
    _atomic_write(METADATA, encoded)
    _atomic_write(RECEIPT, hashlib.sha256(encoded).hexdigest().encode())
    log.info("Built %s in %.2f s. Metadata saved to %s", ENGINE, record["build_seconds"], METADATA)
    return record


def main(argv: list[str] | None = None) -> int:
    """Build or validate the project-local TensorRT engine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-engine", action="store_true", help="Replace the local plan after a successful build.")
    args = parser.parse_args(argv)
    try:
        build_engine(args.rebuild_engine)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        utils.configure_logging().error("TensorRT build failed. %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
