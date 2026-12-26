"""YOLOv8n PyTorch (.pt) -> ONNX (.onnx, Opset 12) conversion and structural validation.

Exports `models/yolov8n.pt` to fixed-shape FP32 `models/yolov8n.onnx` (`(1, 3, 640, 640)`
input -> `(1, 84, 8400)` raw output, `opset=12`, `dynamic=False`, `nms=False`, `simplify=False`)
without modifying the original PyTorch checkpoint or adding external simplifier packages.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto, numpy_helper

from src import inference, utils

DEFAULT_ONNX_OPSET = 12
EXPECTED_INPUT_NAME = "images"
EXPECTED_OUTPUT_NAME = "output0"
EXPECTED_INPUT_SHAPE = [1, 3, 640, 640]
EXPECTED_OUTPUT_SHAPE = [1, 84, 8400]

# Operators verified supported by NVIDIA TensorRT 8.6.1 ONNX Parser at Opset 12
TENSORRT_86_SUPPORTED_YOLO_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Cast",
        "Clip",
        "Concat",
        "Constant",
        "Conv",
        "Div",
        "Exp",
        "Flatten",
        "Gather",
        "Gemm",
        "Identity",
        "LeakyRelu",
        "MatMul",
        "MaxPool",
        "Mul",
        "Pad",
        "Pow",
        "ReduceMean",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Resize",
        "Shape",
        "Sigmoid",
        "Slice",
        "Softmax",
        "Split",
        "Sqrt",
        "Sub",
        "Transpose",
        "Unsqueeze",
    }
)


def _tensor_elem_type_name(elem_type: int) -> str:
    """Return human-readable ONNX TensorProto data type name."""
    try:
        return str(TensorProto.DataType.Name(elem_type))
    except ValueError:
        return f"UNKNOWN({elem_type})"


def _extract_value_info_dims(value_info: Any, allow_zero_dim: bool = False) -> tuple[list[int | str], bool]:
    """Extract dimensions from an ONNX ValueInfoProto and flag whether all dims are static."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return [], False

    dims: list[int | str] = []
    all_static = True
    for dim in tensor_type.shape.dim:
        min_valid = 0 if allow_zero_dim else 1
        if dim.HasField("dim_value") and dim.dim_value >= min_valid:
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(str(dim.dim_param))
            all_static = False
        else:
            dims.append("?")
            all_static = False
    return dims, (all_static and len(dims) > 0)


def validate_onnx_model(
    onnx_path: Path,
    expected_input_shape: list[int] | None = None,
    expected_output_shape: list[int] | None = None,
    expected_opset: int = DEFAULT_ONNX_OPSET,
) -> dict[str, Any]:
    """Run full ONNX structural validation, shape inference, and TensorRT 8.6 readiness checks.

    Raises FileNotFoundError or ValueError with actionable explanations on invalid artifacts.
    """
    resolved = onnx_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"ONNX model file `{resolved}` does not exist. "
            "Why: Export has not been run yet or file path is incorrect. "
            "Next: Run `run_pipeline.bat --stage export` to generate `models/yolov8n.onnx`."
        )

    size_bytes = resolved.stat().st_size
    if size_bytes < 1024:
        raise ValueError(
            f"ONNX model file `{resolved}` is invalid or truncated ({size_bytes} bytes). "
            "Why: Previous export failed or file was corrupted. "
            "Next: Re-run `python -m src.export_onnx --force`."
        )

    try:
        model = onnx.load(str(resolved))
        onnx.checker.check_model(model, full_check=True)
        inferred_model = onnx.shape_inference.infer_shapes(
            model,
            check_type=True,
            strict_mode=True,
            data_prop=True,
        )
    except Exception as exc:
        raise ValueError(
            f"ONNX structural check failed for `{resolved}`: {exc}. "
            "Why: File is not a valid ONNX protobuf or violates ONNX Opset schema rules. "
            "Next: Delete the corrupt file or run `python -m src.export_onnx --force`."
        ) from exc

    graph = inferred_model.graph

    # Opset inspection
    opset_map: dict[str, int] = {}
    for imp in inferred_model.opset_import:
        domain = imp.domain if imp.domain else "ai.onnx"
        opset_map[domain] = int(imp.version)
    primary_opset = opset_map.get("ai.onnx", 0)
    if expected_opset is not None and primary_opset != expected_opset:
        raise ValueError(
            f"ONNX opset mismatch in `{resolved}`: detected opset {primary_opset}, expected {expected_opset}."
        )

    # Filter out graph inputs that are backed by initializers (standard ONNX convention)
    initializer_names = {init.name for init in graph.initializer}
    user_inputs = [inp for inp in graph.input if inp.name not in initializer_names]
    user_outputs = list(graph.output)

    if len(user_inputs) != 1:
        raise ValueError(f"Expected exactly 1 graph input tensor, found {len(user_inputs)}.")
    if len(user_outputs) != 1:
        raise ValueError(
            f"Expected exactly 1 raw detection output tensor (`nms=False`), found {len(user_outputs)}."
        )

    inp_info = user_inputs[0]
    out_info = user_outputs[0]

    inp_dims, inp_static = _extract_value_info_dims(inp_info)
    out_dims, out_static = _extract_value_info_dims(out_info)
    inp_dtype = _tensor_elem_type_name(inp_info.type.tensor_type.elem_type)
    out_dtype = _tensor_elem_type_name(out_info.type.tensor_type.elem_type)

    if not inp_static or not out_static:
        raise ValueError(
            f"Dynamic dimensions detected (`input={inp_dims}`, `output={out_dims}`); static shapes are required."
        )
    if inp_dtype != "FLOAT" or out_dtype != "FLOAT":
        raise ValueError(
            f"Expected FP32 (`FLOAT`) input and output tensors, got input={inp_dtype}, output={out_dtype}."
        )

    target_in = expected_input_shape if expected_input_shape is not None else EXPECTED_INPUT_SHAPE
    target_out = expected_output_shape if expected_output_shape is not None else EXPECTED_OUTPUT_SHAPE

    if inp_dims != target_in:
        raise ValueError(f"Input tensor shape mismatch: got {inp_dims}, expected {target_in}.")
    if out_dims != target_out:
        raise ValueError(f"Output tensor shape mismatch: got {out_dims}, expected {target_out}.")

    # Inspect intermediate value_info entries. Note: ONNX's offline shape_inference does
    # not fold `Constant` node outputs into `Slice` bounds in YOLOv8's DFL Detect head
    # (`unk__*` symbols), whereas ONNX Runtime and TensorRT 8.6.1 resolve them statically
    # at graph load time because all graph inputs and outputs are strictly fixed.
    symbolic_intermediates: list[str] = []
    for vi in graph.value_info:
        vi_dims, vi_static = _extract_value_info_dims(vi, allow_zero_dim=True)
        if vi_dims and not vi_static:
            symbolic_intermediates.append(f"{vi.name}:{vi_dims}")

    # Operator histogram & initializer statistics
    op_counts = Counter(node.op_type for node in graph.node)
    initializer_bytes = 0
    initializer_dtypes: Counter[str] = Counter()
    total_parameter_elements = 0
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        initializer_bytes += int(arr.nbytes)
        total_parameter_elements += int(arr.size)
        initializer_dtypes[_tensor_elem_type_name(init.data_type)] += 1

    static_io_consistent = bool(inp_static and out_static)
    unverified_trt_ops = sorted(set(op_counts.keys()) - TENSORRT_86_SUPPORTED_YOLO_OPS)
    has_embedded_nms = any("NonMaxSuppression" in op or "NMS" in op for op in op_counts)
    trt_ready = (
        len(unverified_trt_ops) == 0
        and not has_embedded_nms
        and static_io_consistent
        and primary_opset == 12
    )

    metadata_props = {prop.key: prop.value for prop in inferred_model.metadata_props}

    return {
        "onnx_path": str(resolved),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024 * 1024), 3),
        "ir_version": int(inferred_model.ir_version),
        "producer_name": inferred_model.producer_name,
        "producer_version": inferred_model.producer_version,
        "opset_imports": opset_map,
        "primary_opset": primary_opset,
        "input": {
            "name": inp_info.name,
            "shape": inp_dims,
            "dtype": inp_dtype,
            "is_static": inp_static,
        },
        "output": {
            "name": out_info.name,
            "shape": out_dims,
            "dtype": out_dtype,
            "is_static": out_static,
        },
        "static_shape_consistent": static_io_consistent,
        "symbolic_intermediate_tensors": symbolic_intermediates,
        "num_nodes": len(graph.node),
        "operator_types_count": len(op_counts),
        "operator_histogram": dict(sorted(op_counts.items())),
        "initializers": {
            "count": len(graph.initializer),
            "total_elements": total_parameter_elements,
            "total_bytes": initializer_bytes,
            "total_mb": round(initializer_bytes / (1024 * 1024), 3),
            "dtype_counts": dict(sorted(initializer_dtypes.items())),
        },
        "embedded_nms_present": has_embedded_nms,
        "tensorrt_8_6_parser_ready": trt_ready,
        "unverified_tensorrt_ops": unverified_trt_ops,
        "embedded_metadata_props": metadata_props,
    }


def export_yolov8n_to_onnx(
    weights_path: Path | None = None,
    onnx_output_path: Path | None = None,
    imgsz: int = 640,
    batch_size: int = 1,
    opset: int = DEFAULT_ONNX_OPSET,
    device: str = "cuda:0",
    force: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Export pretrained `models/yolov8n.pt` to fixed-shape FP32 `models/yolov8n.onnx`.

    Validates and reuses an existing valid ONNX model when `force=False` and the recorded
    source checkpoint SHA-256 and export parameters match.
    """
    log = logger or utils.configure_logging()

    if batch_size != 1:
        raise ValueError(f"Fixed-shape ONNX export requires `batch_size=1`, got {batch_size}.")
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"`imgsz` must be a positive multiple of 32, got {imgsz}.")
    if opset != DEFAULT_ONNX_OPSET:
        raise ValueError(f"The baseline requires ONNX opset {DEFAULT_ONNX_OPSET}, got {opset}.")

    expected_in_shape = [1, 3, imgsz, imgsz]
    num_anchors = (imgsz // 8) ** 2 + (imgsz // 16) ** 2 + (imgsz // 32) ** 2
    expected_out_shape = [1, 84, num_anchors]

    if weights_path is None:
        pt_meta = inference.ensure_yolov8n_weights(logger=log)
        resolved_pt = Path(pt_meta["weights_path"])
    else:
        resolved_pt = weights_path.expanduser().resolve()
        if not resolved_pt.is_file():
            raise FileNotFoundError(
                f"Source PyTorch checkpoint `{resolved_pt}` was not found. "
                "Why: Pretrained weights have not been acquired or path is invalid. "
                "Next: Run `run_pipeline.bat --stage baseline` or omit `--weights` to use `models/yolov8n.pt`."
            )

    resolved_onnx = (
        onnx_output_path.expanduser().resolve()
        if onnx_output_path is not None
        else resolved_pt.with_suffix(".onnx")
    )
    metadata_path = resolved_onnx.parent / f"{resolved_onnx.stem}_onnx_metadata.json"

    source_sha_before = utils.compute_sha256(resolved_pt)

    # Check if a valid, up-to-date ONNX artifact already exists
    if not force and resolved_onnx.is_file():
        try:
            structural = validate_onnx_model(
                resolved_onnx,
                expected_input_shape=expected_in_shape,
                expected_output_shape=expected_out_shape,
                expected_opset=opset,
            )
            onnx_sha = utils.compute_sha256(resolved_onnx)
            source_matches = False
            prev_meta: dict[str, Any] = {}
            prev_elapsed_ms: float | None = None
            if metadata_path.is_file():
                prev_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
                rec_pt_sha = prev_meta.get("source_checkpoint_sha256")
                rec_onnx_sha = prev_meta.get("onnx_sha256")
                source_matches = (rec_pt_sha == source_sha_before and rec_onnx_sha == onnx_sha)
                prev_elapsed_ms = prev_meta.get("export_elapsed_ms")

            if source_matches:
                log.info(
                    "Reusing verified existing ONNX model: `%s` (%.3f MiB, Opset %d, SHA-256: %s)",
                    resolved_onnx,
                    structural["file_size_mb"],
                    structural["primary_opset"],
                    onnx_sha[:16],
                )
                record = {
                    "reused_existing": True,
                    "source_checkpoint_path": str(resolved_pt),
                    "source_checkpoint_sha256": source_sha_before,
                    "source_checkpoint_size_bytes": resolved_pt.stat().st_size,
                    "onnx_path": str(resolved_onnx),
                    "onnx_sha256": onnx_sha,
                    "onnx_size_bytes": structural["file_size_bytes"],
                    "onnx_size_mb": structural["file_size_mb"],
                    "export_elapsed_ms": prev_elapsed_ms,
                    "export_parameters": {
                        "format": "onnx",
                        "opset": opset,
                        "precision": "fp32",
                        "half": False,
                        "int8": False,
                        "dynamic": False,
                        "simplify": False,
                        "nms": False,
                        "batch": batch_size,
                        "imgsz": imgsz,
                    },
                    "structural_validation": structural,
                }
                if record != prev_meta:
                    metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                return record
            log.info(
                "Existing ONNX artifact `%s` lacks matching provenance metadata for `%s`; re-exporting...",
                resolved_onnx.name,
                resolved_pt.name,
            )
        except Exception as exc:
            log.warning("Existing ONNX file `%s` failed validation (%s); re-exporting clean artifact...", resolved_onnx, exc)

    utils.ensure_free_disk_space(resolved_onnx.parent, required_mb=100.0)
    utils.configure_local_runtime_dirs()

    import torch
    from ultralytics import YOLO

    if device.strip().lower().startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested CUDA device `{device}` for ONNX export, but `torch.cuda.is_available()` is False. "
                "Why: CUDA runtime or NVIDIA driver is unavailable. "
                "Next: Verify `nvidia-smi` or pass `--device cpu` explicitly if CPU export is intended."
            )
        device_idx = int(device.split(":", 1)[1]) if ":" in device else 0
        if device_idx < 0 or device_idx >= torch.cuda.device_count():
            raise ValueError(
                f"Requested CUDA device index {device_idx}, but only {torch.cuda.device_count()} GPU(s) detected."
            )
        export_device: str | int = device_idx
    elif device.strip().lower() == "cpu":
        export_device = "cpu"
    else:
        raise ValueError(f"Unsupported export device `{device}`. Use `cuda:0` or `cpu`.")

    # Stage export in an isolated temp folder inside .venv/cache so `models/yolov8n.pt`
    # is never opened for writing and failed exports never leave corrupt `.onnx` files.
    staging_dir = Path(sys.prefix) / "cache" / f"onnx_export_staging_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_pt = staging_dir / resolved_pt.name

    try:
        shutil.copy2(resolved_pt, staged_pt)
        log.info(
            "Exporting `%s` -> `%s` (opset=%d, FP32, shape=%s, dynamic=False, nms=False, simplify=False)...",
            resolved_pt.name,
            resolved_onnx.name,
            opset,
            tuple(expected_in_shape),
        )

        t0 = time.perf_counter()
        yolo_model = YOLO(str(staged_pt), task="detect")
        exported_file_str = yolo_model.export(
            format="onnx",
            imgsz=imgsz,
            half=False,
            int8=False,
            dynamic=False,
            simplify=False,
            opset=opset,
            nms=False,
            batch=batch_size,
            device=export_device,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        export_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        del yolo_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        staged_onnx = Path(exported_file_str)
        if not staged_onnx.is_file():
            raise RuntimeError(f"Ultralytics exporter did not produce an ONNX file at `{staged_onnx}`.")

        structural = validate_onnx_model(
            staged_onnx,
            expected_input_shape=expected_in_shape,
            expected_output_shape=expected_out_shape,
            expected_opset=opset,
        )

        resolved_onnx.parent.mkdir(parents=True, exist_ok=True)
        part_onnx = resolved_onnx.with_name(f"{resolved_onnx.name}.{os.getpid()}.part")
        try:
            shutil.copy2(staged_onnx, part_onnx)
            os.replace(part_onnx, resolved_onnx)
        finally:
            part_onnx.unlink(missing_ok=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    source_sha_after = utils.compute_sha256(resolved_pt)
    if source_sha_after != source_sha_before:
        raise RuntimeError("Integrity violation: source PyTorch checkpoint SHA-256 changed during ONNX export!")

    # Update structural path to final destination and compute final SHA-256
    structural["onnx_path"] = str(resolved_onnx)
    onnx_sha = utils.compute_sha256(resolved_onnx)

    record = {
        "reused_existing": False,
        "source_checkpoint_path": str(resolved_pt),
        "source_checkpoint_sha256": source_sha_before,
        "source_checkpoint_size_bytes": resolved_pt.stat().st_size,
        "onnx_path": str(resolved_onnx),
        "onnx_sha256": onnx_sha,
        "onnx_size_bytes": structural["file_size_bytes"],
        "onnx_size_mb": structural["file_size_mb"],
        "export_elapsed_ms": export_elapsed_ms,
        "export_parameters": {
            "format": "onnx",
            "opset": opset,
            "precision": "fp32",
            "half": False,
            "int8": False,
            "dynamic": False,
            "simplify": False,
            "nms": False,
            "batch": batch_size,
            "imgsz": imgsz,
            "device": str(device),
        },
        "structural_validation": structural,
    }
    metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    log.info(
        "ONNX export & structural check PASSED in %.2f ms -> `%s` (%.3f MiB, %d nodes, SHA-256: %s)",
        export_elapsed_ms,
        resolved_onnx,
        structural["file_size_mb"],
        structural["num_nodes"],
        onnx_sha,
    )
    return record


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `python -m src.export_onnx`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.export_onnx",
        description="Export pretrained YOLOv8n PyTorch weights to static FP32 ONNX (Opset 12) and validate structure.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to source PyTorch `.pt` checkpoint (default: models/yolov8n.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for exported `.onnx` model (default: models/yolov8n.onnx).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Fixed square input resolution (default: 640).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Fixed batch size (default: 1).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_ONNX_OPSET,
        help=f"Target ONNX opset version (default: {DEFAULT_ONNX_OPSET}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device used for dry-run tracing during export (default: cuda:0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-export even if a valid `models/yolov8n.onnx` already exists.",
    )
    parser.add_argument(
        "--validate-only",
        type=Path,
        default=None,
        help="Validate an existing `.onnx` file structurally without running export.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ONNX conversion and structural validation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logger = utils.configure_logging()

    try:
        if args.validate_only is not None:
            report = validate_onnx_model(args.validate_only, expected_opset=args.opset)
            print(json.dumps(report, indent=2))
            return 0

        export_yolov8n_to_onnx(
            weights_path=args.weights,
            onnx_output_path=args.output,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            opset=args.opset,
            device=args.device,
            force=args.force,
            logger=logger,
        )
        return 0
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:
        logger.error("ONNX export failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
