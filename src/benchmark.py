"""Reproducible process-isolated GPU benchmarking, numerical validation, and reporting.

Supports:
    - `--stage baseline` : Standalone PyTorch FP32 baseline benchmark.
    - `--stage export`   : YOLOv8n PyTorch (.pt) -> ONNX (.onnx, Opset 12) conversion & validation.
    - `--stage onnx`     : Process-isolated PyTorch FP32 vs. ONNX Runtime GPU (`standard` and
                           `iobinding` modes) benchmark, 130-image raw numerical & class-aware
                           detection validation, and comparison charts.
    - `--stage tensorrt` : Local FP32 engine build, native inference and PyTorch parity.
    - `--stage benchmark` and `--stage all` : Four isolated FP32 configurations,
      native profiling, numerical agreement and COCO validation.

Measurement Boundaries:
    - Each backend/mode runs in its own isolated child Python process so CUDA contexts,
      caching allocators, and host RSS memory never contaminate subsequent backends.
    - PyTorch, IOBinding and TensorRT use synchronized wall times for host-to-device
      staging, resident forward execution and device-to-host transfer.
    - In `onnx_standard` mode (`session.run`), ONNX Runtime combines H2D copy, GPU compute,
      and D2H copy inside a single C++ `Run()` call; this measurement is explicitly labeled
      `combined_h2d_compute_d2h_ms` rather than mislabeled as isolated GPU kernel compute.
    - Visualization, file serialization, and numerical cross-checks execute strictly outside
      the timed benchmark loops.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src import export_onnx, inference, utils

IMPLEMENTED_STAGES = ("baseline", "export", "onnx", "tensorrt", "benchmark", "all")

HISTORICAL_PYTORCH_REFERENCE: dict[str, Any] = {
    "run_id": "run_20261226_001449",
    "gpu_inference_mean_ms": 21.0508,
    "end_to_end_mean_ms": 26.4516,
    "end_to_end_fps": 37.80,
    "end_to_end_with_disk_read_mean_ms": 33.7786,
    "process_rss_peak_mb": 593.79,
    "device_vram_delta_mb": 113.0,
    "model_size_mb": 6.246,
}


def compute_latency_stats(samples_ms: list[float]) -> dict[str, float]:
    """Compute summary latency statistics (`mean`, `std`, `min`, `median`, `p95`, `p99`, `max`)."""
    if not samples_ms:
        raise ValueError("Cannot compute latency statistics on an empty sample list.")
    arr = np.asarray(samples_ms, dtype=np.float64)
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("Latency samples must be finite and non-negative.")

    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=0)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "median_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def compute_fps_from_mean_ms(mean_latency_ms: float, batch_size: int = 1) -> float:
    """Calculate throughput/FPS (`batch_size * 1000 / mean_latency_ms`)."""
    if mean_latency_ms <= 0.0:
        raise ValueError(f"Mean latency must be positive to compute FPS, got {mean_latency_ms}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    return round(float(batch_size * 1000.0 / mean_latency_ms), 2)


def compute_relative_change(baseline_val: float, candidate_val: float) -> dict[str, float | None]:
    """Compute delta, percentage change, and speedup ratio relative to baseline."""
    delta = round(candidate_val - baseline_val, 4)
    pct_change = round(((candidate_val - baseline_val) / baseline_val) * 100.0, 2) if baseline_val > 0 else None
    speedup = round(baseline_val / candidate_val, 4) if candidate_val > 0 else None
    return {
        "baseline": round(baseline_val, 4),
        "candidate": round(candidate_val, 4),
        "delta": delta,
        "percent_change": pct_change,
        "speedup_ratio": speedup,
    }


def create_unique_run_dir(results_root: Path | None = None) -> Path:
    """Create a unique, non-overwriting `results/run_<timestamp>` output directory."""
    base = (results_root or (utils.get_repo_root() / "results")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    utils.ensure_free_disk_space(base, required_mb=150.0)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


# ============================================================================
# 1. Process-Isolated Single-Backend Benchmark Worker
# ============================================================================


def _execute_backend_worker(
    worker_kind: str,
    model_path: Path,
    image_paths: list[Path],
    device: str,
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
    max_detections: int,
    warmup_iterations: int,
    measured_iterations: int,
    repeats: int,
    collect_samples_count: int = 0,
    samples_output_dir: Path | None = None,
    profile_onnx: bool = True,
) -> dict[str, Any]:
    """Run inside a dedicated child process to benchmark a single backend without contamination."""
    is_onnx = worker_kind in ("onnx_standard", "onnx_iobinding")
    if is_onnx and not inference.OnnxRuntimeBackend.is_pytorch_absent():
        raise RuntimeError("Isolation violation: PyTorch was already imported inside ONNX worker at startup.")

    gpu_before = utils.query_nvidia_smi()
    rss_before_mb = utils.get_process_rss_mb()
    vram_samples_used_mb: list[float] = []
    if gpu_before:
        vram_samples_used_mb.append(float(gpu_before["vram_used_mb"]))

    backend = inference.create_backend(worker_kind, model_path, device, imgsz)
    telemetry = [gpu_before]
    load_start = time.perf_counter()
    backend.load()
    backend.synchronize()
    model_load_ms = round((time.perf_counter() - load_start) * 1000, 4)
    rss_after_load_mb = utils.get_process_rss_mb()
    rss_peak_mb = rss_after_load_mb

    gpu_after_load = utils.query_nvidia_smi()
    telemetry.append(gpu_after_load)
    if gpu_after_load:
        vram_samples_used_mb.append(float(gpu_after_load["vram_used_mb"]))

    alloc_after_load = (
        backend.get_allocator_memory_mb()
        if isinstance(backend, inference.PyTorchBackend)
        else {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0}
    )
    reusable_buf_bytes = (
        backend.get_reusable_buffer_bytes()
        if isinstance(backend, inference.OnnxRuntimeBackend)
        else {"gpu_device_bytes": 0, "pinned_host_bytes": 0}
    )

    profiler_summary: dict[str, Any] | None = None
    all_image_decode_ms: list[float] = []
    all_preprocess_ms: list[float] = []
    all_h2d_ms: list[float] = []
    all_gpu_infer_ms: list[float] = []
    all_d2h_ms: list[float] = []
    all_combined_session_ms: list[float] = []
    all_postprocess_ms: list[float] = []
    all_e2e_ms: list[float] = []
    all_e2e_disk_ms: list[float] = []
    repeat_summaries: list[dict[str, float]] = []
    prediction_records: list[dict[str, Any]] = []
    cuda_driver_free_mb: float | None = None
    cuda_driver_total_mb: float | None = None

    sample_checkpoints = {
        max(0, measured_iterations // 4 - 1),
        max(0, measured_iterations // 2 - 1),
        max(0, (3 * measured_iterations) // 4 - 1),
        measured_iterations - 1,
    }

    try:
        # Warm-up loop
        for w_idx in range(warmup_iterations):
            img_p = image_paths[w_idx % len(image_paths)]
            orig_bgr = inference.load_image_bgr(img_p)
            inp_tensor, meta = inference.preprocess_array(orig_bgr, target_size=(imgsz, imgsz))
            raw_out = backend.infer_raw(inp_tensor)
            _ = inference.postprocess_predictions(
                raw_out,
                meta,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
                class_names=backend.class_names,
            )
            backend.synchronize()
            del orig_bgr, inp_tensor, raw_out

        if isinstance(backend, inference.PyTorchBackend):
            backend.reset_peak_memory()
            import torch

        # Measured repeats
        for rep in range(repeats):
            rep_e2e: list[float] = []
            rep_gpu: list[float] = []

            for idx in range(measured_iterations):
                img_p = image_paths[idx % len(image_paths)]

                backend.synchronize()
                t_disk0 = time.perf_counter()
                orig_bgr = inference.load_image_bgr(img_p)
                t_disk1 = time.perf_counter()

                t_e2e0 = t_disk1

                inp_tensor, meta = inference.preprocess_array(orig_bgr, target_size=(imgsz, imgsz))
                t_pre1 = time.perf_counter()

                if worker_kind == "onnx_standard":
                    raw_host = backend.infer_raw(inp_tensor, copy_output=False)
                else:
                    dev_inp = backend.host_to_device(inp_tensor)
                    backend.synchronize()
                    t_h2d1 = time.perf_counter()
                    if isinstance(backend, inference.PyTorchBackend):
                        raw_dev = backend.forward_raw(dev_inp)
                    else:
                        backend.forward_raw()
                    backend.synchronize()
                    t_infer1 = time.perf_counter()
                    if isinstance(backend, inference.PyTorchBackend):
                        raw_host = backend.device_to_host(raw_dev)
                        del dev_inp, raw_dev
                    else:
                        raw_host = backend.device_to_host(copy_output=False)

                # All three D2H implementations return host-readable, synchronized arrays.
                t_post0 = time.perf_counter()
                _ = inference.postprocess_predictions(
                    raw_host,
                    meta,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                    class_names=backend.class_names,
                )
                t_post1 = time.perf_counter()

                disk_ms = (t_disk1 - t_disk0) * 1000.0
                pre_ms = (t_pre1 - t_e2e0) * 1000.0
                post_ms = (t_post1 - t_post0) * 1000.0
                e2e_ms = (t_post1 - t_e2e0) * 1000.0

                combined = (t_post0 - t_pre1) * 1000.0
                all_combined_session_ms.append(combined)
                if worker_kind != "onnx_standard":
                    all_h2d_ms.append((t_h2d1 - t_pre1) * 1000)
                    all_gpu_infer_ms.append((t_infer1 - t_h2d1) * 1000)
                    all_d2h_ms.append((t_post0 - t_infer1) * 1000)
                    rep_gpu.append(all_gpu_infer_ms[-1])
                else:
                    rep_gpu.append(combined)
                all_image_decode_ms.append(disk_ms)
                all_preprocess_ms.append(pre_ms)
                all_postprocess_ms.append(post_ms)
                all_e2e_ms.append(e2e_ms)
                all_e2e_disk_ms.append(disk_ms + e2e_ms)
                rep_e2e.append(e2e_ms)

                if idx in sample_checkpoints:
                    rss_peak_mb = max(rss_peak_mb, utils.get_process_rss_mb())
                    snap = utils.query_nvidia_smi()
                    telemetry.append(snap)
                    if snap:
                        vram_samples_used_mb.append(float(snap["vram_used_mb"]))
                    if cuda_driver_free_mb is None:
                        if isinstance(backend, inference.PyTorchBackend):
                            fb, tb = torch.cuda.mem_get_info(backend.device)
                            cuda_driver_free_mb = round(fb / (1024 * 1024), 1)
                            cuda_driver_total_mb = round(tb / (1024 * 1024), 1)
                        elif isinstance(backend, inference.OnnxRuntimeBackend) and backend._cudart is not None:
                            err, fb, tb = backend._cudart.cudaMemGetInfo()
                            if int(err) == 0:
                                cuda_driver_free_mb = round(fb / (1024 * 1024), 1)
                                cuda_driver_total_mb = round(tb / (1024 * 1024), 1)
                        elif isinstance(backend, inference.TensorRTBackend) and backend._cuda is not None:
                            err, fb, tb = backend._cuda.cudaMemGetInfo()
                            if int(err) == 0:
                                cuda_driver_free_mb = round(fb / (1024 * 1024), 1)
                                cuda_driver_total_mb = round(tb / (1024 * 1024), 1)

                del orig_bgr, inp_tensor

            repeat_summaries.append(
                {
                    "repeat_index": rep + 1,
                    "gpu_or_session_mean_ms": round(float(np.mean(rep_gpu)), 4),
                    "end_to_end_mean_ms": round(float(np.mean(rep_e2e)), 4),
                    "end_to_end_median_ms": round(float(np.percentile(rep_e2e, 50)), 4),
                    "end_to_end_fps": compute_fps_from_mean_ms(float(np.mean(rep_e2e))),
                }
            )

        alloc_peak = (
            backend.get_allocator_memory_mb()
            if isinstance(backend, inference.PyTorchBackend)
            else {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "peak_reserved_mb": 0.0}
        )
        rss_peak_mb = max(rss_peak_mb, utils.get_process_rss_mb())
        gpu_after = utils.query_nvidia_smi()
        telemetry.append(gpu_after)
        if gpu_after:
            vram_samples_used_mb.append(float(gpu_after["vram_used_mb"]))

        # Windows PeakWorkingSetSize captures transient allocations between telemetry samples.
        import psutil

        peak_wset = getattr(psutil.Process().memory_info(), "peak_wset", 0)
        rss_peak_mb = max(rss_peak_mb, round(peak_wset / 1024**2, 3))

        # Outside timed loop: profiler check (for onnx_iobinding) & visual samples if requested
        if profile_onnx and worker_kind == "onnx_iobinding" and isinstance(backend, inference.OnnxRuntimeBackend):
            sample_img = inference.load_image_bgr(image_paths[0])
            sample_inp, _ = inference.preprocess_array(sample_img, target_size=(imgsz, imgsz))
            profiler_summary = backend.profile_gpu_execution(sample_inp)
            del sample_img, sample_inp

        if collect_samples_count > 0:
            ds_samples_dir = utils.get_repo_root() / "data" / "samples"
            eval_imgs: list[Path] = []
            if ds_samples_dir.is_dir():
                for sp in sorted(ds_samples_dir.iterdir()):
                    if sp.is_file() and sp.suffix.lower() in inference.SUPPORTED_IMAGE_EXTENSIONS:
                        eval_imgs.append(sp)
            for p in image_paths[: max(16, collect_samples_count)]:
                if p not in eval_imgs:
                    eval_imgs.append(p)

            if samples_output_dir is not None:
                samples_output_dir.mkdir(parents=True, exist_ok=True)

            for s_idx, img_p in enumerate(eval_imgs):
                orig_bgr, dets, _ = backend.predict_image(
                    img_p,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                )
                prediction_records.append(
                    {
                        "image_name": img_p.name,
                        "orig_height": int(orig_bgr.shape[0]),
                        "orig_width": int(orig_bgr.shape[1]),
                        "num_detections": len(dets),
                        "detections": [asdict(d) for d in dets],
                    }
                )
                if samples_output_dir is not None and s_idx < collect_samples_count:
                    annotated = inference.annotate_image(orig_bgr, dets)
                    inference.save_image_bgr(annotated, samples_output_dir / img_p.name)

        if is_onnx and not inference.OnnxRuntimeBackend.is_pytorch_absent():
            raise RuntimeError("Isolation violation: PyTorch was imported during ONNX Runtime execution.")
    finally:
        backend.close()

    rss_after_cleanup_mb = utils.get_process_rss_mb()

    isolated_gpu_available = worker_kind != "onnx_standard"
    latencies: dict[str, Any] = {
        "image_decode_disk": compute_latency_stats(all_image_decode_ms),
        "preprocess": compute_latency_stats(all_preprocess_ms),
        "host_to_device": compute_latency_stats(all_h2d_ms) if isolated_gpu_available else None,
        "gpu_inference": compute_latency_stats(all_gpu_infer_ms) if isolated_gpu_available else None,
        "device_to_host": compute_latency_stats(all_d2h_ms) if isolated_gpu_available else None,
        "combined_h2d_compute_d2h": compute_latency_stats(all_combined_session_ms),
        "postprocess": compute_latency_stats(all_postprocess_ms),
        "end_to_end": compute_latency_stats(all_e2e_ms),
        "end_to_end_with_disk_read": compute_latency_stats(all_e2e_disk_ms),
    }

    primary_compute_mean = (
        latencies["gpu_inference"]["mean_ms"]
        if isolated_gpu_available
        else latencies["combined_h2d_compute_d2h"]["mean_ms"]
    )
    throughput = {
        "inference_only_fps": compute_fps_from_mean_ms(latencies["gpu_inference"]["mean_ms"])
        if isolated_gpu_available
        else None,
        "combined_session_run_fps": compute_fps_from_mean_ms(primary_compute_mean)
        if not isolated_gpu_available
        else None,
        "end_to_end_fps": compute_fps_from_mean_ms(latencies["end_to_end"]["mean_ms"]),
        "end_to_end_with_disk_read_fps": compute_fps_from_mean_ms(latencies["end_to_end_with_disk_read"]["mean_ms"]),
    }

    vram_baseline = float(gpu_before["vram_used_mb"]) if gpu_before else 0.0
    vram_peak = max(vram_samples_used_mb) if vram_samples_used_mb else 0.0
    vram_delta = round(max(0.0, vram_peak - vram_baseline), 1)

    return {
        "worker_kind": worker_kind,
        "backend": "onnxruntime" if is_onnx else worker_kind,
        "execution_mode": "pytorch_eager_fused" if worker_kind == "pytorch" else worker_kind.replace("onnx_", ""),
        "isolated_forward_timing_available": isolated_gpu_available,
        "gpu_timing_label": "Synchronized forward wall time" if isolated_gpu_available else "Combined session.run",
        "telemetry_samples": telemetry,
        "samples_ms": {
            "image_decode_disk": all_image_decode_ms,
            "preprocess": all_preprocess_ms,
            "host_to_device": all_h2d_ms,
            "gpu_inference": all_gpu_infer_ms,
            "device_to_host": all_d2h_ms,
            "combined_h2d_compute_d2h": all_combined_session_ms,
            "postprocess": all_postprocess_ms,
            "end_to_end": all_e2e_ms,
            "end_to_end_with_disk_read": all_e2e_disk_ms,
        },
        "pytorch_imported_in_worker": not inference.OnnxRuntimeBackend.is_pytorch_absent(),
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "model_load_ms": model_load_ms,
        "repeats": repeats,
        "measured_iterations_per_repeat": measured_iterations,
        "total_measured_iterations": repeats * measured_iterations,
        "repeat_summaries": repeat_summaries,
        "repeat_e2e_mean_std_ms": round(float(np.std([r["end_to_end_mean_ms"] for r in repeat_summaries])), 4),
        "latencies_ms": latencies,
        "throughput": throughput,
        "memory": {
            "pytorch_allocator_mb": {
                "allocated_after_load_mb": alloc_after_load["allocated_mb"],
                "reserved_after_load_mb": alloc_after_load["reserved_mb"],
                "peak_allocated_mb": alloc_peak["peak_allocated_mb"],
                "peak_reserved_mb": alloc_peak["peak_reserved_mb"],
            }
            if worker_kind == "pytorch"
            else None,
            "onnx_reusable_buffers_mb": {
                "gpu_device_mb": round(reusable_buf_bytes["gpu_device_bytes"] / (1024 * 1024), 3),
                "pinned_host_mb": round(reusable_buf_bytes["pinned_host_bytes"] / (1024 * 1024), 3),
            }
            if is_onnx
            else None,
            "device_gpu_vram_mb": {
                "total_vram_mb": gpu_before["vram_total_mb"] if gpu_before else None,
                "baseline_used_before_load_mb": vram_baseline if gpu_before else None,
                "free_before_load_mb": gpu_before["vram_free_mb"] if gpu_before else None,
                "observed_peak_used_mb": vram_peak if vram_samples_used_mb else None,
                "incremental_peak_delta_mb": vram_delta if vram_samples_used_mb else None,
                "sampled_used_series_mb": vram_samples_used_mb,
                "cuda_driver_free_during_benchmark_mb": cuda_driver_free_mb,
                "cuda_driver_total_mb": cuda_driver_total_mb,
            },
            "process_ram_mb": {
                "rss_before_load_mb": rss_before_mb,
                "rss_after_load_mb": rss_after_load_mb,
                "rss_peak_during_benchmark_mb": rss_peak_mb,
                "rss_after_cleanup_mb": rss_after_cleanup_mb,
            },
        },
        "gpu_telemetry": {
            "temperature_before_c": gpu_before["temperature_c"] if gpu_before else None,
            "temperature_after_c": gpu_after["temperature_c"] if gpu_after else None,
            "power_state_before": gpu_before["power_state"] if gpu_before else None,
            "power_state_after": gpu_after["power_state"] if gpu_after else None,
        },
        "onnx_profiler_verification": profiler_summary,
        "predictions": prediction_records,
    }


def _spawn_benchmark_subprocess(payload: dict[str, Any], timeout_sec: int = 600) -> dict[str, Any]:
    """Execute `_execute_backend_worker` inside an isolated child Python process."""
    cache_dir = Path(sys.prefix) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    req_file = cache_dir / f"bench_worker_req_{os.getpid()}_{payload['worker_kind']}.json"
    out_file = cache_dir / f"bench_worker_out_{os.getpid()}_{payload['worker_kind']}.json"
    req_file.write_text(json.dumps(payload), encoding="utf-8")

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.benchmark",
                "--internal-worker-req",
                str(req_file),
                "--internal-worker-out",
                str(out_file),
            ],
            cwd=str(utils.get_repo_root()),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not out_file.is_file():
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Isolated benchmark worker `{payload['worker_kind']}` failed: {err_msg}")
        return json.loads(out_file.read_text(encoding="utf-8"))
    finally:
        req_file.unlink(missing_ok=True)
        out_file.unlink(missing_ok=True)


# ============================================================================
# 2. Process-Isolated Raw Numerical & Class-Aware Detection Validation
# ============================================================================


def _worker_dump_pytorch_reference(
    weights_path: Path,
    image_paths: list[Path],
    device: str,
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
    max_detections: int,
    raw_bin_path: Path,
    dets_json_path: Path,
) -> None:
    """Stream unrounded PyTorch FP32 `(1, 84, 8400)` raw outputs to disk inside isolated worker."""
    backend = inference.PyTorchBackend(
        weights_path=weights_path,
        device=device,
        input_size=(imgsz, imgsz),
        precision="fp32",
    )
    backend.load()
    det_map: list[dict[str, Any]] = []
    try:
        with raw_bin_path.open("wb") as raw_handle:
            for img_p in image_paths:
                orig_bgr, inp_tensor, meta = inference.preprocess_image(img_p, target_size=(imgsz, imgsz))
                raw_out = backend.infer_raw(inp_tensor)
                raw_handle.write(np.ascontiguousarray(raw_out, dtype=np.float32).tobytes())

                dets = inference.postprocess_predictions(
                    raw_out,
                    meta,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                    class_names=backend.class_names,
                )
                det_map.append(
                    {
                        "image_name": img_p.name,
                        "orig_shape": [int(orig_bgr.shape[0]), int(orig_bgr.shape[1])],
                        "detections": [asdict(d) for d in dets],
                    }
                )
                del orig_bgr, inp_tensor, raw_out
    finally:
        backend.close()

    dets_json_path.write_text(json.dumps(det_map), encoding="utf-8")


def _worker_compare_against_reference(
    onnx_path: Path,
    image_paths: list[Path],
    device: str,
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
    max_detections: int,
    raw_bin_path: Path,
    dets_json_path: Path,
    report_out_path: Path,
    tensorrt_dir: Path | None = None,
    sample_count: int = 0,
) -> None:
    """Compare native backend outputs with streamed PyTorch results in a fresh process."""
    kind = "tensorrt" if tensorrt_dir is not None else "onnx"
    if not inference.OnnxRuntimeBackend.is_pytorch_absent():
        raise RuntimeError(f"PyTorch imported inside {kind} numerical validation worker.")

    pt_records = json.loads(dets_json_path.read_text(encoding="utf-8"))
    if not image_paths or len(pt_records) != len(image_paths):
        raise RuntimeError("Incomplete PyTorch references. Check source images and retry.")
    predictions = []
    backend_std = None
    if tensorrt_dir is not None:
        backend = inference.TensorRTBackend(device=device, input_size=(imgsz, imgsz))
    else:
        backend = inference.OnnxRuntimeBackend(
            onnx_path=onnx_path, device=device, input_size=(imgsz, imgsz), execution_mode="iobinding"
        )
        backend_std = inference.OnnxRuntimeBackend(
            onnx_path=onnx_path, device=device, input_size=(imgsz, imgsz), execution_mode="standard"
        )

    num_anchors = (imgsz // 8) ** 2 + (imgsz // 16) ** 2 + (imgsz // 32) ** 2
    tensor_shape = (1, 84, num_anchors)
    slice_bytes = int(np.prod(tensor_shape)) * 4
    eps = 1e-5

    global_max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    total_elems = 0

    box_max_abs = 0.0
    box_sum_abs = 0.0
    box_elems = 0

    cls_max_abs = 0.0
    cls_sum_abs = 0.0
    cls_elems = 0

    global_max_rel_safeguarded = 0.0
    sum_rel_safeguarded = 0.0
    active_max_rel = 0.0
    iob_vs_std_max_abs = 0.0

    tol_tight_pass_elems = 0  # atol=1e-4, rtol=1e-3
    tol_std_pass_elems = 0    # atol=1e-3, rtol=1e-2

    total_pt_dets = 0
    total_candidate_dets = 0
    total_matched_dets = 0
    exact_count_images = 0
    exact_class_images = 0

    all_matched_ious: list[float] = []
    all_conf_diffs: list[float] = []
    all_coord_diffs: list[float] = []
    discrepancy_images: list[dict[str, Any]] = []
    per_image_summary: list[dict[str, Any]] = []

    backend.load()
    try:
        if backend_std is not None:
            backend_std.load()
        with raw_bin_path.open("rb") as raw_handle:
            for idx, (img_p, pt_rec) in enumerate(zip(image_paths, pt_records)):
                raw_bytes = raw_handle.read(slice_bytes)
                if len(raw_bytes) != slice_bytes:
                    raise RuntimeError(f"Truncated reference raw tensor stream at image index {idx}.")
                pt_raw = np.frombuffer(raw_bytes, dtype=np.float32).reshape(tensor_shape)

                image, inp_tensor, meta = inference.preprocess_image(img_p, target_size=(imgsz, imgsz))
                candidate_raw = backend.infer_raw(inp_tensor, copy_output=True)

                # Spot-check standard vs iobinding bit-level parity on first 10 images
                if backend_std is not None and idx < 10:
                    std_raw = backend_std.infer_raw(inp_tensor, copy_output=True)
                    iob_vs_std_max_abs = max(iob_vs_std_max_abs, float(np.max(np.abs(candidate_raw - std_raw))))

                abs_diff = np.abs(candidate_raw.astype(np.float64) - pt_raw.astype(np.float64))
                img_max_abs = float(np.max(abs_diff))
                global_max_abs = max(global_max_abs, img_max_abs)
                sum_abs += float(np.sum(abs_diff))
                sum_sq += float(np.sum(abs_diff * abs_diff))
                total_elems += int(abs_diff.size)

                box_diff = abs_diff[:, :4, :]
                cls_diff = abs_diff[:, 4:, :]
                box_max_abs = max(box_max_abs, float(np.max(box_diff)))
                box_sum_abs += float(np.sum(box_diff))
                box_elems += int(box_diff.size)

                cls_max_abs = max(cls_max_abs, float(np.max(cls_diff)))
                cls_sum_abs += float(np.sum(cls_diff))
                cls_elems += int(cls_diff.size)

                denom = np.maximum(np.abs(pt_raw.astype(np.float64)), eps)
                rel_diff = abs_diff / denom
                global_max_rel_safeguarded = max(global_max_rel_safeguarded, float(np.max(rel_diff)))
                sum_rel_safeguarded += float(np.sum(rel_diff))

                active_mask = np.abs(pt_raw) >= 1e-2
                if np.any(active_mask):
                    active_rel = abs_diff[active_mask] / np.abs(pt_raw.astype(np.float64)[active_mask])
                    active_max_rel = max(active_max_rel, float(np.max(active_rel)))

                tol_tight_pass_elems += int(np.sum(np.isclose(candidate_raw, pt_raw, rtol=1e-3, atol=1e-4)))
                tol_std_pass_elems += int(np.sum(np.isclose(candidate_raw, pt_raw, rtol=1e-2, atol=1e-3)))

                candidate_dets = inference.postprocess_predictions(
                    candidate_raw,
                    meta,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                )
                if tensorrt_dir is not None:
                    predictions.append({
                        "image_path": str(img_p),
                        "num_detections": len(candidate_dets),
                        "detections": [asdict(d) for d in candidate_dets],
                    })
                    if idx < sample_count:
                        inference.save_image_bgr(
                            inference.annotate_image(image, candidate_dets),
                            tensorrt_dir / "inference_samples" / img_p.name,
                        )
                pt_dets = [inference.Detection(**d) for d in pt_rec["detections"]]

                match_res = inference.match_detections_class_aware(pt_dets, candidate_dets, iou_match_threshold=0.50)
                total_pt_dets += match_res["ref_count"]
                total_candidate_dets += match_res["cand_count"]
                total_matched_dets += match_res["matched_count"]

                if match_res["count_equal"]:
                    exact_count_images += 1
                if match_res["class_multiset_equal"]:
                    exact_class_images += 1

                for pair in match_res["matched_pairs"]:
                    all_matched_ious.append(float(pair["iou"]))
                    all_conf_diffs.append(float(pair["conf_abs_diff"]))
                    all_coord_diffs.append(float(pair["max_coord_abs_diff_px"]))

                if not match_res["count_equal"] or match_res["unmatched_reference"] or match_res["unmatched_candidate"]:
                    discrepancy_images.append(
                        {
                            "image_name": img_p.name,
                            "pytorch_count": match_res["ref_count"],
                            f"{kind}_count": match_res["cand_count"],
                            "matched_count": match_res["matched_count"],
                            "unmatched_pytorch": match_res["unmatched_reference"],
                            f"unmatched_{kind}": match_res["unmatched_candidate"],
                        }
                    )

                per_image_summary.append(
                    {
                        "image_name": img_p.name,
                        "raw_max_abs_error": round(img_max_abs, 6),
                        "pytorch_detections": match_res["ref_count"],
                        f"{kind}_detections": match_res["cand_count"],
                        "matched_detections": match_res["matched_count"],
                        "count_equal": match_res["count_equal"],
                        "class_multiset_equal": match_res["class_multiset_equal"],
                    }
                )
    finally:
        backend.close()
        if backend_std is not None:
            backend_std.close()

    if not inference.OnnxRuntimeBackend.is_pytorch_absent():
        raise RuntimeError(f"PyTorch imported during {kind} numerical validation.")

    report = {
        "images_evaluated": len(image_paths),
        "tensor_shape_per_image": list(tensor_shape),
        "total_tensor_elements_compared": total_elems,
        f"{kind}_worker_pytorch_absent": True,
        "raw_tensor_metrics": {
            "max_abs_error": round(global_max_abs, 6),
            "mean_abs_error": round(sum_abs / max(1, total_elems), 8),
            "rmse": round(float(np.sqrt(sum_sq / max(1, total_elems))), 8),
            "box_channels_0_to_4_px": {
                "max_abs_error_px": round(box_max_abs, 6),
                "mean_abs_error_px": round(box_sum_abs / max(1, box_elems), 8),
            },
            "class_prob_channels_4_to_84": {
                "max_abs_error": round(cls_max_abs, 6),
                "mean_abs_error": round(cls_sum_abs / max(1, cls_elems), 8),
            },
            "relative_error": {
                "formula": f"|y_{kind} - y_pytorch| / max(|y_pytorch|, 1e-5)",
                "near_zero_epsilon": eps,
                "max_safeguarded_rel_error": round(global_max_rel_safeguarded, 6),
                "mean_safeguarded_rel_error": round(sum_rel_safeguarded / max(1, total_elems), 8),
                "max_rel_error_for_activations_ge_0_01": round(active_max_rel, 6),
            },
            "tolerance_checks": {
                "rtol_1e-3_atol_1e-4_pass_fraction": round(tol_tight_pass_elems / max(1, total_elems), 8),
                "rtol_1e-2_atol_1e-3_pass_fraction": round(tol_std_pass_elems / max(1, total_elems), 8),
                "all_within_rtol_1e-2_atol_1e-3": tol_std_pass_elems == total_elems,
            },
        },
        "detection_consistency": {
            "matching_method": "Class-aware greedy IoU matching (IoU >= 0.50 within identical class_id)",
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "total_pytorch_detections": total_pt_dets,
            f"total_{kind}_detections": total_candidate_dets,
            "total_matched_pairs": total_matched_dets,
            "exact_count_agreement_images": exact_count_images,
            "exact_count_agreement_rate": round(exact_count_images / max(1, len(image_paths)), 4),
            "exact_class_agreement_images": exact_class_images,
            "exact_class_agreement_rate": round(exact_class_images / max(1, len(image_paths)), 4),
            "matched_box_iou_min": round(min(all_matched_ious), 6) if all_matched_ious else 1.0,
            "matched_box_iou_mean": round(float(np.mean(all_matched_ious)), 6) if all_matched_ious else 1.0,
            "matched_conf_abs_diff_max": round(max(all_conf_diffs), 6) if all_conf_diffs else 0.0,
            "matched_conf_abs_diff_mean": round(float(np.mean(all_conf_diffs)), 6) if all_conf_diffs else 0.0,
            "matched_box_coord_abs_diff_max_px": round(max(all_coord_diffs), 4) if all_coord_diffs else 0.0,
            "matched_box_coord_abs_diff_mean_px": round(float(np.mean(all_coord_diffs)), 4) if all_coord_diffs else 0.0,
            "boundary_discrepancy_images_count": len(discrepancy_images),
            "boundary_discrepancies": discrepancy_images,
        },
        "per_image_summary": per_image_summary,
    }
    if tensorrt_dir is not None:
        report["passed"] = (
            tol_tight_pass_elems == total_elems
            and exact_count_images == exact_class_images == len(image_paths)
            and total_matched_dets == total_pt_dets
            and min(all_matched_ious, default=1.0) >= 0.99
            and max(all_conf_diffs, default=0.0) <= 1e-3
        )
        (tensorrt_dir / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    else:
        report["iobinding_vs_standard_max_abs_diff"] = round(iob_vs_std_max_abs, 8)
    report_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_isolated_numerical_validation(
    pt_weights: Path,
    onnx_weights: Path,
    image_paths: list[Path],
    device: str = "cuda:0",
    imgsz: int = 640,
    conf_threshold: float = inference.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = inference.DEFAULT_IOU_THRESHOLD,
    max_detections: int = inference.DEFAULT_MAX_DETECTIONS,
    tensorrt_dir: Path | None = None,
    sample_count: int = 0,
) -> dict[str, Any]:
    """Run two sequential isolated subprocesses to compare raw tensors & detections across backends."""
    cache_dir = Path(sys.prefix) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    manifest_file = cache_dir / f"numval_imgs_{pid}.json"
    raw_bin_file = cache_dir / f"numval_pt_raw_{pid}.bin"
    dets_json_file = cache_dir / f"numval_pt_dets_{pid}.json"
    report_file = cache_dir / f"numval_report_{pid}.json"

    raw_bytes = len(image_paths) * 84 * 21 * (imgsz // 32) ** 2 * 4
    utils.ensure_free_disk_space(cache_dir, required_mb=100 + raw_bytes / 1024**2)
    manifest_file.write_text(json.dumps([str(p) for p in image_paths]), encoding="utf-8")

    common_cfg = {
        "pt_weights": str(pt_weights),
        "onnx_weights": str(onnx_weights),
        "tensorrt_dir": str(tensorrt_dir.resolve()) if tensorrt_dir is not None else None,
        "sample_count": sample_count,
        "manifest_file": str(manifest_file),
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "max_detections": max_detections,
        "raw_bin_file": str(raw_bin_file),
        "dets_json_file": str(dets_json_file),
        "report_file": str(report_file),
    }
    cfg_file = cache_dir / f"numval_cfg_{pid}.json"
    cfg_file.write_text(json.dumps(common_cfg), encoding="utf-8")

    try:
        # Subprocess 1: PyTorch reference generation
        proc_pt = subprocess.run(
            [sys.executable, "-m", "src.benchmark", "--internal-numval-dump", str(cfg_file)],
            cwd=str(utils.get_repo_root()),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if proc_pt.returncode != 0:
            raise RuntimeError(f"PyTorch numerical reference worker failed: {proc_pt.stderr or proc_pt.stdout}")

        # Subprocess 2: native runtime comparison without importing PyTorch
        proc_compare = subprocess.run(
            [sys.executable, "-m", "src.benchmark", "--internal-numval-compare", str(cfg_file)],
            cwd=str(utils.get_repo_root()),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if proc_compare.returncode != 0 or not report_file.is_file():
            raise RuntimeError(f"Numerical comparison worker failed: {proc_compare.stderr or proc_compare.stdout}")

        return json.loads(report_file.read_text(encoding="utf-8"))
    finally:
        for temp_p in (manifest_file, raw_bin_file, dets_json_file, report_file, cfg_file):
            temp_p.unlink(missing_ok=True)


# ============================================================================
# 3. Comparison Tables, Charts, and Markdown Summaries
# ============================================================================


def _generate_onnx_charts(charts_dir: Path, worker_results: dict[str, dict[str, Any]]) -> list[str]:
    """Render readable PNG comparison charts for latency, FPS, VRAM, host RAM, and model size."""
    utils.configure_local_runtime_dirs()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    pt = worker_results["pytorch"]
    ort_std = worker_results["onnx_standard"]
    ort_iob = worker_results["onnx_iobinding"]

    labels = ["PyTorch FP32\n(Baseline)", "ONNX Runtime\n(Standard)", "ONNX Runtime\n(IOBinding)"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    saved_files: list[str] = []

    def _annotate_bars(ax: Any, bars: Any, fmt: str = "{:.2f}") -> None:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                fmt.format(height),
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    # Chart 1: Inference & End-to-End Latency (ms)
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    x = np.arange(len(labels))
    width = 0.34
    compute_vals = [
        worker["latencies_ms"]["combined_h2d_compute_d2h"]["mean_ms"]
        for worker in (pt, ort_std, ort_iob)
    ]
    e2e_vals = [
        pt["latencies_ms"]["end_to_end"]["mean_ms"],
        ort_std["latencies_ms"]["end_to_end"]["mean_ms"],
        ort_iob["latencies_ms"]["end_to_end"]["mean_ms"],
    ]
    b1 = ax.bar(x - width / 2, compute_vals, width, label="Combined H2D, inference and D2H", color="#4C72B0")
    b2 = ax.bar(x + width / 2, e2e_vals, width, label="Core End-to-End Latency (Preprocess -> NMS)", color="#55A868")
    _annotate_bars(ax, b1, "{:.2f} ms")
    _annotate_bars(ax, b2, "{:.2f} ms")
    ax.set_ylabel("Mean Latency (ms) — Lower is Better")
    ax.set_title("YOLOv8n FP32 Latency Comparison on NVIDIA Quadro P1000 (640x640, Batch=1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(e2e_vals) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p1 = charts_dir / "latency_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_files.append(p1.name)

    # Chart 2: End-to-End FPS
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    fps_core = [
        pt["throughput"]["end_to_end_fps"],
        ort_std["throughput"]["end_to_end_fps"],
        ort_iob["throughput"]["end_to_end_fps"],
    ]
    fps_disk = [
        pt["throughput"]["end_to_end_with_disk_read_fps"],
        ort_std["throughput"]["end_to_end_with_disk_read_fps"],
        ort_iob["throughput"]["end_to_end_with_disk_read_fps"],
    ]
    b1 = ax.bar(x - width / 2, fps_core, width, label="Core End-to-End FPS (In-Memory Frame)", color="#55A868")
    b2 = ax.bar(x + width / 2, fps_disk, width, label="End-to-End FPS (Incl. Disk JPEG Decode)", color="#8172B3")
    _annotate_bars(ax, b1, "{:.1f}")
    _annotate_bars(ax, b2, "{:.1f}")
    ax.set_ylabel("Frames Per Second (FPS) — Higher is Better")
    ax.set_title("YOLOv8n FP32 End-to-End Application FPS on Quadro P1000")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(fps_core) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    p2 = charts_dir / "fps_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_files.append(p2.name)

    # Chart 3: Device-Level GPU VRAM Delta & Peak (MiB)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    vram_deltas = [
        pt["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
        ort_std["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
        ort_iob["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
    ]
    bars = ax.bar(x, vram_deltas, width=0.48, color=colors)
    _annotate_bars(ax, bars, "{:.1f} MiB")
    ax.set_ylabel("Incremental Device VRAM Usage (MiB) — Lower is Better")
    ax.set_title("Device-Level GPU VRAM Footprint Above WDDM Baseline (nvidia-smi)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(vram_deltas) * 1.28, 50.0))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p3 = charts_dir / "gpu_memory_comparison.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_files.append(p3.name)

    # Chart 4: Peak Host Process Physical RAM (RSS MiB)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    ram_peaks = [
        pt["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
        ort_std["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
        ort_iob["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
    ]
    bars = ax.bar(x, ram_peaks, width=0.48, color=colors)
    _annotate_bars(ax, bars, "{:.1f} MiB")
    ax.set_ylabel("Peak Process RSS RAM (MiB) — Lower is Better")
    ax.set_title("Isolated Worker Peak Host Physical RAM (RSS)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(ram_peaks) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p4 = charts_dir / "host_ram_comparison.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_files.append(p4.name)

    # Chart 5: Model Artifact File Size on Disk (MiB)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=150)
    m_labels = ["PyTorch Checkpoint\n(yolov8n.pt)", "ONNX Opset 12 FP32\n(yolov8n.onnx)"]
    m_sizes = [pt["model_size_mb"], ort_iob["model_size_mb"]]
    bars = ax.bar(np.arange(2), m_sizes, width=0.45, color=["#4C72B0", "#55A868"])
    _annotate_bars(ax, bars, "{:.3f} MiB")
    ax.set_ylabel("Artifact File Size (MiB)")
    ax.set_title("Model File Size Comparison on Disk")
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0, max(m_sizes) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p5 = charts_dir / "model_size_comparison.png"
    fig.savefig(p5)
    plt.close(fig)
    saved_files.append(p5.name)

    return saved_files


def _write_multi_worker_benchmark_csv(csv_path: Path, workers: list[dict[str, Any]]) -> None:
    """Write benchmark.csv containing one standardized row per isolated backend/mode worker."""
    rows: list[dict[str, Any]] = []
    for w in workers:
        lat = w["latencies_ms"]
        mem = w["memory"]
        thr = w["throughput"]
        iso = w["isolated_forward_timing_available"]
        rows.append(
            {
                "worker_kind": w["worker_kind"],
                "backend": w["backend"],
                "execution_mode": w["execution_mode"],
                "precision": "FP32",
                "input_shape": "(1, 3, 640, 640)",
                "repeats": w["repeats"],
                "total_measured_iterations": w["total_measured_iterations"],
                "model_size_mb": w["model_size_mb"],
                "model_load_ms": w["model_load_ms"],
                "preprocess_mean_ms": lat["preprocess"]["mean_ms"],
                "h2d_mean_ms": lat["host_to_device"]["mean_ms"] if iso else "",
                "gpu_inference_mean_ms": lat["gpu_inference"]["mean_ms"] if iso else "",
                "gpu_inference_median_ms": lat["gpu_inference"]["median_ms"] if iso else "",
                "gpu_inference_p95_ms": lat["gpu_inference"]["p95_ms"] if iso else "",
                "gpu_inference_p99_ms": lat["gpu_inference"]["p99_ms"] if iso else "",
                "d2h_mean_ms": lat["device_to_host"]["mean_ms"] if iso else "",
                "combined_h2d_compute_d2h_mean_ms": lat["combined_h2d_compute_d2h"]["mean_ms"],
                "postprocess_mean_ms": lat["postprocess"]["mean_ms"],
                "end_to_end_mean_ms": lat["end_to_end"]["mean_ms"],
                "end_to_end_median_ms": lat["end_to_end"]["median_ms"],
                "end_to_end_p95_ms": lat["end_to_end"]["p95_ms"],
                "end_to_end_p99_ms": lat["end_to_end"]["p99_ms"],
                "end_to_end_with_disk_mean_ms": lat["end_to_end_with_disk_read"]["mean_ms"],
                "inference_only_fps": thr["inference_only_fps"] if iso else "",
                "end_to_end_fps": thr["end_to_end_fps"],
                "end_to_end_with_disk_fps": thr["end_to_end_with_disk_read_fps"],
                "device_vram_baseline_mb": mem["device_gpu_vram_mb"]["baseline_used_before_load_mb"],
                "device_vram_peak_mb": mem["device_gpu_vram_mb"]["observed_peak_used_mb"],
                "device_vram_incremental_delta_mb": mem["device_gpu_vram_mb"]["incremental_peak_delta_mb"],
                "process_rss_peak_mb": mem["process_ram_mb"]["rss_peak_during_benchmark_mb"],
                "pytorch_imported_in_worker": w["pytorch_imported_in_worker"],
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_onnx_comparison(worker_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute speedup, latency delta, FPS gain, and resource deltas vs. PyTorch FP32 baseline."""
    pt = worker_results["pytorch"]
    ort_std = worker_results["onnx_standard"]
    ort_iob = worker_results["onnx_iobinding"]

    pt_h2d_gpu_d2h = pt["latencies_ms"]["combined_h2d_compute_d2h"]["mean_ms"]
    iob_h2d_gpu_d2h = ort_iob["latencies_ms"]["combined_h2d_compute_d2h"]["mean_ms"]

    return {
        "reference_backend": "pytorch",
        "historical_pytorch_reference": HISTORICAL_PYTORCH_REFERENCE,
        "onnx_standard_vs_pytorch": {
            "core_end_to_end_ms": compute_relative_change(
                pt["latencies_ms"]["end_to_end"]["mean_ms"],
                ort_std["latencies_ms"]["end_to_end"]["mean_ms"],
            ),
            "end_to_end_with_disk_ms": compute_relative_change(
                pt["latencies_ms"]["end_to_end_with_disk_read"]["mean_ms"],
                ort_std["latencies_ms"]["end_to_end_with_disk_read"]["mean_ms"],
            ),
            "combined_h2d_compute_d2h_ms": compute_relative_change(
                pt_h2d_gpu_d2h,
                ort_std["latencies_ms"]["combined_h2d_compute_d2h"]["mean_ms"],
            ),
            "end_to_end_fps": compute_relative_change(
                pt["throughput"]["end_to_end_fps"],
                ort_std["throughput"]["end_to_end_fps"],
            ),
            "device_vram_delta_mb": compute_relative_change(
                pt["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
                ort_std["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
            ),
            "process_rss_peak_mb": compute_relative_change(
                pt["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
                ort_std["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
            ),
            "model_size_mb": compute_relative_change(pt["model_size_mb"], ort_std["model_size_mb"]),
        },
        "onnx_iobinding_vs_pytorch": {
            "gpu_forward_ms": compute_relative_change(
                pt["latencies_ms"]["gpu_inference"]["mean_ms"],
                ort_iob["latencies_ms"]["gpu_inference"]["mean_ms"],
            ),
            "combined_h2d_compute_d2h_ms": compute_relative_change(pt_h2d_gpu_d2h, iob_h2d_gpu_d2h),
            "core_end_to_end_ms": compute_relative_change(
                pt["latencies_ms"]["end_to_end"]["mean_ms"],
                ort_iob["latencies_ms"]["end_to_end"]["mean_ms"],
            ),
            "end_to_end_with_disk_ms": compute_relative_change(
                pt["latencies_ms"]["end_to_end_with_disk_read"]["mean_ms"],
                ort_iob["latencies_ms"]["end_to_end_with_disk_read"]["mean_ms"],
            ),
            "end_to_end_fps": compute_relative_change(
                pt["throughput"]["end_to_end_fps"],
                ort_iob["throughput"]["end_to_end_fps"],
            ),
            "device_vram_delta_mb": compute_relative_change(
                pt["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
                ort_iob["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"] or 0.0,
            ),
            "process_rss_peak_mb": compute_relative_change(
                pt["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
                ort_iob["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
            ),
            "model_size_mb": compute_relative_change(pt["model_size_mb"], ort_iob["model_size_mb"]),
        },
        "onnx_iobinding_vs_onnx_standard": {
            "combined_h2d_compute_d2h_ms": compute_relative_change(
                ort_std["latencies_ms"]["combined_h2d_compute_d2h"]["mean_ms"],
                iob_h2d_gpu_d2h,
            ),
            "core_end_to_end_ms": compute_relative_change(
                ort_std["latencies_ms"]["end_to_end"]["mean_ms"],
                ort_iob["latencies_ms"]["end_to_end"]["mean_ms"],
            ),
            "end_to_end_fps": compute_relative_change(
                ort_std["throughput"]["end_to_end_fps"],
                ort_iob["throughput"]["end_to_end_fps"],
            ),
        },
    }


def _write_comparison_csv(csv_path: Path, comparison: dict[str, Any]) -> None:
    """Write flat comparison.csv table summarizing key speedup and resource deltas."""
    rows: list[dict[str, Any]] = []
    for pair_name in ("onnx_standard_vs_pytorch", "onnx_iobinding_vs_pytorch", "onnx_iobinding_vs_onnx_standard"):
        metrics = comparison[pair_name]
        for metric_name, vals in metrics.items():
            rows.append(
                {
                    "comparison": pair_name,
                    "metric": metric_name,
                    "baseline_value": vals["baseline"],
                    "candidate_value": vals["candidate"],
                    "delta": vals["delta"],
                    "percent_change": vals["percent_change"],
                    "speedup_ratio": vals["speedup_ratio"],
                }
            )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_onnx_summary_md(
    md_path: Path,
    run_id: str,
    export_meta: dict[str, Any],
    workers: dict[str, dict[str, Any]],
    comparison: dict[str, Any],
    num_val: dict[str, Any],
) -> None:
    """Generate comprehensive Markdown summary report for an ONNX run."""
    pt = workers["pytorch"]
    ort_std = workers["onnx_standard"]
    ort_iob = workers["onnx_iobinding"]
    cmp_iob = comparison["onnx_iobinding_vs_pytorch"]
    cmp_std = comparison["onnx_standard_vs_pytorch"]
    raw_m = num_val["raw_tensor_metrics"]
    det_m = num_val["detection_consistency"]
    prof = ort_iob.get("onnx_profiler_verification") or {}

    lines = [
        f"# ONNX Runtime GPU Benchmark & Validation Summary (`{run_id}`)",
        "",
        "## 1. Artifact Provenance",
        f"- **Source PyTorch Checkpoint:** `{export_meta['source_checkpoint_path']}` (`{round(export_meta['source_checkpoint_size_bytes'] / (1024 * 1024), 3)} MiB`, SHA-256: `{export_meta['source_checkpoint_sha256']}`)",
        f"- **Exported ONNX Model:** `{export_meta['onnx_path']}` (`{export_meta['onnx_size_mb']} MiB`, Opset `{export_meta['structural_validation']['primary_opset']}`, Nodes `{export_meta['structural_validation']['num_nodes']}`, SHA-256: `{export_meta['onnx_sha256']}`)",
        "",
        "## 2. Process-Isolated Latency & Throughput Comparison (`FP32`, `1x3x640x640`)",
        "",
        "| Metric | PyTorch FP32 (Re-run) | ONNX Runtime (`standard`) | ONNX Runtime (`iobinding`) | ORT `iobinding` vs PyTorch |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Model / Session Load (ms) | {pt['model_load_ms']:.2f} | {ort_std['model_load_ms']:.2f} | {ort_iob['model_load_ms']:.2f} | — |",
        f"| Preprocessing Mean (ms) | {pt['latencies_ms']['preprocess']['mean_ms']:.3f} | {ort_std['latencies_ms']['preprocess']['mean_ms']:.3f} | {ort_iob['latencies_ms']['preprocess']['mean_ms']:.3f} | — |",
        f"| Host-to-Device Mean (ms) | {pt['latencies_ms']['host_to_device']['mean_ms']:.3f} | *(in session.run)* | {ort_iob['latencies_ms']['host_to_device']['mean_ms']:.3f} | — |",
        f"| Synchronized Forward Mean (ms) | {pt['latencies_ms']['gpu_inference']['mean_ms']:.3f} | N/A | {ort_iob['latencies_ms']['gpu_inference']['mean_ms']:.3f} | {cmp_iob['gpu_forward_ms']['percent_change']:+.2f}% ({cmp_iob['gpu_forward_ms']['speedup_ratio']:.2f}x) |",
        f"| Combined Mean (ms) | {pt['latencies_ms']['combined_h2d_compute_d2h']['mean_ms']:.3f} | {ort_std['latencies_ms']['combined_h2d_compute_d2h']['mean_ms']:.3f} | {ort_iob['latencies_ms']['combined_h2d_compute_d2h']['mean_ms']:.3f} | {cmp_iob['combined_h2d_compute_d2h_ms']['percent_change']:+.2f}% |",
        f"| Device-to-Host Mean (ms) | {pt['latencies_ms']['device_to_host']['mean_ms']:.3f} | *(in session.run)* | {ort_iob['latencies_ms']['device_to_host']['mean_ms']:.3f} | — |",
        f"| Postprocessing Mean (ms) | {pt['latencies_ms']['postprocess']['mean_ms']:.3f} | {ort_std['latencies_ms']['postprocess']['mean_ms']:.3f} | {ort_iob['latencies_ms']['postprocess']['mean_ms']:.3f} | — |",
        f"| **Core End-to-End Mean (ms)** | **{pt['latencies_ms']['end_to_end']['mean_ms']:.3f}** | **{ort_std['latencies_ms']['end_to_end']['mean_ms']:.3f}** | **{ort_iob['latencies_ms']['end_to_end']['mean_ms']:.3f}** | **{cmp_iob['core_end_to_end_ms']['percent_change']:+.2f}% ({cmp_iob['core_end_to_end_ms']['speedup_ratio']:.2f}x)** |",
        f"| Core End-to-End P95 / P99 (ms) | {pt['latencies_ms']['end_to_end']['p95_ms']:.2f} / {pt['latencies_ms']['end_to_end']['p99_ms']:.2f} | {ort_std['latencies_ms']['end_to_end']['p95_ms']:.2f} / {ort_std['latencies_ms']['end_to_end']['p99_ms']:.2f} | {ort_iob['latencies_ms']['end_to_end']['p95_ms']:.2f} / {ort_iob['latencies_ms']['end_to_end']['p99_ms']:.2f} | — |",
        f"| **Core End-to-End FPS** | **{pt['throughput']['end_to_end_fps']:.2f}** | **{ort_std['throughput']['end_to_end_fps']:.2f}** ({cmp_std['end_to_end_fps']['percent_change']:+.2f}%) | **{ort_iob['throughput']['end_to_end_fps']:.2f}** | **{cmp_iob['end_to_end_fps']['percent_change']:+.2f}%** |",
        f"| End-to-End FPS (incl. Disk Decode) | {pt['throughput']['end_to_end_with_disk_read_fps']:.2f} | {ort_std['throughput']['end_to_end_with_disk_read_fps']:.2f} | {ort_iob['throughput']['end_to_end_with_disk_read_fps']:.2f} | — |",
        f"| Incremental Device VRAM Delta (MiB) | +{pt['memory']['device_gpu_vram_mb']['incremental_peak_delta_mb']} | +{ort_std['memory']['device_gpu_vram_mb']['incremental_peak_delta_mb']} | +{ort_iob['memory']['device_gpu_vram_mb']['incremental_peak_delta_mb']} | {cmp_iob['device_vram_delta_mb']['delta']:+.1f} MiB |",
        f"| Peak Process RSS RAM (MiB) | {pt['memory']['process_ram_mb']['rss_peak_during_benchmark_mb']:.2f} | {ort_std['memory']['process_ram_mb']['rss_peak_during_benchmark_mb']:.2f} | {ort_iob['memory']['process_ram_mb']['rss_peak_during_benchmark_mb']:.2f} | {cmp_iob['process_rss_peak_mb']['delta']:+.2f} MiB |",
        f"| Model File Size (MiB) | {pt['model_size_mb']:.3f} | {ort_std['model_size_mb']:.3f} | {ort_iob['model_size_mb']:.3f} | {cmp_iob['model_size_mb']['percent_change']:+.2f}% |",
        "",
        "## 3. GPU Profiler & Numerical Validation Summary",
        f"- **ONNX Runtime Worker PyTorch Isolation:** `pytorch_imported = {ort_iob['pytorch_imported_in_worker']}`",
        f"- **Profiled Nodes:** `{prof.get('cuda_executed_nodes_count', 0)}` CUDA nodes, `{prof.get('cpu_assigned_nodes_count', 0)}` CPU nodes (`0` unintended compute fallbacks)",
        f"- **Numerical Validation (`{num_val['images_evaluated']}` images, `{num_val['total_tensor_elements_compared']}` elements):** Max Abs Error `{raw_m['max_abs_error']:.6f}`, Mean Abs Error `{raw_m['mean_abs_error']:.8f}`",
        f"- **Class-Aware Detection Matching:** `{det_m['exact_count_agreement_images']}/{num_val['images_evaluated']}` exact count agreement, `{det_m['total_matched_pairs']}` matched detections, Min Matched IoU `{det_m['matched_box_iou_min']:.6f}`, Max Conf Diff `{det_m['matched_conf_abs_diff_max']:.6f}`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# 4. Top-Level Pipeline Stages (`baseline`, `export`, `onnx`)
# ============================================================================


def run_onnx_stage(
    source: Path | None = None,
    pt_weights_path: Path | None = None,
    onnx_weights_path: Path | None = None,
    device: str = "cuda:0",
    imgsz: int = 640,
    batch_size: int = 1,
    precision: str = "fp32",
    conf_threshold: float = inference.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = inference.DEFAULT_IOU_THRESHOLD,
    max_detections: int = inference.DEFAULT_MAX_DETECTIONS,
    warmup_iterations: int = 20,
    measured_iterations: int = 100,
    repeats: int = 2,
    sample_count: int = 8,
    force_export: bool = False,
    results_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute complete ONNX export/validation, isolated benchmarks, and comparison reporting."""
    log = logger or utils.configure_logging()

    if batch_size != 1:
        raise ValueError(f"fixed-shape pipeline requires `--batch-size 1`, got {batch_size}.")
    if precision.lower() != "fp32":
        raise ValueError(f"pipeline requires `--precision fp32`, got `{precision}`.")
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"`--imgsz` must be a positive multiple of 32, got {imgsz}.")
    if warmup_iterations < 0 or measured_iterations < 1 or repeats < 1:
        raise ValueError("`--warmup >= 0`, `--iterations >= 1`, and `--repeats >= 1` are required.")
    if not (0.0 < conf_threshold <= 1.0) or not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("`--conf` must be in (0, 1] and `--iou` must be in [0, 1].")
    if max_detections < 1 or sample_count < 0:
        raise ValueError("`--max-det >= 1` and `--sample-count >= 0` are required.")

    if pt_weights_path is not None and not pt_weights_path.expanduser().resolve().is_file():
        raise FileNotFoundError(
            f"Source PyTorch checkpoint `{pt_weights_path.expanduser().resolve()}` was not found. "
            "Why: Pretrained weights do not exist at the specified `--weights` path. "
            "Next: Verify `--weights` or omit it to use `models/yolov8n.pt`."
        )

    prevalidated_source: Path | None = None
    prevalidated_images: list[Path] | None = None
    if source is not None:
        prevalidated_source = source.expanduser().resolve()
        prevalidated_images = inference.collect_image_paths(prevalidated_source)

    run_dir = create_unique_run_dir(results_root)
    file_handler = utils.add_file_log_handler(log, run_dir / "run.log")

    try:
        log.info("=== ONNX Export, Validation & Process-Isolated GPU Benchmark (`%s`) ===", run_dir.name)
        utils.configure_local_runtime_dirs()

        # 1. Ensure model artifacts & test dataset
        export_meta = export_onnx.export_yolov8n_to_onnx(
            weights_path=pt_weights_path,
            onnx_output_path=onnx_weights_path,
            imgsz=imgsz,
            batch_size=batch_size,
            opset=export_onnx.DEFAULT_ONNX_OPSET,
            device=device,
            force=force_export,
            logger=log,
        )
        resolved_pt = Path(export_meta["source_checkpoint_path"])
        resolved_onnx = Path(export_meta["onnx_path"])

        dataset_meta = inference.ensure_coco128_dataset(logger=log)
        if prevalidated_source is not None and prevalidated_images is not None:
            resolved_source = prevalidated_source
            bench_images = prevalidated_images
        else:
            resolved_source = Path(dataset_meta["images_dir"])
            bench_images = inference.collect_image_paths(resolved_source)
        log.info("Validated benchmark image source: %d image(s) from `%s`.", len(bench_images), resolved_source)

        # Build numerical validation image list (samples + all COCO128 images = 130 images when default source)
        val_images: list[Path] = []
        samples_dir = Path(dataset_meta["samples_dir"])
        if source is None and samples_dir.is_dir():
            for sp in sorted(samples_dir.iterdir()):
                if sp.is_file() and sp.suffix.lower() in inference.SUPPORTED_IMAGE_EXTENSIONS:
                    val_images.append(sp)
        for p in bench_images:
            if p not in val_images:
                val_images.append(p)

        # 2. Sequential process-isolated benchmarks
        worker_order = [
            ("pytorch", resolved_pt, 0),
            ("onnx_standard", resolved_onnx, 0),
            ("onnx_iobinding", resolved_onnx, sample_count),
        ]
        worker_results: dict[str, dict[str, Any]] = {}

        for w_kind, m_path, s_cnt in worker_order:
            log.info(
                "Launching isolated benchmark subprocess for `%s` (%d warm-up, %d x %d measured iterations)...",
                w_kind,
                warmup_iterations,
                repeats,
                measured_iterations,
            )
            w_res = _spawn_benchmark_subprocess(
                {
                    "worker_kind": w_kind,
                    "model_path": str(m_path),
                    "image_paths": [str(p) for p in bench_images],
                    "device": device,
                    "imgsz": imgsz,
                    "conf_threshold": conf_threshold,
                    "iou_threshold": iou_threshold,
                    "max_detections": max_detections,
                    "warmup_iterations": warmup_iterations,
                    "measured_iterations": measured_iterations,
                    "repeats": repeats,
                    "collect_samples_count": s_cnt,
                    "samples_output_dir": str(run_dir / "inference_samples") if s_cnt > 0 else None,
                }
            )
            worker_results[w_kind] = w_res
            log.info(
                "  [%s] E2E Mean: %.3f ms (%.2f FPS) | Peak RSS: %.1f MiB | VRAM Delta: +%s MiB",
                w_kind,
                w_res["latencies_ms"]["end_to_end"]["mean_ms"],
                w_res["throughput"]["end_to_end_fps"],
                w_res["memory"]["process_ram_mb"]["rss_peak_during_benchmark_mb"],
                w_res["memory"]["device_gpu_vram_mb"]["incremental_peak_delta_mb"],
            )

        # 3. Process-isolated raw numerical & class-aware detection validation
        log.info(
            "Running process-isolated raw numerical & class-aware detection validation across %d image(s)...",
            len(val_images),
        )
        numerical_report = run_isolated_numerical_validation(
            pt_weights=resolved_pt,
            onnx_weights=resolved_onnx,
            image_paths=val_images,
            device=device,
            imgsz=imgsz,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        log.info(
            "Numerical validation complete: Max Abs Error=%.6f | Mean Abs Error=%.8f | Count Agreement=%d/%d | Min Matched IoU=%.6f",
            numerical_report["raw_tensor_metrics"]["max_abs_error"],
            numerical_report["raw_tensor_metrics"]["mean_abs_error"],
            numerical_report["detection_consistency"]["exact_count_agreement_images"],
            numerical_report["images_evaluated"],
            numerical_report["detection_consistency"]["matched_box_iou_min"],
        )

        # 4. Compute comparisons, render charts, and save structured outputs
        comparison_payload = _build_onnx_comparison(worker_results)
        chart_files = _generate_onnx_charts(run_dir / "charts", worker_results)

        ram_total_mb, ram_avail_mb = utils.get_host_ram_mb()
        environment_payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "cpu_processor": platform.processor(),
            "cpu_logical_cores": os.cpu_count(),
            "host_ram_mb": {"total_mb": ram_total_mb, "available_mb": ram_avail_mb},
            "gpu": utils.query_nvidia_smi(),
            "installed_packages": utils.get_installed_package_versions(),
            "onnx_artifact": export_meta,
            "dataset_provenance": dataset_meta,
        }

        predictions_records = worker_results["onnx_iobinding"].pop("predictions", [])
        worker_results["pytorch"].pop("predictions", None)
        worker_results["onnx_standard"].pop("predictions", None)

        benchmark_payload = {
            "run_id": run_dir.name,
            "timestamp": environment_payload["timestamp"],
            "stage": "onnx",
            "configuration": {
                "stage": "onnx",
                "device": device,
                "precision": "fp32",
                "batch_size": batch_size,
                "imgsz": imgsz,
                "input_tensor_shape": [batch_size, 3, imgsz, imgsz],
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "max_detections": max_detections,
                "warmup_iterations": warmup_iterations,
                "measured_iterations_per_repeat": measured_iterations,
                "repeats": repeats,
                "source_path": str(resolved_source),
                "unique_source_images": len(bench_images),
            },
            "workers": worker_results,
            "charts_generated": chart_files,
        }

        (run_dir / "environment.json").write_text(json.dumps(environment_payload, indent=2), encoding="utf-8")
        (run_dir / "benchmark.json").write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
        (run_dir / "comparison.json").write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
        (run_dir / "numerical_validation.json").write_text(json.dumps(numerical_report, indent=2), encoding="utf-8")
        (run_dir / "predictions.json").write_text(
            json.dumps(
                {
                    "backend": "onnxruntime",
                    "execution_mode": "iobinding",
                    "model_path": str(resolved_onnx),
                    "onnx_sha256": export_meta["onnx_sha256"],
                    "input_shape": [1, 3, imgsz, imgsz],
                    "conf_threshold": conf_threshold,
                    "iou_threshold": iou_threshold,
                    "images": predictions_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_multi_worker_benchmark_csv(
            run_dir / "benchmark.csv",
            [worker_results["pytorch"], worker_results["onnx_standard"], worker_results["onnx_iobinding"]],
        )
        _write_comparison_csv(run_dir / "comparison.csv", comparison_payload)
        _write_onnx_summary_md(
            run_dir / "summary.md",
            run_id=run_dir.name,
            export_meta=export_meta,
            workers=worker_results,
            comparison=comparison_payload,
            num_val=numerical_report,
        )

        log.info("ONNX benchmark & validation complete. Artifacts written to `%s`.", run_dir)
        return {
            "run_dir": str(run_dir),
            "benchmark": benchmark_payload,
            "comparison": comparison_payload,
            "numerical_validation": numerical_report,
        }
    finally:
        log.removeHandler(file_handler)
        file_handler.close()


# Standalone PyTorch baseline CSV
def _write_baseline_csv(csv_path: Path, worker_res: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Write single-row benchmark.csv for standalone `--stage baseline` runs."""
    lat = worker_res["latencies_ms"]
    mem = worker_res["memory"]
    thr = worker_res["throughput"]
    row = {
        "backend": "pytorch",
        "model": "yolov8n",
        "precision": "FP32",
        "device": cfg["device"],
        "input_shape": f"(1, 3, {cfg['imgsz']}, {cfg['imgsz']})",
        "warmup_iterations": cfg["warmup_iterations"],
        "measured_iterations": cfg["measured_iterations"],
        "model_size_mb": worker_res["model_size_mb"],
        "model_load_ms": worker_res["model_load_ms"],
        "preprocess_mean_ms": lat["preprocess"]["mean_ms"],
        "h2d_mean_ms": lat["host_to_device"]["mean_ms"],
        "gpu_inference_mean_ms": lat["gpu_inference"]["mean_ms"],
        "gpu_inference_median_ms": lat["gpu_inference"]["median_ms"],
        "gpu_inference_p95_ms": lat["gpu_inference"]["p95_ms"],
        "gpu_inference_p99_ms": lat["gpu_inference"]["p99_ms"],
        "d2h_mean_ms": lat["device_to_host"]["mean_ms"],
        "postprocess_mean_ms": lat["postprocess"]["mean_ms"],
        "end_to_end_mean_ms": lat["end_to_end"]["mean_ms"],
        "end_to_end_median_ms": lat["end_to_end"]["median_ms"],
        "end_to_end_p95_ms": lat["end_to_end"]["p95_ms"],
        "end_to_end_p99_ms": lat["end_to_end"]["p99_ms"],
        "inference_only_throughput_fps": thr["inference_only_fps"],
        "end_to_end_application_fps": thr["end_to_end_fps"],
        "end_to_end_with_disk_read_fps": thr["end_to_end_with_disk_read_fps"],
        "pytorch_peak_allocated_mb": mem["pytorch_allocator_mb"]["peak_allocated_mb"],
        "device_vram_delta_mb": mem["device_gpu_vram_mb"]["incremental_peak_delta_mb"],
        "process_rss_peak_mb": mem["process_ram_mb"]["rss_peak_during_benchmark_mb"],
    }
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def run_pytorch_baseline_stage(
    source: Path | None = None,
    weights_path: Path | None = None,
    device: str = "cuda:0",
    imgsz: int = 640,
    batch_size: int = 1,
    precision: str = "fp32",
    conf_threshold: float = inference.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = inference.DEFAULT_IOU_THRESHOLD,
    max_detections: int = inference.DEFAULT_MAX_DETECTIONS,
    warmup_iterations: int = 20,
    measured_iterations: int = 100,
    sample_count: int = 8,
    results_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute standalone PyTorch FP32 baseline benchmark (`--stage baseline`)."""
    log = logger or utils.configure_logging()
    if batch_size != 1 or precision.lower() != "fp32":
        raise ValueError("`--stage baseline` requires `--batch-size 1` and `--precision fp32`.")
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"`--imgsz` must be a positive multiple of 32, got {imgsz}.")
    if warmup_iterations < 0 or measured_iterations < 1:
        raise ValueError("`--warmup >= 0` and `--iterations >= 1` are required.")
    if not (0.0 < conf_threshold <= 1.0) or not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("`--conf` must be in (0, 1] and `--iou` must be in [0, 1].")
    if max_detections < 1 or sample_count < 0:
        raise ValueError("`--max-det >= 1` and `--sample-count >= 0` are required.")

    prevalidated_weights: Path | None = None
    if weights_path is not None:
        prevalidated_weights = weights_path.expanduser().resolve()
        if not prevalidated_weights.is_file():
            raise FileNotFoundError(
                f"PyTorch weights file `{prevalidated_weights}` not found. "
                "Why: Checkpoint does not exist at the specified `--weights` path. "
                "Next: Verify `--weights` or omit it to use `models/yolov8n.pt`."
            )

    prevalidated_source: Path | None = None
    prevalidated_images: list[Path] | None = None
    if source is not None:
        prevalidated_source = source.expanduser().resolve()
        prevalidated_images = inference.collect_image_paths(prevalidated_source)

    run_dir = create_unique_run_dir(results_root)
    file_handler = utils.add_file_log_handler(log, run_dir / "run.log")

    try:
        log.info("=== PyTorch FP32 Baseline Stage (`%s`) ===", run_dir.name)
        if prevalidated_weights is not None:
            resolved_weights = prevalidated_weights
            w_bytes = resolved_weights.stat().st_size
            model_meta: dict[str, Any] = {
                "model_name": resolved_weights.stem,
                "task": "detect",
                "weights_path": str(resolved_weights),
                "file_size_bytes": w_bytes,
                "file_size_mb": round(w_bytes / (1024 * 1024), 3),
                "sha256": utils.compute_sha256(resolved_weights),
                "reused_existing": True,
            }
        else:
            model_meta = inference.ensure_yolov8n_weights(logger=log)
            resolved_weights = Path(model_meta["weights_path"])
        dataset_meta = inference.ensure_coco128_dataset(logger=log)
        if prevalidated_source is not None and prevalidated_images is not None:
            resolved_source = prevalidated_source
            image_paths = prevalidated_images
        else:
            resolved_source = Path(dataset_meta["images_dir"])
            image_paths = inference.collect_image_paths(resolved_source)

        w_res = _spawn_benchmark_subprocess(
            {
                "worker_kind": "pytorch",
                "model_path": str(resolved_weights),
                "image_paths": [str(p) for p in image_paths],
                "device": device,
                "imgsz": imgsz,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "max_detections": max_detections,
                "warmup_iterations": warmup_iterations,
                "measured_iterations": measured_iterations,
                "repeats": 1,
                "collect_samples_count": sample_count,
                "samples_output_dir": str(run_dir / "inference_samples"),
            }
        )

        predictions = w_res.pop("predictions", [])
        cfg = {
            "stage": "baseline",
            "device": device,
            "precision": "fp32",
            "batch_size": batch_size,
            "imgsz": imgsz,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "max_detections": max_detections,
            "warmup_iterations": warmup_iterations,
            "measured_iterations": measured_iterations,
            "source_path": str(resolved_source),
            "unique_source_images": len(image_paths),
        }
        ram_total_mb, ram_avail_mb = utils.get_host_ram_mb()
        env_payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "gpu": utils.query_nvidia_smi(),
            "host_ram_mb": {"total_mb": ram_total_mb, "available_mb": ram_avail_mb},
            "installed_packages": utils.get_installed_package_versions(),
            "model_provenance": model_meta,
            "dataset_provenance": dataset_meta,
        }
        bench_payload = {"run_id": run_dir.name, "configuration": cfg, "result": w_res}

        (run_dir / "environment.json").write_text(json.dumps(env_payload, indent=2), encoding="utf-8")
        (run_dir / "benchmark.json").write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
        (run_dir / "predictions.json").write_text(
            json.dumps({"backend": "pytorch", "images": predictions}, indent=2),
            encoding="utf-8",
        )
        _write_baseline_csv(run_dir / "benchmark.csv", w_res, cfg)
        (run_dir / "summary.md").write_text(
            f"# PyTorch FP32 Baseline Summary (`{run_dir.name}`)\n\n"
            f"- **GPU Forward Mean:** `{w_res['latencies_ms']['gpu_inference']['mean_ms']:.3f} ms`\n"
            f"- **Core End-to-End Mean:** `{w_res['latencies_ms']['end_to_end']['mean_ms']:.3f} ms` "
            f"(`{w_res['throughput']['end_to_end_fps']:.2f} FPS`)\n",
            encoding="utf-8",
        )
        return {"run_dir": str(run_dir), "benchmark": bench_payload}
    finally:
        log.removeHandler(file_handler)
        file_handler.close()


# ============================================================================
# 5. Interactive Menu & CLI Entry Point
# ============================================================================


def prepare_models(rebuild: bool, logger: logging.Logger) -> dict:
    """Acquire missing artifacts and verify trusted engine provenance in isolation."""
    from src import build_tensorrt as builder

    pt = builder.ONNX.with_suffix(".pt")
    if not pt.is_file():
        logger.info("Downloading the official YOLOv8n checkpoint")
        utils.download_file_atomic(inference.OFFICIAL_YOLOV8N_URL, pt, expected_sha256=builder.CHECKPOINT_SHA256)
    if utils.compute_sha256(pt) != builder.CHECKPOINT_SHA256:
        raise ValueError("Unexpected checkpoint hash. Restore official yolov8n.pt before continuing.")
    if not builder.ONNX.is_file():
        logger.info("Exporting the missing static ONNX model")
        subprocess.run([sys.executable, "-m", "src.export_onnx"], cwd=str(utils.get_repo_root()), check=True)

    logger.info("Checking the local TensorRT engine. A new build may take several minutes.")
    cmd = [sys.executable, "-m", "src.build_tensorrt"]
    if rebuild:
        cmd.append("--rebuild-engine")
    proc = subprocess.run(cmd, cwd=str(utils.get_repo_root()), capture_output=True, text=True)
    diagnostics = (proc.stdout + proc.stderr).strip()
    if proc.returncode:
        raise RuntimeError(f"TensorRT builder failed. {diagnostics}")
    logger.info("%s", diagnostics.removeprefix("[INFO] "))
    engine = json.loads(builder.METADATA.read_text(encoding="utf-8"))
    return engine


def run_tensorrt_stage(
    args: argparse.Namespace, source: Path | None, logger: logging.Logger,
) -> Path:
    """Build in isolation and validate native FP32 predictions against PyTorch."""
    from src import build_tensorrt as builder

    if args.weights or args.onnx_model or args.force_export:
        raise ValueError("TensorRT uses the official local artifacts. Omit model overrides and --force-export.")
    if args.batch_size != 1 or args.imgsz != 640 or args.device != "cuda:0" or args.precision != "fp32":
        raise ValueError("Use --device cuda:0 --imgsz 640 --precision fp32 --batch-size 1 for TensorRT.")
    if not (0 < args.conf <= 1 and 0 <= args.iou <= 1 and args.max_det > 0 and args.sample_count >= 0):
        raise ValueError("Check --conf, --iou, --max-det and --sample-count. Use defaults to retry.")
    if source is not None:
        images = inference.collect_image_paths(source)
    else:
        dataset = inference.ensure_coco128_dataset(logger=logger)
        images = sorted(Path(dataset["samples_dir"]).glob("*.jpg"))
        images.extend(inference.collect_image_paths(Path(dataset["images_dir"])))

    run_dir = create_unique_run_dir(args.results_dir)
    handler = utils.add_file_log_handler(logger, run_dir / "run.log")
    try:
        logger.info("TensorRT FP32 validation output %s", run_dir)
        engine = prepare_models(args.rebuild_engine, logger)
        pt = builder.ONNX.with_suffix(".pt")
        environment = {
            "engine": engine, "packages": utils.get_installed_package_versions(),
            "python": platform.python_version(), "platform": platform.platform(),
            "max_detections": args.max_det, "confidence": args.conf, "iou": args.iou,
        }
        (run_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
        logger.info("Comparing isolated PyTorch and TensorRT predictions on %d images", len(images))
        report = run_isolated_numerical_validation(
            pt, builder.ONNX, images, conf_threshold=args.conf, iou_threshold=args.iou,
            max_detections=args.max_det, tensorrt_dir=run_dir, sample_count=args.sample_count,
        )
        raw = report["raw_tensor_metrics"]
        det = report["detection_consistency"]
        passed = report["passed"]
        (run_dir / "numerical_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = (
            f"# TensorRT FP32 validation on {len(images)} images\n\n"
            f"**{'PASS' if passed else 'FAIL'}** against PyTorch at 640 x 640, batch 1.\n\n"
            f"- Maximum raw absolute error was {raw['max_abs_error']}.\n"
            f"- Matched {det['total_matched_pairs']} of {det['total_pytorch_detections']} "
            f"PyTorch detections with {det['total_tensorrt_detections']} TensorRT detections.\n"
            f"- Minimum matched IoU was {det['matched_box_iou_min']}.\n"
            f"- Maximum confidence difference was {det['matched_conf_abs_diff_max']}.\n\n"
            "This comparison measures detection agreement. Labeled accuracy remains unevaluated.\n"
        )
        (run_dir / "summary.md").write_text(summary, encoding="utf-8")
        if not passed:
            raise RuntimeError(f"TensorRT parity check failed. Inspect {run_dir / 'numerical_validation.json'}.")
        logger.info("TensorRT validation PASS. Saved predictions and reports to %s", run_dir)
        return run_dir
    except Exception as exc:
        logger.error("TensorRT stage failed. %s", exc)
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def _prompt_interactive_options() -> tuple[str, Path | None] | None:
    """Display interactive stage selector when `run_pipeline.bat` is run without arguments."""
    print("============================================================================")
    print(" YOLO Inference Optimization Pipeline")
    print("============================================================================")
    print("  [1] Run ONNX Runtime GPU inference, validation & comparison (Default)")
    print("  [2] Run ONNX Runtime GPU on a custom image or folder path")
    print("  [3] Export YOLOv8n PyTorch (.pt) -> ONNX (.onnx, Opset 12) only")
    print("  [4] Run PyTorch FP32 baseline only")
    print("  [5] Build or reuse TensorRT FP32 engine and validate detections")
    print("  [6] Benchmark all four configurations and evaluate COCO accuracy")
    print("  [7] Prepare artifacts and run the full comparison")
    print("  [Q] Quit")
    choice = input("Select option [1]: ").strip().lower()

    if choice in ("", "1"):
        return "onnx", None
    if choice == "2":
        raw_path = input("Enter path to image file or folder: ").strip().strip('"')
        if not raw_path:
            raise ValueError("No source path entered.")
        return "onnx", Path(raw_path)
    if choice == "3":
        return "export", None
    if choice == "4":
        return "baseline", None
    if choice == "5":
        return "tensorrt", None
    if choice in ("6", "7"):
        return ("benchmark" if choice == "6" else "all"), None
    if choice in ("q", "quit", "exit"):
        return None
    raise ValueError(f"Unrecognized menu selection `{choice}`. Choose 1 to 7 or Q.")


def validate_stage_selection(stage: str) -> str:
    """Validate requested stage name and reject unimplemented future stages explicitly."""
    normalized = stage.strip().lower()
    if normalized in IMPLEMENTED_STAGES:
        return normalized
    raise ValueError(
        f"Unknown pipeline stage `{stage}`. "
        f"Supported stages are {', '.join(IMPLEMENTED_STAGES)}."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build minimal, validated CLI parser for `run_pipeline.bat` and `src.benchmark`."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline.bat",
        description="YOLOv8n on PyTorch, ONNX Runtime GPU and native TensorRT.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Choose baseline, export, onnx, tensorrt, benchmark or all.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional path to an input image or directory of images (defaults to COCO128 images).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional path to PyTorch `.pt` checkpoint (default: models/yolov8n.pt).",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=None,
        help="Optional path to `.onnx` model artifact (default: models/yolov8n.onnx).",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Target GPU device (default: cuda:0).")
    parser.add_argument("--imgsz", type=int, default=640, help="Fixed square input size (default: 640).")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1).")
    parser.add_argument("--precision", type=str, default="fp32", help="Precision (default: fp32).")
    parser.add_argument("--conf", type=float, default=inference.DEFAULT_CONF_THRESHOLD, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=inference.DEFAULT_IOU_THRESHOLD, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--max-det", type=int, default=inference.DEFAULT_MAX_DETECTIONS, help="Max detections (default: 300).")
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up iterations (default: 20).")
    parser.add_argument("--iterations", type=int, default=100, help="Measured iterations per repeat (default: 100).")
    parser.add_argument("--repeats", type=int, help="Repeats (default 2 for onnx, 3 for benchmark/all).")
    parser.add_argument("--accuracy-images", type=int, choices=(500, 5000), default=5000,
                        help="COCO val2017 evaluation size for benchmark/all (default 5000).")
    parser.add_argument("--sample-count", type=int, default=8, help="Annotated visual samples to save (default: 8).")
    parser.add_argument("--force-export", action="store_true", help="Force ONNX re-export even if valid artifact exists.")
    parser.add_argument("--rebuild-engine", action="store_true", help="Rebuild the local TensorRT engine.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Root output folder (default: results/).")
    parser.add_argument("--non-interactive", action="store_true", help="Disable interactive menu when no args provided.")

    # Internal subprocess worker flags (hidden from user CLI --help)
    parser.add_argument("--internal-worker-req", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--internal-worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--internal-numval-dump", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--internal-numval-compare", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `run_pipeline.bat` and `python -m src.benchmark`."""
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    # Dispatch hidden isolated subprocess workers immediately
    if args.internal_worker_req is not None and args.internal_worker_out is not None:
        req = json.loads(args.internal_worker_req.read_text(encoding="utf-8"))
        res = _execute_backend_worker(
            worker_kind=req["worker_kind"],
            model_path=Path(req["model_path"]),
            image_paths=[Path(p) for p in req["image_paths"]],
            device=req["device"],
            imgsz=int(req["imgsz"]),
            conf_threshold=float(req["conf_threshold"]),
            iou_threshold=float(req["iou_threshold"]),
            max_detections=int(req["max_detections"]),
            warmup_iterations=int(req["warmup_iterations"]),
            measured_iterations=int(req["measured_iterations"]),
            repeats=int(req["repeats"]),
            collect_samples_count=int(req.get("collect_samples_count", 0)),
            samples_output_dir=Path(req["samples_output_dir"]) if req.get("samples_output_dir") else None,
            profile_onnx=req.get("profile_onnx", True),
        )
        args.internal_worker_out.write_text(json.dumps(res), encoding="utf-8")
        return 0

    if args.internal_numval_dump is not None:
        cfg = json.loads(args.internal_numval_dump.read_text(encoding="utf-8"))
        imgs = [Path(p) for p in json.loads(Path(cfg["manifest_file"]).read_text(encoding="utf-8"))]
        _worker_dump_pytorch_reference(
            weights_path=Path(cfg["pt_weights"]),
            image_paths=imgs,
            device=cfg["device"],
            imgsz=int(cfg["imgsz"]),
            conf_threshold=float(cfg["conf_threshold"]),
            iou_threshold=float(cfg["iou_threshold"]),
            max_detections=int(cfg["max_detections"]),
            raw_bin_path=Path(cfg["raw_bin_file"]),
            dets_json_path=Path(cfg["dets_json_file"]),
        )
        return 0

    if args.internal_numval_compare is not None:
        cfg = json.loads(args.internal_numval_compare.read_text(encoding="utf-8"))
        imgs = [Path(p) for p in json.loads(Path(cfg["manifest_file"]).read_text(encoding="utf-8"))]
        _worker_compare_against_reference(
            onnx_path=Path(cfg["onnx_weights"]),
            image_paths=imgs,
            device=cfg["device"],
            imgsz=int(cfg["imgsz"]),
            conf_threshold=float(cfg["conf_threshold"]),
            iou_threshold=float(cfg["iou_threshold"]),
            max_detections=int(cfg["max_detections"]),
            raw_bin_path=Path(cfg["raw_bin_file"]),
            dets_json_path=Path(cfg["dets_json_file"]),
            report_out_path=Path(cfg["report_file"]),
            tensorrt_dir=Path(cfg["tensorrt_dir"]) if cfg["tensorrt_dir"] else None,
            sample_count=int(cfg["sample_count"]),
        )
        return 0

    logger = utils.configure_logging()

    try:
        selected_source = args.source
        if len(raw_argv) == 0 and not args.non_interactive and sys.stdin is not None and sys.stdin.isatty():
            interactive_choice = _prompt_interactive_options()
            if interactive_choice is None:
                logger.info("Pipeline cancelled by user.")
                return 0
            selected_stage, selected_source = interactive_choice
        else:
            selected_stage = validate_stage_selection(args.stage or "onnx")

        if selected_stage in ("benchmark", "all"):
            from src.comparison import run_comparison

            run_comparison(args, selected_source, logger)
            return 0
        if selected_stage == "tensorrt":
            run_tensorrt_stage(args, selected_source, logger)
            return 0
        if args.rebuild_engine:
            raise ValueError("--rebuild-engine requires --stage tensorrt, benchmark or all.")
        if selected_stage == "export":
            rec = export_onnx.export_yolov8n_to_onnx(
                weights_path=args.weights,
                onnx_output_path=args.onnx_model,
                imgsz=args.imgsz,
                batch_size=args.batch_size,
                opset=export_onnx.DEFAULT_ONNX_OPSET,
                device=args.device,
                force=args.force_export,
                logger=logger,
            )
            logger.info("Export output locations:")
            logger.info("  ONNX Model    : %s", rec["onnx_path"])
            logger.info("  ONNX Metadata : %s", Path(rec["onnx_path"]).parent / f"{Path(rec['onnx_path']).stem}_onnx_metadata.json")
            return 0

        if selected_stage == "baseline":
            res = run_pytorch_baseline_stage(
                source=selected_source,
                weights_path=args.weights,
                device=args.device,
                imgsz=args.imgsz,
                batch_size=args.batch_size,
                precision=args.precision,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                max_detections=args.max_det,
                warmup_iterations=args.warmup,
                measured_iterations=args.iterations,
                sample_count=args.sample_count,
                results_root=args.results_dir,
                logger=logger,
            )
            logger.info("Baseline output directory: %s", res["run_dir"])
            return 0

        res = run_onnx_stage(
            source=selected_source,
            pt_weights_path=args.weights,
            onnx_weights_path=args.onnx_model,
            device=args.device,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            precision=args.precision,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            max_detections=args.max_det,
            warmup_iterations=args.warmup,
            measured_iterations=args.iterations,
            repeats=2 if args.repeats is None else args.repeats,
            sample_count=args.sample_count,
            force_export=args.force_export,
            results_root=args.results_dir,
            logger=logger,
        )
        run_dir = Path(res["run_dir"])
        logger.info("Final output locations:")
        logger.info("  Summary Report       : %s", run_dir / "summary.md")
        logger.info("  Benchmark JSON / CSV : %s | %s", run_dir / "benchmark.json", run_dir / "benchmark.csv")
        logger.info("  Comparison JSON / CSV: %s | %s", run_dir / "comparison.json", run_dir / "comparison.csv")
        logger.info("  Numerical Validation : %s", run_dir / "numerical_validation.json")
        logger.info("  Predictions JSON     : %s", run_dir / "predictions.json")
        logger.info("  Comparison Charts    : %s", run_dir / "charts")
        logger.info("  Annotated Samples    : %s", run_dir / "inference_samples")
        logger.info("  Execution Log        : %s", run_dir / "run.log")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        logger.error("Invalid configuration or argument: %s", exc)
        return 2
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user.")
        return 130
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
