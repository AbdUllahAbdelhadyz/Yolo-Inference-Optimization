"""Reproducible PyTorch FP32 baseline benchmark and pipeline stage runner (Phase 2).

Measurement Boundaries:
    - Model loading (`model_load_ms`): Checkpoint read, Conv+BN fusion, FP32 transfer to
      `cuda:0`, `.eval()` transition, and `torch.cuda.synchronize()`. Measured once outside
      the inference loop.
    - Image decode (`image_load_ms`): Incremental per-iteration disk read + OpenCV BGR decode,
      tracked separately so storage I/O is transparent and never conflated with tensor compute.
    - Preprocessing (`preprocess_ms`): In-memory `640x640` letterbox resize, BGR->RGB,
      HWC->NCHW transpose, contiguous FP32 `[0, 1]` normalization.
    - Host-to-Device (`h2d_ms`): Synchronized host NumPy `(1, 3, 640, 640)` transfer to `cuda:0`.
    - GPU Inference (`gpu_inference_ms`): Raw FP32 forward pass measured via hardware CUDA
      events (`torch.cuda.Event(enable_timing=True)`) under `torch.inference_mode()`.
    - Device-to-Host (`d2h_ms`): Synchronized `(1, 84, 8400)` output copy from `cuda:0` to host.
    - Postprocessing (`postprocess_ms`): Output tensor validation, box decoding, confidence
      filtering (`0.25`), pure-NumPy class-aware NMS (`0.45`), box unpadding/rescaling & clipping.
    - End-to-End (`end_to_end_ms`): Synchronized wall-clock latency from start of in-memory
      preprocessing to completion of postprocessing (`preprocess` through `postprocess`).
    - Excluded from timed loop: Annotated image rendering, JSON/CSV/Markdown serialization,
      and Ultralytics consistency cross-checks execute strictly after timed iterations finish.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src import inference, utils

IMPLEMENTED_STAGES: tuple[str, ...] = ("baseline",)
PLANNED_FUTURE_STAGES: dict[str, str] = {
    "export": "Phase 3 (ONNX conversion and ONNX Runtime GPU inference)",
    "onnx": "Phase 3 (ONNX conversion and ONNX Runtime GPU inference)",
    "tensorrt": "Phase 4 (TensorRT 8.6.1 engine building and native inference)",
    "benchmark": "Phase 5 (Multi-backend benchmarking, accuracy validation, and charts)",
    "all": "Phase 5-6 (Full end-to-end multi-backend pipeline)",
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


def create_unique_run_dir(results_root: Path | None = None) -> Path:
    """Create a unique, non-overwriting `results/run_<timestamp>` output directory."""
    base = (results_root or (utils.get_repo_root() / "results")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    utils.ensure_free_disk_space(base, required_mb=100.0)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_benchmark_csv(csv_path: Path, summary_payload: dict[str, Any]) -> None:
    """Write flat tabular benchmark metrics for spreadsheet inspection and future comparisons."""
    lat = summary_payload["latencies_ms"]
    mem = summary_payload["memory"]
    cfg = summary_payload["configuration"]
    mdl = summary_payload["model"]

    row = {
        "backend": "pytorch",
        "model": mdl["model_name"],
        "precision": cfg["precision"].upper(),
        "device": cfg["device"],
        "input_shape": f"({cfg['batch_size']}, 3, {cfg['imgsz']}, {cfg['imgsz']})",
        "warmup_iterations": cfg["warmup_iterations"],
        "measured_iterations": cfg["measured_iterations"],
        "model_size_mb": mdl["file_size_mb"],
        "model_load_ms": summary_payload["model_load_ms"],
        "preprocess_mean_ms": lat["preprocess"]["mean_ms"],
        "preprocess_median_ms": lat["preprocess"]["median_ms"],
        "preprocess_p95_ms": lat["preprocess"]["p95_ms"],
        "h2d_mean_ms": lat["host_to_device"]["mean_ms"],
        "gpu_inference_mean_ms": lat["gpu_inference"]["mean_ms"],
        "gpu_inference_median_ms": lat["gpu_inference"]["median_ms"],
        "gpu_inference_p95_ms": lat["gpu_inference"]["p95_ms"],
        "gpu_inference_p99_ms": lat["gpu_inference"]["p99_ms"],
        "d2h_mean_ms": lat["device_to_host"]["mean_ms"],
        "postprocess_mean_ms": lat["postprocess"]["mean_ms"],
        "postprocess_median_ms": lat["postprocess"]["median_ms"],
        "end_to_end_mean_ms": lat["end_to_end"]["mean_ms"],
        "end_to_end_median_ms": lat["end_to_end"]["median_ms"],
        "end_to_end_p95_ms": lat["end_to_end"]["p95_ms"],
        "end_to_end_p99_ms": lat["end_to_end"]["p99_ms"],
        "inference_only_throughput_fps": summary_payload["throughput"]["inference_only_fps"],
        "end_to_end_application_fps": summary_payload["throughput"]["end_to_end_fps"],
        "end_to_end_with_disk_read_fps": summary_payload["throughput"]["end_to_end_with_disk_read_fps"],
        "pytorch_peak_allocated_mb": mem["pytorch_allocator_mb"]["peak_allocated_mb"],
        "pytorch_peak_reserved_mb": mem["pytorch_allocator_mb"]["peak_reserved_mb"],
        "device_vram_used_during_run_mb": mem["device_gpu_vram_mb"]["nvidia_smi_used_during_benchmark_mb"],
        "device_vram_delta_mb": mem["device_gpu_vram_mb"]["nvidia_smi_used_delta_mb"],
        "process_rss_peak_mb": mem["process_ram_mb"]["rss_peak_during_benchmark_mb"],
        "gpu_temp_after_c": summary_payload["gpu_telemetry"]["temperature_after_c"],
    }

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _write_summary_markdown(md_path: Path, benchmark_data: dict[str, Any], env_data: dict[str, Any]) -> None:
    """Generate human-readable `summary.md` inside `results/run_<timestamp>/`."""
    cfg = benchmark_data["configuration"]
    mdl = benchmark_data["model"]
    lat = benchmark_data["latencies_ms"]
    thr = benchmark_data["throughput"]
    mem = benchmark_data["memory"]
    cons = benchmark_data["ultralytics_consistency"]
    gpu = env_data.get("gpu") or {}

    lines = [
        f"# Baseline Benchmark Summary (`{benchmark_data['run_id']}`)",
        "",
        "## 1. Experiment Configuration",
        f"- **Stage:** PyTorch FP32 Baseline (`--stage baseline`)",
        f"- **Model:** `{mdl['model_name']}` (`{mdl['file_size_mb']} MB`, SHA-256: `{mdl['sha256']}`)",
        f"- **Device:** `{cfg['device']}` ({gpu.get('name', 'N/A')}, Compute Capability `{gpu.get('compute_capability', 'N/A')}`, Driver `{gpu.get('driver_version', 'N/A')}`)",
        f"- **Input Tensor Shape / Precision:** `(1, 3, {cfg['imgsz']}, {cfg['imgsz']})` / `{cfg['precision'].upper()}`",
        f"- **Thresholds:** `conf={cfg['conf_threshold']}`, `iou={cfg['iou_threshold']}`, `max_det={cfg['max_detections']}`",
        f"- **Iterations:** `{cfg['warmup_iterations']}` warm-up, `{cfg['measured_iterations']}` measured (`{cfg['unique_source_images']}` source image(s) from `{cfg['source_path']}`)",
        "",
        "## 2. Stage-by-Stage Latency Breakdown (Milliseconds)",
        "",
        "| Stage | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Std (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    stage_labels = (
        ("image_decode_disk", "Disk Read + OpenCV Decode *(outside core E2E)*"),
        ("preprocess", "Shared Preprocessing (`640x640` letterbox + FP32 NCHW)"),
        ("host_to_device", "Host-to-Device Transfer (`CPU -> cuda:0`)"),
        ("gpu_inference", "GPU Forward Pass (CUDA Event timed)"),
        ("device_to_host", "Device-to-Host Transfer (`cuda:0 -> CPU`)"),
        ("postprocess", "Shared Postprocessing (Decode + NumPy NMS + Rescale)"),
        ("end_to_end", "**End-to-End In-Memory Pipeline** *(Preprocess -> Postprocess)*"),
        ("end_to_end_with_disk_read", "End-to-End Including Disk Decode"),
    )
    for key, title in stage_labels:
        s = lat[key]
        lines.append(
            f"| {title} | {s['mean_ms']:.3f} | {s['median_ms']:.3f} | {s['p95_ms']:.3f} | "
            f"{s['p99_ms']:.3f} | {s['min_ms']:.3f} | {s['max_ms']:.3f} | {s['std_ms']:.3f} |"
        )

    lines.extend(
        [
            "",
            f"- **One-Time Model Loading Latency:** `{benchmark_data['model_load_ms']:.2f} ms`",
            f"- **End-to-End Application FPS (In-Memory Frame Pipeline):** **`{thr['end_to_end_fps']:.2f} FPS`**",
            f"- **End-to-End FPS (Including Disk Image Read/Decode):** `{thr['end_to_end_with_disk_read_fps']:.2f} FPS`",
            f"- **GPU Inference-Only Kernel Throughput *(not application FPS)*:** `{thr['inference_only_fps']:.2f} img/s`",
            "",
            "## 3. Memory & Thermal Telemetry",
            f"- **PyTorch CUDA Allocator:** Allocated `{mem['pytorch_allocator_mb']['allocated_after_load_mb']} MiB` | "
            f"Peak Allocated `{mem['pytorch_allocator_mb']['peak_allocated_mb']} MiB` | "
            f"Peak Reserved `{mem['pytorch_allocator_mb']['peak_reserved_mb']} MiB`",
            f"- **Device-Level GPU VRAM (`nvidia-smi`):** Before Load `{mem['device_gpu_vram_mb']['nvidia_smi_used_before_load_mb']} MiB` -> "
            f"During Benchmark `{mem['device_gpu_vram_mb']['nvidia_smi_used_during_benchmark_mb']} MiB` "
            f"(Delta: `+{mem['device_gpu_vram_mb']['nvidia_smi_used_delta_mb']} MiB` / `{mem['device_gpu_vram_mb']['total_vram_mb']} MiB` total)",
            f"- **Process Physical RAM (RSS):** Before Load `{mem['process_ram_mb']['rss_before_load_mb']} MiB` -> "
            f"Peak `{mem['process_ram_mb']['rss_peak_during_benchmark_mb']} MiB`",
            f"- **GPU Temperature:** `{benchmark_data['gpu_telemetry']['temperature_before_c']} °C` -> "
            f"`{benchmark_data['gpu_telemetry']['temperature_after_c']} °C` "
            f"(Power state: `{benchmark_data['gpu_telemetry']['power_state_before']}` -> `{benchmark_data['gpu_telemetry']['power_state_after']}`)",
            "",
            "## 4. Ultralytics Official Pipeline Consistency Verification",
            f"- **Verification Status:** `{'PASS' if cons['passed'] else 'FAIL'}` (`{cons['images_evaluated']}` images, `{cons['total_detections']}` total detections)",
            f"- **Exact Count & Class Sequence Matches:** `{cons['exact_count_matches']}/{cons['images_evaluated']}` count, `{cons['exact_class_matches']}/{cons['images_evaluated']}` class order",
            f"- **Max Confidence Difference:** `{cons['max_conf_abs_diff']:.6f}`",
            f"- **Min Matched Bounding Box IoU:** `{cons['min_matched_box_iou']:.6f}` (max coordinate delta `{cons['max_box_coord_abs_diff_px']:.4f} px`)",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")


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
    """Execute the complete Phase 2 PyTorch FP32 baseline benchmark and generate artifacts."""
    log = logger or utils.configure_logging()

    if batch_size != 1:
        raise ValueError(
            f"Phase 2 fixed-shape baseline requires `--batch-size 1`, got {batch_size}. "
            "Why: 4 GB Quadro P1000 baseline contract uses fixed `(1, 3, 640, 640)` inputs."
        )
    if precision.lower() != "fp32":
        raise ValueError(f"Phase 2 baseline requires `--precision fp32`, got `{precision}`.")
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"`--imgsz` must be a positive multiple of 32, got {imgsz}.")
    if warmup_iterations < 0 or measured_iterations < 1:
        raise ValueError("`--warmup` must be >= 0 and `--iterations` must be >= 1.")
    if not (0.0 < conf_threshold <= 1.0) or not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("`--conf` must be in (0, 1] and `--iou` must be in [0, 1].")

    run_dir = create_unique_run_dir(results_root)
    file_handler = utils.add_file_log_handler(log, run_dir / "run.log")

    try:
        log.info("=== Phase 2: PyTorch FP32 Baseline Pipeline (`%s`) ===", run_dir.name)
        utils.configure_local_runtime_dirs()

        # 1. Acquire / verify model weights and test dataset
        if weights_path is None:
            model_meta = inference.ensure_yolov8n_weights(logger=log)
            resolved_weights = Path(model_meta["weights_path"])
        else:
            resolved_weights = weights_path.expanduser().resolve()
            if not resolved_weights.is_file():
                model_meta = inference.ensure_yolov8n_weights(resolved_weights.parent, logger=log)
                resolved_weights = Path(model_meta["weights_path"])
            else:
                sha = utils.compute_sha256(resolved_weights)
                sz = resolved_weights.stat().st_size
                model_meta = {
                    "model_name": resolved_weights.stem,
                    "task": "detect",
                    "weights_path": str(resolved_weights),
                    "source_url": "user_provided",
                    "release_tag": "custom",
                    "ultralytics_package_version": utils.get_installed_package_versions().get("ultralytics"),
                    "file_size_bytes": sz,
                    "file_size_mb": round(sz / (1024 * 1024), 3),
                    "sha256": sha,
                    "num_classes": 80,
                    "license": inference.OFFICIAL_YOLOV8N_LICENSE,
                    "reused_existing": True,
                }

        dataset_meta = inference.ensure_coco128_dataset(logger=log)
        resolved_source = source.expanduser().resolve() if source is not None else Path(dataset_meta["images_dir"])
        image_paths = inference.collect_image_paths(resolved_source)
        log.info("Source validated: %d image(s) from `%s`.", len(image_paths), resolved_source)

        # 2. Pre-load hardware & memory snapshot
        gpu_before = utils.query_nvidia_smi()
        rss_before_mb = utils.get_process_rss_mb()
        ram_total_mb, ram_avail_before_mb = utils.get_host_ram_mb()

        # 3. Initialize PyTorch FP32 GPU backend
        backend = inference.PyTorchBackend(
            weights_path=resolved_weights,
            device=device,
            input_size=(imgsz, imgsz),
            precision="fp32",
        )
        model_load_ms = round(backend.load(), 4)
        alloc_after_load = backend.get_allocator_memory_mb()
        rss_after_load_mb = utils.get_process_rss_mb()
        log.info(
            "Model loaded on `%s` in %.2f ms (PyTorch allocator: %.2f MiB allocated).",
            backend.device,
            model_load_ms,
            alloc_after_load["allocated_mb"],
        )

        import torch

        use_cuda_events = backend.device.type == "cuda"
        rss_peak_mb = rss_after_load_mb
        gpu_during: dict[str, Any] | None = None
        cuda_driver_free_mb: float | None = None
        cuda_driver_total_mb: float | None = None

        try:
            # 4. Warm-up iterations (stabilize cuDNN autotuning, CUDA context, and GPU clocks)
            log.info("Running %d warm-up iteration(s)...", warmup_iterations)
            for w_idx in range(warmup_iterations):
                img_p = image_paths[w_idx % len(image_paths)]
                orig_bgr = inference.load_image_bgr(img_p)
                inp_tensor, meta = inference.preprocess_array(orig_bgr, target_size=(imgsz, imgsz))
                dev_inp = backend.host_to_device(inp_tensor)
                raw_dev = backend.forward_raw(dev_inp)
                raw_host = backend.device_to_host(raw_dev)
                _ = inference.postprocess_predictions(
                    raw_host,
                    meta,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                    class_names=backend.class_names,
                )
                backend.synchronize()
                del orig_bgr, inp_tensor, dev_inp, raw_dev, raw_host

            backend.reset_peak_memory()

            # 5. Timed benchmark loop (no visualization or disk writes inside loop)
            log.info("Running %d measured iteration(s) (batch_size=1, FP32, %dx%d)...", measured_iterations, imgsz, imgsz)
            image_decode_times: list[float] = []
            preprocess_times: list[float] = []
            h2d_times: list[float] = []
            gpu_infer_times: list[float] = []
            d2h_times: list[float] = []
            postprocess_times: list[float] = []
            e2e_times: list[float] = []
            e2e_with_disk_times: list[float] = []

            midpoint = measured_iterations // 2

            for idx in range(measured_iterations):
                img_p = image_paths[idx % len(image_paths)]

                t_disk_start = time.perf_counter()
                orig_bgr = inference.load_image_bgr(img_p)
                t_disk_end = time.perf_counter()

                # Core in-memory end-to-end boundary begins here
                backend.synchronize()
                t_e2e_start = time.perf_counter()

                t_pre_start = t_e2e_start
                inp_tensor, meta = inference.preprocess_array(orig_bgr, target_size=(imgsz, imgsz))
                t_pre_end = time.perf_counter()

                t_h2d_start = t_pre_end
                dev_inp = backend.host_to_device(inp_tensor)
                backend.synchronize()
                t_h2d_end = time.perf_counter()

                if use_cuda_events:
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    raw_dev = backend.forward_raw(dev_inp)
                    ev_end.record()
                    backend.synchronize()
                    infer_ms = float(ev_start.elapsed_time(ev_end))
                else:
                    t_inf_start = time.perf_counter()
                    raw_dev = backend.forward_raw(dev_inp)
                    infer_ms = (time.perf_counter() - t_inf_start) * 1000.0

                t_d2h_start = time.perf_counter()
                raw_host = backend.device_to_host(raw_dev)
                backend.synchronize()
                t_d2h_end = time.perf_counter()

                t_post_start = t_d2h_end
                _ = inference.postprocess_predictions(
                    raw_host,
                    meta,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    max_detections=max_detections,
                    class_names=backend.class_names,
                )
                t_post_end = time.perf_counter()

                disk_ms = (t_disk_end - t_disk_start) * 1000.0
                pre_ms = (t_pre_end - t_pre_start) * 1000.0
                h2d_ms = (t_h2d_end - t_h2d_start) * 1000.0
                d2h_ms = (t_d2h_end - t_d2h_start) * 1000.0
                post_ms = (t_post_end - t_post_start) * 1000.0
                e2e_ms = (t_post_end - t_e2e_start) * 1000.0

                image_decode_times.append(disk_ms)
                preprocess_times.append(pre_ms)
                h2d_times.append(h2d_ms)
                gpu_infer_times.append(infer_ms)
                d2h_times.append(d2h_ms)
                postprocess_times.append(post_ms)
                e2e_times.append(e2e_ms)
                e2e_with_disk_times.append(disk_ms + e2e_ms)

                if idx == midpoint:
                    rss_peak_mb = max(rss_peak_mb, utils.get_process_rss_mb())
                    gpu_during = utils.query_nvidia_smi()
                    if use_cuda_events:
                        free_b, total_b = torch.cuda.mem_get_info(backend.device)
                        cuda_driver_free_mb = round(free_b / (1024 * 1024), 1)
                        cuda_driver_total_mb = round(total_b / (1024 * 1024), 1)

                del orig_bgr, inp_tensor, dev_inp, raw_dev, raw_host

            alloc_peak = backend.get_allocator_memory_mb()
            rss_peak_mb = max(rss_peak_mb, utils.get_process_rss_mb())
            if gpu_during is None:
                gpu_during = utils.query_nvidia_smi()
            gpu_after = utils.query_nvidia_smi()

            # 6. Collect structured predictions & save representative annotated samples (outside timed loop)
            eval_images: list[Path] = []
            samples_dir = Path(dataset_meta["samples_dir"])
            if source is None and samples_dir.is_dir():
                for sp in sorted(samples_dir.iterdir()):
                    if sp.is_file() and sp.suffix.lower() in inference.SUPPORTED_IMAGE_EXTENSIONS:
                        eval_images.append(sp)
            for p in image_paths[: max(16, sample_count)]:
                if p not in eval_images:
                    eval_images.append(p)

            log.info("Generating structured `predictions.json` (%d images) and %d annotated sample(s)...", len(eval_images), min(sample_count, len(eval_images)))
            prediction_records: list[dict[str, Any]] = []
            samples_out_dir = run_dir / "inference_samples"
            samples_out_dir.mkdir(parents=True, exist_ok=True)

            for s_idx, img_p in enumerate(eval_images):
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
                if s_idx < sample_count:
                    annotated = inference.annotate_image(orig_bgr, dets)
                    inference.save_image_bgr(annotated, samples_out_dir / img_p.name)

            # 7. Cross-validate against official Ultralytics prediction pipeline
            consistency_subset = eval_images[: min(10, len(eval_images))]
            log.info("Validating detection consistency against official Ultralytics pipeline on %d image(s)...", len(consistency_subset))
            consistency_report = inference.validate_against_ultralytics(
                backend=backend,
                image_paths=consistency_subset,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
            )
            log.info(
                "Ultralytics consistency: %s (exact count %d/%d, max conf diff %.6f, min box IoU %.6f).",
                "PASS" if consistency_report["passed"] else "FAIL",
                consistency_report["exact_count_matches"],
                consistency_report["images_evaluated"],
                consistency_report["max_conf_abs_diff"],
                consistency_report["min_matched_box_iou"],
            )
        finally:
            backend.close()

        rss_after_cleanup_mb = utils.get_process_rss_mb()

        # 8. Compute statistics & persist structured outputs
        latencies = {
            "image_decode_disk": compute_latency_stats(image_decode_times),
            "preprocess": compute_latency_stats(preprocess_times),
            "host_to_device": compute_latency_stats(h2d_times),
            "gpu_inference": compute_latency_stats(gpu_infer_times),
            "device_to_host": compute_latency_stats(d2h_times),
            "postprocess": compute_latency_stats(postprocess_times),
            "end_to_end": compute_latency_stats(e2e_times),
            "end_to_end_with_disk_read": compute_latency_stats(e2e_with_disk_times),
        }

        throughput = {
            "inference_only_fps": compute_fps_from_mean_ms(latencies["gpu_inference"]["mean_ms"], batch_size=batch_size),
            "end_to_end_fps": compute_fps_from_mean_ms(latencies["end_to_end"]["mean_ms"], batch_size=batch_size),
            "end_to_end_with_disk_read_fps": compute_fps_from_mean_ms(
                latencies["end_to_end_with_disk_read"]["mean_ms"], batch_size=batch_size
            ),
        }

        used_before = gpu_before["vram_used_mb"] if gpu_before else 0.0
        used_during = gpu_during["vram_used_mb"] if gpu_during else 0.0
        vram_delta = round(max(0.0, used_during - used_before), 1)

        environment_payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "cpu_processor": platform.processor(),
            "cpu_logical_cores": utils.os.cpu_count(),
            "host_ram_mb": {"total_mb": ram_total_mb, "available_before_run_mb": ram_avail_before_mb},
            "gpu": gpu_before,
            "installed_packages": utils.get_installed_package_versions(),
            "model_provenance": model_meta,
            "dataset_provenance": dataset_meta,
        }

        benchmark_payload = {
            "run_id": run_dir.name,
            "timestamp": environment_payload["timestamp"],
            "phase": "Phase 2 - PyTorch FP32 Baseline",
            "backend": "pytorch",
            "configuration": {
                "stage": "baseline",
                "device": str(backend.device),
                "precision": "fp32",
                "batch_size": batch_size,
                "imgsz": imgsz,
                "input_tensor_shape": [batch_size, 3, imgsz, imgsz],
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "max_detections": max_detections,
                "warmup_iterations": warmup_iterations,
                "measured_iterations": measured_iterations,
                "source_path": str(resolved_source),
                "unique_source_images": len(image_paths),
            },
            "measurement_boundaries": {
                "core_end_to_end": "Starts at in-memory letterbox preprocessing and ends after postprocessing NMS & coordinate restoration (CUDA synchronized).",
                "excluded_from_core_timing": "Visualization, disk output serialization, and Ultralytics consistency checks run strictly after measured iterations.",
                "gpu_inference_timing_method": "CUDA hardware events (torch.cuda.Event) with explicit device synchronization.",
            },
            "model": model_meta,
            "model_load_ms": model_load_ms,
            "latencies_ms": latencies,
            "throughput": throughput,
            "memory": {
                "pytorch_allocator_mb": {
                    "allocated_after_load_mb": alloc_after_load["allocated_mb"],
                    "reserved_after_load_mb": alloc_after_load["reserved_mb"],
                    "peak_allocated_mb": alloc_peak["peak_allocated_mb"],
                    "peak_reserved_mb": alloc_peak["peak_reserved_mb"],
                },
                "device_gpu_vram_mb": {
                    "total_vram_mb": gpu_before["vram_total_mb"] if gpu_before else None,
                    "nvidia_smi_used_before_load_mb": used_before if gpu_before else None,
                    "nvidia_smi_free_before_load_mb": gpu_before["vram_free_mb"] if gpu_before else None,
                    "nvidia_smi_used_during_benchmark_mb": used_during if gpu_during else None,
                    "nvidia_smi_free_during_benchmark_mb": gpu_during["vram_free_mb"] if gpu_during else None,
                    "nvidia_smi_used_delta_mb": vram_delta if (gpu_before and gpu_during) else None,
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
            "ultralytics_consistency": consistency_report,
        }

        (run_dir / "environment.json").write_text(json.dumps(environment_payload, indent=2), encoding="utf-8")
        (run_dir / "benchmark.json").write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
        (run_dir / "predictions.json").write_text(
            json.dumps(
                {
                    "backend": "pytorch",
                    "model": model_meta["model_name"],
                    "checkpoint_sha256": model_meta["sha256"],
                    "input_shape": [1, 3, imgsz, imgsz],
                    "conf_threshold": conf_threshold,
                    "iou_threshold": iou_threshold,
                    "images": prediction_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_benchmark_csv(run_dir / "benchmark.csv", benchmark_payload)
        _write_summary_markdown(run_dir / "summary.md", benchmark_payload, environment_payload)

        log.info(
            "Baseline complete | GPU Inference Mean: %.2f ms | E2E Mean: %.2f ms (%.2f FPS) | Output: `%s`",
            latencies["gpu_inference"]["mean_ms"],
            latencies["end_to_end"]["mean_ms"],
            throughput["end_to_end_fps"],
            run_dir,
        )
        return {"run_dir": str(run_dir), "benchmark": benchmark_payload, "environment": environment_payload}
    finally:
        log.removeHandler(file_handler)
        file_handler.close()


def _prompt_interactive_options() -> tuple[str, Path | None] | None:
    """Prompt user interactively when `run_pipeline.bat` is launched with no arguments."""
    print("============================================================================")
    print(" YOLO Inference Optimization Pipeline (Current Scope: Phase 2 Baseline)")
    print("============================================================================")
    print("  [1] Run PyTorch FP32 baseline inference & benchmark on COCO128 (Default)")
    print("  [2] Run PyTorch FP32 baseline on a custom image or folder path")
    print("  [Q] Quit")
    choice = input("Select option [1]: ").strip().lower()

    if choice in ("", "1"):
        return "baseline", None
    if choice == "2":
        raw_path = input("Enter path to image file or folder: ").strip().strip('"')
        if not raw_path:
            raise ValueError("No source path entered.")
        return "baseline", Path(raw_path)
    if choice in ("q", "quit", "exit"):
        return None
    raise ValueError(f"Unrecognized menu selection `{choice}`. Choose 1, 2, or Q.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build minimal, validated CLI argument parser for `run_pipeline.bat` and `src.benchmark`."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline.bat",
        description="YOLO Inference Optimization Pipeline (Phase 2: PyTorch FP32 Baseline).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Pipeline stage to execute. Currently implemented in Phase 2: `baseline`.",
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
        help="Optional path to pretrained YOLOv8n `.pt` checkpoint (defaults to models/yolov8n.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device for baseline inference (default: cuda:0; silent CPU fallback disabled).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Fixed square input dimension (default: 640).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Inference batch size (default: 1).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp32",
        help="Baseline floating-point precision (default: fp32).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=inference.DEFAULT_CONF_THRESHOLD,
        help=f"Confidence threshold (default: {inference.DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=inference.DEFAULT_IOU_THRESHOLD,
        help=f"NMS IoU threshold (default: {inference.DEFAULT_IOU_THRESHOLD}).",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=inference.DEFAULT_MAX_DETECTIONS,
        help=f"Maximum detections per image (default: {inference.DEFAULT_MAX_DETECTIONS}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warm-up iterations prior to timing (default: 20).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of measured benchmark iterations (default: 100).",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=8,
        help="Number of annotated visual inference sample images to save (default: 8).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional root directory for `run_<timestamp>` outputs (default: results/).",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive menu prompt when invoked without arguments.",
    )
    return parser


def validate_stage_selection(stage: str) -> str:
    """Validate requested stage name and reject unimplemented future stages explicitly."""
    normalized = stage.strip().lower()
    if normalized in IMPLEMENTED_STAGES:
        return normalized
    if normalized in PLANNED_FUTURE_STAGES:
        raise ValueError(
            f"Pipeline stage `{normalized}` is not implemented yet. "
            f"Why: `{normalized}` belongs to {PLANNED_FUTURE_STAGES[normalized]}. "
            "Next: Run `--stage baseline` in Phase 2."
        )
    valid_list = ", ".join(IMPLEMENTED_STAGES)
    raise ValueError(
        f"Unknown pipeline stage `{stage}`. "
        f"Why: Supported stage in Phase 2 is `{valid_list}`. "
        f"Next: Use `run_pipeline.bat --stage baseline`."
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `run_pipeline.bat` and `python -m src.benchmark`."""
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)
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
            selected_stage = validate_stage_selection(args.stage or "baseline")

        result = run_pytorch_baseline_stage(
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
        run_dir = Path(result["run_dir"])
        logger.info("Final output locations:")
        logger.info("  Summary Report : %s", run_dir / "summary.md")
        logger.info("  Benchmark JSON : %s", run_dir / "benchmark.json")
        logger.info("  Benchmark CSV  : %s", run_dir / "benchmark.csv")
        logger.info("  Predictions    : %s", run_dir / "predictions.json")
        logger.info("  Environment    : %s", run_dir / "environment.json")
        logger.info("  Visual Samples : %s", run_dir / "inference_samples")
        logger.info("  Execution Log  : %s", run_dir / "run.log")
        return 0
    except ValueError as exc:
        logger.error("Invalid configuration or argument: %s", exc)
        return 2
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user.")
        return 130
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
