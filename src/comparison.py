"""Orchestrate isolated FP32 measurements, profiling and COCO scoring."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from src import accuracy, benchmark, build_tensorrt as builder, inference, utils


def execution_order(repeat: int) -> tuple[str, ...]:
    """Rotate the starting configuration on every zero-based repeat."""
    keys = inference.BACKENDS
    offset = repeat % len(keys)
    return keys[offset:] + keys[:offset]


def aggregate(workers: list[dict]) -> dict:
    """Pool individual frame samples and retain repeat means and telemetry."""
    if not workers or len({w["worker_kind"] for w in workers}) != 1:
        raise ValueError("Supply worker results from exactly one configuration.")
    latency = {}
    for stage in workers[0]["samples_ms"]:
        samples = [w["samples_ms"][stage] for w in workers]
        if not any(samples):
            continue
        if len({len(s) for s in samples}) != 1:
            raise ValueError("All repeats must have the same sample count.")
        stats = benchmark.compute_latency_stats([v for run in samples for v in run])
        means = [statistics.fmean(run) for run in samples]
        stats["repeat_means_ms"] = means
        stats["repeat_mean_std_ms"] = statistics.pstdev(means)
        latency[stage] = stats

    def rate(stage: str) -> float | None:
        return 1000 / latency[stage]["mean_ms"] if stage in latency else None

    mem = [w["memory"] for w in workers]
    device = [m["device_gpu_vram_mb"] for m in mem]
    if any(d["baseline_used_before_load_mb"] is None for d in device):
        raise RuntimeError("Missing device telemetry. Check nvidia-smi and retry.")
    return {
        "latency": latency,
        "load_ms": benchmark.compute_latency_stats([w["model_load_ms"] for w in workers]),
        "forward_images_s": rate("gpu_inference"),
        "combined_images_s": rate("combined_h2d_compute_d2h"),
        "core_fps": rate("end_to_end"),
        "decode_inclusive_fps": rate("end_to_end_with_disk_read"),
        "peak_ram_mib": max(m["process_ram_mb"]["rss_peak_during_benchmark_mb"] for m in mem),
        "mean_baseline_vram_mib": statistics.fmean(d["baseline_used_before_load_mb"] for d in device),
        "observed_peak_vram_mib": max(d["observed_peak_used_mb"] for d in device),
        "incremental_vram_mib": statistics.fmean(d["incremental_peak_delta_mb"] for d in device),
        "artifact_mib": workers[0]["model_size_bytes"] / 1024**2,
        "repeats": workers,
    }


def _measure(args: argparse.Namespace, images: list[Path], logger: logging.Logger) -> dict:
    paths = {"pytorch": builder.ONNX.with_suffix(".pt"), "tensorrt": builder.ENGINE}
    runs = {kind: [] for kind in inference.BACKENDS}
    start = time.perf_counter()
    total = args.repeats * len(runs)
    for rep in range(args.repeats):
        for index, kind in enumerate(execution_order(rep)):
            done = rep * len(runs) + index
            eta = (time.perf_counter() - start) * (total - done) / done if done else None
            logger.info("Timing %d/%d %s%s", done + 1, total, kind,
                        f", ~{eta:.0f} s left in timing" if eta else "")
            worker = benchmark._spawn_benchmark_subprocess({
                "worker_kind": kind, "model_path": str(paths.get(kind, builder.ONNX)),
                "image_paths": [str(p) for p in images], "device": args.device, "imgsz": args.imgsz,
                "conf_threshold": args.conf, "iou_threshold": args.iou, "max_detections": args.max_det,
                "warmup_iterations": args.warmup, "measured_iterations": args.iterations, "repeats": 1,
                "profile_onnx": False,
            })
            if kind != "pytorch" and worker["pytorch_imported_in_worker"]:
                raise RuntimeError(f"PyTorch was imported by {kind}. Check backend isolation.")
            logger.info("%s core %.3f ms", kind, worker["latencies_ms"]["end_to_end"]["mean_ms"])
            runs[kind].append(worker)
    return {kind: aggregate(group) for kind, group in runs.items()}


def _score(run: Path, size: int, logger: logging.Logger) -> dict:
    scores = {
        "dataset": "COCO val2017" if size == 5000 else "COCO val2017 subset",
        "selection": "All IDs sorted" if size == 5000 else "random.Random(seed).sample(sorted(ids), 500), sorted",
        "seed": accuracy.SEED if size == 500 else None, "images": size,
        "archives": accuracy.ARCHIVES, "confidence": accuracy.CONFIDENCE, "iou_nms": accuracy.NMS_IOU,
        "max_detections": accuracy.MAX_DET, "operating_score": accuracy.OPERATING_SCORE,
        "precision_recall": "micro, IoU 0.50, all areas, COCO crowd ignores", "backends": {},
    }
    for kind in inference.BACKENDS:
        logger.info("COCOeval %s on %d validation images", kind, size)
        temp = run / f"{kind}_accuracy.tmp"
        try:
            subprocess.run(
                [sys.executable, "-m", "src.accuracy", kind, str(temp), "--images", str(size)],
                cwd=str(utils.get_repo_root()),
                check=True,
            )
            result = json.loads(temp.read_text(encoding="utf-8"))
        finally:
            temp.unlink(missing_ok=True)
        for key in ("image_ids", "category_ids", "categories_with_ground_truth"):
            value = result.pop(key)
            if scores.setdefault(key, value) != value:
                raise RuntimeError(f"COCO selection mismatch for {kind}. Check data archives.")
        scores["backends"][kind] = result
        logger.info("%s AP50 %.6f, AP50-95 %.6f", kind, result["map50"], result["map50_95"])
        _save(run, "accuracy_metrics", scores)
    return scores


def _save(run: Path, name: str, data: dict) -> None:
    (run / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def run_comparison(args: argparse.Namespace, source: Path | None, logger: logging.Logger) -> Path:
    """Run all four configurations with identical images and separate validation passes."""
    if args.repeats is None:
        args.repeats = 3
    if args.repeats < 3 or args.iterations < 100 or args.warmup < 20:
        raise ValueError("Use at least 3 repeats, 100 iterations and 20 warm-up images.")
    if (args.imgsz, args.device, args.batch_size, args.precision) != (640, "cuda:0", 1, "fp32"):
        raise ValueError("Use 640x640, cuda:0, batch 1 and fp32 for the comparison.")
    if args.weights or args.onnx_model or args.force_export:
        raise ValueError("Use the verified project artifacts. Omit overrides and --force-export.")
    if not (0 < args.conf <= 1 and 0 <= args.iou <= 1 and args.max_det > 0 and args.sample_count >= 0):
        raise ValueError("Invalid detection or sample settings. Retry with default thresholds.")
    if source is None:
        source = Path(inference.ensure_coco128_dataset(logger=logger)["images_dir"])
    images = inference.collect_image_paths(source)
    run = benchmark.create_unique_run_dir(args.results_dir)
    handler = utils.add_file_log_handler(logger, run / "run.log")
    try:
        logger.info("Comparison output %s", run)
        engine = benchmark.prepare_models(args.rebuild_engine, logger)
        accuracy.prepare_dataset()
        export = json.loads((builder.MODELS / "yolov8n_onnx_metadata.json").read_text(encoding="utf-8"))
        env = {
            "python": platform.python_version(), "os": platform.platform(),
            "packages": utils.get_installed_package_versions(), "gpu": utils.query_nvidia_smi(),
            "host_ram_mib": utils.get_host_ram_mb()[0], "engine": engine,
            "onnx_export_ms": export.get("export_elapsed_ms"),
            "engine_build_seconds": engine["build_seconds"],
        }
        _save(run, "environment", env)
        config = {
            "precision": "fp32", "batch_size": 1, "imgsz": 640, "device": "cuda:0",
            "confidence": args.conf, "iou": args.iou, "max_detections": args.max_det,
            "warmup": args.warmup, "iterations": args.iterations, "repeats": args.repeats,
            "order": [execution_order(i) for i in range(args.repeats)],
            "source": str(source), "images": [p.name for p in images],
            "sha256": [utils.compute_sha256(p) for p in images],
            "selection": "Each warm-up and measured pass starts at index 0 and cycles through images.",
        }
        workers = _measure(args, images, logger)
        _save(run, "benchmark", {"configuration": config, "backends": workers})
        logger.info("Inspecting TensorRT layers and profiling outside the clean benchmark")
        subprocess.run(
            [sys.executable, "-m", "src.profiling", str(run / "profiling_summary.json")],
            cwd=str(utils.get_repo_root()),
            check=True,
        )
        logger.info("Checking numerical agreement on up to 130 timing-source images")
        kwargs = dict(pt_weights=builder.ONNX.with_suffix(".pt"), onnx_weights=builder.ONNX,
                      image_paths=images[:130], conf_threshold=args.conf,
                      iou_threshold=args.iou, max_detections=args.max_det)
        validation = {
            "onnx_iobinding": benchmark.run_isolated_numerical_validation(**kwargs),
            "tensorrt": benchmark.run_isolated_numerical_validation(
                **kwargs, tensorrt_dir=run, sample_count=args.sample_count,
            ),
        }
        _save(run, "numerical_validation", validation)
        scores = _score(run, args.accuracy_images, logger)
        from src import reports

        reports.write_reports(run, workers, scores)
        logger.info("Completed comparison. See %s and %s", run / "summary.md", run / "charts")
        return run
    except Exception as exc:
        logger.error("Comparison failed. Partial files preserved in %s. %s", run, exc)
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
