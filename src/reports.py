"""Render tables and charts from measured GPU runs and COCO bbox scores."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src import inference, utils

LABELS = {
    "pytorch": "PyTorch",
    "onnx_standard": "ORT Standard",
    "onnx_iobinding": "ORT IOBinding",
    "tensorrt": "TensorRT",
}
METRICS = ("map50", "map50_95", "precision", "recall")
COLORS = ("#355675", "#5D799B", "#387F9B", "#007A65")


def benchmark_rows(workers: dict, scores: dict) -> list[dict]:
    """Flatten pooled statistics for CSV. Leave unavailable measurements blank."""
    rows = []
    for kind, worker in workers.items():
        row = {"backend": kind, **{k: v for k, v in worker.items() if not isinstance(v, (dict, list))}}
        for stage, stats in {"load": worker["load_ms"], **worker["latency"]}.items():
            for name, value in stats.items():
                if name != "repeat_means_ms":
                    row[f"{stage}_{name}"] = value
        row.update({metric: scores["backends"][kind][metric] for metric in METRICS})
        rows.append(row)
    return rows


def compare(rows: list[dict]) -> list[dict]:
    """Use signed differences, percentage points for accuracy and like-for-like speedups."""
    lookup = {row["backend"]: row for row in rows}
    pairs = [("pytorch", k) for k in lookup if k != "pytorch"] + [("onnx_iobinding", "tensorrt")]
    comparisons = []
    for ref, target in pairs:
        base, candidate = lookup[ref], lookup[target]
        result = {"reference": ref, "candidate": target}
        for key, prefix in (
            ("gpu_inference_mean_ms", "forward"),
            ("combined_h2d_compute_d2h_mean_ms", "combined"),
            ("end_to_end_mean_ms", "core"),
            ("end_to_end_with_disk_read_mean_ms", "decode_inclusive"),
        ):
            a, b = base.get(key), candidate.get(key)
            result[prefix + "_speedup"] = a / b if a and b else None
            result[prefix + "_reduction_pct"] = (1 - b / a) * 100 if a and b else None
        for key in ("core_fps", "decode_inclusive_fps", "peak_ram_mib", "incremental_vram_mib", "artifact_mib"):
            a, b = base[key], candidate[key]
            result[key + "_delta"] = b - a
            result[key + "_change_pct"] = (b / a - 1) * 100 if a else None
        ram_change = result["peak_ram_mib_change_pct"]
        result["peak_ram_reduction_pct"] = -ram_change if ram_change is not None else None
        for key in METRICS:
            a, b = base[key], candidate[key]
            result[key + "_delta_pp"] = (b - a) * 100 if None not in (a, b) else None
        comparisons.append(result)
    return comparisons


def _csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _charts(run: Path, rows: list[dict], scores: dict) -> None:
    utils.configure_local_runtime_dirs()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = run / "charts"
    folder.mkdir(exist_ok=True)
    label = f"{scores['dataset']}  /  {scores['images']:,} images"
    perf = "Quadro P1000  /  FP32  /  batch 1  /  640 × 640"
    charts = (
        ("inference", "combined_h2d_compute_d2h_mean_ms", "Inference including transfers", "ms", 2),
        ("forward", "gpu_inference_mean_ms", "GPU-resident forward pass", "ms", 2),
        ("end_to_end", "end_to_end_mean_ms", "Core end-to-end latency", "ms", 2),
        ("fps", "core_fps", "Core throughput", "FPS", 2),
        ("peak_ram", "peak_ram_mib", "Peak process working set", "MiB", 1),
        ("incremental_vram", "incremental_vram_mib", "Mean incremental device memory", "MiB", 1),
        ("model_size", "artifact_mib", "Model artifact size", "MiB", 2),
        ("map50", "map50", "COCO AP at IoU 0.50", "%", 4),
        ("map50_95", "map50_95", "COCO AP at IoU 0.50–0.95", "%", 4),
    )
    for name, key, title, unit, decimals in charts:
        values = [row.get(key) for row in rows]
        fig, ax = plt.subplots(figsize=(8.4, 4.1), dpi=150)
        fig.subplots_adjust(top=0.72, bottom=0.15, left=0.215, right=0.93)
        fig.text(0.05, 0.87, title, fontsize=17, weight="bold", color="#16324B")
        subtitle = label if unit == "%" else perf
        if unit == "%":
            max_delta = 100 * max(abs(v - values[0]) for v in values)
            subtitle += f"  /  Largest absolute change vs PyTorch {max_delta:.7f} pp"
        if name == "forward":
            subtitle = "Synchronized wall time  /  ORT Standard exposes combined timing only"
        fig.text(0.05, 0.785, subtitle, fontsize=10, color="#456079")
        scale = 100 if unit == "%" else 1
        limit = 100 if unit == "%" else max(v for v in values if v is not None) * 1.28
        x_span = max(1, limit)
        for idx, value in enumerate(values):
            if value is None:
                ax.text(x_span * 0.015, idx, "Unavailable", va="center", color="#526475")
                continue
            width = value * scale
            ax.barh(idx, width, height=0.58, color=COLORS[idx])
            ax.text(width + x_span * 0.015, idx, f"{width:.{decimals}f} {unit}", va="center",
                    fontsize=10, weight="bold", color="#213D54")
        ax.set_yticks(range(len(rows)), [LABELS[row["backend"]] for row in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, x_span)
        ax.grid(axis="x", color="#DFE6ED")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors="#405670")
        fig.savefig(folder / f"{name}.png")
        plt.close(fig)


def _summary(run: Path, rows: list[dict], differences: list[dict], scores: dict) -> str:
    config = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))["configuration"]
    profile = json.loads((run / "profiling_summary.json").read_text(encoding="utf-8"))
    env = json.loads((run / "environment.json").read_text(encoding="utf-8"))
    lines = [
        "# YOLOv8n FP32 comparison", "",
        f"{env['gpu']['name']}, driver {env['gpu']['driver_version']}, CUDA 11.8, batch 1, 640 × 640. "
        f"Each configuration ran in {config['repeats']} fresh processes with {config['warmup']} warm-ups "
        f"and {config['iterations']} timed images each. Confidence was {config['confidence']} "
        f"and NMS IoU was {config['iou']}.", "",
        "## Performance", "",
        "All times are mean milliseconds. Forward excludes transfers. Combined includes both transfers. "
        "Core includes preprocessing and postprocessing. Inclusive also includes reading and decoding.", "",
        "| Backend | Forward | Combined | Core | Inclusive | Core FPS | Inclusive FPS | Peak RAM MiB | Δ VRAM MiB | Size MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        forward = f"{r['gpu_inference_mean_ms']:.3f}" if "gpu_inference_mean_ms" in r else "N/A"
        lines.append(
            f"| {LABELS[r['backend']]} | {forward} | {r['combined_h2d_compute_d2h_mean_ms']:.3f} "
            f"| {r['end_to_end_mean_ms']:.3f} | {r['end_to_end_with_disk_read_mean_ms']:.3f} "
            f"| {r['core_fps']:.2f} | {r['decode_inclusive_fps']:.2f} | {r['peak_ram_mib']:.1f} "
            f"| {r['incremental_vram_mib']:.1f} | {r['artifact_mib']:.3f} |"
        )
    lines.extend([
        "", "ORT Standard exposes combined time only. RAM is the maximum Windows process peak working set. "
        "VRAM is the average of sampled device-wide peak minus pre-load usage per repeat. "
        "WDDM desktop activity can affect these samples.", "",
        "## Changes against the reference", "",
        "| Candidate vs reference | Combined speedup | Core reduction | FPS change | RAM reduction | VRAM change MiB | AP change pp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in differences:
        lines.append(
            f"| {LABELS[row['candidate']]} vs {LABELS[row['reference']]} | {row['combined_speedup']:.3f}× "
            f"| {row['core_reduction_pct']:+.2f}% | {row['core_fps_change_pct']:+.2f}% "
            f"| {row['peak_ram_reduction_pct']:+.2f}% | {row['incremental_vram_mib_delta']:+.2f} "
            f"| {row['map50_95_delta_pp']:+.7f} |"
        )
    lines.extend([
        "", f"## {scores['dataset']} accuracy on {scores['images']:,} images", "",
        "COCOeval bbox, confidence 0.001, NMS IoU 0.70. Precision and recall use micro counts at score ≥ 0.25 and IoU 0.50.",
        "", "| Backend | AP50 % | AP50–95 % | Precision % | Recall % |", "|---|---:|---:|---:|---:|",
    ])
    for row in rows:
        metrics = " | ".join(f"{row[key] * 100:.5f}" if row[key] is not None else "N/A" for key in METRICS)
        lines.append(f"| {LABELS[row['backend']]} | {metrics} |")
    fastest = min(rows, key=lambda r: r["end_to_end_mean_ms"])
    top = profile["layers"][0]
    lines.extend([
        "", f"{LABELS[fastest['backend']]} recorded the lowest mean core latency on this run. "
        f"The separate TensorRT profile contains {profile['layer_count']} inspected layers. "
        f"The largest average layer time was {top['averageMs']:.4f} ms for `{top['name']}`. "
        "Profiler overhead and synthetic inputs exclude these timings from the comparison.", "",
        "See benchmark.json for individual measurements and repeat variability, environment.json for "
        "conversion and build times, and profiling_summary.json for diagnostic tactic provenance.", "",
    ])
    lines.extend(["## Variability and resources", "",
                  "| Backend | Core P95 ms | Core P99 ms | SD of repeat means ms | Mean baseline VRAM MiB | Sampled peak MiB |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in rows:
        lines.append(
            f"| {LABELS[row['backend']]} | {row['end_to_end_p95_ms']:.3f} | {row['end_to_end_p99_ms']:.3f} "
            f"| {row['end_to_end_repeat_mean_std_ms']:.3f} | {row['mean_baseline_vram_mib']:.1f} "
            f"| {row['observed_peak_vram_mib']:.1f} |"
        )
    lines.extend(["", "## Validation and profiling", ""])
    validation = run / "numerical_validation.json"
    if validation.is_file():
        for key, result in json.loads(validation.read_text(encoding="utf-8")).items():
            match = result["detection_consistency"]
            lines.append(
                f"- {LABELS[key]} matched {match['total_matched_pairs']} of {match['total_pytorch_detections']} "
                f"PyTorch detections on {result['images_evaluated']} images. "
                f"Maximum raw absolute error was {result['raw_tensor_metrics']['max_abs_error']}."
            )
    if env.get("onnx_export_ms") is not None:
        lines.append(f"- Artifact metadata records {env['onnx_export_ms'] / 1000:.3f} s for ONNX export "
                     f"and {env['engine_build_seconds']:.3f} s for engine building. Both are outside timing.")
    if "diagnostic_build" in profile:
        lines.append("- Detailed tactic names apply only to the diagnostic build. "
                     "The deployed engine stores layer names only.")
    lines.extend(["", "[All charts](charts/) · [Raw timing data](benchmark.json) · "
                  "[COCO metrics and IDs](accuracy_metrics.json) · [Layer profile](profiling_summary.json)", ""])
    return "\n".join(lines)


def write_reports(run: Path, workers: dict, scores: dict) -> None:
    """Save CSV, JSON, Markdown and chart views of one run."""
    rows = benchmark_rows(workers, scores)
    changes = compare(rows)
    _csv(run / "benchmark.csv", rows)
    _csv(run / "comparison.csv", changes)
    (run / "comparison.json").write_text(json.dumps(changes, indent=2, allow_nan=False), encoding="utf-8")
    (run / "summary.md").write_text(_summary(run, rows, changes, scores), encoding="utf-8")
    _charts(run, rows, scores)
