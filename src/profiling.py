"""Inspect and profile the verified TensorRT engine separately from timed workers."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from src import build_tensorrt as builder, inference, utils


def _trtexec(*options: str) -> None:
    utils.register_process_dll_directories()
    tools = [
        candidate
        for lib in utils.find_tensorrt_dll_directories()
        for candidate in (lib.parent / "bin" / "trtexec.exe", lib / "trtexec.exe")
    ]
    exe = next((p for p in tools if p.is_file()), None)
    if not exe:
        raise FileNotFoundError("Missing trtexec.exe. Restore the local TensorRT 8.6.1 ZIP installation.")
    result = subprocess.run([str(exe), *options], capture_output=True, text=True, timeout=1200)
    if result.returncode:
        diag = (result.stderr or result.stdout)[-1500:]
        raise RuntimeError(f"trtexec failed. Check free VRAM and CUDA DLLs. {diag}")


def diagnostic_layers(configuration: dict) -> list[dict]:
    """Cache only inspector JSON for an independent detailed build, never a second plan."""
    digest = configuration["source_onnx_sha256"]
    if utils.compute_sha256(builder.ONNX) != digest:
        raise ValueError("ONNX changed since engine validation. Verify model artifacts.")
    cache = Path(sys.prefix) / "cache" / f"diagnostic_{digest}.json"
    if cache.exists():
        previous = json.loads(cache.read_text(encoding="utf-8"))
        if previous["configuration"] == configuration:
            return previous["layers"]
    utils.configure_logging().info("Building a separate detailed tactic inspection in memory (several minutes)")
    tmp = cache.with_suffix(".tmp")
    try:
        _trtexec(f"--onnx={builder.ONNX}", "--noTF32", "--skipInference",
                 f"--memPoolSize=workspace:{builder.WORKSPACE_MIB}",
                 "--profilingVerbosity=detailed", f"--exportLayerInfo={tmp}")
        layers = json.loads(tmp.read_text(encoding="utf-8"))["Layers"]
        selected = [{k: layer[k] for k in ("Name", "LayerType", "TacticName", "TacticValue") if k in layer}
                    for layer in layers]
        builder._atomic_write(cache, json.dumps({"configuration": configuration, "layers": selected}).encode())
        return selected
    finally:
        tmp.unlink(missing_ok=True)


def profile_engine(output: Path) -> dict:
    """Run trtexec on the deployed plan and keep any diagnostic tactics clearly separate."""
    backend = inference.TensorRTBackend()
    try:
        backend.load()
        import tensorrt as trt

        engine = backend.engine
        inspector = engine.create_engine_inspector()
        layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
        names = [item if isinstance(item, str) else item["Name"] for item in layers]
        report = {
            "engine_sha256": backend.metadata["engine_sha256"],
            "verbosity": str(engine.profiling_verbosity),
            "layer_count": engine.num_layers,
            "context_bytes": engine.device_memory_size,
            "tactic_sources_mask": engine.tactic_sources,
            "reusable_device_bytes": sum(a.nbytes for a in backend._host.values()),
            "reusable_pinned_host_bytes": sum(a.nbytes for a in backend._host.values()),
            "fused_sigmoid_mul_layers": [
                n for n in names if n.startswith("PWN(") and "/Sigmoid" in n and "/Mul" in n
            ],
        }
        del inspector, engine
    finally:
        backend.close()

    options = ["--noDataTransfers", "--separateProfileRun", "--warmUp=500",
               "--duration=0", "--iterations=100"]
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_suffix(".layers.tmp")
    try:
        _trtexec(f"--loadEngine={builder.ENGINE}", *options, f"--exportProfile={path}")
        count, *timings = json.loads(path.read_text(encoding="utf-8"))
    finally:
        path.unlink(missing_ok=True)
    report["trtexec_options"] = options
    report["profile_iterations"] = count["count"]
    report["layers"] = sorted(timings, key=lambda layer: layer["averageMs"], reverse=True)
    report["reformat_ms"] = sum(t["averageMs"] for t in timings if "Reformatting" in t["name"])
    report["profile_total_ms"] = sum(t["averageMs"] for t in timings)
    if all(isinstance(item, str) for item in layers):
        diagnostic = diagnostic_layers(backend.metadata["configuration"])
        report["diagnostic_build"] = {
            "note": "Separate FP32 build. Its tactics cannot be attributed to the deployed plan.",
            "layers": diagnostic,
            "tactics": dict(Counter(row["TacticName"] for row in diagnostic if row.get("TacticName"))),
        }
    else:
        report["engine_details"] = layers
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New profiling_summary.json path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file to preserve previous results.")
    profile_engine(args.output)
