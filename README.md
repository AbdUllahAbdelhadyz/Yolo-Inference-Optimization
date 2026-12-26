# YOLO Inference Optimization (`PyTorch → ONNX → TensorRT`)

An end-to-end object detection deployment and benchmarking pipeline engineered for resource-constrained NVIDIA Pascal GPUs (**NVIDIA Quadro P1000**, 4 GB VRAM, Compute Capability `6.1`) on Windows.

The project converts official pretrained **YOLOv8n** weights from PyTorch to static ONNX and native TensorRT, enforces an identical preprocessing and postprocessing contract across all runtimes, isolates GPU and host memory measurements in separate worker processes, and validates detection accuracy across all 5,000 images of the official **COCO 2017** validation split.

---

## Contents

1. [Overview and Objectives](#1-overview-and-objectives)
2. [Architecture and Conversion Pipeline](#2-architecture-and-conversion-pipeline)
3. [Native Inference, Shared Contract, and CUDA Memory Management](#3-native-inference-shared-contract-and-cuda-memory-management)
4. [Hardware and Software Requirements](#4-hardware-and-software-requirements)
5. [Installation](#5-installation)
6. [Usage and CLI Reference](#6-usage-and-cli-reference)
7. [Benchmark Methodology](#7-benchmark-methodology)
8. [Measured Performance Comparison](#8-measured-performance-comparison)
9. [COCO 2017 Accuracy Evaluation](#9-coco-2017-accuracy-evaluation)
10. [Automated Testing](#10-automated-testing)
11. [Repository Structure](#11-repository-structure)
12. [Known Limitations](#12-known-limitations)
13. [Troubleshooting](#13-troubleshooting)
14. [License, Third-Party Notices, and Data Sources](#14-license-third-party-notices-and-data-sources)

---

## 1. Overview and Objectives

Deploying modern object detectors on legacy workstation and edge GPUs requires careful alignment of compiler support, memory budgets, and numerical validation. Modern TensorRT 10.x and CUDA 13 toolchains dropped NVIDIA Pascal (`sm_61`), and consumer/workstation Pascal GPUs (`GP107`) lack Tensor Cores and execute FP16 arithmetic at a 1:64 throughput ratio relative to FP32.

Primary engineering objectives:

- Convert official pretrained **YOLOv8n** (`v8.2.0`) weights along a verified **PyTorch (`.pt`) → ONNX (`.onnx`, Opset 12) → TensorRT (`.engine`, FP32)** pipeline compatible with Compute Capability `6.1`.
- Implement direct GPU inference backends for **PyTorch**, **ONNX Runtime** (`CUDAExecutionProvider` in both Standard and IOBinding modes), and **native TensorRT** (`execute_async_v3` with `cuda-python` runtime bindings).
- Eliminate cross-backend preprocessing, NMS, and memory contamination so latency, throughput, RAM, VRAM, and model size comparisons are strictly like-for-like.
- Verify numerical equivalence on raw `(1, 84, 8400)` output tensors and evaluate labeled bounding-box accuracy (`mAP50`, `mAP50–95`, precision, and recall) on the full 5,000-image **COCO `val2017`** dataset.

### Headline Results (NVIDIA Quadro P1000, FP32, `640 × 640`, Batch 1)

| Metric | PyTorch FP32 | TensorRT FP32 | Change |
| :--- | ---: | ---: | ---: |
| **GPU-resident forward latency** | 22.013 ms | **11.853 ms** | **1.86× speedup** (`-46.15%`) |
| **Core end-to-end latency** | 27.724 ms | **17.314 ms** | **37.55% reduction** (`1.60×`) |
| **Core throughput** | 36.07 FPS | **57.76 FPS** | **+60.12%** |
| **Throughput incl. JPEG decode** | 32.70 FPS | **49.27 FPS** | **+50.70%** (`30.583 → 20.294 ms`) |
| **Peak process working set (RAM)** | 601.48 MiB | **296.47 MiB** | **50.71% reduction** |
| **COCO `val2017` `mAP50–95` (5,000 images)** | 36.56572242% | **36.56570769%** | `-0.00001473 pp` |

---

## 2. Architecture and Conversion Pipeline

```mermaid
flowchart LR
    subgraph Artifacts["Conversion Pipeline (Static FP32, Batch 1)"]
        PT["yolov8n.pt<br/>Ultralytics v8.2.0<br/>6.25 MiB (FP16 weights)"]
        ONNX["yolov8n.onnx<br/>Static Opset 12 FP32<br/>12.23 MiB (nms=False)"]
        TRT["yolov8n.engine<br/>TensorRT 8.6.1 Plan<br/>19.07 MiB (SM 6.1)"]
        PT -->|"src.export_onnx"| ONNX -->|"src.build_tensorrt<br/>512 MiB workspace"| TRT
    end

    subgraph Runtime["Shared Frame Pipeline (Isolated Worker Processes)"]
        IN["Input Image<br/>OpenCV BGR uint8"]
        PRE["Shared Preprocessing<br/>640x640 Letterbox, RGB [0,1]<br/>(1, 3, 640, 640) FP32"]
        GPU["Selected GPU Backend<br/>1. PyTorch (cuda:0)<br/>2. ORT Standard / IOBinding<br/>3. Native TensorRT"]
        POST["Shared NumPy Postprocessing<br/>Conf Filter + Class-Aware NMS<br/>Box Unpadding & Clipping"]
        IN --> PRE --> GPU -->|"Raw (1, 84, 8400) FP32"| POST
    end

    PT -.-> GPU
    ONNX -.-> GPU
    TRT -.-> GPU
```

### Conversion Stages

1. **PyTorch Source Checkpoint (`models/yolov8n.pt`):** Official Ultralytics YOLOv8n `v8.2.0` checkpoint verified by SHA-256 before and after every load or export. On-disk weights remain unmodified (`6.246 MiB`, stored in half precision on disk and upcast to FP32 in memory).
2. **ONNX Export and Validation (`src/export_onnx.py`):** Stages a temporary copy of the checkpoint and exports a static FP32 **Opset 12** graph (`input="images"` `[1, 3, 640, 640]` → `output="output0"` `[1, 84, 8400]`, `dynamic=False`, `nms=False`, `simplify=False`, `12.229 MiB`). Validates the exported model with `onnx.checker.check_model(full_check=True)`, strict shape inference, operator compatibility checks for TensorRT 8.6.1, and provenance sidecar hashes (`yolov8n_onnx_metadata.json`).
3. **TensorRT Engine Build (`src/build_tensorrt.py`):** Parses the verified Opset 12 ONNX graph with `tensorrt==8.6.1`, explicitly disables `FP16`, `INT8`, and `TF32` builder flags, caps builder tactic workspace at `512 MiB` to stay within the 4 GB VRAM budget, and serializes `models/yolov8n.engine` (`19.067 MiB`). Records GPU model, compute capability, driver, CUDA/TensorRT versions, shapes, and SHA-256 digests in `models/yolov8n_engine_metadata.json` paired with a local environment build receipt under `.venv/cache/`. Stale, modified, or untrusted engine files are rejected before deserialization.

---

## 3. Native Inference, Shared Contract, and CUDA Memory Management

### Shared Preprocessing and Postprocessing (`src/inference.py`)

Top-level imports in `src/inference.py` exclude `torch` and `ultralytics` so ONNX Runtime and TensorRT processes share the exact image and bounding-box logic with zero PyTorch dependency or memory overhead:

- **Image Decode & Letterbox:** Decodes 3-channel BGR images via `np.fromfile` + `cv2.imdecode` (supporting Windows paths with spaces and Unicode), resizes proportionally with `cv2.INTER_LINEAR` to fit `640 × 640`, applies centered `(114, 114, 114)` constant padding, converts BGR to RGB, and normalizes in-place to a contiguous `(1, 3, 640, 640)` `float32` array in `[0.0, 1.0]`.
- **Raw Output Contract:** Every backend produces a finite `(1, 84, 8400)` `float32` tensor (`4` `[cx, cy, w, h]` box coordinates in `640 × 640` letterbox pixel space + `80` post-sigmoid COCO class probabilities across `8,400` anchor points).
- **Pure-NumPy NMS & Coordinate Restoration:** Filters candidates above `conf_threshold`, converts boxes to `[x1, y1, x2, y2]`, applies deterministic class-offset greedy IoU Non-Maximum Suppression in NumPy (`NMS_CLASS_OFFSET_PX = 7680.0`), removes letterbox padding, rescales to original image dimensions, and clips coordinates to image bounds.

### Backend Implementations

1. **`PyTorchBackend`:** Deep-copies the Ultralytics `DetectionModel` in memory, fuses `Conv2d + BatchNorm2d` layers, disables gradients, and runs FP32 forward passes on `cuda:0` under `torch.inference_mode()` with explicit `torch.cuda.synchronize()` boundaries. Never silently falls back to CPU.
2. **`OnnxRuntimeBackend`:** Interfaces directly with `onnxruntime-gpu==1.16.3` (`GraphOptimizationLevel.ORT_ENABLE_ALL`, deterministic `cudnn_conv_algo_search="HEURISTIC"`). Node-level ORT profiling verifies that all `177` executed runtime nodes run on `CUDAExecutionProvider` with `0` CPU fallback nodes. Supports two execution modes:
   - **`standard`:** Host-array `session.run()`, measuring combined H2D transfer, GPU execution, and D2H transfer in one synchronous C++ call.
   - **`iobinding`:** Preallocates reusable GPU buffers (`cudaMalloc`) and page-locked host buffers (`cudaMallocHost`) bound via `session.io_binding()`, isolating H2D DMA, GPU compute, and D2H DMA.
3. **`TensorRTBackend`:** Deserializes the locally verified `.engine` plan with the native TensorRT 8.6.1 Python API, binds preallocated device buffers via `IExecutionContext.set_tensor_address`, stages inputs/outputs in page-locked host memory (`cudaMallocHost`), and executes `cudaMemcpyAsync` (H2D) → `execute_async_v3` → `cudaMemcpyAsync` (D2H) → `cudaStreamSynchronize` on a dedicated non-default CUDA stream via `cuda.bindings.runtime`.

### CUDA Memory Management and Process Isolation

- **Strict Process Isolation:** Every benchmark repeat, numerical validation pass, `trtexec` profiling pass, and COCO `val2017` evaluation spawns a fresh child Python process. ONNX Runtime and TensorRT workers verify `"torch" not in sys.modules` (and `"onnxruntime" not in sys.modules` for standalone TensorRT), preventing PyTorch's CUDA context and caching allocator from inflating RAM or VRAM readings.
- **Process-Local Windows DLL Resolution (`src/utils.py`):** Locates CUDA 11.8, cuDNN 8.7, and TensorRT 8.6.1 DLL directories inside `.venv` via `sysconfig` and registers them strictly for the active process using persistent `os.add_dll_directory()` handles—requiring no global CUDA Toolkit installation and making zero edits to user or system `PATH`.
- **Stream Safety & Deterministic Cleanup:** Because ONNX Runtime `1.16.3` dispatches GPU kernels on a private `cudaStreamNonBlocking` stream, `OnnxRuntimeBackend` explicitly synchronizes stream `0` and calls `iobinding.synchronize_inputs()` / `iobinding.synchronize_outputs()` across DMA boundaries, achieving exact `0.0` bit-for-bit parity with `standard` mode. All backends bound GPU memory arenas (`1 GiB` ORT limit, `512 MiB` TensorRT workspace) and release streams, execution contexts, device allocations (`cudaFree`), and pinned host allocations (`cudaFreeHost`) deterministically in `close()`.

---

## 4. Hardware and Software Requirements

### Verified Target Hardware

- **GPU:** NVIDIA Quadro P1000 (`GP107`, Pascal architecture, Compute Capability `6.1`, `4,096 MiB` GDDR5 VRAM, Windows WDDM)
- **NVIDIA Display Driver:** `582.42` (any R522+ Windows driver supporting CUDA 11.8+)
- **CPU & System RAM:** Intel Core i7-8850H (6 cores / 12 threads), 16 GB system RAM
- **Operating System:** Windows 10 / 11 64-bit (verified on Windows 11 Pro x64, Build `26300`)

### Verified Software Stack

- **Python:** CPython `3.10` (64-bit; verified on `3.10.20`)
- **System Runtime:** Microsoft Visual C++ 2015–2022 Redistributable (x64)
- **Pinned Python Packages (`requirements.txt`):**
  - `numpy==1.26.4` (NumPy 1.x C-ABI required by PyTorch 2.2 and ORT 1.16)
  - `opencv-python==4.10.0.84`
  - `torch==2.2.2+cu118` and `torchvision==0.17.2+cu118` (bundles CUDA 11.8 and cuDNN 8.7 runtime DLLs)
  - `ultralytics==8.2.103`
  - `onnx==1.16.1` and `onnxruntime-gpu==1.16.3`
  - `cuda-python==11.8.4`
  - `pycocotools==2.0.10`
  - `psutil==6.1.1` and `pytest==8.3.3`
- **NVIDIA TensorRT `8.6.1` (`v8.6.1.6` for Windows 10/11 x64, CUDA 11.8):** Required for TensorRT engine building, native inference, and `trtexec` profiling (TensorRT 8.6.x is the final TensorRT release family supporting Pascal `sm_61`).

---

## 5. Installation

1. **Clone the repository** on a 64-bit Windows machine with CPython `3.10` (64-bit) and an NVIDIA Pascal (`sm_61`) GPU driver installed.
2. **Acquire the official NVIDIA TensorRT 8.6.1 Windows archive** (required for TensorRT stages; PyTorch and ONNX Runtime stages work without it):
   - Sign in to NVIDIA Developer at https://developer.nvidia.com/nvidia-tensorrt-8x-download
   - Select **TensorRT 8.6 GA Update 1 (`v8.6.1.6`)** and download **`TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`**.
   - Place the ZIP archive in the repository root directory (or extract it and set `TENSORRT_ROOT` to the `TensorRT-8.6.1.6` folder).
3. **Run the idempotent environment setup script** from `cmd.exe` or PowerShell:

```bat
setup.bat
```

`setup.bat` locates 64-bit Python 3.10, creates or reuses `.venv`, installs pinned packages from `requirements.txt` (skipping installation when versions already match), extracts the local TensorRT 8.6.1 DLLs, `trtexec.exe`, and `cp310` wheel into `.venv\tensorrt\`, and runs isolated synthetic GPU calculations across PyTorch, ONNX Runtime, and TensorRT:

- **Exit code `0`:** Complete 3-backend GPU environment verified.
- **Exit code `2`:** Core PyTorch + ONNX Runtime GPU environment verified; awaiting manual placement of `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`.
- **Exit code `1`:** Missing Python 3.10, dependency installation error, or failed GPU validation.

---

## 6. Usage and CLI Reference

### Primary Batch Pipeline (`run_pipeline.bat`)

Model weights (`models/yolov8n.pt`) and datasets (`data/coco128/` and official `data/coco2017/` archives) are downloaded automatically with SHA-256 verification when a stage requires them and reused on subsequent runs. Each execution creates a non-overwriting `results/run_<timestamp>/` output folder.

```bat
:: Launch interactive stage menu (defaults to `--stage onnx` in non-interactive stdin)
run_pipeline.bat

:: Run standalone PyTorch FP32 baseline benchmark
run_pipeline.bat --stage baseline

:: Export models/yolov8n.pt -> models/yolov8n.onnx (static FP32, Opset 12) and validate graph structure
run_pipeline.bat --stage export

:: Benchmark PyTorch vs. ONNX Runtime (Standard & IOBinding), validate 130-image parity, and render charts
run_pipeline.bat --stage onnx

:: Build or reuse the verified local TensorRT FP32 engine and validate 130-image parity against PyTorch
run_pipeline.bat --stage tensorrt

:: Run the four-way FP32 benchmark, trtexec profiling, numerical checks, and COCO val2017 evaluation (3 repeats)
run_pipeline.bat --stage benchmark

:: Verify all artifacts and run the balanced 4-repeat comparison + full 5,000-image COCO val2017 evaluation
run_pipeline.bat --stage all --repeats 4
```

### Common Optional Arguments

```bat
:: Run inference/timing stages on a custom image file or folder (supports paths with spaces)
run_pipeline.bat --stage onnx --source "C:\Test Images"
run_pipeline.bat --stage tensorrt --source "C:\Test Images"

:: Evaluate COCO accuracy on a deterministic 500-image subset (seed=42) for faster iteration
run_pipeline.bat --stage benchmark --accuracy-images 500

:: Force clean ONNX re-export or rebuild a stale TensorRT engine on the current GPU
run_pipeline.bat --stage export --force-export
run_pipeline.bat --stage tensorrt --rebuild-engine

:: Display all supported CLI options
run_pipeline.bat --help
```

### Direct Python Module CLIs

```bat
:: Structurally validate an existing ONNX model
.\.venv\Scripts\python.exe -m src.export_onnx --validate-only "models\yolov8n.onnx"

:: Build or verify the local TensorRT FP32 engine
.\.venv\Scripts\python.exe -m src.build_tensorrt

:: Run standalone single-backend inference and save annotated detections
.\.venv\Scripts\python.exe -m src.inference --backend pytorch --source "data\samples" --output-dir "results\pytorch_samples"
.\.venv\Scripts\python.exe -m src.inference --backend onnx --onnx-mode iobinding --source "data\samples" --output-dir "results\onnx_samples"
.\.venv\Scripts\python.exe -m src.inference --backend tensorrt --source "data\samples" --output-dir "results\tensorrt_samples"
```

---

## 7. Benchmark Methodology

- **Balanced Worker Rotation:** `run_pipeline.bat --stage all --repeats 4` executes `4` rotations across `PyTorch`, `ORT Standard`, `ORT IOBinding`, and `TensorRT`, shifting the starting backend on each repeat so every configuration runs first once. Every repeat starts in a fresh child process (`16` isolated timing processes total).
- **Warm-Up and Sample Pooling:** Each worker performs `20` untimed warm-up iterations followed by `100` measured iterations over the same sorted `COCO128` image sequence (`640 × 640`, FP32, `batch=1`, `conf=0.25`, `iou=0.45`, `max_det=300`), pooling `400` measured frames per configuration (`1,600` frames total).
- **Synchronized Timing Boundaries:**
  - **GPU-Resident Forward (`gpu_inference`):** Synchronized wall time starting with input tensors already on GPU and ending after device/stream synchronization (unavailable separately for `ORT Standard`, whose `session.run()` combines H2D, compute, and D2H).
  - **Combined Inference (`combined_h2d_compute_d2h`):** Host-to-device staging/transfer + GPU compute + device-to-host transfer, ending with host-readable FP32 output.
  - **Core End-to-End (`end_to_end`):** In-memory `640 × 640` letterbox preprocessing + combined inference + pure-NumPy NMS and box restoration.
  - **Decode-Inclusive End-to-End (`end_to_end_with_disk_read`):** Disk read and OpenCV JPEG decode + core end-to-end latency (OS file cache enabled).
  - **Excluded from Frame Timing:** Model conversion (`1.802 s` ONNX export, `121.062 s` TensorRT build), backend loading, visualization rendering, file logging, `trtexec` layer profiling, and COCO `val2017` accuracy scoring all execute strictly outside timed frame loops.

---

## 8. Measured Performance Comparison

**Benchmark Provenance:** All performance, memory, profiling, and COCO `val2017` accuracy figures below come from the verified historical benchmark run `run_20261226_014003`, executed on 26 December 2026 via `run_pipeline.bat --stage all --repeats 4` on the target Quadro P1000 workstation (historical development revision `4626ab3`, using the verified FP32 engine built at historical revision `fb1a540` / `tensorrt-fp32-verified`; those identifiers record development-repository provenance rather than files or commits inside a clean public clone). A compact, sanitized machine-readable summary of the measured values and experimental configuration is included at [assets/benchmarks/benchmark_summary.json](assets/benchmarks/benchmark_summary.json). Subsequent code-review hardening touched only upfront CLI argument checks and error-rollback guards without altering preprocessing, postprocessing, model artifacts, or timed execution kernels; the historical benchmark run was preserved rather than re-run.

### Latency and Throughput (`4 × 100 = 400` Pooled Frames per Configuration)

| Configuration | Load (ms) | Forward Mean (ms) | Combined Mean (ms) | Core Mean (ms) | Core P95 / P99 (ms) | Repeat SD (ms) | Core FPS | With Decode Mean (ms) | With Decode FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch FP32** | 2,997.64 | 22.013 | 24.214 | 27.724 | 29.797 / 33.257 | 0.415 | 36.07 | 30.583 | 32.70 |
| **ORT Standard FP32** | 554.59 | — | 27.133 | 30.603 | 34.090 / 37.175 | 0.448 | 32.68 | 33.624 | 29.74 |
| **ORT IOBinding FP32** | 534.66 | 24.387 | 25.917 | 29.248 | 31.822 / 34.004 | 0.348 | 34.19 | 32.181 | 31.07 |
| **TensorRT FP32** | **429.26** | **11.853** | **14.086** | **17.314** | **18.804 / 21.114** | **0.203** | **57.76** | **20.294** | **49.27** |

![GPU-resident forward latency](assets/benchmarks/inference_latency.png)

![Core end-to-end latency](assets/benchmarks/end_to_end_latency.png)

![Core throughput](assets/benchmarks/core_fps.png)

### Memory Footprint, Model Size, and Pairwise Speedups

| Configuration | Peak Process RAM (MiB) | Mean Baseline VRAM (MiB) | Sampled Peak VRAM (MiB) | Mean Incremental VRAM (MiB) | Artifact Size (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PyTorch FP32** | 601.48 | 831.25 | 957.0 | 119.25 | **6.246** |
| **ORT Standard FP32** | 448.50 | 840.00 | 987.0 | 142.50 | 12.229 |
| **ORT IOBinding FP32** | 450.79 | 836.00 | 989.0 | 151.00 | 12.229 |
| **TensorRT FP32** | **296.47** | 835.50 | **937.0** | **98.50** | 19.067 |

*(Note: PyTorch's internal CUDA caching allocator peaked at `37.98 MiB` allocated and `58.00 MiB` reserved; device-wide `nvidia-smi` readings additionally include the CUDA context, cuDNN/TensorRT runtime workspaces, and Windows WDDM display allocations.)*

![Peak process working set](assets/benchmarks/peak_process_ram.png)

| Comparison | Forward Speedup | Combined Speedup | Core Latency Reduction | Core FPS Change | Peak RAM Reduction | Incremental VRAM Δ (MiB) | Artifact Size Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ORT Standard vs. PyTorch** | — | 0.892× | -10.38% | -9.41% | +25.43% | +23.25 | +95.78% |
| **ORT IOBinding vs. PyTorch** | 0.903× | 0.934× | -5.50% | -5.21% | +25.05% | +31.75 | +95.78% |
| **TensorRT vs. PyTorch** | **1.857×** (`1.86×`) | **1.719×** | **+37.55%** | **+60.12%** | **+50.71%** | **-20.75** | +205.25% |
| **TensorRT vs. ORT IOBinding** | **2.057×** | **1.840×** | **+40.80%** | **+68.93%** | **+34.23%** | **-52.50** | +55.91% |

### Engineering Trade-Offs and Profiling Findings

- **Why ONNX Runtime was slower than PyTorch on Pascal `GP107`:** Although `ORT_ENABLE_ALL` folded constants and fused `57` `Sigmoid + Mul` (`SiLU`) pairs into `QuickGelu` CUDA kernels, ORT `1.16.3` still dispatches `64` `Conv` kernels and `57` activation kernels separately across the Quadro P1000's `112 GB/s` GDDR5 memory bus (with deterministic `HEURISTIC` cuDNN search). `IOBinding` with pinned host buffers cut D2H transfer time to `0.328 ms` (vs. `0.950 ms` in PyTorch) and outperformed `ORT Standard` by `1.355 ms` core latency, while both ORT modes cut host RAM by ~`151–153 MiB` (`-25%`) relative to PyTorch.
- **TensorRT Latency and RAM Gains vs. Artifact Size:** Native TensorRT `8.6.1` fused graph layers down to `221` engine layers (with detection-head `/model.22/` layers accounting for `33.08%` of `trtexec`-profiled kernel time), cutting GPU-resident forward latency from `22.013 ms` to `11.853 ms` (`1.86×`) and halving peak host RAM (`601.48 → 296.47 MiB`). In exchange, TensorRT produced the largest on-disk artifact (`19.067 MiB`, `+12.82 MiB` over the FP16-serialized `.pt` file) and slightly higher host-to-device staging time (`1.867 ms` vs. `1.251 ms`, which includes an explicit `np.isfinite` input check and pinned buffer copy).
- **WDDM VRAM Granularity:** Under Windows WDDM with an active display attached to the GPU, `nvidia-smi` reports device-wide VRAM across all desktop processes rather than exact per-process CUDA commitments. Incremental VRAM values (`98.50–151.00 MiB`) represent the mean per-repeat peak minus each repeat's own pre-load baseline across multi-point samples.

---

## 9. COCO 2017 Accuracy Evaluation

Each configuration was evaluated in an isolated worker process across **all 5,000 official COCO `val2017` images and all 80 object categories** (`data/coco2017/val2017.zip` and `annotations_trainval2017.zip`, verified against published SHA-256 checksums). JPEGs were decoded directly from the archive with EXIF auto-orientation disabled, checked against annotation dimensions, mapped from contiguous YOLO indices (`0..79`) to non-contiguous COCO category IDs (`1..90`), and scored with `pycocotools==2.0.10` `COCOeval` (`iouType="bbox"`, `conf > 0.001`, class-aware NMS `iou = 0.70`, `max_det = 100`).

| Configuration | Total Detections | COCO `mAP50` (%) | COCO `mAP50–95` (%) | `Δ mAP50` vs. PyTorch (pp) | `Δ mAP50–95` vs. PyTorch (pp) | Micro Precision @ 0.25 (%) | Micro Recall @ 0.25 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch FP32** | 376,152 | 51.38148871 | **36.56572242** | `0.00000000` | `0.00000000` | 71.42242 | 50.24632 |
| **ORT Standard FP32** | 376,145 | 51.38147685 | **36.56572107** | `-0.00001186` | `-0.00000135` | 71.42242 | 50.24632 |
| **ORT IOBinding FP32** | 376,145 | 51.38147685 | **36.56572107** | `-0.00001186` | `-0.00000135` | 71.42242 | 50.24632 |
| **TensorRT FP32** | 376,151 | 51.38147978 | **36.56570769** | `-0.00000893` | **`-0.00001473`** | 71.42242 | 50.24632 |

![COCO mAP50-95 comparison](assets/benchmarks/coco_map_comparison.png)

- **Negligible FP32 Conversion Drift:** TensorRT `mAP50–95` differed from PyTorch by `-0.00001473` percentage points (`< 1.5 × 10⁻⁵ pp`), and all four configurations produced identical micro precision (`71.42242%`, `18,257` TP / `7,305` FP) and micro recall (`50.24632%`, `18,078` FN) at the `score ≥ 0.25, IoU ≥ 0.50` operating point with COCO crowd-region ignores applied.
- **Raw Tensor & Detection Agreement (`128` COCO128 Images):** Every single element across `90,316,800` raw `(1, 84, 8400)` FP32 output values passed `rtol=1e-3, atol=1e-4` against PyTorch (`max_abs_error = 0.004211` for ORT IOBinding, `0.006805` for TensorRT; `0.0` difference between ORT Standard and IOBinding). Both ORT IOBinding and TensorRT matched `597 / 597` PyTorch detections with minimum matched box IoU `0.999917` and `0.999969` respectively.

---

## 10. Automated Testing

The test suite (`55` tests: `40` CPU unit tests and `15` GPU hardware integration tests) separates fast CPU logic tests from Quadro P1000 GPU runtime tests using explicit `pytest` markers (`cpu` and `gpu`).

```bat
:: Run all 40 CPU unit tests (CLI validation, letterbox/NMS geometry, ONNX schema, engine provenance, COCOeval math, reporting)
.\.venv\Scripts\python.exe -m pytest -m cpu -v

:: Run all 15 GPU integration tests (isolated PyTorch/ORT/TensorRT execution, zero-PyTorch worker isolation, parity, batch stages)
.\.venv\Scripts\python.exe -m pytest -m gpu -v -rs

:: Run the complete 55-test suite
.\.venv\Scripts\python.exe -m pytest -v -rs
```

---

## 11. Repository Structure

```text
yolo-inference-optimization/
├── assets/
│   └── benchmarks/                 # Sanitized aggregate summary & benchmark charts
│       ├── benchmark_summary.json
│       ├── coco_map_comparison.png
│       ├── core_fps.png
│       ├── end_to_end_latency.png
│       ├── inference_latency.png
│       └── peak_process_ram.png
├── data/                           # Auto-downloaded COCO128 & COCO val2017 archives (git-ignored)
├── models/                         # Local .pt, .onnx, .engine, and provenance JSONs (git-ignored)
├── results/                        # Timestamped run_<timestamp>/ benchmark outputs (git-ignored)
├── src/
│   ├── __init__.py
│   ├── accuracy.py                 # Official COCO val2017 archive verification & COCOeval scoring
│   ├── benchmark.py                # Pipeline CLI, isolated worker benchmarks & numerical parity
│   ├── build_tensorrt.py           # Static FP32 TensorRT 8.6.1 engine builder & provenance verifier
│   ├── comparison.py               # Rotating multi-process orchestrator & sample pooling
│   ├── export_onnx.py              # Static FP32 Opset 12 ONNX exporter & structural validator
│   ├── inference.py                # Shared letterbox/NMS contract & PyTorch, ORT, TensorRT backends
│   ├── profiling.py                # Native TensorRT layer inspector & isolated trtexec profiler
│   ├── reports.py                  # CSV, JSON, Markdown summary, and Matplotlib chart generator
│   └── utils.py                    # Process-local Windows DLL loader, GPU telemetry & SHA-256 I/O
├── tests/
│   ├── conftest.py                 # Pytest cpu/gpu markers & .venv-local temp directory config
│   ├── test_accuracy_evaluation.py # Deterministic subset selection, category IDs & crowd ignores
│   ├── test_benchmark.py           # Rotation order, pooled percentiles, signed deltas & charts
│   ├── test_environment.py         # DLL resolution, dependency pins & isolated synthetic GPU checks
│   ├── test_onnx_inference.py      # ONNX schema validation, IOBinding buffer reuse & PyTorch parity
│   ├── test_pytorch_inference.py   # Shared contract, NumPy NMS, Ultralytics parity & spaced paths
│   └── test_tensorrt_inference.py  # Build-receipt security, CUDA stream cleanup & native TRT parity
├── .gitignore
├── LICENSE                         # Official GNU Affero General Public License v3.0
├── README.md
├── requirements.txt                # Pinned Python 3.10 + CUDA 11.8 dependency versions
├── run_pipeline.bat                # Windows pipeline launcher (interactive menu & CLI)
└── setup.bat                       # Idempotent Windows .venv installer & GPU runtime validator
```

---

## 12. Known Limitations

- **Hardware and Precision Scope:** All reported measurements apply specifically to the **NVIDIA Quadro P1000** (`GP107`, Compute Capability `6.1`, `4 GB` VRAM) on Windows at **FP32** precision, fixed `640 × 640` input resolution, and **batch size `1`**. On `GP107`, native FP16 executes at `1:64` of FP32 throughput (despite TensorRT's `platform_has_fast_fp16` returning `True` for `sm >= 60` ISA presence), so FP16 is intentionally disabled. Calibrated INT8 (`__dp4a`) and dynamic batching are outside the current baseline scope.
- **Hardware-Bound TensorRT Plans:** Serialized TensorRT `.engine` files are specific to the exact GPU architecture, TensorRT version, and CUDA runtime used to build them. Engines must be built locally on the target GPU (`run_pipeline.bat --stage tensorrt --rebuild-engine`) and are never distributed in Git.
- **Legacy Pascal Software Stack:** `CUDA 11.8`, `cuDNN 8.7`, `PyTorch 2.2.2+cu118`, `onnxruntime-gpu 1.16.3`, `TensorRT 8.6.1`, and `NumPy 1.26.4` are pinned deliberately for Pascal `sm_61` compatibility. Newer GPU generations (e.g., Turing, Ampere, Ada, Hopper, Blackwell), CUDA 12/13 toolchains, TensorRT 10.x, Linux builds, and NumPy 2.x are untested and unsupported by these pins.
- **Windows WDDM Telemetry:** `nvidia-smi` memory readings on Windows WDDM reflect device-wide VRAM across the OS desktop rather than isolated per-process GPU page tables, and short sub-frame memory transients between sampling checkpoints may not be captured.

---

## 13. Troubleshooting

- **`run_pipeline.bat` reports `.venv` missing or dependency mismatch:** Run `setup.bat` from the repository root to initialize or repair the Python 3.10 virtual environment.
- **`setup.bat` exits with code `2` (`PARTIAL SETUP SUCCESS`):** Core PyTorch and ONNX Runtime GPU backends are ready, but `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip` was not found. Place the official NVIDIA ZIP in the repository root and re-run `setup.bat` (existing pip packages will not be reinstalled).
- **ONNX Runtime `LoadLibrary failed with error 126` in custom scripts:** Call `src.utils.register_process_dll_directories()` before `import onnxruntime` or `import tensorrt` so Windows resolves `.venv`-local CUDA 11.8 and cuDNN 8.7 DLLs without a global CUDA Toolkit.
- **Stale or untrusted `models/yolov8n.engine` error:** If the driver, TensorRT version, ONNX export, or `.venv/cache/yolov8n_engine.sha256` build receipt changed, rebuild safely on the local GPU with `run_pipeline.bat --stage tensorrt --rebuild-engine`.
- **Corrupt or mismatched `models/yolov8n.onnx`:** Re-export cleanly from the verified checkpoint via `run_pipeline.bat --stage export --force-export`.
- **COCO `val2017` archive SHA-256 mismatch:** Move the flagged incomplete or altered `.zip` file out of `data/coco2017/`, check free disk space (`>= 1.5 GB` recommended), and re-run `--stage benchmark` or `--stage all`.

---

## 14. License, Third-Party Notices, and Data Sources

### Project License

This repository's source code, scripts, and generated benchmark documentation are licensed under the **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** — see [LICENSE](LICENSE) for the complete, unmodified license text.

### Third-Party Software, Models, and Datasets

This repository distributes **source code and aggregate benchmark summaries only**. No proprietary SDK binaries, pretrained model weights, serialized TensorRT engines, or dataset images/archives are redistributed in this repository; each external dependency is acquired directly from its official upstream publisher during local setup:

- **Ultralytics & Pretrained YOLOv8n (`ultralytics==8.2.103`, `yolov8n.pt` `v8.2.0`):** Copyright (c) Ultralytics (`https://github.com/ultralytics/ultralytics`), licensed under **GNU AGPL-3.0** (`https://github.com/ultralytics/ultralytics/blob/main/LICENSE`). Official checkpoint URL: `https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt` (SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`).
- **Open-Source Python Dependencies:**
  - `torch==2.2.2+cu118`, `torchvision==0.17.2+cu118`, `numpy==1.26.4`, `psutil==6.1.1`: **BSD-3-Clause**
  - `pycocotools==2.0.10`: **Simplified BSD / FreeBSD (BSD-2-Clause)**
  - `onnx==1.16.1`, `opencv-python==4.10.0.84`, `onnx-graphsurgeon==0.3.12`: **Apache License 2.0**
  - `onnxruntime-gpu==1.16.3`, `pytest==8.3.3`: **MIT License**
  - `matplotlib==3.10.9` (used for chart generation): **PSF-based Matplotlib License**
- **NVIDIA Proprietary Runtime Libraries (`tensorrt==8.6.1` `v8.6.1.6`, `cuda-python==11.8.4`, CUDA 11.8, cuDNN 8.7):** Installed locally by the end user into `.venv` and governed by their respective **NVIDIA Software License Agreements** (`https://developer.nvidia.com/nvidia-tensorrt-8x-download`). Never bundled or redistributed by this repository.
- **Evaluation Datasets (`MS COCO 2017` & `COCO128`):**
  - Official COCO `val2017` images (`val2017.zip`, SHA-256 `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05`) and instance annotations (`annotations_trainval2017.zip`, SHA-256 `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268`) from `https://cocodataset.org/#download`.
  - `COCO128` subset (`coco128.zip`, SHA-256 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`) from `https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip`.
  - COCO annotations are licensed by the COCO Consortium under **CC BY 4.0** (`https://cocodataset.org/#termsofuse`), while individual images remain governed by their respective Flickr / photographer Creative Commons licenses.
