# YOLO Inference Optimization (`PyTorch → ONNX → TensorRT`)

A lightweight, reproducible object detection inference optimization pipeline engineered specifically for resource-constrained NVIDIA Pascal GPUs (**NVIDIA Quadro P1000**, 4 GB VRAM, Compute Capability `6.1`) on Windows.

---

## 1. Project Overview & Implementation Status

This project runs pretrained **YOLOv8n** on three GPU backends with shared preprocessing and postprocessing. The current benchmarks compare PyTorch and ONNX Runtime. The TensorRT stage checks numerical and detection agreement against PyTorch.

```text
PyTorch (.pt, FP32)  ──►  ONNX (.onnx, Opset 12, FP32)  ──►  NVIDIA TensorRT (.engine)
```

| Phase | Scope | Status |
| :---: | :--- | :---: |
| **Phase 1** | Environment verification, compatibility lock, process-local DLL loader, `setup.bat`, synthetic GPU tests | **Completed** *(PyTorch, ONNX Runtime GPU, and TensorRT `8.6.1` all `PASS`)* |
| **Phase 2** | Official `yolov8n.pt` & `COCO128` acquisition, PyTorch-free shared preprocess/postprocess contract, FP32 GPU baseline | **Completed** *(`37.80 FPS` E2E baseline)* |
| **Phase 3** | Static FP32 ONNX export (Opset 12), structural & `130`-image numerical validation, direct `OnnxRuntimeBackend` (`IOBinding` & `Standard`), comparison charts | **Completed** *(`130/130` detection parity, `-24.9%` host RAM, `37/37` tests `PASS`)* |
| **Phase 4** | Native TensorRT 8.6.1 engine builder, metadata validation & CUDA Runtime inference | **Completed** (605 matched detections on 130 images) |
| **Phase 5** | Process-isolated 3-backend benchmarking, labeled validation accuracy (`mAP50`, `mAP50-95`) & final reporting | Planned |
| **Phase 6** | Full pipeline stage integration, final testing & portfolio preparation | Planned |

---

## 2. Target Hardware & Legacy Pascal (`sm_61`) Compatibility Boundaries

- **Verified Hardware:** NVIDIA Quadro P1000 (`GP107`, Pascal microarchitecture, `4096 MiB` GDDR5, Compute Capability `6.1` / `sm_61`) on Windows 11 Pro 64-bit (NVIDIA Driver `582.42`).
- **Legacy Toolchain & Compatibility Scope:**
  - **SDK Ceiling:** Modern NVIDIA toolchains (`TensorRT 10.x+`, `CUDA 13.0+`) dropped Pascal (`sm_61`) support, and `torch==2.2.2+cu118` / `onnxruntime-gpu==1.16.3` require the NumPy 1.x C-ABI (`numpy==1.26.4`). This repository intentionally pins a verified legacy-compatible stack (`Python 3.10`, `CUDA 11.8`, `cuDNN 8.7`, `ONNX Runtime GPU 1.16.3`, `TensorRT 8.6.1`). Compatibility with newer unverified GPU generations (e.g., Ada/Blackwell), `CUDA 12/13`, `TensorRT 10+`, or `NumPy 2.x` is **not** claimed.
  - **Precision Characteristics on `GP107` (`sm_61`):**
    - **No Tensor Cores:** All compute executes on Pascal CUDA cores.
    - **FP32** is the baseline precision for all three backends.
    - **`FP16` (ISA-Supported, Not Compute-Accelerated):** `sm_61` supports `half2` instructions for ISA compatibility (`platform_has_fast_fp16 == True`), **but** `GP107` executes FP16 at a **1:64 FP16-to-FP32 arithmetic throughput ratio**, so FP16 is not enabled by default.
    - **`INT8` (`__dp4a`):** `sm_61` supports hardware 4-way 8-bit integer dot-product instructions (`__dp4a`, 32-bit `INT32` accumulation, 4:1 instruction throughput), reserved only as an optional later experiment.
  - **VRAM & Process Isolation (~3.0 GB Usable VRAM under Windows WDDM):** All benchmarks default to `batch_size=1` and execute each backend in a separate child process so PyTorch and ONNX Runtime never share a CUDA context or host RAM footprint.
  - **Zero System-Wide CUDA Toolkit Required:** `src/utils.py` registers `.venv`-local CUDA `11.8`, cuDNN `8.7`, and TensorRT `8.6.1` DLL directories via `os.add_dll_directory()` without modifying system `PATH` or importing `torch` inside ONNX Runtime / TensorRT workers.

---

## 3. Software Requirements & Verified Stack

- **Python:** CPython `3.10` (64-bit; verified on `3.10.20`)
- **NVIDIA Display Driver:** R522+ supporting CUDA 11.8+ (verified on `582.42`)
- **Microsoft Visual C++ 2015–2022 Redistributable (x64)**
- **Pinned `.venv` Packages ([requirements.txt](requirements.txt)):**
  - `torch==2.2.2+cu118`, `torchvision==0.17.2+cu118`, `ultralytics==8.2.103`
  - `onnx==1.16.1`, `onnxruntime-gpu==1.16.3`, `cuda-python==11.8.4`
  - `numpy==1.26.4`, `opencv-python==4.10.0.84`, `psutil==6.1.1`, `pytest==8.3.3`
- **NVIDIA TensorRT `8.6.1` (`v8.6.1.6`, CUDA 11.8):** Installed and validated in `.venv` from the official NVIDIA Windows x64 ZIP distribution.

---

## 4. Environment Setup (`setup.bat`)

Run `setup.bat` from **Command Prompt (`cmd.exe`)** or **PowerShell**:

```bat
setup.bat
```

`setup.bat` idempotently detects 64-bit Python 3.10, creates/reuses `.venv`, installs missing pinned dependencies, extracts local TensorRT 8.6.1 binaries if present, and validates PyTorch, ONNX Runtime GPU, and TensorRT sequentially in isolated child processes (`exit 0` = complete 3-backend setup; `exit 2` = core PyTorch + ORT ready, awaiting manual TensorRT ZIP; `exit 1` = error).

### Reproducing TensorRT 8.6.1 on a Clean Machine

> **Note:** TensorRT `8.6.1` is **already installed and validated (`PASS`)** in the project environment. Manual ZIP steps are only required when reproducing `.venv` from scratch on a clean machine:
> 1. Sign in at https://developer.nvidia.com/nvidia-tensorrt-8x-download and download **`TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`** (TensorRT 8.6 GA Update 1 for Windows 10/11 x64, CUDA 11.x).
> 2. Place the ZIP in the repository root (or set `TENSORRT_ROOT` to an extracted `TensorRT-8.6.1.6` folder) and run `setup.bat`.

---

## 5. Model Conversion, Inference & Pipeline Usage

### Shared Tensor Contract (`src/inference.py`)
- **Input Tensor:** `(1, 3, 640, 640)` C-contiguous `float32` RGB in `[0.0, 1.0]` (`640×640` aspect-ratio-preserving letterbox, `(114, 114, 114)` pad).
- **Raw Output Tensor:** `(1, 84, 8400)` `float32` (`4` `[cx, cy, w, h]` box coords in `640×640` space + `80` COCO class probabilities; `nms=False`, `dynamic=False`).
- **Postprocessing:** PyTorch-free pure-NumPy confidence filtering (`conf=0.25`), class-aware greedy IoU NMS (`iou=0.45`, `max_det=300`), coordinate unpadding/rescaling, and clipping.

### Batch Pipeline Interface (`run_pipeline.bat`)

```bat
:: Interactive stage menu (or non-interactive `--stage onnx` when stdin is non-TTY)
run_pipeline.bat

:: Run standalone Phase 2 PyTorch FP32 baseline benchmark
run_pipeline.bat --stage baseline

:: Export models/yolov8n.pt -> models/yolov8n.onnx (Opset 12, static FP32) and validate structure
run_pipeline.bat --stage export

:: Run Phase 3 isolated PyTorch vs. ONNX Runtime (Standard & IOBinding) benchmark, 130-image validation & charts
run_pipeline.bat --stage onnx

:: Run ONNX Runtime GPU stage on a custom image or folder path (supports spaces)
run_pipeline.bat --stage onnx --source "D:\TestImages"

:: Build or reuse a local TensorRT engine and validate predictions on 130 images
run_pipeline.bat --stage tensorrt

:: Validate a single image or folder with the same two isolated GPU workers
run_pipeline.bat --stage tensorrt --source "D:\Test Images"

:: Inspect all CLI options
run_pipeline.bat --help
```

### Native TensorRT workflow

Select option 5 in the interactive menu or use `--stage tensorrt`. The first run obtains any missing official weights, exports a missing ONNX model and builds `models/yolov8n.engine`. The builder uses TensorRT 8.6.1 with a 512 MiB workspace limit, fixed 640 × 640 input, FP32, batch 1 and GPU 0. Its workspace limit covers tactic selection. Weights, buffers and the CUDA context also require VRAM.

The stage runs PyTorch and TensorRT sequentially in separate processes. It saves `environment.json`, `predictions.json`, `numerical_validation.json`, `summary.md`, annotated samples and `run.log` in a new `results/run_<timestamp>/`. Allow about 2.7 MiB of temporary disk space per image for the raw PyTorch reference. The stage removes this temporary data after comparison.

Only load engines built in your trusted local environment. The loader checks the source hashes, GPU, driver, CUDA and TensorRT versions, shapes, precision and engine hash against `models/yolov8n_engine_metadata.json` and a separate build receipt under `.venv/cache/`. Keep that environment private. If the receipt is missing or the configuration changes, verify the original model files and run `run_pipeline.bat --stage tensorrt --rebuild-engine`. A copied engine and metadata pair alone cannot authorize loading.

### Direct Module CLIs

```bat
:: Export and/or structurally validate an ONNX artifact
.\.venv\Scripts\python.exe -m src.export_onnx --validate-only "models\yolov8n.onnx"

:: Standalone inference with PyTorch or ONNX Runtime GPU (`iobinding` or `standard`)
.\.venv\Scripts\python.exe -m src.inference --backend onnx --onnx-mode iobinding --source "data\samples" --output-dir "results\onnx_samples"

:: Build or verify the engine from the existing project export
.\.venv\Scripts\python.exe -m src.build_tensorrt

:: Run TensorRT alone on the verified engine
.\.venv\Scripts\python.exe -m src.inference --backend tensorrt --source "data\samples"
```

---

## 6. Actual Benchmark & Validation Results (`Quadro P1000`, `FP32`, `640×640`, `Batch=1`)

Measured in isolated child processes via `run_pipeline.bat --stage onnx` (`results/run_20261226_004036/`, `20` warm-up + `2 × 100` measured iterations per worker across `COCO128`; historical Phase 2 baseline `results/run_20261226_001449/` preserved at `26.45 ms` / `37.80 FPS`):

| Metric | PyTorch FP32 (Phase 3 Re-run) | ONNX Runtime (`standard`) | ONNX Runtime (`iobinding`) | ORT `iobinding` vs. PyTorch |
| :--- | ---: | ---: | ---: | ---: |
| **Artifact Size on Disk** | `6.246 MB` *(FP16 ckpt)* | `12.229 MB` *(FP32 weights)* | `12.229 MB` *(FP32 weights)* | `+95.79%` |
| **Model / Session Load** | `124.57 ms` | `198.24 ms` | `211.23 ms` | `+69.57%` |
| **Preprocessing (Mean)** | `2.15 ms` | `2.08 ms` | `2.10 ms` | — |
| **Host-to-Device (Mean)** | `1.08 ms` | *(in `session.run`)* | **`1.03 ms`** | `-4.80%` |
| **GPU Forward Pass (Mean)** | **`21.20 ms`** | *(combined: `25.99 ms`)* | **`23.47 ms`** | `+10.71%` (`0.903x`) |
| **Device-to-Host (Mean)** | `0.88 ms` | *(in `session.run`)* | **`0.30 ms`** | **`-65.96%` (`3.11x` faster)** |
| **Postprocessing (Mean)** | `0.97 ms` | `0.99 ms` | `0.96 ms` | — |
| **Core End-to-End (Mean / P95 / P99)** | **`26.40` / `27.77` / `30.94 ms`** | `29.05` / `29.86` / `30.47 ms` | **`27.86` / `28.84` / `29.12 ms`** | `+5.53%` (`-4.10%` vs `standard`) |
| **Core End-to-End Application FPS** | **`37.88 FPS`** | `34.42 FPS` | **`35.89 FPS`** | `-5.25%` (`+4.27%` vs `standard`) |
| **End-to-End FPS (incl. Disk Decode)** | `33.81 FPS` | `31.06 FPS` | `32.29 FPS` | `-4.50%` |
| **Peak Process Physical RAM (RSS)** | `592.60 MiB` | **`443.93 MiB`** | **`445.32 MiB`** | **`-147.28 MiB` (`-24.85%`)** |
| **Incremental Device VRAM (`nvidia-smi`)** | `+120.0 MiB` | `+157.0 MiB` | `+157.0 MiB` | `+37.0 MiB` |

### Key Findings & Numerical Fidelity (`130` Images, `91,728,000` Tensor Elements)
- **GPU Execution Verified:** ONNX Runtime profiler confirmed **`177 / 177` runtime nodes executed on `CUDAExecutionProvider`** (`0` CPU nodes, `0` PyTorch imports).
- **100% Detection Agreement:** Across all `130` images (`605` total objects), raw FP32 tensors matched PyTorch with `max_abs_error = 0.004211` and `mean_abs_error = 1.06e-6` (`100.0%` pass rate at `rtol=1e-3, atol=1e-4`), yielding **`130 / 130` exact detection count & class agreement** and **`min_matched_box_iou = 0.999917`**.
- **Trade-off Summary:** `IOBinding` with preallocated `cudaMalloc` / `cudaMallocHost` buffers accelerated D2H copies by **`3.11×`** and improved ONNX Runtime E2E FPS by **`+4.27%`** over `session.run()`, while reducing host process RAM by **`-24.85%` (`-147.3 MiB`)** compared to PyTorch. Static FP32 ONNX Runtime `1.16.3` remains `+5.53%` slower in E2E latency than PyTorch eager on `GP107` because `Conv` (`64` nodes) and `QuickGelu` SiLU (`57` nodes) execute as separate global-memory kernels — a bottleneck targeted by native TensorRT `8.6.1` layer fusion in Phase 4.

---

### TensorRT FP32 validation

On the Quadro P1000, the engine build took 121.06 seconds and produced a 19,993,052-byte plan. All 91,728,000 raw output elements passed `rtol=1e-3`, `atol=1e-4` against PyTorch. Across COCO128 and two public samples, classes and counts agreed on 130/130 images. All 605 boxes matched, with minimum IoU 0.999969 and maximum confidence difference 0.000003. This smoke test measures agreement. TensorRT throughput and labeled mAP remain pending.

## 7. Automated Testing (43 tests, 29 CPU and 14 GPU)

```bat
:: Run CPU unit tests (CLI, DLLs, spaced paths, letterbox, NumPy NMS, ONNX schema checks, class-aware matching)
.\.venv\Scripts\python.exe -m pytest -m cpu -v

:: Run GPU integration tests (PyTorch, ORT IOBinding/profiler/isolation, TensorRT runtime, 17-image parity, batch stages)
.\.venv\Scripts\python.exe -m pytest -m gpu -v -rs
```

---

## 8. Repository Structure

```text
yolo-inference-optimization/
├── models/                         # Local checkpoint, ONNX, engine and provenance metadata (git-ignored)
├── data/                           # COCO128 test subset & public visual samples (git-ignored)
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Process-local DLL loader, telemetry, SHA-256 & atomic downloads
│   ├── export_onnx.py              # Static FP32 Opset-12 ONNX exporter & structural validator
│   ├── build_tensorrt.py           # FP32 builder and local engine verification
│   ├── inference.py                # Shared preprocessing, postprocessing and three GPU backends
│   └── benchmark.py                # Process-isolated benchmark runner, 130-image validator & chart generator
├── tests/
│   ├── conftest.py                 # Pytest CPU/GPU markers & .venv temp directory isolation
│   ├── test_environment.py         # Environment & synthetic GPU runtime checks
│   ├── test_pytorch_inference.py   # Shared contract, NMS, Ultralytics parity & baseline tests
│   ├── test_onnx_inference.py      # ONNX export, structure, IOBinding, isolation & parity tests
│   └── test_tensorrt_inference.py  # Engine checks, CUDA execution, buffer reuse and parity
├── results/                        # Non-overwriting run_<timestamp>/ reports & charts (git-ignored)
├── setup.bat                       # Idempotent Windows environment setup & GPU validator
├── run_pipeline.bat                # Pipeline launcher (baseline, export, onnx and tensorrt)
├── requirements.txt                # Pinned Python 3.10 + CUDA 11.8 dependencies
├── README.md                       # Project documentation
└── .gitignore
```

---

## 9. Troubleshooting

- **`run_pipeline.bat` reports `.venv` missing or dependencies mismatched:** Run `setup.bat` first.
- **ONNX Runtime `LoadLibrary failed with error 126`:** Call `src.utils.register_process_dll_directories()` before importing `onnxruntime` so Windows resolves `.venv`-local CUDA 11.8 and cuDNN 8.7 DLLs without a global CUDA Toolkit.
- **Corrupt or outdated `models/yolov8n.onnx`:** Re-export cleanly via `.\.venv\Scripts\python.exe -m src.export_onnx --force`.

---

## 10. Model & Dataset Licensing

- **Model (`yolov8n.pt` / `yolov8n.onnx`):** Derived from official Ultralytics YOLOv8n (`v8.2.0`, `.pt` SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`, `.onnx` SHA-256 `080d6f6f01abd35959f5c481ef0c97b8863a29c7420cc767e7ef4febfcf522a0`), licensed under **GNU AGPL-3.0** (https://github.com/ultralytics/ultralytics).
- **Test Dataset (`COCO128`):** Curated 128-image MS COCO `train2017` subset (`coco128.zip` SHA-256 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`), governed by the **COCO Consortium Terms of Use / CC BY 4.0** and respective Flickr image licenses.
- **Runtime Libraries:** NVIDIA CUDA, cuDNN, and TensorRT binaries are governed by their respective NVIDIA Software License Agreements.
