# YOLO Inference Optimization (`PyTorch → ONNX → TensorRT`)

A lightweight, reproducible object detection inference optimization pipeline engineered for resource-constrained NVIDIA Pascal GPUs (**NVIDIA Quadro P1000**, 4 GB VRAM, Compute Capability `6.1`) on Windows.

---

## 1. Project Overview & Implementation Status

This project converts and benchmarks official pretrained **YOLOv8n** object detection models across three isolated GPU inference backends sharing an identical preprocessing and postprocessing contract:

```text
PyTorch (.pt, FP32)  ──►  ONNX (.onnx, Opset 12)  ──►  NVIDIA TensorRT (.engine)
```

| Phase | Scope | Status |
| :---: | :--- | :---: |
| **Phase 1** | Environment verification, compatibility lock, process-local DLL loader, `setup.bat`, synthetic GPU tests | **Completed** *(PyTorch, ONNX Runtime GPU, and TensorRT `8.6.1` all `PASS`)* |
| **Phase 2** | Official `yolov8n.pt` & `COCO128` acquisition, PyTorch-free shared preprocess/postprocess contract, FP32 GPU baseline & `run_pipeline.bat` | **Completed** *(`37.80 FPS` E2E, `28/28` automated tests `PASS`)* |
| **Phase 3** | ONNX export (Opset 12), structural/numerical verification & direct ONNX Runtime GPU inference | Planned |
| **Phase 4** | Native TensorRT 8.6.1 engine builder, metadata validation & CUDA Runtime inference | Planned |
| **Phase 5** | Process-isolated multi-backend latency, memory, model size, and accuracy (`mAP50`, `mAP50-95`) benchmarking & reporting | Planned |
| **Phase 6** | Full pipeline stage integration, final testing & portfolio preparation | Planned |

---

## 2. Target Hardware & Pascal (`sm_61`) Compatibility

- **Target GPU:** NVIDIA Quadro P1000 (`GP107`, Pascal microarchitecture, `4096 MiB` GDDR5, Compute Capability `6.1` / `sm_61`)
- **Operating System:** Windows 10 / 11 64-bit (verified on Windows 11 Pro 26H2, NVIDIA Driver `582.42`)
- **Hardware & Toolchain Compatibility Notes:**
  - **Toolchain / SDK Ceiling:** TensorRT `10.x` and CUDA `13.0` dropped support for Compute Capability `6.1`. This project pins **CUDA `11.8`** and **TensorRT `8.6.1`**, the final mature stack supporting Pascal `sm_61`.
  - **Precision Support on `GP107` (`sm_61`):**
    - **No Tensor Cores:** Tensor Cores were introduced on Volta (`sm_70`) / Turing (`sm_75`); all arithmetic runs on Pascal CUDA cores.
    - **`FP32` (Baseline):** Native full-rate single-precision execution path.
    - **`FP16` (ISA-Supported, Not Compute-Accelerated):** `sm_61` supports native `half2` instructions for ISA compatibility (causing TensorRT's `platform_has_fast_fp16` flag to report `True`), **but** `GP107` executes FP16 at a **1:64 FP16-to-FP32 arithmetic throughput ratio** (unlike datacenter `GP100` `sm_60`). FP16 therefore reduces compute throughput on Quadro P1000 and is not enabled by default.
    - **`INT8` (Supported via `__dp4a`):** Although `GP107` lacks INT8 Tensor Cores, `sm_61` provides native **`__dp4a`** instructions (4-way 8-bit integer dot product with 32-bit `INT32` accumulation at 4:1 instruction throughput), making calibrated INT8 an optional later experiment.
  - **VRAM Budget (~3.0 GB Usable):** With Windows WDDM reserving ~0.9 GB for display composition, all workflows default to `batch_size=1` and run each backend in an isolated process.
  - **Process-Local CUDA & TensorRT DLL Resolution:** `src/utils.py` loads CUDA `11.8` / cuDNN `8.7` DLLs from `.venv\Lib\site-packages\torch\lib` and TensorRT `8.6.1` DLLs from `.venv\tensorrt` via `os.add_dll_directory()` without modifying system `PATH` or importing `torch` in ONNX Runtime / TensorRT workers.

---

## 3. Software Requirements & Verified Stack

- **Python:** CPython `3.10` (64-bit; verified on `3.10.20`)
- **NVIDIA Display Driver:** R522+ supporting CUDA 11.8+ (verified on `582.42`)
- **Microsoft Visual C++ 2015–2022 Redistributable (x64)**
- **Pinned `.venv` Packages (`requirements.txt`):**
  - `torch==2.2.2+cu118`, `torchvision==0.17.2+cu118`
  - `ultralytics==8.2.103`
  - `onnx==1.16.1`, `onnxruntime-gpu==1.16.3`
  - `cuda-python==11.8.4`
  - `numpy==1.26.4` (`<2.0` C-ABI required by Torch 2.2.2 & ORT 1.16.3), `opencv-python==4.10.0.84`
  - `psutil==6.1.1`, `pytest==8.3.3`
- **NVIDIA TensorRT `8.6.1` (`v8.6.1.6`, CUDA 11.8):** Installed and validated in `.venv` from the official NVIDIA Windows x64 ZIP distribution (`tensorrt==8.6.1`, `onnx-graphsurgeon==0.3.12`, `graphsurgeon==0.4.6`).

---

## 4. Environment Setup & Reproduction (`setup.bat`)

Run `setup.bat` from **Command Prompt (`cmd.exe`)** or **PowerShell**:

```bat
setup.bat
```

`setup.bat` idempotently detects 64-bit Python 3.10, creates or reuses `.venv`, installs missing pinned packages, configures local TensorRT 8.6.1 binaries if present, and executes sequential process-isolated synthetic GPU checks across PyTorch, ONNX Runtime GPU, and TensorRT (`exit code 0` = complete 3-backend setup; `exit code 2` = core PyTorch + ORT ready, awaiting manual TensorRT ZIP; `exit code 1` = failure).

### Reproducing TensorRT 8.6.1 on a Clean Machine

> **Note:** TensorRT `8.6.1` is **already installed and validated (`PASS`)** on the development workstation. The manual download steps below are needed **only when reproducing the environment from scratch** on a new machine or fresh checkout, because NVIDIA requires Developer Program sign-in for the Windows x64 ZIP archive:

1. Sign in at https://developer.nvidia.com/nvidia-tensorrt-8x-download.
2. Under **TensorRT 8.6 GA Update 1 (v8.6.1.6)**, download **`TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`**.
3. Place the ZIP in the repository root (`yolo-inference-optimization\TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`) — or extract it and set `TENSORRT_ROOT` to the extracted `TensorRT-8.6.1.6` directory.
4. Run `setup.bat` to extract the DLLs into `.venv\tensorrt`, install `tensorrt-8.6.1-cp310-none-win_amd64.whl` offline, and verify GPU engine building and execution.

---

## 5. Inference & Baseline Benchmark Usage (Phase 2)

### Shared Inference Tensor Contract

All backends share the PyTorch-independent preprocessing and postprocessing functions in `src/inference.py`:
- **Input:** `(1, 3, 640, 640)` C-contiguous `float32` RGB in `[0.0, 1.0]`, resized via centered aspect-ratio-preserving `640×640` letterbox (`(114, 114, 114)` pad).
- **Raw Output:** `(1, 84, 8400)` `float32` (`4` `[cx, cy, w, h]` box coords in `640×640` space + `80` COCO class probabilities).
- **Postprocessing:** Pure-NumPy confidence filtering (`conf=0.25`), class-aware greedy IoU NMS (`iou=0.45`, `max_det=300`), coordinate unpadding/rescaling, and clipping to original image dimensions.

### Pipeline Batch Interface (`run_pipeline.bat`)

```bat
:: Interactive default mode (or non-interactive baseline when stdin is non-TTY)
run_pipeline.bat

:: Explicit Phase 2 PyTorch FP32 baseline benchmark on COCO128 (20 warm-up, 100 measured iterations)
run_pipeline.bat --stage baseline

:: Run baseline on a custom image file or folder (supports paths with spaces)
run_pipeline.bat --stage baseline --source "D:\TestImages"

:: View all configurable CLI options
run_pipeline.bat --help
```

*(Only `--stage baseline` is active in Phase 2; unimplemented future stages such as `export`, `tensorrt`, `benchmark`, and `all` return exit code `2` with phase guidance.)*

### Standalone PyTorch FP32 Inference CLI

```bat
.\.venv\Scripts\python.exe -m src.inference --source "data\samples" --output-dir "results\sample_check"
```

---

## 6. Actual Phase 2 Baseline Results (`Quadro P1000`, `FP32`, `640×640`, `Batch=1`)

Measured via `run_pipeline.bat --stage baseline` (`results/run_20261226_001449/`, `20` warm-up + `100` measured iterations across `COCO128`, visualization & disk writes excluded from core timing):

| Stage / Metric | Mean | Median | P95 | P99 | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Model Loading (`yolov8n.pt`, `6.246 MB`)** | `148.80 ms` | — | — | — | One-time load + Conv/BN fusion + `cuda:0` transfer |
| **Preprocessing (`640×640` letterbox + FP32 NCHW)** | `2.24 ms` | `2.02 ms` | `3.20 ms` | `3.73 ms` | OpenCV + NumPy (CPU) |
| **Host-to-Device (`CPU → cuda:0`)** | `1.15 ms` | `1.08 ms` | `1.53 ms` | `1.77 ms` | CUDA synchronized |
| **GPU Forward Pass** | **`21.05 ms`** | **`21.05 ms`** | **`21.17 ms`** | **`21.21 ms`** | Hardware `torch.cuda.Event` (`std = 0.08 ms`) |
| **Device-to-Host (`cuda:0 → CPU`)** | `0.89 ms` | `0.81 ms` | `1.27 ms` | `1.60 ms` | CUDA synchronized `(1, 84, 8400)` copy |
| **Postprocessing (Decode + NumPy NMS + Rescale)** | `1.01 ms` | `0.90 ms` | `1.56 ms` | `2.07 ms` | Pure NumPy class-aware NMS |
| **Core End-to-End Pipeline** | **`26.45 ms`** | **`26.15 ms`** | **`28.01 ms`** | **`29.07 ms`** | **`37.80 FPS`** application throughput (`47.50 img/s` GPU-only) |

- **Memory Footprint:**
  - **PyTorch CUDA Allocator:** `12.13 MiB` allocated post-load (`37.98 MiB` peak allocated / `58.00 MiB` peak reserved during benchmark).
  - **Device-Level GPU VRAM (`nvidia-smi`):** `940.0 MiB` → `1053.0 MiB` (`+113.0 MiB` total device delta including CUDA context & cuDNN, out of `4096.0 MiB`).
  - **Host Process RSS RAM:** `345.29 MiB` pre-load → `593.79 MiB` peak during benchmark.
- **Ultralytics Official Pipeline Consistency (`10` images, `33` detections):** **`PASS`** (`10/10` exact detection count and class order matches, max confidence delta `0.000002`, min matched box IoU `0.999888`).

---

## 7. Automated Testing

```bat
:: Run CPU-only unit tests (20 tests: CLI, DLLs, spaced paths, letterbox, NumPy NMS, metrics)
.\.venv\Scripts\python.exe -m pytest -m cpu -v

:: Run GPU hardware & baseline integration tests (8 tests: PyTorch, ORT, TensorRT, Ultralytics parity, batch runner)
.\.venv\Scripts\python.exe -m pytest -m gpu -v -rs
```

---

## 8. Repository Structure (Current Phase 2 State)

```text
yolo-inference-optimization/
├── models/                         # Pretrained yolov8n.pt & provenance metadata (git-ignored)
├── data/                           # COCO128 test subset & public visual samples (git-ignored)
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Process-local DLL loader, telemetry, SHA-256 & atomic downloads
│   ├── inference.py                # Shared preprocess/postprocess contract, data/model loader & PyTorchBackend
│   └── benchmark.py                # CUDA-timed baseline benchmark runner & run_<timestamp> reporter
├── tests/
│   ├── conftest.py                 # Pytest CPU/GPU markers & .venv temp directory isolation
│   ├── test_phase1_environment.py  # Phase 1 environment & 3-backend synthetic GPU tests
│   └── test_phase2_baseline.py     # Phase 2 contract, NMS, parity, metrics & batch runner tests
├── results/                        # Non-overwriting run_<timestamp>/ outputs (git-ignored)
├── setup.bat                       # Idempotent Windows environment setup & GPU validator
├── run_pipeline.bat                # Pipeline entry point (currently supports `--stage baseline`)
├── requirements.txt                # Pinned Python 3.10 + CUDA 11.8 dependencies
├── AGENTS.md                       # Master engineering standards & phase specifications
├── README.md                       # Project documentation
└── .gitignore
```

---

## 9. Troubleshooting

- **`run_pipeline.bat` reports `.venv` missing or dependencies mismatched:** Run `setup.bat` first to initialize or repair `.venv`.
- **ONNX Runtime / TensorRT `LoadLibrary failed with error 126`:** Call `src.utils.register_process_dll_directories()` prior to importing `onnxruntime` or `tensorrt` so Windows locates the `.venv`-local CUDA 11.8, cuDNN 8.7, and TensorRT 8.6.1 DLLs without a system-wide CUDA Toolkit.
- **NumPy 2.x ABI crash (`_ARRAY_API not found`):** Keep `numpy==1.26.4` and `opencv-python==4.10.0.84` pinned (`.\.venv\Scripts\python.exe -m src.utils --check-deps`).

---

## 10. Model & Dataset Licensing

- **Model (`yolov8n.pt`):** Official Ultralytics YOLOv8n (`v8.2.0` release asset, SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`), licensed under **GNU AGPL-3.0** (https://github.com/ultralytics/ultralytics).
- **Test Dataset (`COCO128`):** First 128 images of MS COCO `train2017` curated by Ultralytics (`coco128.zip` SHA-256 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`), governed by the **COCO Consortium Terms of Use / CC BY 4.0** (annotations) and respective Flickr image licenses.
- **Runtime Libraries:** NVIDIA CUDA, cuDNN, and TensorRT binaries are governed by their respective NVIDIA Software License Agreements.
