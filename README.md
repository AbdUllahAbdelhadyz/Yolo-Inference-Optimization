# YOLO Inference Optimization (`PyTorch → ONNX → TensorRT`)

A lightweight, reproducible object detection inference optimization pipeline engineered specifically for resource-constrained NVIDIA Pascal GPUs (**NVIDIA Quadro P1000**, 4 GB VRAM, Compute Capability `6.1`) on Windows.

---

## 1. Project Overview & Implementation Status

This project runs pretrained **YOLOv8n** on a 4 GB Pascal GPU. It compares four FP32 configurations with shared preprocessing and postprocessing, profiles TensorRT separately and evaluates bounding boxes on the official COCO 2017 validation set.

```text
PyTorch (.pt, FP32)  ──►  ONNX (.onnx, Opset 12, FP32)  ──►  NVIDIA TensorRT (.engine)
```

| Phase | Scope | Status |
| :---: | :--- | :---: |
| **Phase 1** | Environment verification, compatibility lock, process-local DLL loader, `setup.bat`, synthetic GPU tests | **Completed** *(PyTorch, ONNX Runtime GPU, and TensorRT `8.6.1` all `PASS`)* |
| **Phase 2** | Official YOLOv8n and COCO128 acquisition, shared preprocessing and postprocessing, PyTorch FP32 baseline | **Completed** |
| **Phase 3** | Static opset 12 export, structural validation and direct ONNX Runtime inference with Standard and IOBinding modes | **Completed** |
| **Phase 4** | Native TensorRT engine builder, metadata validation and CUDA Runtime inference | **Completed** |
| **Phase 5** | Four-way benchmark, TensorRT profiling, full COCO val2017 accuracy evaluation and reporting | **Completed** |
| **Phase 6** | Final code review and portfolio preparation | Planned |

---

## 2. Target hardware and compatibility

The verified machine runs Windows 11 Pro x64, NVIDIA driver 582.42 and a Quadro P1000 with 4,096 MiB of VRAM (Pascal GP107, compute capability 6.1). The results below apply to the pinned stack on this GPU. All four configurations use FP32 at batch size one.

Each timed repeat starts a new process. ONNX Runtime and TensorRT workers load their CUDA libraries without importing PyTorch. `src/utils.py` registers project-local DLL directories for the current process, leaving the system CUDA installation and global PATH unchanged.

---

## 3. Software Requirements & Verified Stack

- **Python:** CPython `3.10` (64-bit; verified on `3.10.20`)
- **NVIDIA Display Driver:** R522+ supporting CUDA 11.8+ (verified on `582.42`)
- **Microsoft Visual C++ 2015–2022 Redistributable (x64)**
- **Pinned `.venv` Packages ([requirements.txt](requirements.txt)):**
  - `torch==2.2.2+cu118`, `torchvision==0.17.2+cu118`, `ultralytics==8.2.103`
  - `onnx==1.16.1`, `onnxruntime-gpu==1.16.3`, `cuda-python==11.8.4`
  - `numpy==1.26.4`, `opencv-python==4.10.0.84`, `psutil==6.1.1`, `pytest==8.3.3`
  - `pycocotools==2.0.10` for bounding-box evaluation with COCOeval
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

:: Verify all artifacts, run the complete comparison and score all 5,000 validation images
run_pipeline.bat --stage all --repeats 4

:: Compare all four configurations with default timing settings
run_pipeline.bat --stage benchmark

:: Use custom timing images and a reproducible 500-image labeled validation subset
run_pipeline.bat --stage benchmark --source "D:\Test Images" --accuracy-images 500

:: Inspect all CLI options
run_pipeline.bat --help
```

### Final comparison

Both `benchmark` and `all` check the official model artifacts, acquire missing inputs and reuse the verified local engine. Both run the four-way comparison, numerical checks, separate TensorRT profiling and labeled accuracy evaluation. Interactive options 6 and 7 select these stages. The ONNX-only stage remains the default.

The first comparison downloads about 1.07 GB into ignored `data/coco2017/`. It checks the two [official COCO archives](https://cocodataset.org/#download) against [published SHA-256 digests](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco.txt) and reads the JPEGs directly from the ZIP. The subset option reduces inference and scoring time while using the same archives. The full run can take several minutes per configuration.

Use at least 20 warm-ups, 100 measured frames and three repeats. Four repeats balance the order. The `--source` option changes timing and numerical inputs only. Labeled evaluation always uses COCO val2017. Each new `results/run_<timestamp>/` includes benchmark and comparison CSV/JSON, environment and validation records, profiling, annotated samples, nine charts, a log and `summary.md`.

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

## 6. Measured performance and accuracy

On the Quadro P1000, **TensorRT delivered 49.27 FPS including image decoding**, up from 32.70 FPS with PyTorch. Its mean core latency fell by 37.55% versus PyTorch and 40.80% versus ONNX Runtime (ORT) IOBinding.

The 26 December 2026 run used `run_pipeline.bat --stage all --repeats 4` with YOLOv8n FP32, 640 × 640 and batch 1. Each configuration ran in four fresh processes, starting first once. Each process used 20 warm-ups followed by the same first 100 sorted COCO128 images. Results pool 400 measured frames per configuration. Timing used confidence 0.25 and class-aware NMS at IoU 0.45.

| Backend | Forward ms | Combined ms | Core ms | Core P95 ms | Core FPS | With decode ms | With decode FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 22.013 | 24.214 | 27.724 | 29.797 | 36.07 | 30.583 | 32.70 |
| ORT Standard | — | 27.133 | 30.603 | 34.090 | 32.68 | 33.624 | 29.74 |
| ORT IOBinding | 24.387 | 25.917 | 29.248 | 31.822 | 34.19 | 32.181 | 31.07 |
| TensorRT | 11.853 | 14.086 | 17.314 | 18.804 | 57.76 | 20.294 | 49.27 |

Forward measures synchronized wall time with data on the GPU. Combined includes input and output transfers. ORT Standard exposes only the combined call. Core adds preprocessing and postprocessing. The last two columns also include file reading and decoding. FPS uses the corresponding mean latency. Combined speedup for TensorRT was 1.719× versus PyTorch and 1.840× versus ORT IOBinding.

| Backend | Peak process RAM MiB | Incremental VRAM MiB | Artifact MiB | COCO mAP50 % | COCO mAP50–95 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 601.48 | 119.25 | 6.246 | 51.38149 | 36.56572 |
| ORT Standard | 448.50 | 142.50 | 12.229 | 51.38148 | 36.56572 |
| ORT IOBinding | 450.79 | 151.00 | 12.229 | 51.38148 | 36.56572 |
| TensorRT | 296.47 | 98.50 | 19.067 | 51.38148 | 36.56571 |

RAM is the highest process peak working set across repeats. VRAM averages each repeat's sampled device peak minus its own pre-load baseline. Other Windows applications can affect readings and short peaks can be missed. TensorRT reduced peak RAM by 50.71% versus PyTorch while increasing artifact size by 12.82 MiB. Both ORT configurations used less RAM and more incremental VRAM than PyTorch, with higher core latency.

### Accuracy and profiling

- All four configurations ran separately on **all 5,000 COCO val2017 images** with official instance annotations. COCOeval scored bounding boxes at confidence above 0.001, NMS IoU 0.70 and a 100-detection limit. TensorRT mAP50–95 was 0.00001473 percentage points below PyTorch. All four achieved 71.42242% micro precision and 50.24632% micro recall at score ≥ 0.25 and IoU 0.50.
- On the separate 128-image numerical check, IOBinding and TensorRT each matched all 597 PyTorch detections. The minimum matched box IoU was 0.999917 and 0.999969 respectively.
- Separate `trtexec` profiling found 221 engine layers, including 57 grouped Sigmoid and Mul operations. Detection-head entries accounted for 33.08% of profiled time. Named tactics were available only from a separate diagnostic build. The measured engine stores layer names only.
- The reused artifacts recorded 1.802 s for ONNX export and 121.062 s for engine building. These one-time costs, profiling and accuracy evaluation are outside frame timing.

The local run is `results/run_20261226_014003/`. See the generated `summary.md`, `benchmark.json`, `comparison.csv`, `accuracy_metrics.json` and `profiling_summary.json` for full details. New executions create a separate directory.

---

## 7. Automated Testing (55 tests, 40 CPU and 15 GPU)

```bat
:: Run CPU unit tests including COCO scoring, benchmark metrics and report generation
.\.venv\Scripts\python.exe -m pytest -m cpu -v

:: Run GPU integration tests (PyTorch, ORT IOBinding/profiler/isolation, TensorRT runtime, 17-image parity, batch stages)
.\.venv\Scripts\python.exe -m pytest -m gpu -v -rs
```

---

## 8. Repository Structure

```text
yolo-inference-optimization/
├── models/                         # Local checkpoint, ONNX, engine and provenance metadata (git-ignored)
├── data/                           # COCO128, official COCO val2017 archives and public samples (ignored)
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Process-local DLL loader, telemetry, SHA-256 & atomic downloads
│   ├── export_onnx.py              # Static FP32 Opset-12 ONNX exporter & structural validator
│   ├── build_tensorrt.py           # FP32 builder and local engine verification
│   ├── inference.py                # Shared preprocessing, postprocessing and three GPU backends
│   ├── benchmark.py                # Pipeline CLI, isolated timing and numerical checks
│   ├── comparison.py               # Rotating worker order and pooled results
│   ├── accuracy.py                 # COCO archive verification and labeled bbox evaluation
│   ├── profiling.py                # Engine inspection and isolated trtexec profiling
│   └── reports.py                  # Final CSV, JSON, Markdown and charts
├── tests/
│   ├── conftest.py                 # Pytest CPU/GPU markers & .venv temp directory isolation
│   ├── test_environment.py         # Environment & synthetic GPU runtime checks
│   ├── test_pytorch_inference.py   # Shared contract, NMS, Ultralytics parity & baseline tests
│   ├── test_onnx_inference.py      # ONNX export, structure, IOBinding, isolation & parity tests
│   ├── test_tensorrt_inference.py  # Engine checks, CUDA execution, buffer reuse and parity
│   ├── test_benchmark.py           # Worker rotation, timing, resource cleanup, batch routing and charts
│   └── test_accuracy_evaluation.py # COCO mapping, selection, scores and crowd handling
├── results/                        # Non-overwriting run_<timestamp>/ reports & charts (git-ignored)
├── setup.bat                       # Idempotent Windows environment setup & GPU validator
├── run_pipeline.bat                # Pipeline launcher (baseline, export, onnx, tensorrt, benchmark and all)
├── requirements.txt                # Pinned Python 3.10 + CUDA 11.8 dependencies
├── README.md                       # Project documentation
└── .gitignore
```

---

## 9. Troubleshooting

- For a COCO checksum error, move the flagged ZIP aside, verify free disk space and rerun the comparison. The pipeline refuses to overwrite a mismatched archive.
- For missing `trtexec.exe`, verify the `bin` directory of the local TensorRT SDK. The detailed tactic inspection builds a separate plan in memory and caches only its inspection data inside `.venv/cache/`.

- **`run_pipeline.bat` reports `.venv` missing or dependencies mismatched:** Run `setup.bat` first.
- **ONNX Runtime `LoadLibrary failed with error 126`:** Call `src.utils.register_process_dll_directories()` before importing `onnxruntime` so Windows resolves `.venv`-local CUDA 11.8 and cuDNN 8.7 DLLs without a global CUDA Toolkit.
- **Corrupt or outdated `models/yolov8n.onnx`:** Re-export cleanly via `.\.venv\Scripts\python.exe -m src.export_onnx --force`.

---

## 10. Model & Dataset Licensing

- COCO 2017 validation uses the official 5,000 images and instance annotations. Review the [COCO terms](https://cocodataset.org/#termsofuse) and individual image licenses before redistribution. The archives remain local.

- **Model (`yolov8n.pt` / `yolov8n.onnx`):** Derived from official Ultralytics YOLOv8n (`v8.2.0`, `.pt` SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`, `.onnx` SHA-256 `080d6f6f01abd35959f5c481ef0c97b8863a29c7420cc767e7ef4febfcf522a0`), licensed under **GNU AGPL-3.0** (https://github.com/ultralytics/ultralytics).
- **Test Dataset (`COCO128`):** Curated 128-image MS COCO `train2017` subset (`coco128.zip` SHA-256 `61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`), governed by the **COCO Consortium Terms of Use / CC BY 4.0** and respective Flickr image licenses.
- **Runtime Libraries:** NVIDIA CUDA, cuDNN, and TensorRT binaries are governed by their respective NVIDIA Software License Agreements.
