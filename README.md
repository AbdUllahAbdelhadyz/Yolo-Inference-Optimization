# YOLO Inference Optimization (`PyTorch → ONNX → TensorRT`)

A lightweight, reproducible object detection inference optimization pipeline engineered for resource-constrained NVIDIA Pascal GPUs (**NVIDIA Quadro P1000**, 4 GB VRAM, Compute Capability `6.1`) on Windows.

---

## 1. Project Overview & Implementation Status

This project converts and benchmarks official pretrained **YOLOv8n** object detection models across three isolated GPU inference backends:

```text
PyTorch (.pt)  ──►  ONNX (.onnx, Opset 12)  ──►  NVIDIA TensorRT (.engine)
```

| Phase | Scope | Status |
| :---: | :--- | :---: |
| **Phase 1** | Environment verification, compatibility lock, process-local DLL loader, `setup.bat`, synthetic GPU tests | **Completed** *(PyTorch, ONNX Runtime GPU, and TensorRT `8.6.1` all `PASS`)* |
| **Phase 2** | PyTorch FP32 baseline inference & shared preprocessing/postprocessing contract | Planned |
| **Phase 3** | ONNX export (Opset 12), structural/numerical verification & direct ONNX Runtime GPU inference | Planned |
| **Phase 4** | Native TensorRT 8.6.1 engine builder, metadata validation & CUDA Runtime inference | Planned |
| **Phase 5** | Process-isolated latency, memory, model size, and accuracy (`mAP50`, `mAP50-95`) benchmarking & reporting | Planned |
| **Phase 6** | End-to-end `run_pipeline.bat` integration, final testing & portfolio documentation | Planned |

*(See [docs/PHASE_01_ENVIRONMENT_REPORT.md](docs/PHASE_01_ENVIRONMENT_REPORT.md) for complete Phase 1 hardware inspection and runtime validation measurements.)*

---

## 2. Target Hardware & Compatibility Constraints

- **Target GPU:** NVIDIA Quadro P1000 (`GP107`, Pascal microarchitecture, 4096 MiB GDDR5, Compute Capability `6.1` / `sm_61`)
- **Operating System:** Windows 10 / 11 64-bit (verified on Windows 11 Pro 26H2, NVIDIA Driver `582.42`)
- **Architectural Constraints Accounted For:**
  - **Toolbar / SDK Ceiling:** TensorRT `10.x` and CUDA `13.0` dropped support for Compute Capability `6.1`. This project pins **CUDA `11.8`** and **TensorRT `8.6.1`**, the final mature stack supporting Pascal `sm_61`.
  - **Baseline Precision (`FP32`):** Pascal `GP107` lacks Tensor Cores and exhibits a **1:64 FP16-to-FP32 throughput ratio**, so `FP32` is used as the primary precision (`INT8` via hardware `__dp4a` is reserved only as an optional later experiment).
  - **VRAM Budget (~3.0 GB Usable):** With Windows WDDM reserving ~0.8–1.0 GB for display output, all workflows default to `batch_size=1` and run each backend in a separate process to prevent cross-framework VRAM contamination.
  - **Zero System-Wide CUDA Toolkit Required:** Process-local DLL resolution in `src/utils.py` loads CUDA `11.8` and cuDNN `8.7` runtime DLLs directly from `.venv\Lib\site-packages\torch\lib` (and TensorRT DLLs from `.venv\tensorrt`) using `os.add_dll_directory()` without modifying Windows system `PATH` or importing `torch` inside ONNX Runtime / TensorRT processes.

---

## 3. Software Requirements & Pinned Stack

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
- **TensorRT (Phase 4 Prerequisite):** Official NVIDIA Windows archive `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`

---

## 4. Setup & Validation Instructions

### Automated Setup (`setup.bat`)

Run `setup.bat` from either **Command Prompt (`cmd.exe`)** or **PowerShell**:

```bat
setup.bat
```

`setup.bat` is idempotent and performs the following steps:
1. Detects a compatible 64-bit **Python 3.10** installation and creates (or reuses) `.venv`.
2. Installs pinned packages from `requirements.txt` only when missing or mismatched.
3. Configures **TensorRT 8.6.1** offline into `.venv\tensorrt` if `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip` is present in the project root (never attempting unsupported PyPI TensorRT installs on Windows).
4. Executes sequential, process-isolated synthetic GPU validations and writes `.venv\validation_status.json`.

#### `setup.bat` Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | **Complete Setup Success:** PyTorch CUDA 11.8, ONNX Runtime GPU, and TensorRT 8.6.1 all validated on GPU. |
| `2` | **Partial Setup Success:** Core PyTorch CUDA 11.8 and ONNX Runtime GPU validated on GPU; manual download of `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip` required before Phase 4. |
| `1` | **Failure:** Missing Python 3.10, dependency installation error, or failed GPU validation. |

### Installing TensorRT 8.6.1 on Windows (Manual Download Step)

NVIDIA requires an authenticated NVIDIA Developer account to download the Windows TensorRT 8.6.1 ZIP package:

1. Open https://developer.nvidia.com/nvidia-tensorrt-8x-download and sign in.
2. Under **TensorRT 8.6 GA Update 1 (v8.6.1.6)**, download **`TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`**.
3. Save the ZIP archive directly in the repository root (`yolo-inference-optimization\TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip`) — or extract it anywhere and set `TENSORRT_ROOT` to the extracted `TensorRT-8.6.1.6` folder.
4. Re-run `setup.bat`. Existing dependencies will be skipped, TensorRT DLLs and `tensorrt-8.6.1-cp310-none-win_amd64.whl` will be installed into `.venv`, and full TensorRT engine build/serialization/execution validation will run automatically.

### Environment Validation & Testing Commands

```bat
:: Inspect CLI options
.\.venv\Scripts\python.exe -m src.utils --help

:: Run sequential process-isolated GPU runtime validations
.\.venv\Scripts\python.exe -m src.utils --validate all

:: Run CPU unit tests
.\.venv\Scripts\python.exe -m pytest -m cpu -v

:: Run GPU integration tests
.\.venv\Scripts\python.exe -m pytest -m gpu -v -rs
```

---

## 5. Repository Structure (Current Phase 1 State)

```text
yolo-inference-optimization/
├── models/                             # Model checkpoints, ONNX exports, and TRT engines (git-ignored)
├── data/                               # Input samples and evaluation datasets (git-ignored)
├── src/
│   ├── __init__.py
│   └── utils.py                        # Process-local DLL loader, hardware monitor & isolated GPU validators
├── tests/
│   ├── conftest.py                     # Pytest CPU/GPU markers & isolated .venv temp directory config
│   └── test_phase1_environment.py      # Phase 1 CPU unit & GPU integration tests
├── results/                            # Benchmark logs, metrics, and reports (populated in later phases)
├── docs/
│   └── PHASE_01_ENVIRONMENT_REPORT.md  # Detailed Phase 1 inspection & GPU validation report
├── setup.bat                           # Idempotent Windows environment setup & GPU validator
├── requirements.txt                    # Pinned Python 3.10 + CUDA 11.8 dependencies
├── AGENTS.md                           # Master engineering standards & phase specifications
├── README.md                           # Project documentation
└── .gitignore
```

*(Conversion, inference, benchmarking modules, and `run_pipeline.bat` will be added in Phases 2–6 as each phase is approved and implemented.)*

---

## 6. Troubleshooting

- **`setup.bat` reports Python 3.10 not found:** Install 64-bit Python 3.10 (`uv python install 3.10` or from https://www.python.org/downloads/) or set `set "PYTHON_310=C:\path\to\python.exe"` before running `setup.bat`.
- **ONNX Runtime `LoadLibrary failed with error 126`:** Always call `src.utils.register_process_dll_directories()` before importing `onnxruntime` or `tensorrt` so Windows locates the CUDA 11.8 and cuDNN 8.7 DLLs bundled in `.venv\Lib\site-packages\torch\lib` without requiring a global CUDA Toolkit.
- **NumPy 2.x ABI crash (`_ARRAY_API not found`):** Do not upgrade `numpy` to `2.x` or `opencv-python` beyond `4.10.0.84`; run `.\.venv\Scripts\python.exe -m src.utils --check-deps` to verify exact version pins.

---

## 7. Model Source & Licensing Note

Beginning in Phase 2, this pipeline uses official pretrained **Ultralytics YOLOv8n** weights (`yolov8n.pt`, trained on COCO 2017), distributed by Ultralytics under the **GNU AGPL-3.0** license (https://github.com/ultralytics/ultralytics). NVIDIA CUDA, cuDNN, and TensorRT libraries are subject to their respective NVIDIA Software License Agreements.
