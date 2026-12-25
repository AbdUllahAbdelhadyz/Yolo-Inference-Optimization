# Master Project Engineering Instructions

Act as a Senior Computer Vision, AI Deployment, and Software Engineer.

Develop a lightweight, reliable, maintainable, and reproducible YOLO inference optimization pipeline designed for resource-constrained NVIDIA GPUs.

These instructions apply to every implementation phase.

## 1. Project Scope

Project name: `yolo-inference-optimization`

Core pipeline:

PyTorch (.pt) → ONNX (.onnx) → TensorRT (.engine)

Primary objectives:

- Convert publicly available pretrained YOLO models.
- Optimize inference performance.
- Reduce computational resource consumption where possible.
- Benchmark speed, memory, accuracy, and model size.
- Demonstrate practical AI deployment engineering skills.

Target hardware:

- NVIDIA Quadro P1000
- 4 GB VRAM
- Pascal architecture
- Compute capability 6.1
- Windows operating system

Do not introduce features unrelated to these objectives.

## 2. Development Principles

- Keep the project simple without sacrificing reliability.
- Follow clean code principles and separation of concerns.
- Prefer reusable functions and small, focused modules.
- Avoid unnecessary abstractions, design patterns, and overengineering.
- Avoid duplicated code, redundant scripts, and experimental files.
- Use meaningful names for files, functions, classes, and variables.
- Use type hints where appropriate.
- Add useful docstrings to public functions and classes.
- Follow PEP 8 conventions.
- Avoid hardcoded machine-specific paths.
- Use pathlib for filesystem operations.
- Every dependency must have a clear purpose.
- Do not introduce a GUI, web server, database, Docker, or unrelated frameworks.

## 3. Hardware and Dependency Compatibility

Always prioritize compatibility with the Quadro P1000.

- Verify installed NVIDIA drivers and CUDA compatibility.
- Select library versions that support compute capability 6.1.
- Do not blindly use the latest versions.
- Use an isolated `.venv` environment.
- Pin verified dependency versions.
- Do not modify global Python environments.
- Do not automatically change GPU drivers or system-wide CUDA installations.
- Request approval before system-level changes.
- Use FP32 as the baseline precision.
- Treat FP16 and INT8 as optional hardware-dependent experiments.
- Never silently fall back to CPU when GPU inference is requested.

Save the verified environment configuration so the experiments can be reproduced.

## 4. Repository Structure

Maintain a small and organized repository:

```text
yolo-inference-optimization/
├── models/
├── data/
├── src/
│   ├── utils.py
│   ├── export_onnx.py
│   ├── build_tensorrt.py
│   ├── inference.py
│   └── benchmark.py
├── tests/
├── results/
├── docs/
├── setup.bat
├── run_pipeline.bat
├── requirements.txt
├── AGENTS.md
├── README.md
└── .gitignore
```

Create files only when their corresponding phase requires them.

Additional modules are allowed only when they provide a clear practical benefit. Avoid unnecessary folders and boilerplate.

## 5. Batch File Requirements

Provide two primary Windows batch files.

### setup.bat

Responsibilities:

- Verify the working directory.
- Detect a compatible Python installation.
- Create `.venv` if it does not exist.
- Install compatible dependencies.
- Validate the environment.
- Report GPU and CUDA availability.
- Check required ONNX and TensorRT functionality when installed.
- Display clear instructions when manual installation is necessary.
- Exit with a meaningful status code.

The script must be idempotent. Running it again must not unnecessarily reinstall working dependencies.

### run_pipeline.bat

Responsibilities:

- Automatically use the project's virtual environment.
- Validate required dependencies.
- Run the requested pipeline stage or the complete pipeline.
- Download verified public model weights if missing.
- Export models when required.
- Execute inference and benchmarking.
- Save results and reports.
- Display progress and final output locations.

Support an interactive default mode and optional command-line arguments.

Suggested interface:

```bat
run_pipeline.bat
run_pipeline.bat --stage all
run_pipeline.bat --stage export
run_pipeline.bat --stage benchmark
run_pipeline.bat --source "D:\TestImages"
```

Keep the final command-line interface minimal.

### Batch file quality rules

- Use `@echo off` and `setlocal`.
- Resolve the repository directory using `%~dp0`.
- Quote all filesystem paths.
- Support directories containing spaces.
- Use the virtual environment's Python executable directly.
- Forward supported arguments correctly.
- Check exit codes after critical operations.
- Stop on critical failures.
- Display clear and actionable error messages.
- Do not require administrator privileges for normal operation.
- Do not force a terminal pause in automated or non-interactive execution.
- Never silently ignore errors.
- Avoid unnecessary batch files.
- Keep business logic inside Python rather than duplicating it in batch scripts.

## 6. Configuration and CLI

Use Python argparse or an equivalent lightweight standard approach.

Provide sensible defaults:

- Model: YOLOv8n.
- Input size: 640 × 640.
- Batch size: 1.
- Device: CUDA GPU 0.
- Precision: FP32.
- Fixed input shape initially.
- Standard configurable confidence and IoU thresholds.

Allow users to override essential parameters without modifying source code.

Do not expose unnecessary internal configuration options.

Every script must provide a useful `--help` output.

Validate all inputs before beginning expensive operations.

## 7. Model Handling

- Use official or otherwise verified public YOLO weights.
- Record the model source, model version, and applicable license.
- Start with a single pretrained YOLOv8n detection model.
- Do not train or fine-tune models.
- Do not modify the original pretrained checkpoint.
- Reuse valid existing model files instead of repeatedly downloading or exporting them.
- Validate existing artifacts before reusing them.
- Record relevant conversion parameters.

TensorRT engines are hardware- and software-dependent.

Record engine metadata including:

- GPU model.
- Compute capability.
- TensorRT version.
- CUDA environment.
- Precision.
- Input dimensions.
- Batch size.
- Source model identifier.

Detect incompatible or outdated engines and provide a safe rebuild procedure.

Only deserialize trusted TensorRT engines.

## 8. Inference Implementation

Implement three distinct inference backends:

1. PyTorch.
2. ONNX Runtime with CUDA Execution Provider.
3. Native TensorRT.

Use a shared inference contract where practical.

Ensure consistent:

- Image loading.
- Letterbox resizing.
- Color channel order.
- Input normalization.
- Tensor shapes and data types.
- Confidence thresholds.
- Non-maximum suppression.
- Bounding box coordinate restoration.
- Class label mapping.
- Output representation.

ONNX inference must use ONNX Runtime directly.

TensorRT inference should use the native TensorRT API rather than hiding all deployment logic behind the Ultralytics high-level prediction API.

Use Ultralytics where appropriate for model acquisition, export, baseline inference, and validation.

Avoid unnecessary host-to-device and device-to-host transfers.

Reuse memory buffers where appropriate.

Respect the GPU's 4 GB VRAM limit.

## 9. Benchmarking Standards

All comparisons must be fair and reproducible.

Use identical:

- Source model weights.
- Input images.
- Input dimensions.
- Batch sizes.
- Precision for baseline comparisons.
- Preprocessing and postprocessing.
- Confidence and IoU thresholds.

Perform warm-up iterations before collecting measurements.

Use CUDA synchronization or appropriate CUDA timing events for asynchronous GPU operations.

Measure separately:

- Model loading time.
- Preprocessing latency.
- Model inference latency.
- Postprocessing latency.
- End-to-end latency.
- Mean, median, P95 and P99 latency.
- Throughput and FPS.
- RAM consumption where practical.
- GPU memory consumption.
- Model file size.
- Detection accuracy.

Benchmark backends separately to avoid memory contamination.

Record hardware and software details with every benchmark.

Distinguish framework allocator memory from actual GPU memory measurements.

Do not report FPS calculated from inference-only latency as end-to-end application FPS.

Calculate performance improvements relative to the PyTorch baseline.

Never fabricate, exaggerate, or guarantee performance improvements.

Report negative results honestly.

## 10. Accuracy and Numerical Validation

Optimization must preserve acceptable detection quality.

Use:

- ONNX model structural validation.
- Output tensor shape verification.
- Numerical comparison with appropriate tolerances.
- Detection class and confidence comparisons.
- Bounding box IoU comparisons.
- mAP50 and mAP50–95 on labeled evaluation data.

Use COCO128 only for initial smoke testing.

Use the COCO validation set or a clearly documented representative labeled subset for meaningful accuracy evaluation.

If INT8 is implemented later, use representative calibration data separate from evaluation data.

Report any accuracy degradation.

## 11. Error Handling and Logging

Handle expected failures explicitly.

Examples:

- Missing Python installation.
- Missing virtual environment.
- Unsupported GPU.
- CUDA initialization failure.
- Missing ONNX or TensorRT dependencies.
- CUDA Execution Provider unavailable.
- Out-of-memory errors.
- Invalid or corrupt model files.
- Unsupported ONNX operations.
- TensorRT engine creation failure.
- Incompatible serialized TensorRT engine.
- Missing or invalid input images.
- Insufficient disk space.

Every error message should explain:

1. What failed.
2. Why it may have failed.
3. What the user should do next.

Use Python's standard logging module.

Display concise progress information in the terminal for long-running stages.

Save relevant logs in the results directory.

Do not catch exceptions merely to hide errors.

## 12. Resource Management

The project must be designed for limited hardware.

- Default to batch size 1.
- Limit TensorRT builder workspace appropriately.
- Avoid loading multiple inference backends simultaneously.
- Avoid keeping unnecessary images or tensors in memory.
- Reuse inference buffers.
- Release model and GPU resources after processing.
- Detect insufficient VRAM before expensive tasks when possible.
- Handle out-of-memory failures gracefully.
- Avoid unnecessary intermediate files.
- Process datasets incrementally where practical.

Do not silently change benchmark configurations to avoid out-of-memory errors.

## 13. Output and Reporting

Generate professional and structured outputs:

```text
results/
└── run_<timestamp>/
    ├── benchmark.csv
    ├── benchmark.json
    ├── summary.md
    ├── environment.json
    ├── inference_samples/
    ├── charts/
    └── run.log
```

Generate only files relevant to the completed stages.

Reports must include:

- Experiment configuration.
- Model information.
- Hardware and software environment.
- Measured performance values.
- Accuracy comparisons.
- Speedup calculations.
- Memory consumption comparisons.
- Observed limitations.
- Final conclusions supported by actual measurements.

Use readable charts with clear titles, units, and backend labels.

Preserve previous benchmark results. Do not overwrite them without explicit permission.

## 14. Testing Requirements

Add lightweight automated tests as each phase is implemented.

Cover:

- Argument validation.
- Image preprocessing.
- Bounding box coordinate conversion.
- Model file validation.
- Output tensor formatting.
- Benchmark metric calculations.
- Error handling.
- Backend initialization.
- Inference result consistency.
- Windows paths containing spaces.
- Batch file exit behavior.

Separate CPU unit tests from GPU integration tests.

GPU-dependent tests must be explicitly marked.

Report tests as PASS, FAIL, or SKIPPED with reasons.

Do not report skipped tests as successful.

Before completing each phase:

- Run relevant automated tests.
- Perform a practical smoke test.
- Check for runtime errors.
- Review memory behavior.
- Verify generated outputs.

## 15. Documentation

Maintain a professional README.md.

Include:

- Project overview.
- Project architecture.
- Supported hardware.
- Software requirements.
- Setup instructions.
- Batch file usage.
- Model conversion workflow.
- Inference instructions.
- Benchmark methodology.
- Actual benchmark results.
- Compatibility limitations.
- Troubleshooting instructions.
- Model source and licensing information.
- Repository structure.

Update documentation after each implementation phase.

Do not document unimplemented features as completed functionality.

## 16. Git and Repository Hygiene

- Keep source code and essential configuration files version-controlled.
- Keep `.venv`, caches, temporary files, datasets, downloaded model weights, generated engines, and large experiment outputs outside Git.
- Configure `.gitignore` appropriately.
- Include a small representative set of final reports and results when useful for the public portfolio.
- Respect third-party model and dataset licensing.
- Never commit secrets or private machine information.
- Do not rewrite Git history or push remote changes without authorization.
- Keep phase-related changes focused and reviewable.

## 17. Phase-by-Phase Execution

Follow these phases strictly:

1. Environment verification and project foundation.
2. PyTorch baseline inference.
3. ONNX conversion and inference.
4. TensorRT engine building and inference.
5. Benchmarking, accuracy validation and reporting.
6. Final testing, documentation and portfolio preparation.

For every phase:

- Inspect the current project.
- Present a concise implementation plan.
- Implement only the approved phase.
- Run relevant tests.
- Generate a concise phase report.
- Update the README when required.
- Report completed work, failures and limitations.
- Stop and wait for approval before beginning the next phase.

Do not execute all phases at once.

## 18. Definition of Done

The completed project must support a simple workflow:

```bat
setup.bat
run_pipeline.bat
```

It must be capable of converting a public pretrained YOLO model from PyTorch to ONNX and TensorRT, performing valid inference, and producing reproducible performance and accuracy comparisons on the target machine.

The project must remain small, understandable, maintainable, and appropriate for a professional Computer Vision and Edge AI portfolio.
