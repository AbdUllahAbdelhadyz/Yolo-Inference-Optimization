"""Phase 1 automated CPU unit tests and isolated GPU runtime integration tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import utils


# ============================================================================
# CPU Unit Tests
# ============================================================================


@pytest.mark.cpu
def test_cli_help_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Every script must provide a useful --help output and exit with code 0."""
    with pytest.raises(SystemExit) as exc_info:
        utils.build_arg_parser().parse_args(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--validate" in captured.out
    assert "--check-deps" in captured.out


@pytest.mark.cpu
def test_cli_invalid_argument_rejected() -> None:
    """Invalid backend selections must fail argument validation before execution."""
    with pytest.raises(SystemExit) as exc_info:
        utils.build_arg_parser().parse_args(["--validate", "unsupported_backend"])
    assert exc_info.value.code != 0


@pytest.mark.cpu
def test_windows_paths_with_spaces_tensorrt_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DLL directory discovery must handle Windows directory names containing spaces."""
    spaced_trt_root = tmp_path / "Program Files With Spaces" / "TensorRT 8.6.1.6"
    spaced_lib_dir = spaced_trt_root / "lib"
    spaced_lib_dir.mkdir(parents=True)
    (spaced_lib_dir / "nvinfer.dll").write_bytes(b"placeholder")

    monkeypatch.setenv("TENSORRT_ROOT", str(spaced_trt_root))
    found_dirs = utils.find_tensorrt_dll_directories(repo_root=tmp_path, site_packages=tmp_path)
    assert spaced_lib_dir.resolve() in found_dirs


@pytest.mark.cpu
def test_setup_bat_fails_cleanly_in_invalid_directory_with_spaces(tmp_path: Path) -> None:
    """setup.bat must handle spaces in %~dp0 and return exit code 1 when repo files are missing."""
    repo_setup = utils.get_repo_root() / "setup.bat"
    assert repo_setup.is_file()

    spaced_dir = tmp_path / "Folder With Spaces"
    spaced_dir.mkdir(parents=True)
    copied_bat = spaced_dir / "setup.bat"
    shutil.copy2(repo_setup, copied_bat)

    proc = subprocess.run(
        ["cmd.exe", "/c", str(copied_bat)],
        cwd=str(spaced_dir),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 1
    assert "[ERROR]" in proc.stdout
    assert "requirements.txt" in proc.stdout


@pytest.mark.cpu
def test_process_local_dll_registration_keeps_handles_and_avoids_torch_import() -> None:
    """Process-local DLL resolution must keep handles alive and avoid importing torch."""
    subprocess_code = (
        "import sys; "
        "from src import utils; "
        "dirs1 = utils.register_process_dll_directories(include_cuda=True, include_tensorrt=False); "
        "path_after_first = len(utils.os.environ.get('PATH', '').split(utils.os.pathsep)); "
        "dirs2 = utils.register_process_dll_directories(include_cuda=True, include_tensorrt=False); "
        "path_after_second = len(utils.os.environ.get('PATH', '').split(utils.os.pathsep)); "
        "assert 'torch' not in sys.modules, 'torch was imported during DLL registration'; "
        "assert dirs1 == dirs2; "
        "assert path_after_first == path_after_second, 'PATH duplicated on repeat call'; "
        "assert len(utils._ACTIVE_DLL_HANDLES) >= len(dirs1)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", subprocess_code],
        cwd=str(utils.get_repo_root()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr or proc.stdout}"


@pytest.mark.cpu
def test_missing_dll_explicit_detection(tmp_path: Path) -> None:
    """Missing DLLs must be identified explicitly rather than silently ignored."""
    loaded, missing, errors = utils.check_dll_loading(
        ("nonexistent_cuda_test_library_999.dll",),
        [tmp_path],
    )
    assert not loaded
    assert "nonexistent_cuda_test_library_999.dll" in missing
    assert "nonexistent_cuda_test_library_999.dll" in errors


@pytest.mark.cpu
def test_pinned_core_dependencies_verified() -> None:
    """All approved Phase 1 core pip packages must match their pinned versions."""
    ok, mismatches = utils.check_core_pip_dependencies()
    assert ok, f"Dependency mismatches detected: {mismatches}"


@pytest.mark.cpu
def test_local_runtime_dirs_and_core_imports() -> None:
    """Ultralytics and ONNX must import cleanly using .venv-isolated config directories."""
    paths = utils.configure_local_runtime_dirs()
    assert Path(paths["YOLO_CONFIG_DIR"]).is_dir()
    assert Path(paths["MPLCONFIGDIR"]).is_dir()

    import onnx
    import ultralytics

    assert onnx.__version__ == "1.16.1"
    assert ultralytics.__version__ == "8.2.103"


# ============================================================================
# GPU Integration Tests (NVIDIA Quadro P1000, Compute Capability 6.1)
# ============================================================================


@pytest.mark.gpu
def test_nvidia_smi_detects_quadro_p1000() -> None:
    """Verify NVIDIA Quadro P1000, Compute Capability 6.1, and 4 GB VRAM via nvidia-smi."""
    gpu = utils.query_nvidia_smi()
    assert gpu is not None, "nvidia-smi did not report an active NVIDIA GPU."
    assert "Quadro P1000" in gpu["name"], f"Unexpected GPU model: {gpu['name']}"
    assert gpu["compute_capability"] == "6.1", f"Expected CC 6.1, got {gpu['compute_capability']}"
    assert gpu["vram_total_mb"] >= 4000.0


@pytest.mark.gpu
def test_isolated_pytorch_cuda_execution() -> None:
    """Validate PyTorch CUDA 11.8 detection, SM 6.1, synchronization, and numerical result."""
    res = utils.run_isolated_backend_validation("pytorch")
    assert res.status == "PASS", f"PyTorch GPU validation failed: {res.error}"
    assert res.details["compute_capability"] == "6.1"
    assert "Quadro P1000" in res.details["gpu_name"]
    assert res.details["synchronized"] is True
    assert res.details["max_abs_diff"] < 1e-5
    assert res.memory_after is not None and res.memory_after["gpu_vram_free_mb"] is not None


@pytest.mark.gpu
def test_isolated_onnxruntime_cuda_execution_without_torch() -> None:
    """Validate ONNX Runtime CUDAExecutionProvider node execution via profiler without torch."""
    res = utils.run_isolated_backend_validation("onnxruntime")
    assert res.status == "PASS", f"ONNX Runtime GPU validation failed: {res.error}"
    assert res.details["torch_imported_in_process"] is False
    assert res.details["active_session_providers"][0] == "CUDAExecutionProvider"

    node_providers = res.details["profiled_node_providers"]
    # ONNX Runtime may fuse MatMul + Add(Bias) into a single Gemm CUDA kernel node (>= 1 node).
    assert len(node_providers) >= 1
    assert all(provider == "CUDAExecutionProvider" for provider in node_providers.values()), (
        f"Unexpected CPU fallback detected in profiled nodes: {node_providers}"
    )
    assert res.details["max_abs_diff"] < 1e-5


@pytest.mark.gpu
def test_cuda_python_runtime_memory_allocation() -> None:
    """Validate cuda-python 11.8.4 device query and GPU buffer allocation/deallocation."""
    utils.register_process_dll_directories(include_cuda=True, include_tensorrt=False)
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart

    err, count = cudart.cudaGetDeviceCount()
    assert int(err) == 0 and count >= 1

    err, ptr = cudart.cudaMalloc(64)
    assert int(err) == 0 and int(ptr) != 0

    (err,) = cudart.cudaFree(ptr)
    assert int(err) == 0


@pytest.mark.gpu
def test_isolated_tensorrt_engine_build_serialize_and_execute() -> None:
    """Validate TensorRT 8.6.1 synthetic engine build, serialization, deserialization, and GPU inference."""
    res = utils.run_isolated_backend_validation("tensorrt")
    if res.status == "NOT TESTED":
        pytest.skip(
            "NOT TESTED (Manual NVIDIA TensorRT 8.6.1 Windows x64 ZIP required): "
            f"{res.error}"
        )
    assert res.status == "PASS", f"TensorRT GPU validation failed: {res.error}"
    assert res.version is not None and res.version.startswith("8.6")
    assert res.details["serialized_engine_bytes"] > 0
    assert res.details["torch_imported_in_process"] is False
    assert res.details["max_abs_diff"] < 1e-5
