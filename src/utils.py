"""Shared environment, DLL resolution, hardware inspection, and validation utilities.

Designed for Windows systems without a global CUDA Toolkit installation, targeting
the NVIDIA Quadro P1000 (Pascal, Compute Capability 6.1, 4 GB VRAM).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Keep Windows DLL directory handles alive for the lifetime of the current process.
# If handles returned by os.add_dll_directory() are garbage-collected, Windows revokes
# those directories from the process DLL search list.
_ACTIVE_DLL_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()

EXPECTED_TENSORRT_ZIP_NAME = "TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip"
TENSORRT_DOWNLOAD_URL = "https://developer.nvidia.com/nvidia-tensorrt-8x-download"

REQUIRED_CUDA11_DLLS: tuple[str, ...] = (
    "cudart64_110.dll",
    "cublas64_11.dll",
    "cublasLt64_11.dll",
    "cufft64_10.dll",
    "curand64_10.dll",
    "cudnn64_8.dll",
)

OPTIONAL_CUDA11_DLLS: tuple[str, ...] = (
    "cudnn_ops_infer64_8.dll",
    "cudnn_cnn_infer64_8.dll",
    "zlibwapi.dll",
)

REQUIRED_TENSORRT_DLLS: tuple[str, ...] = (
    "nvinfer.dll",
    "nvinfer_plugin.dll",
    "nvonnxparser.dll",
)


@dataclass
class MemorySnapshot:
    """Host RAM and GPU VRAM availability at a point in time."""

    ram_total_mb: float
    ram_available_mb: float
    gpu_vram_total_mb: float | None
    gpu_vram_free_mb: float | None


@dataclass
class BackendValidationResult:
    """Structured outcome of an isolated backend runtime validation test."""

    backend: str
    status: str  # "PASS", "FAIL", or "NOT TESTED"
    version: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    missing_dlls: list[str] = field(default_factory=list)
    error: str | None = None
    action: str | None = None
    memory_before: dict[str, float | None] | None = None
    memory_after: dict[str, float | None] | None = None


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure concise standard console logging."""
    logger = logging.getLogger("yolo_opt")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def add_file_log_handler(logger: logging.Logger, log_path: Path) -> logging.FileHandler:
    """Attach a timestamped UTF-8 file log handler for experiment reproducibility."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return file_handler


def configure_local_runtime_dirs() -> dict[str, str]:
    """Redirect Ultralytics and Matplotlib config/cache dirs inside `.venv/cache`.

    Prevents global `%APPDATA%\\Ultralytics` or `%USERPROFILE%\\.matplotlib` writes
    and avoids permission errors in restricted execution environments.
    """
    cache_root = Path(sys.prefix) / "cache"
    yolo_cfg = cache_root / "ultralytics"
    mpl_cfg = cache_root / "matplotlib"
    yolo_cfg.mkdir(parents=True, exist_ok=True)
    mpl_cfg.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cfg))
    return {
        "YOLO_CONFIG_DIR": os.environ["YOLO_CONFIG_DIR"],
        "MPLCONFIGDIR": os.environ["MPLCONFIGDIR"],
    }


def get_repo_root() -> Path:
    """Return the resolved root directory of the repository."""
    return Path(__file__).resolve().parent.parent


def get_site_packages_dir() -> Path:
    """Return the active Python environment's site-packages directory via sysconfig."""
    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        return Path(purelib).resolve()
    return (Path(sys.prefix) / "Lib" / "site-packages").resolve()


def find_cuda_dll_directories(site_packages: Path | None = None) -> list[Path]:
    """Locate CUDA 11.8 and cuDNN 8 DLL directories without importing PyTorch."""
    sp = site_packages or get_site_packages_dir()
    candidates: list[Path] = []

    # 1. PyTorch-bundled CUDA 11.8 + cuDNN 8 runtime inside .venv (no `import torch`)
    torch_lib = sp / "torch" / "lib"
    if torch_lib.is_dir():
        candidates.append(torch_lib.resolve())

    # 2. Modular nvidia-*-cu11 pip wheel directories if installed
    nvidia_root = sp / "nvidia"
    if nvidia_root.is_dir():
        for bin_dir in sorted(nvidia_root.glob("*/bin")):
            if bin_dir.is_dir():
                candidates.append(bin_dir.resolve())

    # 3. Optional system CUDA 11.8 Toolkit if present
    cuda_env = os.environ.get("CUDA_PATH_V11_8") or os.environ.get("CUDA_PATH")
    if cuda_env:
        cuda_bin = Path(cuda_env) / "bin"
        if cuda_bin.is_dir() and (cuda_bin / "cudart64_110.dll").is_file():
            candidates.append(cuda_bin.resolve())

    default_cuda_118 = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin")
    if default_cuda_118.is_dir():
        candidates.append(default_cuda_118.resolve())

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        norm = os.path.normcase(str(path))
        if norm not in seen:
            seen.add(norm)
            unique.append(path)
    return unique


def find_tensorrt_dll_directories(
    repo_root: Path | None = None,
    site_packages: Path | None = None,
) -> list[Path]:
    """Locate TensorRT 8.6.1 native runtime DLL directories (`lib` and `bin`)."""
    root = repo_root or get_repo_root()
    sp = site_packages or get_site_packages_dir()
    roots_to_scan: list[Path] = []

    trt_env = os.environ.get("TENSORRT_ROOT")
    if trt_env:
        env_path = Path(trt_env)
        if env_path.is_dir():
            roots_to_scan.append(env_path.resolve())

    venv_trt_dir = Path(sys.prefix) / "tensorrt"
    if venv_trt_dir.is_dir():
        roots_to_scan.append(venv_trt_dir.resolve())
        for child in sorted(venv_trt_dir.glob("TensorRT-8.6*")):
            if child.is_dir():
                roots_to_scan.append(child.resolve())

    for child in sorted(root.glob("TensorRT-8.6*")):
        if child.is_dir():
            roots_to_scan.append(child.resolve())

    dll_dirs: list[Path] = []
    for trt_root in roots_to_scan:
        for sub in ("lib", "bin", "."):
            candidate = (trt_root / sub).resolve() if sub != "." else trt_root
            if candidate.is_dir() and any(candidate.glob("nvinfer*.dll")):
                dll_dirs.append(candidate)

    sp_trt_libs = sp / "tensorrt_libs"
    if sp_trt_libs.is_dir() and any(sp_trt_libs.glob("nvinfer*.dll")):
        dll_dirs.append(sp_trt_libs.resolve())

    unique: list[Path] = []
    seen: set[str] = set()
    for path in dll_dirs:
        norm = os.path.normcase(str(path))
        if norm not in seen:
            seen.add(norm)
            unique.append(path)
    return unique


def register_process_dll_directories(
    include_cuda: bool = True,
    include_tensorrt: bool = True,
) -> list[str]:
    """Register CUDA/cuDNN and TensorRT DLL paths strictly in the current process.

    Keeps `os.add_dll_directory` handles alive in `_ACTIVE_DLL_HANDLES` and updates
    only the current process's `os.environ['PATH']` (never system/user registry PATH).
    """
    if sys.platform != "win32":
        return []

    target_dirs: list[Path] = []
    if include_cuda:
        target_dirs.extend(find_cuda_dll_directories())
    if include_tensorrt:
        target_dirs.extend(find_tensorrt_dll_directories())

    current_path_entries = os.environ.get("PATH", "").split(os.pathsep)
    normalized_path_entries = {os.path.normcase(p) for p in current_path_entries if p}
    prepend_entries: list[str] = []
    active_dirs: list[str] = []

    for directory in target_dirs:
        dir_str = str(directory)
        norm = os.path.normcase(dir_str)
        active_dirs.append(dir_str)
        if norm not in _REGISTERED_DLL_DIRS:
            if hasattr(os, "add_dll_directory"):
                handle = os.add_dll_directory(dir_str)
                _ACTIVE_DLL_HANDLES.append(handle)
            _REGISTERED_DLL_DIRS.add(norm)
        if norm not in normalized_path_entries:
            prepend_entries.append(dir_str)
            normalized_path_entries.add(norm)

    if prepend_entries:
        os.environ["PATH"] = os.pathsep.join(prepend_entries + current_path_entries)

    return active_dirs


def check_dll_loading(
    dll_names: tuple[str, ...],
    search_dirs: list[Path],
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Verify physical presence and actual Win32 LoadLibrary execution for each DLL.

    Returns:
        loaded_dlls: Mapping of DLL name -> resolved path that loaded successfully.
        missing_dlls: List of DLL names that could not be found or failed to load.
        load_errors: Mapping of failed DLL name -> detailed error message.
    """
    loaded: dict[str, str] = {}
    missing: list[str] = []
    errors: dict[str, str] = {}

    for dll_name in dll_names:
        resolved_path: Path | None = None
        for directory in search_dirs:
            candidate = directory / dll_name
            if candidate.is_file():
                resolved_path = candidate
                break

        target_to_load = str(resolved_path) if resolved_path else dll_name
        try:
            ctypes.WinDLL(target_to_load)
            loaded[dll_name] = str(resolved_path) if resolved_path else "system_search_path"
        except OSError as exc:
            missing.append(dll_name)
            location_note = f"at {resolved_path}" if resolved_path else "not found in registered DLL directories"
            errors[dll_name] = f"{location_note} ({exc})"

    return loaded, missing, errors


def get_host_ram_mb() -> tuple[float, float]:
    """Return (total_mb, available_mb) of physical system RAM."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / (1024 * 1024), 1), round(vm.available / (1024 * 1024), 1)
    except ImportError:
        if sys.platform == "win32":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024 * 1024), 1),
                    round(stat.ullAvailPhys / (1024 * 1024), 1),
                )
        return 0.0, 0.0


def get_process_rss_mb() -> float:
    """Return current Python process Resident Set Size (physical RAM) in MiB."""
    import psutil

    rss_bytes = psutil.Process(os.getpid()).memory_info().rss
    return round(rss_bytes / (1024 * 1024), 2)


def query_nvidia_smi() -> dict[str, Any] | None:
    """Query GPU specifications, VRAM, and temperature via nvidia-smi without a CUDA context."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.free,memory.used,"
                "compute_cap,temperature.gpu,pstate,utilization.gpu,clocks.current.sm,clocks.current.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 9:
            return None

        temp_val: float | None
        try:
            temp_val = float(parts[7])
        except ValueError:
            temp_val = None

        return {
            "index": int(parts[0]),
            "name": parts[1],
            "driver_version": parts[2],
            "vram_total_mb": float(parts[3]),
            "vram_free_mb": float(parts[4]),
            "vram_used_mb": float(parts[5]),
            "compute_capability": parts[6],
            "temperature_c": temp_val,
            "power_state": parts[8],
            "utilization_pct": float(parts[9]) if len(parts) > 9 and parts[9].isdigit() else None,
            "sm_clock_mhz": float(parts[10]) if len(parts) > 10 and parts[10].isdigit() else None,
            "memory_clock_mhz": float(parts[11]) if len(parts) > 11 and parts[11].isdigit() else None,
        }
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def ensure_free_disk_space(target_dir: Path, required_mb: float = 150.0) -> float:
    """Verify free disk space before downloads or output writes.

    Returns available free space in MiB, or raises RuntimeError with actionable guidance.
    """
    probe = target_dir if target_dir.exists() else target_dir.resolve().anchor
    usage = shutil.disk_usage(probe)
    free_mb = round(usage.free / (1024 * 1024), 1)
    if free_mb < required_mb:
        raise RuntimeError(
            f"Insufficient disk space at `{probe}` ({free_mb:.1f} MiB available, {required_mb:.1f} MiB required). "
            "Why: Target drive lacks sufficient free storage to safely save artifacts. "
            "Next: Free disk space on the target drive and retry."
        )
    return free_mb


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file incrementally without buffering it whole in RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file_atomic(
    url: str,
    destination: Path,
    min_bytes: int = 1024,
    expected_sha256: str | None = None,
    timeout_sec: int = 120,
    required_disk_mb: float = 150.0,
) -> str:
    """Download a file atomically via a `.part` temporary file and return its SHA-256 digest.

    Cleans up incomplete `.part` files on network interruption or validation failure so
    corrupt partial downloads are never mistaken for valid artifacts.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(destination.parent, required_mb=required_disk_mb)
    part_path = destination.with_name(destination.name + ".part")
    if part_path.exists():
        part_path.unlink()

    req = urllib.request.Request(url, headers={"User-Agent": "yolo-inference-optimization/1.0"})
    digest = hashlib.sha256()
    bytes_written = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as response:
            content_length_hdr = response.headers.get("Content-Length")
            expected_bytes = int(content_length_hdr) if content_length_hdr and content_length_hdr.isdigit() else None
            with part_path.open("wb") as out_file:
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    digest.update(chunk)
                    bytes_written += len(chunk)

        if expected_bytes is not None and bytes_written != expected_bytes:
            raise RuntimeError(
                f"Incomplete download from `{url}`: received {bytes_written} bytes, expected {expected_bytes} bytes."
            )
        if bytes_written < min_bytes:
            raise RuntimeError(
                f"Downloaded payload from `{url}` is unexpectedly small ({bytes_written} bytes < {min_bytes} bytes)."
            )

        sha256_hex = digest.hexdigest()
        if expected_sha256 and sha256_hex.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for `{destination.name}`: got {sha256_hex}, expected {expected_sha256}."
            )

        os.replace(part_path, destination)
        return sha256_hex
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise RuntimeError(
            f"Failed to download `{url}` to `{destination}`: {exc}. "
            "Why: Network connection was interrupted, blocked, or remote server returned an invalid payload. "
            "Next: Check internet connectivity and re-run the command (clean atomic retry will start automatically)."
        ) from exc


def get_memory_snapshot() -> MemorySnapshot:
    """Capture current host RAM and GPU VRAM availability."""
    ram_total, ram_avail = get_host_ram_mb()
    gpu = query_nvidia_smi()
    return MemorySnapshot(
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        gpu_vram_total_mb=gpu["vram_total_mb"] if gpu else None,
        gpu_vram_free_mb=gpu["vram_free_mb"] if gpu else None,
    )


def get_installed_package_versions() -> dict[str, str | None]:
    """Inspect installed versions of key project packages without importing them."""
    packages = (
        "numpy",
        "opencv-python",
        "torch",
        "torchvision",
        "ultralytics",
        "onnx",
        "onnxruntime-gpu",
        "tensorrt",
        "cuda-python",
        "psutil",
        "pytest",
        "pycocotools",
    )
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _validate_pytorch_worker() -> BackendValidationResult:
    """Run PyTorch CUDA 11.8 validation inside an isolated worker process."""
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        return BackendValidationResult(
            backend="pytorch",
            status="FAIL",
            error=f"Failed to import PyTorch or NumPy: {exc}",
            action="Run `setup.bat` to install torch==2.2.2+cu118 and numpy==1.26.4 into .venv.",
        )

    if not torch.cuda.is_available():
        return BackendValidationResult(
            backend="pytorch",
            status="FAIL",
            version=torch.__version__,
            error="torch.cuda.is_available() returned False (GPU acceleration unavailable).",
            action=(
                "Verify NVIDIA driver status with `nvidia-smi` and ensure the CUDA 11.8 wheel "
                "(`torch==2.2.2+cu118`) is installed rather than a CPU-only PyTorch build."
            ),
        )

    try:
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        capability = torch.cuda.get_device_capability(device)
        if capability != (6, 1):
            return BackendValidationResult(
                backend="pytorch",
                status="FAIL",
                version=torch.__version__,
                details={"gpu_name": gpu_name, "compute_capability": f"{capability[0]}.{capability[1]}"},
                error=f"Expected Compute Capability 6.1, but detected {capability[0]}.{capability[1]} on {gpu_name}.",
                action="Confirm device index 0 corresponds to the target NVIDIA Quadro P1000 GPU.",
            )

        # Minimal 4x4 FP32 synthetic tensor computation (64 bytes per matrix)
        a_np = np.array(
            [[1.0, 2.0, -1.0, 0.5], [0.0, 1.5, 2.0, -0.5], [2.0, -1.0, 0.5, 1.0], [-0.5, 0.5, 1.5, 2.0]],
            dtype=np.float32,
        )
        b_np = np.array(
            [[2.0, 0.0, 1.0, -1.0], [1.0, 1.5, -0.5, 2.0], [0.5, -1.0, 2.0, 0.0], [1.5, 2.0, 0.5, 1.0]],
            dtype=np.float32,
        )
        bias_scalar = np.float32(1.25)
        expected = np.matmul(a_np, b_np) + bias_scalar

        a_gpu = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)
        b_gpu = torch.from_numpy(b_np).to(device=device, dtype=torch.float32)
        c_gpu = torch.matmul(a_gpu, b_gpu) + float(bias_scalar)
        torch.cuda.synchronize(device)

        if not c_gpu.is_cuda:
            return BackendValidationResult(
                backend="pytorch",
                status="FAIL",
                version=torch.__version__,
                error="Output tensor was not resident on CUDA device.",
                action="Check PyTorch device placement configuration.",
            )

        actual = c_gpu.detach().cpu().numpy()
        max_abs_diff = float(np.max(np.abs(actual - expected)))
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)

        del a_gpu, b_gpu, c_gpu
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        gc.collect()

        if not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
            return BackendValidationResult(
                backend="pytorch",
                status="FAIL",
                version=torch.__version__,
                details={"max_abs_diff": max_abs_diff},
                error=f"Numerical validation failed on CUDA tensor matmul (max_abs_diff={max_abs_diff:.3e}).",
                action="Inspect GPU stability and driver version.",
            )

        return BackendValidationResult(
            backend="pytorch",
            status="PASS",
            version=torch.__version__,
            details={
                "cuda_compiled_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "gpu_name": gpu_name,
                "compute_capability": f"{capability[0]}.{capability[1]}",
                "arch_list_contains_sm61": "sm_61" in torch.cuda.get_arch_list(),
                "cuda_mem_free_mb": round(free_bytes / (1024 * 1024), 1),
                "cuda_mem_total_mb": round(total_bytes / (1024 * 1024), 1),
                "max_abs_diff": max_abs_diff,
                "synchronized": True,
            },
        )
    except Exception as exc:
        return BackendValidationResult(
            backend="pytorch",
            status="FAIL",
            version=getattr(torch, "__version__", None),
            error=f"PyTorch CUDA execution raised an exception: {exc}",
            action="Verify GPU VRAM availability and CUDA 11.8 compatibility with driver 582.42.",
        )


def _validate_onnxruntime_worker() -> BackendValidationResult:
    """Run ONNX Runtime GPU validation inside an isolated process WITHOUT importing PyTorch."""
    active_dll_dirs = register_process_dll_directories(include_cuda=True, include_tensorrt=False)
    cuda_dirs = find_cuda_dll_directories()
    loaded_dlls, missing_dlls, dll_errors = check_dll_loading(REQUIRED_CUDA11_DLLS, cuda_dirs)
    opt_loaded, opt_missing, _ = check_dll_loading(OPTIONAL_CUDA11_DLLS, cuda_dirs)

    if "torch" in sys.modules:
        return BackendValidationResult(
            backend="onnxruntime",
            status="FAIL",
            error="Isolation violation: PyTorch was imported inside the ONNX Runtime validation process.",
            action="Ensure process-local DLL resolution uses sysconfig/pathlib without importing torch.",
        )

    if missing_dlls:
        return BackendValidationResult(
            backend="onnxruntime",
            status="FAIL",
            missing_dlls=missing_dlls,
            details={"registered_dll_dirs": active_dll_dirs, "dll_errors": dll_errors},
            error=f"Missing or unloadable CUDA 11.8 / cuDNN 8 runtime DLLs: {', '.join(missing_dlls)}",
            action=(
                "Ensure torch==2.2.2+cu118 (which provides CUDA 11.8 + cuDNN 8 DLLs in site-packages/torch/lib) "
                "is installed in .venv, or install CUDA 11.8 + cuDNN 8.x runtime libraries."
            ),
        )

    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper
        import onnxruntime as ort
    except ImportError as exc:
        return BackendValidationResult(
            backend="onnxruntime",
            status="FAIL",
            error=f"Failed to import ONNX / ONNX Runtime dependencies: {exc}",
            action="Run `setup.bat` to install onnx==1.16.1 and onnxruntime-gpu==1.16.3.",
        )

    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available_providers:
        return BackendValidationResult(
            backend="onnxruntime",
            status="FAIL",
            version=ort.__version__,
            details={"available_providers": available_providers, "registered_dll_dirs": active_dll_dirs},
            error="CUDAExecutionProvider is not listed in onnxruntime.get_available_providers().",
            action="Ensure `onnxruntime-gpu==1.16.3` is installed (and not CPU-only `onnxruntime`).",
        )

    profile_path: Path | None = None
    try:
        # Build a minimal synthetic ONNX opset-12 graph: Y = MatMul(A, B) + Bias (4x4 FP32)
        input_a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [4, 4])
        input_b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [4, 4])
        output_y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 4])

        bias_values = np.array([0.5, -0.5, 1.0, 2.0], dtype=np.float32)
        bias_init = helper.make_tensor("Bias", TensorProto.FLOAT, [4], bias_values.tolist())

        matmul_node = helper.make_node("MatMul", inputs=["A", "B"], outputs=["MM"], name="MatMul_Node")
        add_node = helper.make_node("Add", inputs=["MM", "Bias"], outputs=["Y"], name="Add_Node")

        graph = helper.make_graph(
            nodes=[matmul_node, add_node],
            name="SyntheticCUDAValidation",
            inputs=[input_a, input_b],
            outputs=[output_y],
            initializer=[bias_init],
        )
        model = helper.make_model(
            graph,
            producer_name="yolo-inference-optimization",
            ir_version=8,
            opset_imports=[helper.make_opsetid("", 12)],
        )
        onnx.checker.check_model(model, full_check=True)
        model_bytes = model.SerializeToString()

        sess_options = ort.SessionOptions()
        sess_options.enable_profiling = True
        sess_options.profile_file_prefix = str(get_repo_root() / "results" / "ort_environment_profile")
        sess_options.log_severity_level = 3

        # Request ONLY CUDAExecutionProvider so CPU fallback cannot masquerade as success.
        session = ort.InferenceSession(
            model_bytes,
            sess_options=sess_options,
            providers=[("CUDAExecutionProvider", {"device_id": 0})],
        )
        active_providers = session.get_providers()
        if active_providers[0] != "CUDAExecutionProvider":
            return BackendValidationResult(
                backend="onnxruntime",
                status="FAIL",
                version=ort.__version__,
                details={"active_providers": active_providers},
                error=f"Session failed to bind CUDAExecutionProvider as primary provider ({active_providers}).",
                action="Inspect CUDA 11.8 and cuDNN 8 DLL loading for onnxruntime_providers_cuda.dll.",
            )

        a_np = np.array(
            [[1.0, -2.0, 0.5, 1.5], [0.5, 1.0, -1.5, 2.0], [2.0, 0.0, 1.0, -0.5], [-1.0, 1.5, 0.5, 1.0]],
            dtype=np.float32,
        )
        b_np = np.array(
            [[0.5, 1.0, -1.0, 2.0], [1.5, -0.5, 2.0, 0.0], [1.0, 2.0, 0.5, -1.5], [-0.5, 1.0, 1.5, 0.5]],
            dtype=np.float32,
        )
        expected = np.matmul(a_np, b_np) + bias_values

        # Bind outputs and execute on GPU, then flush profiler trace to verify node execution provider.
        outputs = session.run(["Y"], {"A": a_np, "B": b_np})
        actual = outputs[0]
        profile_file = session.end_profiling()
        profile_path = Path(profile_file)

        node_providers: dict[str, str] = {}
        if profile_path.is_file():
            with profile_path.open("r", encoding="utf-8") as handle:
                trace_events = json.load(handle)
            for event in trace_events:
                if isinstance(event, dict) and event.get("cat") == "Node":
                    args = event.get("args", {})
                    provider = args.get("provider")
                    op_name = args.get("op_name", event.get("name", "unknown"))
                    if provider:
                        node_providers[f"{event.get('name', op_name)} ({op_name})"] = provider

        del session
        gc.collect()

        cuda_nodes = [k for k, v in node_providers.items() if v == "CUDAExecutionProvider"]
        cpu_nodes = [k for k, v in node_providers.items() if v == "CPUExecutionProvider"]

        if not cuda_nodes or cpu_nodes:
            return BackendValidationResult(
                backend="onnxruntime",
                status="FAIL",
                version=ort.__version__,
                details={"node_providers": node_providers, "active_providers": active_providers},
                error=(
                    "ONNX Runtime profiler did not confirm pure CUDAExecutionProvider node execution "
                    f"(cuda_nodes={cuda_nodes}, cpu_nodes={cpu_nodes})."
                ),
                action="Check operator types and CUDAExecutionProvider initialization logs.",
            )

        max_abs_diff = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
            return BackendValidationResult(
                backend="onnxruntime",
                status="FAIL",
                version=ort.__version__,
                details={"max_abs_diff": max_abs_diff, "node_providers": node_providers},
                error=f"Numerical mismatch in ONNX Runtime CUDA execution (max_abs_diff={max_abs_diff:.3e}).",
                action="Verify cuBLAS / CUDA 11.8 runtime library versions.",
            )

        if "torch" in sys.modules:
            return BackendValidationResult(
                backend="onnxruntime",
                status="FAIL",
                version=ort.__version__,
                error="PyTorch was unexpectedly imported during ONNX Runtime validation.",
                action="Keep PyTorch decoupled from ONNX Runtime processes.",
            )

        return BackendValidationResult(
            backend="onnxruntime",
            status="PASS",
            version=ort.__version__,
            details={
                "onnx_version": onnx.__version__,
                "opset_verified": 12,
                "available_providers": available_providers,
                "active_session_providers": active_providers,
                "profiled_node_providers": node_providers,
                "torch_imported_in_process": "torch" in sys.modules,
                "loaded_cuda_dll_count": len(loaded_dlls),
                "optional_dlls_present": list(opt_loaded.keys()),
                "optional_dlls_absent": opt_missing,
                "max_abs_diff": max_abs_diff,
            },
        )
    except Exception as exc:
        return BackendValidationResult(
            backend="onnxruntime",
            status="FAIL",
            version=getattr(ort, "__version__", None),
            details={"registered_dll_dirs": active_dll_dirs},
            error=f"ONNX Runtime CUDA execution failed: {exc}",
            action=(
                "Verify CUDA 11.8 and cuDNN 8 DLL availability (including zlibwapi.dll if required) "
                "and confirm GPU memory is available."
            ),
        )
    finally:
        if profile_path and profile_path.is_file():
            try:
                profile_path.unlink()
            except OSError:
                pass


def _check_cudart_error(err: Any, operation: str) -> None:
    """Raise RuntimeError if a cuda-python cudart status code indicates failure."""
    code = int(err)
    if code != 0:
        raise RuntimeError(f"CUDA Runtime API `{operation}` failed with error code {code}.")


def _validate_tensorrt_worker() -> BackendValidationResult:
    """Run full TensorRT 8.6.1 build -> serialize -> deserialize -> GPU execution check."""
    active_dll_dirs = register_process_dll_directories(include_cuda=True, include_tensorrt=True)
    cuda_dirs = find_cuda_dll_directories()
    trt_dirs = find_tensorrt_dll_directories()

    _, missing_cuda_dlls, _ = check_dll_loading(("cudart64_110.dll", "cublas64_11.dll", "cudnn64_8.dll"), cuda_dirs)
    loaded_trt_dlls, missing_trt_dlls, trt_dll_errors = check_dll_loading(REQUIRED_TENSORRT_DLLS, trt_dirs)

    trt_pkg_version: str | None
    try:
        trt_pkg_version = importlib.metadata.version("tensorrt")
    except importlib.metadata.PackageNotFoundError:
        trt_pkg_version = None

    expected_zip_path = get_repo_root() / EXPECTED_TENSORRT_ZIP_NAME
    manual_install_guide = (
        f"1. Sign in to NVIDIA Developer and open {TENSORRT_DOWNLOAD_URL}\n"
        f"2. Download TensorRT 8.6 GA Update 1 for Windows 10/11 x86_64 CUDA 11.x: `{EXPECTED_TENSORRT_ZIP_NAME}`\n"
        f"3. Place `{EXPECTED_TENSORRT_ZIP_NAME}` at `{expected_zip_path}` (or set TENSORRT_ROOT to an extracted "
        "TensorRT-8.6.1.6 directory) and re-run `setup.bat`."
    )

    if trt_pkg_version is None and missing_trt_dlls:
        return BackendValidationResult(
            backend="tensorrt",
            status="NOT TESTED",
            version=None,
            missing_dlls=missing_trt_dlls + missing_cuda_dlls,
            details={
                "reason": "Official NVIDIA TensorRT 8.6.1 Windows x64 ZIP distribution is not installed yet.",
                "expected_archive_path": str(expected_zip_path),
                "searched_trt_dirs": [str(p) for p in trt_dirs],
            },
            error=(
                "TensorRT 8.6.1 Python bindings and native runtime DLLs "
                f"({', '.join(missing_trt_dlls)}) were not found."
            ),
            action=manual_install_guide,
        )

    if missing_trt_dlls or missing_cuda_dlls:
        all_missing = missing_trt_dlls + missing_cuda_dlls
        return BackendValidationResult(
            backend="tensorrt",
            status="FAIL",
            version=trt_pkg_version,
            missing_dlls=all_missing,
            details={
                "registered_dll_dirs": active_dll_dirs,
                "trt_dll_errors": trt_dll_errors,
                "expected_archive_path": str(expected_zip_path),
            },
            error=f"Missing or unloadable TensorRT / CUDA runtime DLLs: {', '.join(all_missing)}",
            action=manual_install_guide,
        )

    try:
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        import numpy as np
        import tensorrt as trt
    except ImportError as exc:
        return BackendValidationResult(
            backend="tensorrt",
            status="FAIL",
            version=trt_pkg_version,
            error=f"Failed to import TensorRT or cuda-python bindings: {exc}",
            action=manual_install_guide,
        )

    if not trt.__version__.startswith("8.6"):
        return BackendValidationResult(
            backend="tensorrt",
            status="FAIL",
            version=trt.__version__,
            error=(
                f"Unsupported TensorRT version {trt.__version__} detected; "
                "TensorRT 8.6.x is required for Pascal Compute Capability 6.1."
            ),
            action=manual_install_guide,
        )

    d_input: int | None = None
    d_output: int | None = None
    stream: Any = None

    try:
        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        if builder is None:
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                error="trt.Builder(logger) returned None.",
                action="Check NVIDIA GPU driver and CUDA 11.8 DLL compatibility.",
            )

        explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(explicit_batch)
        config = builder.create_builder_config()
        # Bound builder workspace to 64 MiB for synthetic validation to respect 4 GB VRAM limit
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 64 * 1024 * 1024)

        w_np = np.array(
            [[1.5, -0.5, 2.0, 0.0], [0.5, 1.0, -1.0, 1.5], [-1.5, 2.0, 0.5, -0.5], [1.0, 0.0, 1.5, 2.0]],
            dtype=np.float32,
        )
        b_np = np.array([[0.25, -0.75, 1.25, 0.5]], dtype=np.float32)
        x_np = np.ascontiguousarray(np.array([[2.0, -1.0, 0.5, 1.5]], dtype=np.float32))
        expected = np.matmul(x_np, w_np) + b_np

        inp_tensor = network.add_input(name="X", dtype=trt.float32, shape=(1, 4))
        w_const = network.add_constant(shape=(4, 4), weights=trt.Weights(w_np))
        b_const = network.add_constant(shape=(1, 4), weights=trt.Weights(b_np))

        mm_layer = network.add_matrix_multiply(
            inp_tensor,
            trt.MatrixOperation.NONE,
            w_const.get_output(0),
            trt.MatrixOperation.NONE,
        )
        add_layer = network.add_elementwise(
            mm_layer.get_output(0),
            b_const.get_output(0),
            trt.ElementWiseOperation.SUM,
        )
        out_tensor = add_layer.get_output(0)
        out_tensor.name = "Y"
        network.mark_output(out_tensor)

        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                error="TensorRT failed to build and serialize the synthetic FP32 engine on SM 6.1.",
                action="Inspect TensorRT builder logs and verify Compute Capability 6.1 support.",
            )

        has_fast_fp16 = bool(builder.platform_has_fast_fp16)
        has_fast_int8 = bool(builder.platform_has_fast_int8)
        serialized_bytes = bytes(serialized_engine)
        del serialized_engine, config, network, builder

        runtime = trt.Runtime(trt_logger)
        engine = runtime.deserialize_cuda_engine(serialized_bytes)
        if engine is None:
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                error="TensorRT Runtime failed to deserialize the freshly built synthetic engine.",
                action="Verify TensorRT runtime DLL consistency.",
            )

        context = engine.create_execution_context()
        if context is None:
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                error="Failed to create TensorRT execution context.",
                action="Check available GPU VRAM on Quadro P1000.",
            )

        y_out = np.empty((1, 4), dtype=np.float32)

        (err,) = cudart.cudaSetDevice(0)
        _check_cudart_error(err, "cudaSetDevice(0)")

        err, stream = cudart.cudaStreamCreate()
        _check_cudart_error(err, "cudaStreamCreate")

        err, d_input = cudart.cudaMalloc(x_np.nbytes)
        _check_cudart_error(err, "cudaMalloc(input)")

        err, d_output = cudart.cudaMalloc(y_out.nbytes)
        _check_cudart_error(err, "cudaMalloc(output)")

        (err,) = cudart.cudaMemcpyAsync(
            d_input,
            x_np.ctypes.data,
            x_np.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            stream,
        )
        _check_cudart_error(err, "cudaMemcpyAsync(H2D)")

        if hasattr(context, "set_tensor_address") and hasattr(context, "execute_async_v3"):
            context.set_tensor_address("X", int(d_input))
            context.set_tensor_address("Y", int(d_output))
            ok = context.execute_async_v3(int(stream))
        else:
            ok = context.execute_async_v2(bindings=[int(d_input), int(d_output)], stream_handle=int(stream))

        if not ok:
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                error="TensorRT context asynchronous GPU execution returned False.",
                action="Inspect CUDA stream and tensor buffer bindings.",
            )

        (err,) = cudart.cudaMemcpyAsync(
            y_out.ctypes.data,
            d_output,
            y_out.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            stream,
        )
        _check_cudart_error(err, "cudaMemcpyAsync(D2H)")

        (err,) = cudart.cudaStreamSynchronize(stream)
        _check_cudart_error(err, "cudaStreamSynchronize")

        max_abs_diff = float(np.max(np.abs(y_out - expected)))
        if not np.allclose(y_out, expected, rtol=1e-5, atol=1e-6):
            return BackendValidationResult(
                backend="tensorrt",
                status="FAIL",
                version=trt.__version__,
                details={"max_abs_diff": max_abs_diff},
                error=f"TensorRT numerical output mismatch (max_abs_diff={max_abs_diff:.3e}).",
                action="Inspect TensorRT FP32 precision and CUDA memory transfer sizes.",
            )

        del context, engine, runtime
        gc.collect()

        return BackendValidationResult(
            backend="tensorrt",
            status="PASS",
            version=trt.__version__,
            details={
                "serialized_engine_bytes": len(serialized_bytes),
                "loaded_trt_dlls": loaded_trt_dlls,
                "torch_imported_in_process": "torch" in sys.modules,
                "platform_has_fast_fp16": has_fast_fp16,
                "platform_has_fast_int8": has_fast_int8,
                "max_abs_diff": max_abs_diff,
            },
        )
    except Exception as exc:
        return BackendValidationResult(
            backend="tensorrt",
            status="FAIL",
            version=getattr(trt, "__version__", trt_pkg_version),
            error=f"TensorRT engine build/execution raised an exception: {exc}",
            action="Check TensorRT 8.6.1 CUDA 11.8 DLL compatibility and GPU VRAM availability.",
        )
    finally:
        try:
            try:
                from cuda.bindings import runtime as _cudart
            except ImportError:
                from cuda import cudart as _cudart

            if d_input is not None:
                _cudart.cudaFree(d_input)
            if d_output is not None:
                _cudart.cudaFree(d_output)
            if stream is not None:
                _cudart.cudaStreamDestroy(stream)
        except Exception:
            pass


def run_isolated_backend_validation(backend: str, timeout_sec: int = 180) -> BackendValidationResult:
    """Spawn a separate child Python process to validate a single backend cleanly."""
    mem_before = asdict(get_memory_snapshot())
    cmd = [sys.executable, "-m", "src.utils", "--validate-worker", backend]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(get_repo_root()),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        mem_after = asdict(get_memory_snapshot())
        return BackendValidationResult(
            backend=backend,
            status="FAIL",
            error=f"Validation worker timed out after {timeout_sec} seconds.",
            action="Check if GPU driver is responsive via `nvidia-smi`.",
            memory_before=mem_before,
            memory_after=mem_after,
        )

    mem_after = asdict(get_memory_snapshot())
    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    json_line = next((line for line in reversed(stdout_lines) if line.startswith("{") and line.endswith("}")), None)

    if not json_line:
        stderr_msg = proc.stderr.strip() or proc.stdout.strip() or f"Process exited with code {proc.returncode}"
        return BackendValidationResult(
            backend=backend,
            status="FAIL",
            error=f"Worker process crashed or produced no structured result: {stderr_msg}",
            action="Inspect missing system libraries or Python installation integrity.",
            memory_before=mem_before,
            memory_after=mem_after,
        )

    payload = json.loads(json_line)
    result = BackendValidationResult(**payload)
    result.memory_before = mem_before
    result.memory_after = mem_after
    return result


def collect_full_validation_suite(backends: list[str] | None = None) -> dict[str, Any]:
    """Run sequential process-isolated validations and return a complete summary report."""
    selected = backends or ["pytorch", "onnxruntime", "tensorrt"]
    gpu_info = query_nvidia_smi()
    ram_total_mb, ram_avail_mb = get_host_ram_mb()

    results: list[dict[str, Any]] = []
    for name in selected:
        res = run_isolated_backend_validation(name)
        results.append(asdict(res))

    ram_total_after, ram_avail_after = get_host_ram_mb()
    gpu_after = query_nvidia_smi()

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "gpu_smi": gpu_info,
        "host_ram_before_mb": {"total": ram_total_mb, "available": ram_avail_mb},
        "host_ram_after_mb": {"total": ram_total_after, "available": ram_avail_after},
        "gpu_vram_after_mb": {
            "total": gpu_after["vram_total_mb"] if gpu_after else None,
            "free": gpu_after["vram_free_mb"] if gpu_after else None,
        },
        "installed_packages": get_installed_package_versions(),
        "cuda_dll_directories": [str(p) for p in find_cuda_dll_directories()],
        "tensorrt_dll_directories": [str(p) for p in find_tensorrt_dll_directories()],
        "validations": results,
    }


def setup_tensorrt_from_local_archive(logger: logging.Logger) -> int:
    """Configure TensorRT 8.6.1 from an official local NVIDIA Windows x64 ZIP or folder.

    Never attempts unsupported PyPI downloads. Extracts runtime DLLs and Python 3.10
    wheels into `.venv/tensorrt` when an official ZIP archive is present.

    Returns:
        0 if TensorRT 8.6.x bindings and native DLLs are installed and ready.
        2 if the official manual ZIP download is not present yet.
        1 if an archive/wheel was found but extraction or wheel installation failed.
    """
    repo_root = get_repo_root()
    expected_zip = repo_root / EXPECTED_TENSORRT_ZIP_NAME

    # 1. Check if already configured (idempotent fast path)
    register_process_dll_directories(include_cuda=True, include_tensorrt=True)
    trt_dirs = find_tensorrt_dll_directories(repo_root=repo_root)
    _, missing_trt, _ = check_dll_loading(REQUIRED_TENSORRT_DLLS, trt_dirs)
    try:
        inst_ver = importlib.metadata.version("tensorrt")
    except importlib.metadata.PackageNotFoundError:
        inst_ver = None

    if inst_ver and inst_ver.startswith("8.6") and not missing_trt:
        logger.info("TensorRT %s and native DLLs are already configured (%s).", inst_ver, trt_dirs[0])
        return 0

    # 2. Check for an extracted TensorRT 8.6 directory
    extracted_candidates: list[Path] = []
    trt_env_root = os.environ.get("TENSORRT_ROOT")
    if trt_env_root and Path(trt_env_root).is_dir():
        extracted_candidates.append(Path(trt_env_root).resolve())

    venv_trt_base = Path(sys.prefix) / "tensorrt"
    if venv_trt_base.is_dir():
        extracted_candidates.extend(sorted(p.resolve() for p in venv_trt_base.glob("TensorRT-8.6*") if p.is_dir()))
    extracted_candidates.extend(sorted(p.resolve() for p in repo_root.glob("TensorRT-8.6*") if p.is_dir()))

    # 3. If no extracted directory exists, search for the official NVIDIA Windows ZIP archive
    if not extracted_candidates:
        zip_candidates: list[Path] = []
        trt_env_zip = os.environ.get("TENSORRT_ZIP")
        if trt_env_zip and Path(trt_env_zip).is_file():
            zip_candidates.append(Path(trt_env_zip).resolve())
        if expected_zip.is_file():
            zip_candidates.append(expected_zip.resolve())
        for zf in sorted(repo_root.glob("TensorRT-8.6*.zip")):
            if zf.resolve() not in zip_candidates:
                zip_candidates.append(zf.resolve())

        downloads_dir = Path.home() / "Downloads"
        try:
            if downloads_dir.is_dir():
                for zf in sorted(downloads_dir.glob("TensorRT-8.6*Windows*cuda-11*.zip")):
                    zip_candidates.append(zf.resolve())
        except OSError:
            pass

        if not zip_candidates:
            logger.warning(
                "Official NVIDIA TensorRT 8.6.1 Windows x64 archive was not found at `%s`.",
                expected_zip,
            )
            logger.info("Manual download instructions (NVIDIA Developer authentication required):")
            logger.info("  1. Visit: %s", TENSORRT_DOWNLOAD_URL)
            logger.info("  2. Select TensorRT 8.6 GA Update 1 (v8.6.1.6) for Windows 10/11 and CUDA 11.x.")
            logger.info("  3. Download `%s` and save it to: %s", EXPECTED_TENSORRT_ZIP_NAME, expected_zip)
            logger.info("  4. Re-run `setup.bat` to complete TensorRT extraction and GPU validation.")
            return 2

        archive_path = zip_candidates[0]
        logger.info("Found official TensorRT archive: %s", archive_path)
        logger.info("Extracting runtime DLLs and Python 3.10 wheels into `%s`...", venv_trt_base)
        venv_trt_base.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                members_to_extract = [
                    m
                    for m in zf.namelist()
                    if any(
                        part in m.replace("\\", "/").lower()
                        for part in ("/lib/", "/bin/", "/python/", "/onnx_graphsurgeon/", "/graphsurgeon/")
                    )
                    and (
                        m.lower().endswith(".dll")
                        or m.lower().endswith("trtexec.exe")
                        or m.lower().endswith(".whl")
                    )
                ]
                if not members_to_extract:
                    logger.error(
                        "Archive `%s` does not match the official NVIDIA TensorRT 8.6.1 Windows ZIP layout.",
                        archive_path,
                    )
                    return 1
                zf.extractall(path=venv_trt_base, members=members_to_extract)
        except (zipfile.BadZipFile, OSError) as exc:
            logger.error("Failed to extract TensorRT archive `%s`: %s", archive_path, exc)
            return 1

        extracted_candidates.extend(sorted(p.resolve() for p in venv_trt_base.glob("TensorRT-8.6*") if p.is_dir()))
        if not extracted_candidates:
            extracted_candidates.append(venv_trt_base.resolve())

    trt_root = extracted_candidates[0]
    wheel_candidates = sorted((trt_root / "python").glob("tensorrt-8.6*-cp310-none-win_amd64.whl"))
    if not wheel_candidates:
        logger.error(
            "Could not locate `tensorrt-8.6*-cp310-none-win_amd64.whl` under `%s\\python`.",
            trt_root,
        )
        return 1

    wheels_to_install: list[Path] = [wheel_candidates[0]]
    for helper_sub in ("graphsurgeon", "onnx_graphsurgeon"):
        wheels_to_install.extend(sorted((trt_root / helper_sub).glob("*.whl")))

    for whl in wheels_to_install:
        logger.info("Installing local wheel `%s`...", whl.name)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-index", "--no-deps", str(whl)],
            check=False,
        )
        if proc.returncode != 0:
            logger.error("Failed to install TensorRT wheel `%s` (exit code %d).", whl, proc.returncode)
            return 1

    register_process_dll_directories(include_cuda=True, include_tensorrt=True)
    trt_dirs_after = find_tensorrt_dll_directories(repo_root=repo_root)
    _, missing_after, dll_errs_after = check_dll_loading(REQUIRED_TENSORRT_DLLS, trt_dirs_after)
    if missing_after:
        logger.error(
            "TensorRT wheel installed, but native DLLs failed to load: %s | Details: %s",
            missing_after,
            dll_errs_after,
        )
        return 1

    logger.info("TensorRT 8.6.1 local wheel and native runtime DLLs configured successfully.")
    return 0


def check_core_pip_dependencies() -> tuple[bool, list[str]]:
    """Verify whether all pinned pip dependencies in requirements.txt match installed versions."""
    expected = {
        "numpy": "1.26.4",
        "opencv-python": "4.10.0.84",
        "torch": "2.2.2+cu118",
        "torchvision": "0.17.2+cu118",
        "ultralytics": "8.2.103",
        "onnx": "1.16.1",
        "onnxruntime-gpu": "1.16.3",
        "cuda-python": "11.8.4",
        "psutil": "6.1.1",
        "pytest": "8.3.3",
        "pycocotools": "2.0.10",
    }
    mismatches: list[str] = []
    for pkg, req_ver in expected.items():
        try:
            inst_ver = importlib.metadata.version(pkg)
            if inst_ver != req_ver:
                mismatches.append(f"{pkg} (installed={inst_ver}, expected={req_ver})")
        except importlib.metadata.PackageNotFoundError:
            mismatches.append(f"{pkg} (not installed, expected={req_ver})")
    return len(mismatches) == 0, mismatches


def _print_human_summary(report: dict[str, Any], logger: logging.Logger) -> int:
    """Display clear validation summary and compute meaningful process exit code.

    Exit codes:
        0: All requested backends validated with PASS.
        2: Core backends (PyTorch + ONNX Runtime GPU) PASSED, but TensorRT is NOT TESTED
           pending manual download of the official NVIDIA TensorRT 8.6.1 Windows ZIP.
        1: One or more tested backends FAILED.
    """
    logger.info("=== Environment & GPU Runtime Validation ===")
    logger.info("Python: %s (%s)", report["python_version"], report["python_executable"])
    gpu = report.get("gpu_smi")
    if gpu:
        logger.info(
            "GPU: %s | Driver: %s | CC: %s | VRAM Free: %.0f / %.0f MiB",
            gpu["name"],
            gpu["driver_version"],
            gpu["compute_capability"],
            gpu["vram_free_mb"],
            gpu["vram_total_mb"],
        )
    else:
        logger.error("GPU: nvidia-smi failed to detect an NVIDIA GPU.")

    ram_before = report["host_ram_before_mb"]
    logger.info("Host RAM Available: %.0f / %.0f MiB", ram_before["available"], ram_before["total"])

    any_fail = False
    any_not_tested = False

    for item in report["validations"]:
        backend = item["backend"].upper()
        status = item["status"]
        ver = item.get("version") or "N/A"
        mem_after = item.get("memory_after") or {}
        logger.info(
            "--- [%s] %s (version: %s) | Post-check Free RAM: %s MiB, Free VRAM: %s MiB ---",
            status,
            backend,
            ver,
            mem_after.get("ram_available_mb", "N/A"),
            mem_after.get("gpu_vram_free_mb", "N/A"),
        )
        if status == "PASS":
            details = item.get("details", {})
            if "max_abs_diff" in details:
                logger.info("    Numerical check max_abs_diff: %.3e", details["max_abs_diff"])
            if "profiled_node_providers" in details:
                logger.info("    Profiled GPU nodes: %s", details["profiled_node_providers"])
        elif status == "NOT TESTED":
            any_not_tested = True
            if item.get("error"):
                logger.warning("    Reason: %s", item["error"])
            if item.get("action"):
                logger.warning("    Next Steps:\n%s", item["action"])
        else:
            any_fail = True
            if item.get("error"):
                logger.error("    Failure: %s", item["error"])
            if item.get("missing_dlls"):
                logger.error("    Missing DLLs: %s", ", ".join(item["missing_dlls"]))
            if item.get("action"):
                logger.error("    Next Steps:\n%s", item["action"])

    if any_fail:
        return 1
    if any_not_tested:
        return 2
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for environment diagnostics and isolated backend validation."""
    parser = argparse.ArgumentParser(
        prog="python -m src.utils",
        description="Environment inspection, DLL resolution, and isolated GPU runtime validation.",
    )
    parser.add_argument(
        "--check-deps",
        action="store_true",
        help="Verify that all pinned pip dependencies in requirements.txt match installed versions.",
    )
    parser.add_argument(
        "--setup-tensorrt-zip",
        action="store_true",
        help="Configure TensorRT 8.6.1 from a local official NVIDIA Windows x64 ZIP archive if present.",
    )
    parser.add_argument(
        "--validate",
        choices=("all", "pytorch", "onnxruntime", "tensorrt"),
        help="Run sequential, process-isolated GPU runtime validation for one or all backends.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path to save the structured JSON validation report.",
    )
    parser.add_argument(
        "--validate-worker",
        choices=("pytorch", "onnxruntime", "tensorrt"),
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for environment validation and dependency checks."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logger = configure_logging()

    if args.check_deps:
        ok, mismatches = check_core_pip_dependencies()
        if ok:
            logger.info("All pinned core pip dependencies are installed and verified.")
            return 0
        logger.warning("Missing or mismatched core dependencies: %s", "; ".join(mismatches))
        return 1

    if args.setup_tensorrt_zip:
        return setup_tensorrt_from_local_archive(logger)

    if args.validate_worker:
        if args.validate_worker == "pytorch":
            res = _validate_pytorch_worker()
        elif args.validate_worker == "onnxruntime":
            res = _validate_onnxruntime_worker()
        else:
            res = _validate_tensorrt_worker()
        print(json.dumps(asdict(res)))
        return 0 if res.status == "PASS" else (2 if res.status == "NOT TESTED" else 1)

    if args.validate:
        targets = ["pytorch", "onnxruntime", "tensorrt"] if args.validate == "all" else [args.validate]
        report = collect_full_validation_suite(targets)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return _print_human_summary(report, logger)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
