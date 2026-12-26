@echo off
setlocal EnableExtensions

:: ============================================================================
:: YOLO Inference Optimization - Pipeline Runner (run_pipeline.bat)
:: Current Implemented Scope: PyTorch, ONNX Runtime GPU and native TensorRT
::
:: Usage:
::   run_pipeline.bat
::   run_pipeline.bat --stage baseline
::   run_pipeline.bat --stage export
::   run_pipeline.bat --stage onnx
::   run_pipeline.bat --stage tensorrt
::   run_pipeline.bat --stage benchmark
::   run_pipeline.bat --stage all
::   run_pipeline.bat --stage benchmark --accuracy-images 500
::   run_pipeline.bat --stage onnx --source "D:\TestImages"
::   run_pipeline.bat --help
:: ============================================================================

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

set "VENV_PYTHON=%REPO_ROOT%\.venv\Scripts\python.exe"

if not exist "%REPO_ROOT%\src\benchmark.py" (
    echo [ERROR] Could not locate "src\benchmark.py" in "%REPO_ROOT%".
    echo         Why: run_pipeline.bat must be executed from a valid repository checkout.
    echo         Next: Restore missing repository files in "%REPO_ROOT%" and retry.
    endlocal & exit /b 1
)

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Project virtual environment was not found at "%REPO_ROOT%\.venv".
    echo         Why: The Python 3.10 environment has not been initialized yet.
    echo         Next: Run "setup.bat" first, then re-run "run_pipeline.bat".
    endlocal & exit /b 1
)

pushd "%REPO_ROOT%"
if errorlevel 1 (
    echo [ERROR] Failed to change working directory to "%REPO_ROOT%".
    endlocal & exit /b 1
)

:: Validate pinned core dependencies quickly unless user only asked for --help / -h
set "SKIP_DEP_CHECK=0"
if /i "%~1"=="--help" set "SKIP_DEP_CHECK=1"
if /i "%~1"=="-h" set "SKIP_DEP_CHECK=1"

if "%SKIP_DEP_CHECK%"=="0" (
    "%VENV_PYTHON%" -m src.utils --check-deps >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Required dependencies in ".venv" are missing or mismatched.
        echo         Why: Environment setup is incomplete or package versions drifted.
        echo         Next: Run "setup.bat" to restore verified dependencies, then retry.
        popd >nul 2>&1
        endlocal & exit /b 1
    )
)

"%VENV_PYTHON%" -m src.benchmark %*
set "PIPELINE_RC=%ERRORLEVEL%"

popd >nul 2>&1
endlocal & exit /b %PIPELINE_RC%
