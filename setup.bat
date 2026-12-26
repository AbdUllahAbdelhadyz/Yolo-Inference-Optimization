@echo off
setlocal EnableExtensions

:: ============================================================================
:: YOLO Inference Optimization - Environment Setup & GPU Validation (setup.bat)
:: Target Hardware: NVIDIA Quadro P1000 (Pascal, Compute Capability 6.1, 4 GB)
::
:: Exit Codes:
::   0 - Complete setup success (PyTorch, ONNX Runtime GPU, and TensorRT 8.6.1)
::   2 - Partial setup success (Core PyTorch + ONNX Runtime GPU ready;
::       official NVIDIA TensorRT 8.6.1 Windows x64 ZIP requires manual download)
::   1 - Critical setup or validation error
:: ============================================================================

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

if not exist "%REPO_ROOT%\requirements.txt" (
    echo [ERROR] Could not locate "requirements.txt" in "%REPO_ROOT%".
    echo         Why: setup.bat must reside in the repository root directory.
    echo         Next: Run setup.bat directly from the yolo-inference-optimization root.
    exit /b 1
)

if not exist "%REPO_ROOT%\src\utils.py" (
    echo [ERROR] Could not locate "src\utils.py" in "%REPO_ROOT%".
    echo         Why: Repository source files are incomplete or missing.
    echo         Next: Restore "src\utils.py" and re-run setup.bat.
    exit /b 1
)

pushd "%REPO_ROOT%"
if errorlevel 1 (
    echo [ERROR] Failed to change working directory to "%REPO_ROOT%".
    exit /b 1
)

set "VENV_DIR=%REPO_ROOT%\.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "VALIDATION_JSON=%VENV_DIR%\validation_status.json"

echo ============================================================================
echo [SETUP] Repository Root : "%REPO_ROOT%"
echo [SETUP] Virtual Env     : "%VENV_DIR%"
echo ============================================================================

:: ----------------------------------------------------------------------------
:: Step 1: Verify or Create Python 3.10 Virtual Environment (.venv)
:: ----------------------------------------------------------------------------
if exist "%VENV_PYTHON%" (
    call :check_python_310 "%VENV_PYTHON%"
    if errorlevel 1 (
        echo [ERROR] Existing virtual environment at "%VENV_DIR%" is not Python 3.10.
        echo         Why: Target binary wheels require CPython 3.10 ^(cp310-win_amd64^).
        echo         Next: Remove "%VENV_DIR%" manually and re-run setup.bat.
        goto :exit_fail
    )
    echo [INFO] Reusing existing Python 3.10 virtual environment.
) else (
    set "BASE_PYTHON="
    call :detect_python_310
    if not defined BASE_PYTHON (
        echo [ERROR] Compatible Python 3.10 installation was not found on this machine.
        echo         Why: PyTorch 2.2.2+cu118, ONNX Runtime GPU 1.16.3, and TensorRT 8.6.1
        echo              require CPython 3.10 ^(64-bit^) on Windows.
        echo         Next: Install Python 3.10 ^(e.g., `uv python install 3.10` or download
        echo               Python 3.10 x64 from https://www.python.org/downloads/^), or set
        echo               `set "PYTHON_310=C:\path\to\python.exe"` and re-run setup.bat.
        goto :exit_fail
    )
    echo [INFO] Detected compatible Python 3.10:
    call :print_var BASE_PYTHON
    echo [INFO] Creating isolated virtual environment at "%VENV_DIR%"...
    call :create_venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment at "%VENV_DIR%".
        echo         Why: Python `venv` module failed or disk space is insufficient.
        echo         Next: Check free disk space on drive "%REPO_ROOT:~0,2%" and re-run setup.bat.
        goto :exit_fail
    )
)

:: Ensure pip is operational inside .venv (supports resuming interrupted setups)
"%VENV_PYTHON%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] Bootstrapping pip inside "%VENV_DIR%" via ensurepip...
    "%VENV_PYTHON%" -m ensurepip --upgrade
    if errorlevel 1 (
        echo [ERROR] Failed to initialize pip inside "%VENV_DIR%".
        echo         Next: Delete "%VENV_DIR%" and re-run setup.bat.
        goto :exit_fail
    )
)

:: ----------------------------------------------------------------------------
:: Step 2: Idempotent Installation of Pinned Dependencies
:: ----------------------------------------------------------------------------
echo [INFO] Checking pinned Python dependencies...
"%VENV_PYTHON%" -m src.utils --check-deps
if errorlevel 1 (
    echo [INFO] Installing missing or mismatched dependencies from requirements.txt...
    "%VENV_PYTHON%" -m pip install --disable-pip-version-check -r "%REPO_ROOT%\requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        echo         Why: Network interruption, PyPI index error, or insufficient disk space.
        echo         Next: Verify internet connectivity and free disk space, then re-run
        echo               setup.bat ^(cached wheels will resume automatically^).
        goto :exit_fail
    )
    "%VENV_PYTHON%" -m src.utils --check-deps
    if errorlevel 1 (
        echo [ERROR] Post-install dependency verification detected version mismatches.
        echo         Next: Inspect pip output above and re-run setup.bat.
        goto :exit_fail
    )
) else (
    echo [INFO] Skipping pip install ^(all pinned dependencies already satisfied^).
)

:: ----------------------------------------------------------------------------
:: Step 3: Official NVIDIA TensorRT 8.6.1 Windows x64 ZIP Configuration
:: ----------------------------------------------------------------------------
echo [INFO] Checking NVIDIA TensorRT 8.6.1 Windows x64 runtime and wheel...
"%VENV_PYTHON%" -m src.utils --setup-tensorrt-zip
set "TRT_SETUP_RC=%ERRORLEVEL%"
if not "%TRT_SETUP_RC%"=="0" if not "%TRT_SETUP_RC%"=="2" (
    echo [ERROR] TensorRT 8.6.1 local archive extraction or wheel installation failed.
    echo         Next: Verify the TensorRT 8.6.1 Windows x64 CUDA 11.8 ZIP archive is intact
    echo               and contains `python\tensorrt-8.6.1-cp310-none-win_amd64.whl`.
    goto :exit_fail
)

:: ----------------------------------------------------------------------------
:: Step 4: Sequential Process-Isolated GPU & Runtime Validation
:: ----------------------------------------------------------------------------
echo [INFO] Running sequential process-isolated GPU runtime validations...
"%VENV_PYTHON%" -m src.utils --validate all --json-out "%VALIDATION_JSON%"
set "VALIDATE_RC=%ERRORLEVEL%"

echo ============================================================================
if "%VALIDATE_RC%"=="0" (
    echo [COMPLETE SETUP SUCCESS] All GPU backends ^(PyTorch, ONNX Runtime GPU, TensorRT 8.6.1^)
    echo                          verified on NVIDIA Quadro P1000.
    echo                          Validation record: "%VALIDATION_JSON%"
    echo ============================================================================
    goto :exit_ok
)

if "%VALIDATE_RC%"=="2" (
    echo [PARTIAL SETUP SUCCESS] Core GPU environment is verified and ready:
    echo   - PyTorch 2.2.2+cu118      : PASS ^(CUDA 11.8, SM 6.1^)
    echo   - ONNX Runtime GPU 1.16.3  : PASS ^(CUDAExecutionProvider^)
    echo   - TensorRT 8.6.1           : NOT TESTED ^(Manual NVIDIA ZIP archive required^)
    echo.
    echo   To enable TensorRT 8.6.1:
    echo     1. Download `TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip` from:
    echo        https://developer.nvidia.com/nvidia-tensorrt-8x-download
    echo     2. Place the ZIP in "%REPO_ROOT%\TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8.zip"
    echo     3. Re-run `setup.bat` ^(existing dependencies will NOT be reinstalled^).
    echo ============================================================================
    goto :exit_partial
)

echo [SETUP FAILED] One or more GPU runtime validations failed ^(exit code %VALIDATE_RC%^).
echo                Review the error details and corrective actions printed above.
echo ============================================================================
goto :exit_fail

:exit_ok
popd >nul 2>&1
endlocal & exit /b 0

:exit_partial
popd >nul 2>&1
endlocal & exit /b 2

:exit_fail
popd >nul 2>&1
endlocal & exit /b 1

:: ============================================================================
:: Subroutines
:: ============================================================================
:detect_python_310
if defined PYTHON_310 (
    if exist "%PYTHON_310%" (
        call :check_python_310 "%PYTHON_310%"
        if not errorlevel 1 (
            set "BASE_PYTHON=%PYTHON_310%"
            exit /b 0
        )
    )
)

:: Try Windows py launcher if functional
py -3.10 -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else 1)" >nul 2>&1
if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`py -3.10 -c "import sys; print(sys.executable)" 2^>nul`) do (
        if exist "%%~P" (
            set "BASE_PYTHON=%%~P"
            exit /b 0
        )
    )
)

:: Try python on PATH
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else 1)" >nul 2>&1
if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`python -c "import sys; print(sys.executable)" 2^>nul`) do (
        if exist "%%~P" (
            set "BASE_PYTHON=%%~P"
            exit /b 0
        )
    )
)

:: Try uv python find 3.10 (PATH or standard user install)
uv python find 3.10 >nul 2>&1
if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`uv python find 3.10 2^>nul`) do (
        call :check_python_310 "%%~P"
        if not errorlevel 1 (
            set "BASE_PYTHON=%%~P"
            exit /b 0
        )
    )
)

if exist "%USERPROFILE%\.local\bin\uv.exe" (
    for /f "usebackq delims=" %%P in (`"%USERPROFILE%\.local\bin\uv.exe" python find 3.10 2^>nul`) do (
        call :check_python_310 "%%~P"
        if not errorlevel 1 (
            set "BASE_PYTHON=%%~P"
            exit /b 0
        )
    )
)

:: Try standard Windows per-user and system install locations
for %%C in (
    "%APPDATA%\uv\python\cpython-3.10-windows-x86_64-none\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Python\pythoncore-3.10-64\python.exe"
    "%ProgramFiles%\Python310\python.exe"
    "C:\Python310\python.exe"
) do (
    if exist "%%~C" (
        call :check_python_310 "%%~C"
        if not errorlevel 1 (
            set "BASE_PYTHON=%%~C"
            exit /b 0
        )
    )
)
exit /b 1

:check_python_310
if not exist "%~1" exit /b 1
"%~1" -c "import sys, struct; sys.exit(0 if (sys.version_info[:2] == (3, 10) and struct.calcsize('P') * 8 == 64) else 1)" >nul 2>&1
exit /b %ERRORLEVEL%

:create_venv
"%BASE_PYTHON%" -m venv "%VENV_DIR%"
exit /b %ERRORLEVEL%

:print_var
call echo   "%%%~1%%%"
exit /b 0
