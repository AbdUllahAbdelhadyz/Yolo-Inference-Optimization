"""Pytest configuration registering explicit CPU and GPU test markers."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register custom CPU/GPU markers and isolate pytest temp dirs inside .venv."""
    if not config.option.basetemp:
        config.option.basetemp = str(Path(sys.prefix) / "cache" / "pytest_tmp")
    config.addinivalue_line("markers", "cpu: CPU-only unit, CLI, DLL, and path tests.")
    config.addinivalue_line(
        "markers",
        "gpu: Hardware-dependent GPU runtime tests targeting NVIDIA Quadro P1000 (SM 6.1).",
    )
