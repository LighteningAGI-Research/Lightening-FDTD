"""Shared pytest fixtures for Lightening FDTD."""

from __future__ import annotations

import os

# Deterministic lock — set before any test imports numpy / numba so the
# BLAS / numba thread counts are fixed at first initialization (bit-exact parity).
for _k, _v in {
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "MPLBACKEND": "Agg",
}.items():
    os.environ[_k] = _v

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def straight_waveguide_dir() -> Path:
    """Bundled synthetic straight-waveguide input fixture (current spec/1 schema)."""
    path = Path(__file__).resolve().parent / "fixtures" / "straight_waveguide"
    assert path.is_dir(), f"Missing bundled straight-waveguide fixture at {path}"
    return path
