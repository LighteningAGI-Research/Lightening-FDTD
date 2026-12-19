"""Spawned-worker bootstrap (engine layer, R3).

Lives outside ``_kernels`` because it writes os.environ by design (the kernels
are AST-gated env-free). Pure stdlib: importing this module in a spawned child
pulls neither pydantic nor engine.runner.
"""

from __future__ import annotations

import os


def pin_child_threads() -> None:
    """Pin BLAS/OpenMP/numba threads to 1 in a spawned mode worker.

    Runs in the child before numba is imported. The authoritative OpenBLAS pin
    is the inherited environment (the parent's _blas_env_ctx sets it before
    spawn, so the child's libopenblas initializes single-threaded); this also
    covers libraries loaded later and numba's own pool.
    """
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
