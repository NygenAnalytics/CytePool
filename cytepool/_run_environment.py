"""How long each stage of an analysis took, and the computer that ran it.

A result's provenance records both during the run, since only the run knows them:
``RunTimes`` measures the stages, and ``computing_environment`` names the operating
system, the processor's instructions that numpy uses, numpy's BLAS and numba's
threads. The records of dose-response runs read them back, for the item of OECD's
reporting module for benchmark-dose analyses that names the operating system, which
can change model fits (item 4.3.2.2).
"""

import platform
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any

import numba
import numpy as np


class RunTimes:
    """The start of an analysis, in UTC, and the wall time of its stages, in seconds,
    for the whole analysis and for each cell type."""

    def __init__(self) -> None:
        self.started_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._start = time.perf_counter()
        self._stages: dict[str, float] = {}
        self._groups: dict[str, dict[str, float]] = {}

    @contextmanager
    def stage(self, name: str, group: str | None = None) -> Iterator[None]:
        """Add the wall time of the block to the stage ``name``, of the cell type
        ``group`` or, for None, of the whole analysis."""
        times = self._stages if group is None else self._groups.setdefault(group, {})
        start = time.perf_counter()
        yield
        times[name] = times.get(name, 0.0) + time.perf_counter() - start

    def record(self) -> dict[str, Any]:
        """``started_at``, the seconds of each stage of the whole analysis, and
        ``total``, the seconds since the start."""
        total = time.perf_counter() - self._start
        return {"started_at": self.started_at, **self._stages, "total": total}

    def group_record(self, group: str) -> dict[str, float]:
        """The seconds of each stage that ran in a cell type, as a new dict."""
        return dict(self._groups.get(group, {}))


def computing_environment() -> dict[str, Any]:
    """The computer an analysis runs on: ``operating_system`` and ``machine`` as
    :mod:`platform` names them, ``python_implementation``, the version of
    ``llvmlite``, which compiles numba's code, numpy's ``blas`` (name and version)
    and ``cpu_features``, the instruction sets numpy found and uses, such as
    ``"X86_V3"`` (or ``"X86_V4"``, with AVX-512, on which numpy's float64 ``log2``
    and similar can change the last digits of results), each None where numpy does
    not report it, and ``numba_threads``, the threads numba may use."""
    config = np.show_config(mode="dicts")
    blas = config.get("Build Dependencies", {}).get("blas", {})
    simd = config.get("SIMD Extensions", {})
    return {
        "operating_system": platform.platform(),
        "machine": platform.machine(),
        "python_implementation": platform.python_implementation(),
        "llvmlite": version("llvmlite"),
        "blas": {"name": blas.get("name"), "version": blas.get("version")},
        "cpu_features": simd.get("found"),
        # Numba's configuration attributes exist only at run time.
        "numba_threads": numba.config.NUMBA_NUM_THREADS,  # type: ignore[attr-defined]
    }
