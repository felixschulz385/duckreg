"""What the core needs to know about this machine for its memory and disk plan (`rust/core/src/resources.rs`)."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .. import _core

MB = 1024**2
GB = 1024**3


class InsufficientResourcesError(RuntimeError):
    """Memory or disk cannot hold the fit; raised before any query runs. Not a MemoryError, so fallbacks do not swallow it."""


@dataclass
class ResourcePlan:
    mode: str                         # "memory" or "file"
    memory_limit: Optional[str]       # None: leave DuckDB's default
    threads: Optional[int]
    db_name: Optional[str]            # None: keep the caller's database
    temp_directory: Optional[str]
    max_temp_directory_size: Optional[str]
    cap: int
    working_set: int
    reason: str

    def duckdb_kwargs(self) -> dict:
        out = {"memory_limit": self.memory_limit, "threads": self.threads,
               "temp_directory": self.temp_directory, "max_temp_directory_size": self.max_temp_directory_size}
        return {k: v for k, v in out.items() if v is not None}


def _physical_memory() -> int:
    if hasattr(os, "sysconf"):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    import ctypes  # Windows

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 6)]

    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.total


def _machine(env: Optional[dict], **known) -> dict:
    env = os.environ if env is None else env
    return {"physical": _physical_memory(), "env": {k: v for k, v in env.items() if k.startswith("SLURM_")}, **known}


def detect_memory_cap(root: str = "/", env: Optional[dict] = None) -> int:
    """Smallest of cgroup v2/v1 limits, Slurm's memory request and physical RAM, in bytes. `root` and `env` are test seams."""
    return _core.machine_limits(json.dumps(_machine(env, root=root)))[0]


def available_cpus(env: Optional[dict] = None) -> int:
    """CPUs this process may use: its affinity mask, capped by Slurm's request."""
    return _core.machine_limits(json.dumps(_machine(env)))[1]


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


def scratch_candidates(env: Optional[dict] = None) -> list[Path]:
    env = os.environ if env is None else env
    names = [env.get("OMNIREG_SCRATCH"), env.get("SLURM_TMPDIR"), env.get("TMPDIR"), tempfile.gettempdir()]
    return [Path(n) for n in dict.fromkeys(n for n in names if n)]


def plan_resources(
    n_rows: int, n_fe: int, n_cols: int, *, user_memory_limit: Optional[str] = None,
    user_threads: Optional[int] = None, user_max_temp: Optional[str] = None,
    has_user_db: bool = False, cap: Optional[int] = None, env: Optional[dict] = None,
    candidates: Optional[Sequence[Path]] = None,
) -> ResourcePlan:
    scratch = scratch_candidates(env) if candidates is None else candidates
    request = {
        "machine": _machine(env, cap=cap), "n_rows": n_rows, "n_effects": n_fe, "n_columns": n_cols,
        "memory_limit": user_memory_limit, "threads": user_threads, "max_temp_directory_size": user_max_temp,
        "has_database": has_user_db, "scratch": [(str(c), _free(c) if c.exists() else 0) for c in scratch],
    }
    try:
        return ResourcePlan(**json.loads(_core.plan_resources(json.dumps(request))))
    except ValueError as exc:
        raise InsufficientResourcesError(str(exc)) from None
