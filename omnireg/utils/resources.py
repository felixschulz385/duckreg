"""Automatic DuckDB memory / disk plan: detect the memory cap, size the fit, pick :memory: or a file."""
from __future__ import annotations

import os
import shutil
import socket
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

MB = 1024**2
GB = 1024**3
# Calibrated against 100M-row sciCORE OOC runs (ooc-20261209 & ooc_demean): 100M 2-FE peak RSS 29-36 GiB, pooled 9.0 GiB.
C_MAP = 4.0            # FE working set as a multiple of N * bytes_per_row
C_POOLED = 1.5         # pooled OLS (n_fe == 0) streams into compressed strata without FE/residual stores
MEM_FRACTION = 0.55    # use :memory: while the working set is at most this share of DuckDB's limit
MIN_DUCK = 256 * MB    # below this DuckDB cannot run the fit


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


def _read_int(path: Path) -> Optional[int]:
    try:
        text = path.read_text().strip()
        return int(text) if text.isdigit() else None
    except OSError:
        return None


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


def detect_memory_cap(root: str = "/", env: Optional[dict] = None) -> int:
    """Smallest of cgroup v2/v1 limits, Slurm's memory request and physical RAM, in bytes. `root` and `env` are test seams."""
    env, root_p = os.environ if env is None else env, Path(root)
    caps = [_physical_memory()]
    for rel in ("sys/fs/cgroup/memory.max", "sys/fs/cgroup/memory/memory.limit_in_bytes"):
        value = _read_int(root_p / rel)
        if value and value < 2**60:  # cgroup v1 reports ~2**63 for "unlimited"
            caps.append(value)
    # Slurm: a memory request of 0 means "all of the node", so it sets no cap.
    per_node = int(env.get("SLURM_MEM_PER_NODE") or 0)
    per_cpu = int(env.get("SLURM_MEM_PER_CPU") or 0) * int(env.get("SLURM_CPUS_PER_TASK") or 0)
    caps += [mb * MB for mb in (per_node, per_cpu) if mb]
    return min(caps)


def _rss_now() -> int:
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0  # shortcut: no /proc (macOS, Windows); the reserve below still covers the interpreter


def estimate_working_set(n_rows: int, n_fe: int, n_cols: int) -> int:
    """Working set estimate: MAP uses _fe_store + _resid_store; pooled OLS only streams staging/strata."""
    if n_fe <= 0:
        bytes_per_row = 8 + 8 * n_cols
        return int(C_POOLED * n_rows * bytes_per_row)
    bytes_per_row = 8 + 8 * n_fe + 4 * n_fe + 8 * n_cols
    return int(C_MAP * n_rows * bytes_per_row)


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


def available_cpus(env: Optional[dict] = None) -> int:
    """CPUs this process may use: its affinity mask, capped by Slurm's request."""
    env = os.environ if env is None else env
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if env.get("SLURM_CPUS_PER_TASK"):
        n = min(n, int(env["SLURM_CPUS_PER_TASK"]))
    return max(1, n)


def scratch_candidates(env: Optional[dict] = None) -> list[Path]:
    env = os.environ if env is None else env
    names = [env.get("OMNIREG_SCRATCH"), env.get("SLURM_TMPDIR"), env.get("TMPDIR"), tempfile.gettempdir()]
    return [Path(n) for n in dict.fromkeys(n for n in names if n)]


def plan_resources(
    n_rows: int, n_fe: int, n_cols: int, *, user_memory_limit: Optional[str] = None,
    user_threads: Optional[int] = None, user_max_temp: Optional[str] = None,
    has_user_db: bool = False, cap: Optional[int] = None, env: Optional[dict] = None,
    candidates: Optional[Sequence[Path]] = None, cpus: Optional[int] = None,
) -> ResourcePlan:
    env = os.environ if env is None else env
    physical = _physical_memory()
    cap = cap or detect_memory_cap(env=env)
    reserve = max(512 * MB, int(0.15 * cap))
    duck = int(0.7 * (cap - _rss_now() - reserve))
    if duck < MIN_DUCK:
        raise InsufficientResourcesError(
            f"Only {max(duck, 0) // MB} MB left for DuckDB after reserving {reserve // MB} MB of the {cap // MB} MB memory cap; "
            f"need at least {MIN_DUCK // MB} MB. Raise the job memory (--mem).")
    work = estimate_working_set(n_rows, n_fe, n_cols)
    # an explicit user limit wins; the plan then sizes against it
    duck_eff = _to_bytes(user_memory_limit) if user_memory_limit else duck
    need_file = work > MEM_FRACTION * duck_eff and not has_user_db
    # leave DuckDB's own default alone unless the cap binds (cgroup/Slurm) or a file is needed
    set_limit = user_memory_limit is None and (cap < physical or need_file)
    spill = max(0, work - duck_eff)
    need_dir = int(1.5 * work) if need_file else (int(1.1 * spill) if spill else 0)

    directory = None
    if need_dir:
        cands = list(candidates) if candidates is not None else scratch_candidates(env)
        tried = []
        for c in cands:
            free = _free(c) if c.exists() else 0
            tried.append(f"{c} ({free // GB} GB free)")
            if free >= need_dir:
                directory = c
                break
        if directory is None:
            raise InsufficientResourcesError(
                f"The fit needs about {need_dir // GB} GB of scratch disk but no directory has it: {'; '.join(tried)}. "
                "Set OMNIREG_SCRATCH, pass cache_dir or db_name, or reduce the data.")
    db_name = temp = max_temp = None
    if directory is not None:
        if need_file:
            db_name = str(directory / f"omnireg_{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:8]}.db")
            temp = db_name + ".tmp"
        else:
            temp = str(directory / f"omnireg_{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp")
        if user_max_temp is None:
            free_dir = _free(directory)
            safety_reserve = min(1 * GB, free_dir // 10)
            room = free_dir - min(work, free_dir // 4) - safety_reserve
            max_temp = f"{max(room, 0) // MB}MB"
    threads = None
    if user_threads is None:
        n = cpus or available_cpus(env)
        if env.get("SLURM_CPUS_PER_TASK"):
            n = min(n, int(env["SLURM_CPUS_PER_TASK"]))
        threads = max(1, min(n, duck_eff // (512 * MB)))
    mode = "file" if need_file else "memory"
    return ResourcePlan(
        mode=mode, memory_limit=f"{duck // MB}MB" if set_limit else None, threads=threads, db_name=db_name,
        temp_directory=temp, max_temp_directory_size=max_temp, cap=cap, working_set=work,
        reason=f"working set {work // MB} MB vs DuckDB limit {duck_eff // MB} MB (cap {cap // MB} MB) -> {mode}")


def _to_bytes(text: str) -> int:
    t = text.strip().upper().replace("IB", "B")
    for unit, mult in (("TB", 1024**4), ("GB", GB), ("MB", MB), ("KB", 1024), ("B", 1)):
        if t.endswith(unit):
            return int(float(t[: -len(unit)]) * mult)
    return int(float(t))
