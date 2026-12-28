import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def _peak_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _run_worker(core: str, case: str, parquet_path: str) -> tuple[float, float]:
    repo_root = str(Path(__file__).resolve().parents[2])
    code = f"""
import json, resource, sys, time, duckdb
from pathlib import Path

def peak_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0

case = {case!r}
pq = {parquet_path!r}
if case == "pooled":
    formula = "y ~ x1 + x2"
    se = "HC1"
elif case == "balanced":
    formula = "y ~ x1 + x2 | unit + year"
    se = "HC1"
elif case == "staggered":
    formula = "y ~ x1 + x2 | unit + year"
    se = {{"CRV1": "unit"}}
else:
    raise ValueError(case)

if {core!r} == "python":
    sys.path.insert(0, "rust/tests")
    from omnireg import ols
    from test_trial import python_core
    t0 = time.perf_counter()
    with python_core():
        res = ols(formula, data=pq, se_method=se, engine="duckdb")
    dt = time.perf_counter() - t0
    _ = res.n_obs
else:
    import omnireg._core as omnireg_core
    from omnireg.core.spec import from_formula, to_json
    from omnireg.core.vcov import VcovSpec
    from omnireg.utils.formula_parser import FormulaParser

    parsed = FormulaParser().parse(formula)
    vs = VcovSpec.build(se_method=se, has_fixef=bool(parsed.get_fe_names()), is_iv=False)
    spec_json = to_json(from_formula(parsed, vcov=vs.vcov_detail, clusters=tuple(vs.cluster_vars or ())))
    con = duckdb.connect(":memory:")
    t0 = time.perf_counter()
    out = json.loads(omnireg_core.fit(con, f"read_parquet('{{pq}}')", spec_json))
    dt = time.perf_counter() - t0
    _ = out["n_obs"]
    con.close()

print(json.dumps({{"seconds": dt, "peak_mb": peak_mb()}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    return float(res["seconds"]), float(res["peak_mb"])


def _generate_datasets(tmpdir: Path, n: int) -> dict[str, Path]:
    rng = np.random.default_rng(42)
    paths: dict[str, Path] = {}

    # 1. Pooled OLS
    p_pooled = tmpdir / "pooled.parquet"
    con = duckdb.connect(":memory:")
    con.execute(
        f"""
        COPY (
            SELECT
                (i % 10)::DOUBLE AS x1,
                sin(i::DOUBLE) AS x2,
                (1.5 * (i % 10)::DOUBLE - 0.7 * sin(i::DOUBLE) + (hash(i) % 1000) / 1000.0)::DOUBLE AS y
            FROM range({n}) t(i)
        ) TO '{p_pooled}' (FORMAT PARQUET)
        """
    )
    paths["pooled"] = p_pooled

    # 2. Balanced panel (L0 * L1 == N)
    n_t = 20
    n_u = max(1, n // n_t)
    n_bal = n_u * n_t
    p_bal = tmpdir / "balanced.parquet"
    con.execute(
        f"""
        COPY (
            SELECT
                (i // {n_t})::INTEGER AS unit,
                (i % {n_t})::INTEGER AS year,
                cos(i::DOUBLE) AS x1,
                ((i % 7) - 3)::DOUBLE AS x2,
                (1.2 * cos(i::DOUBLE) + 0.5 * ((i % 7) - 3)::DOUBLE + ((i // {n_t}) % 50) * 0.1 + (i % {n_t}) * 0.2 + (hash(i) % 1000) / 1000.0)::DOUBLE AS y
            FROM range({n_bal}) t(i)
        ) TO '{p_bal}' (FORMAT PARQUET)
        """
    )
    paths["balanced"] = p_bal

    # 3. Staggered panel (unbalanced, exact reduced solve)
    n_stag_u = max(100, n // 15)
    p_stag = tmpdir / "staggered.parquet"
    con.execute(
        f"""
        COPY (
            SELECT
                (i % {n_stag_u})::INTEGER AS unit,
                ((i // {n_stag_u}) + ((i % {n_stag_u}) % 10))::INTEGER AS year,
                sin(i::DOUBLE) AS x1,
                ((i % 5))::DOUBLE AS x2,
                (0.8 * sin(i::DOUBLE) - 0.4 * (i % 5)::DOUBLE + ((i % {n_stag_u}) % 30) * 0.1 + (hash(i) % 1000) / 1000.0)::DOUBLE AS y
            FROM range({n}) t(i)
        ) TO '{p_stag}' (FORMAT PARQUET)
        """
    )
    paths["staggered"] = p_stag
    con.close()
    _ = rng
    return paths


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    print(f"Benchmarking N={n:,} (alternating python/rust, 2 runs each)")
    print(f"{'Case':<12} {'Core':<8} {'Run':<4} {'Seconds':>10} {'Peak MB':>10}")
    print("-" * 48)
    with tempfile.TemporaryDirectory() as tmp:
        paths = _generate_datasets(Path(tmp), n)
        for case in ("pooled", "balanced", "staggered"):
            pq = str(paths[case])
            totals = {"python": [], "rust": []}
            mems = {"python": [], "rust": []}
            for run in (1, 2):
                for core in ("python", "rust"):
                    sec, mem = _run_worker(core, case, pq)
                    totals[core].append(sec)
                    mems[core].append(mem)
                    print(f"{case:<12} {core:<8} {run:<4} {sec:>10.3f} {mem:>10.1f}")
            py_min = min(totals["python"])
            ru_min = min(totals["rust"])
            py_mem = max(mems["python"])
            ru_mem = max(mems["rust"])
            print(
                f"  -> {case} ratio (rust/python): "
                f"time={ru_min / py_min:.3f}x ({ru_min:.3f}s vs {py_min:.3f}s), "
                f"mem={ru_mem / py_mem:.3f}x ({ru_mem:.1f}MB vs {py_mem:.1f}MB)"
            )


if __name__ == "__main__":
    main()
