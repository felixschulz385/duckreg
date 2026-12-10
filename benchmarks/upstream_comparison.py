#!/usr/bin/env python3
"""Side-by-side comparison of this fork vs upstream py-econometrics/duckreg (v0.4.1) and pyfixest.

Covers the T8 outreach scenarios:
1. Pooled compressed OLS (HC1 parity + CRV1 analytic vs upstream cluster bootstrap)
2. Pooled OLS high-cardinality strata (O(k^2) vs upstream O(M^2) np.diag)
3. Pooled OLS large outcome offset (COUNT*VAR_POP stability vs upstream SUM(y^2) cancellation)
4. Balanced 2-way panel (fork Mundlak/demean + analytic CRV1 vs upstream DuckMundlak/DuckDoubleDemeaning)
5. Hard unbalanced FE panels (staggered, worker-firm, 3-way FE) where upstream is biased or unsupported
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _generate_scenarios(data_dir: Path, seed: int = 20260714) -> list[dict[str, Any]]:
    from benchmarks.benchlib import generate_data

    rng = np.random.default_rng(seed)
    scenarios: list[dict[str, Any]] = []

    def save_df(name: str, df: pd.DataFrame) -> Path:
        path = data_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path

    # 1 & 2: Pooled compressed OLS (N=1,000,000, K=5 binary covariates -> 32 strata, 200 clusters)
    n_pool = 1_000_000
    x_bin = rng.integers(0, 2, size=(n_pool, 5)).astype(np.float64)
    cluster = rng.integers(0, 200, size=n_pool, dtype=np.int64)
    cl_shock = rng.normal(0.0, 0.8, size=200)
    beta_pool = np.array([0.5, 0.75, 1.0, 1.25, 1.5])
    y_pool = 2.0 + x_bin @ beta_pool + cl_shock[cluster] + rng.normal(size=n_pool)
    pool_path = save_df(
        "pooled_compressed",
        pd.DataFrame({
            "y": y_pool,
            "cluster": cluster,
            **{f"x{i + 1}": x_bin[:, i] for i in range(5)},
        }),
    )
    scenarios.append({
        "scenario": "pooled_compressed_hc1",
        "parquet": str(pool_path),
        "N": n_pool,
        "formula": "y ~ x1 + x2 + x3 + x4 + x5",
        "target_coefs": ["x1", "x2", "x3", "x4", "x5"],
        "vcov": "HC1",
        "cluster": None,
        "reps": 3,
        "arms": ["pyfixest", "fork_numpy", "fork_duckdb", "upstream_hc1"],
    })
    scenarios.append({
        "scenario": "pooled_compressed_crv1",
        "parquet": str(pool_path),
        "N": n_pool,
        "formula": "y ~ x1 + x2 + x3 + x4 + x5",
        "target_coefs": ["x1", "x2", "x3", "x4", "x5"],
        "vcov": "CRV1",
        "cluster": "cluster",
        "reps": 3,
        "arms": ["pyfixest", "fork_numpy", "fork_duckdb", "upstream_boot100"],
    })

    # 3: High-cardinality strata HC1 (N=200,000, 15,000 strata -> upstream np.diag allocates 1.8 GB)
    n_hi = 200_000
    x1_hi = rng.integers(0, 100, size=n_hi).astype(np.float64)
    x2_hi = rng.integers(0, 150, size=n_hi).astype(np.float64)
    y_hi = 1.0 + 0.4 * x1_hi - 0.2 * x2_hi + rng.normal(size=n_hi)
    hi_path = save_df("pooled_high_strata", pd.DataFrame({"y": y_hi, "x1": x1_hi, "x2": x2_hi}))
    scenarios.append({
        "scenario": "pooled_high_strata_hc1",
        "parquet": str(hi_path),
        "N": n_hi,
        "formula": "y ~ x1 + x2",
        "target_coefs": ["x1", "x2"],
        "vcov": "HC1",
        "cluster": None,
        "reps": 3,
        "arms": ["pyfixest", "fork_numpy", "fork_duckdb", "upstream_hc1"],
    })

    # 4: Large outcome offset HC1 (N=100,000, y_shift=1e8 -> upstream SUM(y^2) cancels)
    n_off = 100_000
    x_off = rng.integers(0, 2, size=(n_off, 3)).astype(np.float64)
    y_off = 1e8 + 1.2 * x_off[:, 0] - 0.7 * x_off[:, 1] + 0.5 * x_off[:, 2] + rng.normal(size=n_off)
    off_path = save_df(
        "pooled_large_offset",
        pd.DataFrame({"y": y_off, "x1": x_off[:, 0], "x2": x_off[:, 1], "x3": x_off[:, 2]}),
    )
    scenarios.append({
        "scenario": "pooled_large_offset_hc1",
        "parquet": str(off_path),
        "N": n_off,
        "formula": "y ~ x1 + x2 + x3",
        "target_coefs": ["x1", "x2", "x3"],
        "vcov": "HC1",
        "cluster": None,
        "reps": 3,
        "arms": ["pyfixest", "fork_numpy", "fork_duckdb", "upstream_hc1"],
    })

    # 5: Balanced 2-way panel (N=200,000 = 1,000 units x 200 periods)
    n_u, n_t = 1_000, 200
    fe1_bal = np.repeat(np.arange(n_u, dtype=np.int64), n_t)
    fe2_bal = np.tile(np.arange(n_t, dtype=np.int64), n_u)
    u_eff = rng.normal(size=n_u)
    t_eff = rng.normal(size=n_t)
    # Correlated binary treatment so Mundlak / FE differ from pooled OLS and compress well
    p_treat = 1.0 / (1.0 + np.exp(-(0.5 * u_eff[fe1_bal] + 0.5 * t_eff[fe2_bal])))
    x1_bal = (rng.random(n_u * n_t) < p_treat).astype(np.float64)
    y_bal = 1.5 * x1_bal + u_eff[fe1_bal] + t_eff[fe2_bal] + rng.normal(size=n_u * n_t)
    bal_path = save_df(
        "fe_balanced_2way",
        pd.DataFrame({"y": y_bal, "x1": x1_bal, "fe1": fe1_bal, "fe2": fe2_bal}),
    )
    scenarios.append({
        "scenario": "fe_balanced_2way",
        "parquet": str(bal_path),
        "N": n_u * n_t,
        "formula": "y ~ x1 | fe1 + fe2",
        "target_coefs": ["x1"],
        "vcov": "CRV1",
        "cluster": "fe1",
        "reps": 3,
        "arms": [
            "pyfixest",
            "fork_mundlak",
            "fork_demean",
            "upstream_mundlak_boot100",
            "upstream_double_demean_boot100",
        ],
    })

    # 6: Staggered unbalanced 2-way FE (N=200,000, T=40, W=5)
    df_stag, _, _, _ = generate_data({
        "N": 200_000, "K": 1, "nFE1": 40_000, "nFE2": 40,
        "fe_structure": "staggered", "window": 5,
        "data_regime": "continuous", "seed": seed,
    })
    stag_path = save_df("fe_staggered", df_stag[["y", "x1", "fe1", "fe2"]])
    scenarios.append({
        "scenario": "fe_staggered",
        "parquet": str(stag_path),
        "N": len(df_stag),
        "formula": "y ~ x1 | fe1 + fe2",
        "target_coefs": ["x1"],
        "vcov": "CRV1",
        "cluster": "fe1",
        "reps": 3,
        "arms": [
            "pyfixest",
            "fork_demean",
            "fork_mundlak_reject",
            "upstream_mundlak_n0",
            "upstream_double_demean_n0",
        ],
    })

    # 7: Worker-firm mobility graph (N=200,000, movers=30)
    df_wf, _, _, _ = generate_data({
        "N": 200_000, "K": 1, "nFE1": 50_000, "nFE2": 5_000,
        "fe_structure": "workfirm", "movers": 30,
        "data_regime": "continuous", "seed": seed,
    })
    wf_path = save_df("fe_workfirm", df_wf[["y", "x1", "fe1", "fe2"]])
    scenarios.append({
        "scenario": "fe_workfirm",
        "parquet": str(wf_path),
        "N": len(df_wf),
        "formula": "y ~ x1 | fe1 + fe2",
        "target_coefs": ["x1"],
        "vcov": "CRV1",
        "cluster": "fe1",
        "reps": 3,
        "arms": [
            "pyfixest",
            "fork_demean",
            "upstream_mundlak_n0",
            "upstream_double_demean_n0",
        ],
    })

    # 8: 3-way FE (N=200,000, staggered_3fe)
    df_3fe, _, _, _ = generate_data({
        "N": 200_000, "K": 1, "nFE1": 25_000, "nFE2": 40, "nFE3": 200,
        "fe_structure": "staggered_3fe", "window": 8,
        "data_regime": "continuous", "seed": seed,
    })
    fe3_path = save_df("fe_3way", df_3fe[["y", "x1", "fe1", "fe2", "fe3"]])
    scenarios.append({
        "scenario": "fe_3way",
        "parquet": str(fe3_path),
        "N": len(df_3fe),
        "formula": "y ~ x1 | fe1 + fe2 + fe3",
        "target_coefs": ["x1"],
        "vcov": "CRV1",
        "cluster": "fe1",
        "reps": 3,
        "arms": ["pyfixest", "fork_demean"],
    })

    return scenarios


def _worker_fork(spec: dict[str, Any], arm: str) -> dict[str, Any]:
    from duckreg import duckreg

    se_method: Any = {"CRV1": spec["cluster"]} if spec["vcov"] == "CRV1" else spec["vcov"]
    kw: dict[str, Any] = {"se_method": se_method, "threads": 1}
    if arm == "fork_numpy":
        kw["fitter"] = "numpy"
    elif arm == "fork_duckdb":
        kw["fitter"] = "duckdb"
    elif arm == "fork_mundlak":
        kw["fe_method"] = "mundlak"
        kw["fitter"] = "duckdb"
    elif arm == "fork_mundlak_reject":
        kw["fe_method"] = "mundlak"
        try:
            duckreg(spec["formula"], data=spec["parquet"], **kw)
            return {"status": "unexpected_success", "error": "Expected ValueError on unbalanced panel"}
        except ValueError as exc:
            return {"status": "rejected_unbalanced", "error": str(exc), "peak_rss_mb": _peak_rss_mb()}
    elif arm == "fork_demean":
        kw["fe_method"] = "demean"

    # Warmup + measured reps
    times: list[float] = []
    last_mod = None
    for i in range(spec["reps"] + 1):
        t0 = time.perf_counter()
        last_mod = duckreg(spec["formula"], data=spec["parquet"], **kw)
        elapsed = time.perf_counter() - t0
        if i > 0:
            times.append(elapsed)

    coefs = last_mod.coef()
    ses = last_mod.se()
    return {
        "status": "success",
        "wall_seconds": float(np.median(times)),
        "peak_rss_mb": _peak_rss_mb(),
        "coefs": {c: float(coefs[c]) for c in spec["target_coefs"]},
        "ses": {c: float(ses[c]) for c in spec["target_coefs"]},
    }


def _worker_pyfixest(spec: dict[str, Any]) -> dict[str, Any]:
    import pyfixest as pf

    vcov: Any = {"CRV1": spec["cluster"]} if spec["vcov"] == "CRV1" else spec["vcov"]
    times: list[float] = []
    last_fit = None
    for i in range(spec["reps"] + 1):
        t0 = time.perf_counter()
        df = pd.read_parquet(spec["parquet"])
        last_fit = pf.feols(spec["formula"], data=df, vcov=vcov)
        elapsed = time.perf_counter() - t0
        if i > 0:
            times.append(elapsed)

    coefs = last_fit.coef()
    ses = last_fit.se()
    return {
        "status": "success",
        "wall_seconds": float(np.median(times)),
        "peak_rss_mb": _peak_rss_mb(),
        "coefs": {c: float(coefs[c]) for c in spec["target_coefs"]},
        "ses": {c: float(ses[c]) for c in spec["target_coefs"]},
    }


def _worker_upstream(spec: dict[str, Any], arm: str, upstream_dir: str) -> dict[str, Any]:
    sys.path.insert(0, upstream_dir)
    import duckdb
    from duckreg.estimators import DuckDoubleDemeaning, DuckMundlak, DuckRegression

    # Materialize parquet into a DuckDB file once (outside timed loop, fair to upstream)
    with tempfile.TemporaryDirectory(prefix="up_db_") as tmp:
        db_path = str(Path(tmp) / "data.duckdb")
        con = duckdb.connect(db_path)
        con.execute(f"CREATE TABLE data AS SELECT * FROM read_parquet('{spec['parquet']}')")
        con.close()

        reps = 1 if "boot100" in arm else spec["reps"]
        warmups = 0 if "boot100" in arm else 1
        times: list[float] = []
        est = None

        for i in range(warmups + reps):
            t0 = time.perf_counter()
            if arm == "upstream_hc1":
                est = DuckRegression(
                    db_name=db_path, table_name="data",
                    formula=spec["formula"], cluster_col="", seed=42, n_bootstraps=0,
                )
                est.prepare_data()
                est.compress_data()
                est.point_estimate = est.estimate()
                est.fit_vcov()
                est._close_connection()
            elif arm == "upstream_boot100":
                est = DuckRegression(
                    db_name=db_path, table_name="data",
                    formula=spec["formula"], cluster_col=spec["cluster"], seed=42, n_bootstraps=100,
                )
                est.fit()
            elif arm in {"upstream_mundlak_boot100", "upstream_mundlak_n0"}:
                n_boot = 100 if arm.endswith("boot100") else 0
                est = DuckMundlak(
                    db_name=db_path, table_name="data",
                    outcome_var="y", covariates=spec["target_coefs"],
                    unit_col="fe1", time_col="fe2",
                    cluster_col=spec["cluster"] if n_boot else None,
                    seed=42, n_bootstraps=n_boot,
                )
                est.fit()
            elif arm in {"upstream_double_demean_boot100", "upstream_double_demean_n0"}:
                n_boot = 100 if arm.endswith("boot100") else 0
                est = DuckDoubleDemeaning(
                    db_name=db_path, table_name="data",
                    outcome_var="y", treatment_var=spec["target_coefs"][0],
                    unit_col="fe1", time_col="fe2",
                    cluster_col=spec["cluster"] if n_boot else None,
                    seed=42, n_bootstraps=n_boot,
                )
                est.fit()
            else:
                raise ValueError(f"Unknown upstream arm: {arm}")
            elapsed = time.perf_counter() - t0
            if i >= warmups:
                times.append(elapsed)

        # Extract target coefficients (index 0 is intercept in all three upstream estimators)
        pe = np.asarray(est.point_estimate, dtype=float).ravel()
        coefs = {c: float(pe[idx + 1]) for idx, c in enumerate(spec["target_coefs"])}
        ses: dict[str, float] = {}
        if getattr(est, "vcov", None) is not None:
            diag = np.diag(np.asarray(est.vcov, dtype=float))
            se_vec = np.where(diag >= 0, np.sqrt(np.maximum(diag, 0.0)), np.nan)
            ses = {c: float(se_vec[idx + 1]) for idx, c in enumerate(spec["target_coefs"])}
            if np.any(diag < 0):
                return {
                    "status": "negative_variance",
                    "wall_seconds": float(np.median(times)),
                    "peak_rss_mb": _peak_rss_mb(),
                    "coefs": coefs,
                    "ses": ses,
                    "error": f"Negative diagonal in upstream vcov: min={float(diag.min()):.3e}",
                }

        return {
            "status": "success",
            "wall_seconds": float(np.median(times)),
            "peak_rss_mb": _peak_rss_mb(),
            "coefs": coefs,
            "ses": ses,
        }


def _export_upstream(ref: str, dest: Path) -> None:
    check = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "--quiet", ref],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            f"Upstream git ref {ref!r} not found locally. Fetch it first with:\n"
            "  git fetch https://github.com/py-econometrics/duckreg.git master:refs/remotes/upstream/master\n"
            "or pass --upstream-ref <ref>."
        )
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", ref],
        check=True,
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def _run_arm_subprocess(
    spec: dict[str, Any], arm: str, upstream_dir: Path, script_path: Path
) -> dict[str, Any]:
    payload = json.dumps(spec)
    if arm.startswith("fork_"):
        cmd = [sys.executable, str(script_path), "--worker", arm, "--spec", payload]
    elif arm == "pyfixest":
        cmd = [
            "uv", "run", "--no-project", "--with", "pyfixest", "--with", "pyarrow",
            "python", str(script_path), "--worker", arm, "--spec", payload,
        ]
    elif arm.startswith("upstream_"):
        cmd = [
            "uv", "run", "--no-project",
            "--with", "ibis-framework[duckdb]",
            "--with", "duckdb<2",
            "--with", "tqdm",
            "--with", "numpy",
            "--with", "pandas",
            "--with", "pyarrow",
            "python", str(script_path), "--worker", arm,
            "--spec", payload, "--upstream-dir", str(upstream_dir),
        ]
    else:
        raise ValueError(f"Unknown arm: {arm}")

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    return {
        "status": "error",
        "error": (proc.stderr or proc.stdout).strip()[-400:],
    }


def _max_rel_err(ref: dict[str, float], got: dict[str, float]) -> float | None:
    if not ref or not got:
        return None
    errs = []
    for k, rv in ref.items():
        if k not in got or got[k] is None or np.isnan(got[k]):
            return float("nan")
        errs.append(abs(got[k] - rv) / max(abs(rv), 1e-12))
    return float(max(errs)) if errs else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--spec", help=argparse.SUPPRESS)
    parser.add_argument("--upstream-dir", help=argparse.SUPPRESS)
    parser.add_argument("--upstream-ref", default="refs/remotes/upstream/master")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks/runs/upstream-v041")
    args = parser.parse_args()

    if args.worker:
        spec = json.loads(args.spec)
        try:
            if args.worker.startswith("fork_"):
                res = _worker_fork(spec, args.worker)
            elif args.worker == "pyfixest":
                res = _worker_pyfixest(spec)
            elif args.worker.startswith("upstream_"):
                res = _worker_upstream(spec, args.worker, args.upstream_dir)
            else:
                raise ValueError(args.worker)
        except Exception as exc:
            res = {
                "status": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "peak_rss_mb": _peak_rss_mb(),
            }
        print("RESULT_JSON:" + json.dumps(res))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="duckreg_upcmp_") as tmp:
        tmp_path = Path(tmp)
        upstream_dir = tmp_path / "upstream_v041"
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        _export_upstream(args.upstream_ref, upstream_dir)
        scenarios = _generate_scenarios(data_dir)

        for spec in scenarios:
            print(f"\n=== {spec['scenario']} (N={spec['N']:,}, {spec['formula']}, {spec['vcov']}) ===")
            ref_coefs: dict[str, float] = {}
            ref_ses: dict[str, float] = {}
            for arm in spec["arms"]:
                res = _run_arm_subprocess(spec, arm, upstream_dir, script_path)
                if arm == "pyfixest" and res.get("status") == "success":
                    ref_coefs = res.get("coefs", {})
                    ref_ses = res.get("ses", {})
                coef_err = _max_rel_err(ref_coefs, res.get("coefs", {}))
                se_err = _max_rel_err(ref_ses, res.get("ses", {}))
                row = {
                    "scenario": spec["scenario"],
                    "N": spec["N"],
                    "formula": spec["formula"],
                    "vcov": spec["vcov"],
                    "arm": arm,
                    "status": res.get("status"),
                    "wall_seconds": res.get("wall_seconds"),
                    "peak_rss_mb": res.get("peak_rss_mb"),
                    "max_coef_rel_err": coef_err,
                    "max_se_rel_err": se_err,
                    "coefs": json.dumps(res.get("coefs", {})),
                    "ses": json.dumps(res.get("ses", {})),
                    "error": res.get("error", ""),
                }
                rows.append(row)
                ws = f"{row['wall_seconds']:.3f}s" if row["wall_seconds"] is not None else "-"
                rss = f"{row['peak_rss_mb']:.0f}MB" if row["peak_rss_mb"] is not None else "-"
                ce = f"{coef_err:.2e}" if coef_err is not None else "-"
                se = f"{se_err:.2e}" if se_err is not None else "-"
                print(f"  {arm:32s} {str(row['status']):20s} {ws:>9s} {rss:>8s} coef_err={ce:>9s} se_err={se:>9s}")
                if row["error"]:
                    print(f"    note: {row['error'][:160]}")

    df_out = pd.DataFrame(rows)
    csv_path = args.out_dir / "results.csv"
    json_path = args.out_dir / "results.json"
    df_out.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved: {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
