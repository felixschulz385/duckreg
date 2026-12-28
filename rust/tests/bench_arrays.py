import gc
import json
import statistics
import sys
import time

import numpy as np
import pandas as pd

import omnireg._core as omnireg_core
from test_trial import python_core
from omnireg import ols
from omnireg.core.spec import from_formula, to_json
from omnireg.core.vcov import VcovSpec
from omnireg.utils.formula_parser import FormulaParser


def _build_spec_json(formula: str, se_method) -> str:
    parsed = FormulaParser().parse(formula)
    vs = VcovSpec.build(
        se_method=se_method,
        has_fixef=bool(parsed.get_fe_names()),
        is_iv=False,
    )
    spec = from_formula(
        parsed,
        vcov=vs.vcov_detail,
        clusters=tuple(vs.cluster_vars or ()),
    )
    return to_json(spec)


def _make_cases(n: int) -> list[tuple[str, pd.DataFrame, dict, str, object]]:
    rng = np.random.default_rng(42)
    x = [rng.normal(size=n) for _ in range(5)]
    noise = rng.normal(scale=0.5, size=n)

    base_cols = {f"x{i + 1}": x[i] for i in range(5)}
    y_base = 1.0 + sum((i + 1) * 0.3 * x[i] for i in range(5)) + noise

    # 1. Pooled HC1
    c_pooled = {**base_cols, "y": y_base}
    df_pooled = pd.DataFrame(c_pooled, copy=False)

    # 2. Clustered (1,000 clusters)
    g = rng.integers(0, 1_000, size=n, dtype=np.int64)
    c_clust = {**base_cols, "g": g, "y": y_base + 0.1 * (g % 17)}
    df_clust = pd.DataFrame(c_clust, copy=False)

    # 3. One FE (10,000 levels)
    fe_10k = rng.integers(0, 10_000, size=n, dtype=np.int64)
    c_one = {**base_cols, "fe1": fe_10k, "y": y_base + 0.2 * (fe_10k % 23)}
    df_one = pd.DataFrame(c_one, copy=False)

    # 4. Two FEs (100,000 x 1,000 levels)
    fe_100k = np.arange(n, dtype=np.int64) % 100_000
    fe_1k = (fe_100k % 1_000).copy()
    movers = rng.random(n) < 0.15
    fe_1k[movers] = rng.integers(0, 1_000, size=int(movers.sum()), dtype=np.int64)
    c_two = {
        **base_cols,
        "fe1": fe_100k,
        "fe2": fe_1k,
        "y": y_base + 0.2 * (fe_100k % 29) - 0.1 * (fe_1k % 19),
    }
    df_two = pd.DataFrame(c_two, copy=False)

    # 5. Five discrete regressors with four values each
    d = [rng.integers(0, 4, size=n).astype(np.float64) for _ in range(5)]
    c_disc = {f"x{i + 1}": d[i] for i in range(5)}
    c_disc["y"] = 1.0 + sum((i + 1) * 0.4 * d[i] for i in range(5)) + noise
    df_disc = pd.DataFrame(c_disc, copy=False)

    f_ols = "y ~ x1 + x2 + x3 + x4 + x5"
    return [
        ("pooled_hc1", df_pooled, c_pooled, f_ols, "HC1"),
        ("clustered", df_clust, c_clust, f_ols, {"CRV1": "g"}),
        ("one_fe_10k", df_one, c_one, f"{f_ols} | fe1", "HC1"),
        ("two_fe_100k_1k", df_two, c_two, f"{f_ols} | fe1 + fe2", "HC1"),
        ("discrete_4vals", df_disc, c_disc, f_ols, "HC1"),
    ]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    cases = _make_cases(n)
    print(f"Benchmarking N={n:,} (median of 3 alternating runs)")
    print(f"{'Case':<18} {'NumPy (s)':>10} {'Rust (s)':>10} {'Rust/NumPy':>12}")
    print("-" * 54)

    for name, df, cols, formula, se in cases:
        spec_json = _build_spec_json(formula, se)
        times = {"numpy": [], "rust": []}
        for _ in range(3):
            gc.collect()
            t0 = time.perf_counter()
            with python_core():
                res = ols(formula, data=df, se_method=se, engine="numpy")
            times["numpy"].append(time.perf_counter() - t0)
            _ = res.n_obs

            gc.collect()
            t0 = time.perf_counter()
            out = json.loads(omnireg_core.fit_arrays(cols, spec_json))
            times["rust"].append(time.perf_counter() - t0)
            _ = out["n_obs"]

        py_med = statistics.median(times["numpy"])
        ru_med = statistics.median(times["rust"])
        print(f"{name:<18} {py_med:>10.3f} {ru_med:>10.3f} {ru_med / py_med:>11.3f}x")


if __name__ == "__main__":
    main()
