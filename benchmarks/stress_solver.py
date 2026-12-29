"""Repeat a fit in memory with fixed effects and save the input if a run fails or differs.

    python benchmarks/stress_solver.py OUT_DIR --repeats 10000 --units 20000
"""

import argparse
import time
from pathlib import Path

import numpy as np

from benchlib import generate_data
from omnireg import ols


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=10_000)
    parser.add_argument("--units", type=int, default=20_000)
    parser.add_argument("--shape", choices=["staggered", "staggered_3fe"], default="staggered")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frame, *_ = generate_data(dict(
        K=5, seed=1, data_regime="continuous", fe_structure=args.shape, N=args.units * 5,
        nFE1=args.units, nFE2=100, window=5, nFE3=1000,
    ))
    effects = " + ".join(c for c in frame if c.startswith("fe"))
    before = frame.copy()

    reference, failures, start = None, 0, time.perf_counter()
    for i in range(args.repeats):
        try:
            out = ols(f"y ~ D + x1 + x2 + x3 + x4 + x5 | {effects}", frame, engine="memory").point_estimate
            if reference is None:
                reference = out
            gap = np.abs(out - reference).max()
            problem = None if gap <= 1e-8 else f"differs from the first run by {gap:.2e}"
        except (RuntimeError, ValueError) as error:
            problem = str(error)
        if problem:
            failures += 1
            frame.to_parquet(args.out / f"failure-{args.shape}-{args.units}-{i}.parquet")
            print(f"run {i}: {problem}; input changed in memory: {not frame.equals(before)}", flush=True)
    print(f"{args.shape}, {len(frame)} rows: {args.repeats} runs, {failures} failures, "
          f"{time.perf_counter() - start:.0f} s", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
