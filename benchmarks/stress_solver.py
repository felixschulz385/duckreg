"""Repeat the in-memory fixed-effects solve and save the input if a run fails or differs.

    python benchmarks/stress_solver.py OUT_DIR --repeats 10000 --units 20000
"""

import argparse
import time
from pathlib import Path

import numpy as np

from benchlib import generate_data
from duckreg.core.transformers.two_way_solve import demean_reduced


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
    codes = [np.unique(frame[c], return_inverse=True)[1].astype(np.int32) for c in frame if c.startswith("fe")]
    values = frame[["y", "D", "x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
    inputs = [a.copy() for a in (values, *codes)]

    reference, failures, start = None, 0, time.perf_counter()
    for i in range(args.repeats):
        try:
            out = demean_reduced(codes, values, exact=True)
            if reference is None:
                reference = out
            gap = np.abs(out - reference).max()
            problem = None if gap <= 1e-8 else f"differs from the first run by {gap:.2e}"
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            problem = str(error)
        if problem:
            failures += 1
            changed = [not np.array_equal(a, b) for a, b in zip((values, *codes), inputs)]
            np.savez(args.out / f"failure-{args.shape}-{args.units}-{i}.npz", values=values,
                     **{f"code{j}": c for j, c in enumerate(codes)})
            print(f"run {i}: {problem}; inputs changed in memory: {changed}", flush=True)
    print(f"{args.shape}, {len(values)} rows: {args.repeats} runs, {failures} failures, "
          f"{time.perf_counter() - start:.0f} s", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
