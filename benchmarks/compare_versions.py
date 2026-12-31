#!/usr/bin/env python3
"""Compare versions or engines of omnireg: alternating fits on one node, one process per fit.

compare_versions.py gen SHAPE ROWS DATA_DIR
compare_versions.py run OUT.jsonl MEMORY_GB PAIRS DATA_DIR ARMS CASE...
compare_versions.py report OUT.jsonl...

ARMS  LABEL=FOLDER:ENGINE,... where FOLDER holds that version's `omnireg` package. The first is the baseline.
CASE  SHAPE:ROWS:MODEL with a shape from SHAPES and a model from MODELS.

MEMORY_GB only sets DuckDB's limit (60% of it); the job's own limit has to be set in Slurm.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

X = " + ".join(f"x{i}" for i in range(1, 6))
SHAPES = {
    "low": lambda n: dict(fe_structure="balanced", nFE1=1000, nFE2=100),
    "high": lambda n: dict(fe_structure="balanced", nFE1=n // 100, nFE2=n // 500),
    "staggered": lambda n: dict(fe_structure="staggered", nFE1=n // 5, nFE2=40, window=5),
    "threeway": lambda n: dict(fe_structure="staggered_3fe", nFE1=n // 8, nFE2=40, nFE3=50, window=8),
}
MODELS = {
    "pooled": (f"y ~ D + {X}", "HC1"),
    "hc3": (f"y ~ D + {X}", "HC3"),
    "fe": (f"y ~ D + {X} | FE", {"CRV1": "fe1"}),
    "iv": (f"y ~ {X} | FE | (D ~ Z)", {"CRV1": "fe1"}),
    "med": ("y ~ D + via(x1, x2) | FE", {"CRV1": "fe1"}),
}


def gen(shape: str, rows: str, data_dir: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.benchlib import generate_parquet

    n = int(rows)
    case = dict(N=n, K=5, seed=20260714, data_regime="continuous", **SHAPES[shape](n))
    out = Path(data_dir) / f"{shape}-{n}.parquet"
    generate_parquet(case, out.with_suffix(".part"))
    out.with_suffix(".part").rename(out)


def one(folder: str, engine: str, file: str, shape: str, model: str, gb: str) -> None:
    sys.path[0] = folder  # in place of this script's folder
    import inspect
    import omnireg

    assert Path(omnireg.__file__).resolve().is_relative_to(Path(folder).resolve()), omnireg.__file__
    formula, vcov_arg = MODELS[model]
    formula = formula.replace("FE", "fe1 + fe2 + fe3" if shape == "threeway" else "fe1 + fe2")
    vcov_kw = "vcov" if "vcov" in inspect.signature(omnireg.ols).parameters else "se_method"
    cpu, wall = time.process_time(), time.perf_counter()
    m = omnireg.ols(formula, file, engine=engine, threads=4, resources="off",
                    memory_limit=f"{int(float(gb) * 0.6 * 1024)}MB", max_temp_directory_size="600GB",
                    **{vcov_kw: vcov_arg})
    if model == "med":
        d = m.mediation_results.effects.to_tidy_df()
        names = (d.effect_type + ":" + d.mediator).tolist()
        coef, se = dict(zip(names, map(float, d.estimate))), dict(zip(names, map(float, d.std_error)))
    else:
        coef, se = ({k: float(v) for k, v in s.items()} for s in (m.coef(), m.se()))
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
    print(json.dumps(dict(wall=wall, cpu=cpu, rss_gb=rss, n=int(m.n_obs), engine=m.resolved_engine,
                          method=getattr(m, "demean_method", None), coef=coef, se=se)))


def run(out: str, gb: str, pairs: str, data_dir: str, arms: str, *cases: str) -> int:
    parsed = [(label, *target.rsplit(":", 1)) for label, target in (arm.split("=", 1) for arm in arms.split(","))]
    failures = 0
    for spec in cases:
        shape, rows, model = spec.split(":")
        with tempfile.TemporaryDirectory(prefix="omnireg-") as work:  # on the node's own disk through TMPDIR
            file = shutil.copy(Path(data_dir) / f"{shape}-{rows}.parquet", work)
            for pair in range(int(pairs)):
                for label, folder, engine in parsed if pair % 2 == 0 else parsed[::-1]:
                    r = subprocess.run([sys.executable, os.path.abspath(__file__), "one", os.path.abspath(folder), engine, file, shape, model, gb],
                                       cwd=work, capture_output=True, text=True)
                    record = dict(case=spec, gb=float(gb), pair=pair, version=label, node=os.uname().nodename, rc=r.returncode)
                    record.update(json.loads(r.stdout.splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-800:]})
                    failures += r.returncode != 0
                    with open(out, "a") as fh:
                        fh.write(json.dumps(record) + "\n")
    return int(failures > 0)


def report(*files: str) -> None:
    groups: dict = defaultdict(lambda: defaultdict(dict))
    for path in files:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            groups[r["case"], r["gb"]][r["version"]][path, r["pair"]] = r
    print("| Case | GB | Version | Runs | Failed | Time (s) | Time ratio | Range | CPU ratio | Peak GB | Largest gap |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (case, gb), versions in groups.items():
        base = {k: r for k, r in next(iter(versions.values())).items() if r["rc"] == 0}
        for label, runs in versions.items():
            good = {k: r for k, r in runs.items() if r["rc"] == 0}
            shared = [(r, base[k]) for k, r in good.items() if k in base]
            row = [case, f"{gb:g}", label, len(runs), len(runs) - len(good)]
            row.append(f"{statistics.median(r['wall'] for r in good.values()):.2f}" if good else "")
            if shared:
                wall, cpu = ([a[f] / b[f] for a, b in shared] for f in ("wall", "cpu"))
                gap = max(abs(a[f][k] / v - 1) if v else abs(a[f][k]) for a, b in shared for f in ("coef", "se") for k, v in b[f].items())
                assert all(a["n"] == b["n"] for a, b in shared), f"{case}: different numbers of observations"
                row += [f"{statistics.median(wall):.2f}", f"{min(wall):.2f} to {max(wall):.2f}", f"{statistics.median(cpu):.2f}"]
            else:
                gap, row = None, row + ["", "", ""]
            row += [f"{max(r['rss_gb'] for r in good.values()):.2f}" if good else "", "" if gap is None else f"{gap:.0e}"]
            print("| " + " | ".join(map(str, row)) + " |")


if __name__ == "__main__":
    raise SystemExit({"gen": gen, "one": one, "run": run, "report": report}[sys.argv[1]](*sys.argv[2:]))
