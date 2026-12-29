# omnireg benchmark suite

This suite measures omnireg's main claim: it fits regressions on data larger
than memory, at a small cost in speed. The headline `ooc` profile runs omnireg,
pyfixest and R fixest from the same parquet file under a sweep of hard memory
caps. It reports how much slower omnireg gets as the cap shrinks below the data
size, and the cap below which each baseline fails. The suite uses
deterministic workloads, isolated package processes, numerical parity checks,
and immutable run manifests. Benchmark outputs are written below `runs/` and
are ignored by Git.

Create the dedicated Python 3.11 benchmark environment. The install compiles the
core and needs [Rust](https://rustup.rs):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e . pyfixest matplotlib pyarrow
```

Compute nodes without internet or Rust can use the Linux wheel that the `release`
workflow builds: unpack it into the root of the source folder, so that
`omnireg/_core.abi3.so` lies next to the Python files.

## Profiles

| Profile | Purpose | Measurements |
| --- | --- | --- |
| `smoke` | Fast local pooled, FE, and IV coverage for HC1 and CRV1 | One cold fit |
| `standard` | 28 controlled scaling, width, compression, FE-cardinality, and threading scenarios | One cold fit and five steady fits |
| `fixest` | 19 scenarios from 100K to 10M rows: omnireg with its automatic engine vs R fixest, four threads | One cold fit and five steady fits |
| `ooc` | Headline out-of-core sweep: 100M rows, omnireg vs pyfixest vs R fixest under six memory caps | One cold fit |
| `ooc-smoke` | 1M-row plumbing check for `ooc` | One cold fit |
| `diagnostics` | omnireg MAP, cluster-score, and compression components | One cold measurement |

The standard profile is an in-memory speed comparison. It changes one
performance dimension at a time. Its scaling track covers 100K, 1M, and 10M
rows. Additional scenarios isolate 20-covariate width, compressible inputs,
low/high FE cardinality, and four-thread execution.

## Panel shapes

Track kind `panel` builds hard demeaning graphs. `nFE1` is units (workers), `nFE2` is
periods (firms), and `N` is derived from the shape. Regressors load on the FE effects.

| `fe_structure` | Extra field | Rows | Graph |
| --- | --- | --- | --- |
| `random_missing` | `missing` (share) | `round(units * periods * (1 - missing))` | near-balanced, MAP converges in ~6 sweeps |
| `staggered` | `window` W | `units * W` | each unit observed in W contiguous periods, slow MAP |
| `workfirm` | `movers` m | `units * 5` | two firm blocks joined by m movers |
| `staggered_3fe` | `window`, `nFE3` | `units * W` | staggered plus a random `fe3` with `nFE3` levels |

## Out-of-core profile

`ooc` holds 100M rows with 5 covariates, two FE columns, an endogenous
regressor and an instrument. That is 7.45 GiB in memory. Each scenario runs
under a SLURM memory cap (`memory_gb`) of 192, 32, 16, 8, 4 or 2 GB, which is
about 26x down to 0.27x the data size. The cap is the job's `--mem`, a hard
cgroup limit, so a package that needs more memory is killed and recorded as
`oom`. DuckDB gets 60% of the cap as `memory_limit`; the rest covers the Python
process.

Models: pooled HC1, two-way FE CRV1 and IV with two-way FE CRV1 on
low-cardinality FEs (1,000 x 100 groups); FE and IV on high-cardinality FEs
(1M x 200K groups).

- Each package's timer starts from the parquet file: pyfixest
  (`pd.read_parquet` + `feols`) and fixest (`arrow::read_parquet` + `feols`)
  include reading, and omnireg scans the file itself.
- Each dataset is generated once per run under `runs/<run_id>/data/` and
  copied to node-local scratch before the timer starts. omnireg's database
  and spill files live in that scratch directory, which is deleted afterwards.
- omnireg at every cap is checked against omnireg at the largest cap, and
  against each baseline that finished.
- `budget.csv` and the report give, per package and cap, the time,
  `ooc_penalty` (time over the package's own time at the largest cap) and
  `vs_best_baseline_unconstrained` (time over the fastest baseline at the
  largest cap). The plot shows time against cap / data size, with failures
  marked `x`.

fixest runs through `Rscript`. On sciCORE, R, fixest and arrow come from the
`R-bundle-CRAN` module. Export the module setup before `prepare`, `run` or
`submit`; the R child loads it, and the Python process does not:

```bash
export OMNIREG_BENCH_R_SETUP="source /etc/profile && ml purge && ml R-bundle-CRAN/2026.07-foss-2026.1"
```

Generate the datasets once on a compute node, then submit with the 1-day QOS
(scenarios allow 12 hours; the six caps form six resource buckets):

```bash
python benchmarks/bench.py prepare --profile ooc
python benchmarks/bench.py submit --profile ooc --run-id RUN_ID \
  --partition scicore --qos 1day --max-concurrent 6
```

Run `ooc-smoke` the same way first to check the R setup and the SLURM path.
Add `--begin 20:00` (any `sbatch --begin` time) to hold the jobs until then,
e.g. to run overnight.

## Commands

Run the local smoke profile:

```bash
python benchmarks/bench.py run --profile smoke
```

Submit resource-bucketed SLURM arrays:

```bash
python benchmarks/bench.py submit \
  --profile standard \
  --partition scicore \
  --max-concurrent 4
```

`submit` prints the run ID. Reusing it resumes a run and submits only scenarios
whose package result is absent or unsuccessful:

```bash
python benchmarks/bench.py submit --profile standard --run-id RUN_ID
```

Collect or regenerate a report independently:

```bash
python benchmarks/bench.py collect --run-id RUN_ID --report
python benchmarks/bench.py report --run-id RUN_ID
```

Use `--dry-run` with `submit` to inspect the generated `sbatch` commands.

## Compare two versions or two engines

`compare_versions.py` alternates fits of two or more versions or engines on one
node, with one process per fit. Different nodes vary by more than 10%, so separate
runs of the suite cannot show a small change in speed. Give each version its own
folder with its `omnireg` package:

```bash
python benchmarks/compare_versions.py gen high 10000000 DATA_DIR
python benchmarks/compare_versions.py run out.jsonl 8 3 DATA_DIR \
  old=OLD_FOLDER:duckdb,new=NEW_FOLDER:duckdb high:10000000:fe high:10000000:iv
python benchmarks/compare_versions.py report out.jsonl
```

This makes three pairs with 60% of 8 GB as DuckDB's limit. Set the job's own limit
with `sbatch --mem=8G`. The shapes and models are listed at the top of the script.

## Measurement contract

- Package imports, formula construction, and deterministic data generation are
  outside the fit timer. Data-generation time is reported separately.
- Before the timer starts, each Python package fits the model once on a
  2,000-row frame. This keeps pyfixest's one-off numba compilation (~40 s) out
  of the measurement, so "cold" means "first fit on this data".
- In memory-input tracks, omnireg and pyfixest receive the same pandas frame.
  In parquet tracks, every package starts from the same node-local file.
- Package workers run in isolated processes with the same thread environment.
  On SLURM, they run as independent `srun` steps on the same allocation.
- The standard profile reports steady-state median and interquartile range.
  Cold-start time remains available in the raw results.
- Peak process RSS (the Rscript child's for fixest) and SLURM accounting data
  are recorded when available. In memory-input tracks, RSS includes the
  generated input frame.
- Pooled/FE coefficients and standard errors use relative tolerances of `1e-6`
  and `1e-3`; IV uses `1e-3` and `1e-2`. Observation counts must match exactly.
  Invalid comparisons retain their timings but are excluded from speedups.

The IV generator is genuinely endogenous: treatment contains part of the
outcome disturbance and is identified by an independent strong instrument.
Balanced and sparse FE structures and continuous and compressible covariates
are represented by the profiles.

## Run layout

Each `runs/<run_id>/` directory contains:

- `run.json`: Git, Python, package, OS, and hardware provenance.
- `tasks.jsonl`: immutable expanded scenarios and resource assignments.
- `raw/<scenario>/<package>.json`: atomic package-level measurements.
- `results.csv` and `summary.csv`: normalized raw and aggregated results.
- `budget.csv`: per-cap times and penalties for memory-budget scenarios.
- `data/`: generated parquet datasets for parquet tracks (large; delete after
  the run).
- `report.html` and `report_assets/`: deterministic tables and plots.
- `logs/`: SLURM stdout/stderr.

Statuses distinguish missing or malformed output, Python exceptions, numerical
mismatches, convergence failures, timeouts, and OOM failures. Reports calculate
speedups only for complete numerically valid package pairs and use geometric
means for track-level summaries.

## SLURM behavior

Scenarios are grouped by CPU, memory, and time requirements. Defaults are 32 GB
and one hour through 1M rows, 64 GB and four hours at 10M rows, and 192 GB and
six hours at 100M rows. A scenario's `memory_gb` and `time_minutes` override
these defaults. Each package step gets the whole job memory (`srun --mem=0`).
The collection job uses an `afterany` dependency, so no coordinator job polls
the queue. Run-specific node-local scratch prevents DuckDB spill-file
collisions, and each worker deletes its scratch directory when it finishes.

The JSON files in `configs/` are the versioned workload definitions. Change or
add a profile rather than editing the runner for a new experiment.
