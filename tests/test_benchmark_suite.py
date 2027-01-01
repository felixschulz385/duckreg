import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

if sys.version_info < (3, 10):
    pytest.skip("The benchmark environment requires Python 3.11", allow_module_level=True)

pytest.importorskip("resource", reason="the benchmark suite needs Linux or macOS")

from benchmarks import benchlib


def _case(**overrides):
    case = {
        "track": "test",
        "model": "pooled",
        "N": 1000,
        "K": 2,
        "nFE1": 20,
        "nFE2": 5,
        "fe_structure": "balanced",
        "data_regime": "continuous",
        "input_mode": "memory",
        "vcov": "HC1",
        "threads": 1,
        "seed": 7,
        "packages": ["omnireg", "pyfixest"],
        "warmups": 0,
        "repetitions": 1,
    }
    case.update(overrides)
    return case


def _success_result(case, package):
    return {
        "schema_version": 1,
        "scenario_id": case["scenario_id"],
        "package": package,
        "status": "success",
        "case": case,
        "measurements": [{"phase": "cold", "iteration": 0,
                          "wall_seconds": 1.0, "cpu_seconds": 0.9}],
        "coefficients": {"x1": 1.0},
        "standard_errors": {"x1": 0.1},
        "nobs": case["N"],
        "data_digest": "same-data",
    }


def test_shipped_profile_sizes_and_unique_ids():
    expected = {"ci": 3, "smoke": 6, "standard": 28, "ooc": 30, "ooc-smoke": 6,
                "diagnostics": 3, "v07-additions": 33}
    for name, count in expected.items():
        scenarios = benchlib.expand_profile(benchlib.load_profile(name))
        assert len(scenarios) == count
        assert len({case["scenario_id"] for case in scenarios}) == count


def test_v07_additions_formulas_and_distinct_fitter_ids():
    scenarios = benchlib.expand_profile(benchlib.load_profile("v07-additions"))
    iv_nofe = next(c for c in scenarios if c["model"] == "iv_nofe" and c["vcov"] == "iid")
    assert benchlib.formulas(iv_nofe) == (
        "y ~ x1 + x2 + x3 + x4 + x5 | 0 | (D ~ Z)",
        "y ~ x1 + x2 + x3 + x4 + x5 | 0 | D ~ Z",
    )
    auto_cases = [c for c in scenarios if c["track"] == "auto_routing"]
    assert {c["fitter"] for c in auto_cases} == {"auto", "numpy"}
    # Existing profiles keep fitter unset so scenario_ids stay stable.
    assert "fitter" not in benchlib.expand_profile(benchlib.load_profile("standard-parquet"))[0]


def test_identity_includes_second_fe_dimension():
    profile = {
        "schema_version": 1,
        "seed": 7,
        "packages": ["omnireg", "pyfixest"],
        "tracks": [{
            "kind": "explicit",
            "scenarios": [_case(nFE2=5), _case(nFE2=6)],
        }],
    }
    scenarios = benchlib.expand_profile(profile)
    assert len(scenarios) == 2
    assert scenarios[0]["scenario_id"] != scenarios[1]["scenario_id"]


def test_generator_is_deterministic_and_iv_is_endogenous():
    first, truth, digest1, _ = benchlib.generate_data(_case(N=5000))
    second, _, digest2, _ = benchlib.generate_data(_case(N=5000))
    pd.testing.assert_frame_equal(first, second)
    assert digest1 == digest2
    assert truth["D"] == 1.5
    structural_component = first["D"] - 0.8 * first["Z"]
    ols_error_proxy = first["y"] - 1.5 * first["D"]
    assert np.corrcoef(structural_component, ols_error_proxy)[0, 1] > 0.1


def test_resource_buckets():
    assert benchlib.resources_for(_case(N=1_000_000)).memory_gb == 32
    assert benchlib.resources_for(_case(N=10_000_000)).memory_gb == 64
    stress = benchlib.resources_for(_case(N=100_000_000, threads=4))
    assert (stress.memory_gb, stress.time_minutes, stress.cpus) == (192, 360, 4)
    capped = benchlib.resources_for(_case(N=100_000_000, threads=4, memory_gb=2,
                                          time_minutes=720))
    assert (capped.memory_gb, capped.time_minutes) == (2, 720)


def test_ooc_profile_caps_job_memory_and_shares_datasets():
    scenarios = benchlib.expand_profile(benchlib.load_profile("ooc"))
    assert {case["memory_gb"] for case in scenarios} == {192, 32, 16, 8, 4, 2}
    assert all(case["resources"]["memory_gb"] == case["memory_gb"] for case in scenarios)
    assert all(case["input_mode"] == "parquet" for case in scenarios)
    datasets = {benchlib.stable_id({f: c[f] for f in benchlib.DATA_FIELDS}) for c in scenarios}
    assert len(datasets) == 2  # low- and high-cardinality FE data, reused across caps
    # Profiles without budgets keep their scenario IDs.
    assert "memory_gb" not in benchlib.expand_profile(benchlib.load_profile("smoke"))[0]


def test_fixest_requires_parquet_input():
    profile = {"schema_version": 1, "packages": ["omnireg", "fixest"],
               "tracks": [{"kind": "explicit", "scenarios": [_case(packages=["fixest"])]}]}
    with pytest.raises(ValueError, match="parquet"):
        benchlib.expand_profile(profile)


def test_budget_runs_are_checked_against_unconstrained_omnireg(tmp_path, monkeypatch):
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    (tmp_path / "run").mkdir()
    profile = {"schema_version": 1, "seed": 7, "packages": ["omnireg"],
               "tracks": [{"kind": "matrix", "N": [1000], "K": [2],
                           "memory_gb": [16, 4, 2]}]}
    cases = benchlib.expand_profile(profile)
    (tmp_path / "run" / "tasks.jsonl").write_text(
        "".join(json.dumps(case) + "\n" for case in cases))
    seconds = {16: 1.0, 4: 2.0, 2: 3.0}
    for case in cases:
        result = _success_result(case, "omnireg")
        result["measurements"][0]["wall_seconds"] = seconds[case["memory_gb"]]
        if case["memory_gb"] == 2:
            result["coefficients"] = {"x1": 1.5}
        benchlib.atomic_json(benchlib.result_path("run", case["scenario_id"], "omnireg"), result)

    frame = benchlib.collect_results("run")
    by_budget = frame.set_index("memory_gb")
    assert by_budget.loc[4, "validation_status"] == "valid"
    assert by_budget.loc[2, "status"] == "numerical_mismatch"
    assert "omnireg_unconstrained" in by_budget.loc[2, "validation_reason"]
    assert by_budget.loc[16, "validation_status"] == "not_applicable"

    budgets = benchlib.budget_table(frame).set_index("memory_gb")
    assert budgets.loc[4, "ooc_penalty"] == pytest.approx(2.0)
    assert np.isnan(budgets.loc[2, "seconds"])  # mismatched runs never count as fast


def test_atomic_result_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    case = _case(scenario_id="abc", resources={"memory_gb": 32, "time_minutes": 60, "cpus": 1},
                 resource_bucket="c1_m32_t60", schema_version=1)
    (root / "tasks.jsonl").write_text(json.dumps(case) + "\n")
    path = benchlib.result_path("run", "abc", "omnireg")
    benchlib.atomic_json(path, _success_result(case, "omnireg"))
    pending = benchlib.pending_scenarios("run")
    assert pending == [case]
    benchlib.atomic_json(
        benchlib.result_path("run", "abc", "pyfixest"),
        _success_result(case, "pyfixest"),
    )
    assert benchlib.pending_scenarios("run") == []


def test_comparison_detects_mismatch():
    left = {"case": {"model": "fe"}, "nobs": 10,
            "coefficients": {"x1": 1.0}, "standard_errors": {"x1": 0.1}}
    right = {"case": {"model": "fe"}, "nobs": 10,
             "coefficients": {"x1": 1.1}, "standard_errors": {"x1": 0.1}}
    result = benchlib._comparison(left, right)
    assert not result["valid"]
    assert result["reason"] == "numerical_mismatch"


def test_omnireg_result_adapter_supports_iv_result_nobs():
    class FakeResults:
        n_obs = 123

    class FakeIV:
        results = FakeResults()
        resolved_engine = "duckdb"

        def coef(self):
            return pd.Series({"D": 1.5})

        def se(self):
            return pd.Series({"D": 0.1})

    coefficients, standard_errors, nobs, _ = benchlib._extract_result("omnireg", FakeIV())
    assert coefficients == {"D": 1.5}
    assert standard_errors == {"D": 0.1}
    assert nobs == 123


def test_slurm_array_command_and_sacct_parser(tmp_path, monkeypatch):
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    cases = []
    for index in range(2):
        case = _case(
            scenario_id=f"case{index}",
            resources={"memory_gb": 32, "time_minutes": 60, "cpus": 1},
            resource_bucket="c1_m32_t60",
            schema_version=1,
        )
        cases.append(case)
    (root / "tasks.jsonl").write_text("".join(json.dumps(case) + "\n" for case in cases))
    command = benchlib.slurm_array_command("run", cases, 4, "scicore")
    assert "--array=0,1%4" in command
    assert "--mem=32G" in command
    assert "--begin=20:00" in benchlib.slurm_array_command("run", cases, 4, "scicore",
                                                           begin="20:00")
    rows = benchlib.parse_sacct("JobID|State|MaxRSS\n123|COMPLETED|\n123.batch|COMPLETED|10G\n")
    assert rows["123"]["MaxRSS"] == "10G"


def test_collection_reports_missing_and_malformed_results(tmp_path, monkeypatch):
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    case = _case(
        scenario_id="broken",
        resources={"memory_gb": 32, "time_minutes": 60, "cpus": 1},
        resource_bucket="c1_m32_t60",
        schema_version=1,
    )
    (root / "tasks.jsonl").write_text(json.dumps(case) + "\n")
    malformed = benchlib.result_path("run", "broken", "omnireg")
    malformed.parent.mkdir(parents=True)
    malformed.write_text("{not-json")
    frame = benchlib.collect_results("run")
    statuses = dict(zip(frame["package"], frame["status"]))
    assert statuses == {"omnireg": "parse_error", "pyfixest": "missing"}


def test_collection_uses_sacct_to_classify_missing_oom(tmp_path, monkeypatch):
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    case = _case(
        packages=["omnireg"],
        scenario_id="oom-case",
        resources={"memory_gb": 32, "time_minutes": 60, "cpus": 1},
        resource_bucket="c1_m32_t60",
        schema_version=1,
    )
    (root / "tasks.jsonl").write_text(json.dumps(case) + "\n")
    benchlib.atomic_json(root / "submissions.json", {
        "scenarios": {"oom-case": {"accounting_job_id": "123_0"}},
    })

    class Completed:
        returncode = 0
        stdout = "JobID|State|MaxRSS\n123_0|OUT_OF_MEMORY|\n123_0.batch|OUT_OF_MEMORY|31G\n"

    monkeypatch.setattr(benchlib.shutil, "which", lambda name: "/usr/bin/sacct")
    monkeypatch.setattr(benchlib.subprocess, "run", lambda *args, **kwargs: Completed())
    frame = benchlib.collect_results("run")
    assert frame.loc[0, "status"] == "oom"
    assert frame.loc[0, "slurm_max_rss"] == "31G"


@pytest.mark.parametrize("shape", [
    {"fe_structure": ["staggered_3fe"], "units": [3000], "periods": [40], "window": [8], "nFE3": 50},
    {"fe_structure": ["workfirm"], "units": [3000], "periods": [40], "movers": [0]},
])
def test_reference_beta_matches_omnireg(tmp_path, shape):
    from omnireg import ols
    profile = {"schema_version": 1, "seed": 7, "packages": ["omnireg"],
               "tracks": [{"kind": "panel", "K": 2, "models": ["fe"], "vcovs": ["CRV1"],
                           "base": {"input_mode": "parquet"}, **shape}]}
    case = benchlib.expand_profile(profile)[0]
    path = tmp_path / "d.parquet"
    benchlib.generate_parquet(case, path)
    reference = benchlib.reference_beta(path, case)["fe"]
    model = ols(benchlib.formulas(case)[0], pd.read_parquet(path),
                    vcov={"CRV1": "fe1"}, fe_method="demean")
    coef = model.coef()
    for name, value in reference.items():
        assert coef[name] == pytest.approx(value, abs=1e-9)


def test_timeout_keeps_finished_fits(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(benchlib, "RUNS_DIR", tmp_path)
    case = _case(scenario_id="abc", timeout_minutes=1, packages=["omnireg"],
                 resources={"memory_gb": 4, "time_minutes": 5, "cpus": 1})
    path = benchlib.result_path("run", "abc", "omnireg")

    def fake_run(command, **kwargs):
        record = _success_result(case, "omnireg")
        record["measurements"] = [{"phase": "cold", "iteration": i, "wall_seconds": 2.0 + i,
                                   "cpu_seconds": 1.0} for i in range(2)]
        benchlib.atomic_json(path, {**record, "status": "running"})
        raise subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(benchlib.subprocess, "run", fake_run)
    assert benchlib.execute_scenario("run", case) == 1
    saved = benchlib.load_json(path)
    assert saved["status"] == "timeout"
    assert [m["wall_seconds"] for m in saved["measurements"]] == [2.0, 3.0]


@pytest.mark.parametrize("name", ["map_numpy", "map_duckdb", "automatic_compression"])
def test_diagnostics_run(name):
    case = _case(model="diagnostic", diagnostic=name, vcov="none")
    assert benchlib._run_diagnostic(case, benchlib.generate_data(case)[0])["wall_seconds"] > 0


def test_compare_versions(tmp_path):
    root = Path(benchlib.__file__).resolve().parents[1]

    def call(*args):
        return subprocess.run([sys.executable, str(root / "benchmarks/compare_versions.py"), *map(str, args)],
                              check=True, capture_output=True, text=True).stdout

    call("gen", "threeway", 8000, tmp_path)
    out = tmp_path / "out.jsonl"
    call("run", out, 4, 1, tmp_path, f"a={root}:duckdb,b={root}:memory", *(f"threeway:8000:{m}" for m in ("hc3", "iv", "med")))  # each fit starts Python anew
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["engine"] for r in records] == ["duckdb", "memory"] * 3
    assert len(call("report", out).splitlines()) == 8
