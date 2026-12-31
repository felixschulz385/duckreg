import pytest

from omnireg.utils import resources as R
from omnireg.utils.resources import available_cpus, detect_memory_cap

GB, MB = R.GB, R.MB


def test_detect_cap_takes_the_smallest_limit(tmp_path):
    cg = tmp_path / "sys/fs/cgroup"
    cg.mkdir(parents=True)
    (cg / "memory.max").write_text(str(6 * GB))
    assert R.detect_memory_cap(str(tmp_path), env={}) == min(6 * GB, R.detect_memory_cap(str(tmp_path / "none"), env={}))
    assert R.detect_memory_cap(str(tmp_path), env={"SLURM_MEM_PER_NODE": "4096"}) == 4 * GB
    assert R.detect_memory_cap(str(tmp_path), env={"SLURM_MEM_PER_CPU": "1024", "SLURM_CPUS_PER_TASK": "2"}) == 2 * GB
    (cg / "memory.max").write_text("max")  # unlimited is ignored, not parsed as a cap
    assert R.detect_memory_cap(str(tmp_path), env={}) == R.detect_memory_cap(str(tmp_path / "none"), env={})


def test_small_fit_changes_nothing_when_cap_is_physical(tmp_path):
    phys = R.detect_memory_cap(str(tmp_path), env={})
    plan = R.plan_resources(100_000, 2, 6, cap=phys, env={}, candidates=[tmp_path])
    assert plan.mode == "memory" and plan.memory_limit is None and plan.db_name is None


def test_cluster_case_goes_to_a_file_with_free_disk_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_free", lambda p: 500 * GB)
    plan = R.plan_resources(100_000_000, 2, 6, cap=4 * GB, env={}, candidates=[tmp_path])
    assert plan.mode == "file" and plan.db_name.startswith(str(tmp_path)) and plan.temp_directory == plan.db_name + ".tmp"
    assert int(plan.memory_limit[:-2]) * MB <= 0.7 * 4 * GB
    assert int(plan.max_temp_directory_size[:-2]) * MB < 500 * GB  # free space minus the db and a reserve, never a fixed number


def test_no_disk_raises_before_any_query(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_free", lambda p: 1 * GB)
    with pytest.raises(R.InsufficientResourcesError, match="OMNIREG_SCRATCH"):
        R.plan_resources(100_000_000, 2, 6, cap=4 * GB, env={}, candidates=[tmp_path])
    assert not issubclass(R.InsufficientResourcesError, MemoryError)


def test_tiny_cap_raises():
    with pytest.raises(R.InsufficientResourcesError, match="--mem"):
        R.plan_resources(1000, 1, 2, cap=600 * MB, env={})


def test_user_settings_win(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_free", lambda p: 500 * GB)
    plan = R.plan_resources(100_000_000, 2, 6, user_memory_limit="3GB", user_threads=2, user_max_temp="10GB",
                            has_user_db=True, cap=8 * GB, env={}, candidates=[tmp_path])
    assert plan.memory_limit is None and plan.threads is None and plan.max_temp_directory_size is None
    assert plan.mode == "memory" and plan.db_name is None  # the caller's own db is kept


def test_pooled_ols_and_omnireg_scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_free", lambda p: 500 * GB)
    # Pooled OLS (n_fe=0) has a much smaller working set than MAP and stays in memory at 32 GB.
    pooled = R.plan_resources(100_000_000, 0, 7, cap=32 * GB, env={}, candidates=[tmp_path])
    pooled_16 = R.plan_resources(100_000_000, 0, 7, cap=16 * GB, env={}, candidates=[tmp_path])
    fe = R.plan_resources(100_000_000, 2, 7, cap=32 * GB, env={}, candidates=[tmp_path])
    assert pooled.working_set < fe.working_set
    assert pooled.mode == "memory" and pooled_16.mode == "file" and fe.mode == "file"
    # OMNIREG_SCRATCH takes priority over SLURM_TMPDIR.
    cands = R.scratch_candidates({"OMNIREG_SCRATCH": "/a", "SLURM_TMPDIR": "/b", "TMPDIR": "/c"})
    assert [p.as_posix() for p in cands[:3]] == ["/a", "/b", "/c"]


def test_small_disk_keeps_positive_max_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_free", lambda p: 1300 * MB)
    machine = R._machine  # without the memory that the test run itself uses
    monkeypatch.setattr(R, "_machine", lambda env, **known: machine(env, used=0, **known))
    plan = R.plan_resources(1_500_000, 2, 6, cap=int(1.3 * GB), env={}, candidates=[tmp_path])
    assert plan.mode == "file"
    assert plan.max_temp_directory_size != "0MB"
    assert int(plan.max_temp_directory_size[:-2]) > 0


@pytest.mark.parametrize("env", [
    {"SLURM_MEM_PER_NODE": "0"},
    {"SLURM_MEM_PER_CPU": "0", "SLURM_CPUS_PER_TASK": "4"},
])
def test_slurm_memory_zero_sets_no_cap(env, tmp_path):
    assert detect_memory_cap(str(tmp_path), env) == detect_memory_cap(str(tmp_path), {})


def test_available_cpus_respects_slurm():
    assert available_cpus({"SLURM_CPUS_PER_TASK": "1"}) == 1
    assert available_cpus({"SLURM_CPUS_PER_TASK": "100000"}) == available_cpus({})
