//! Memory and disk plan of a fit in DuckDB: how much memory it may use, and whether its database is
//! a file. The caller opens the connection.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::fs;
use std::hash::BuildHasher;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::host::{Error, Result};
use crate::memory::parse_bytes;

const MB: u64 = 1024 * 1024;
const GB: u64 = 1024 * MB;
// Calibrated with fits of 100M rows on sciCORE: two fixed effects peaked at 29 to 36 GiB, pooled OLS at 9 GiB.
const WORK_EFFECTS: f64 = 4.0;
const WORK_POOLED: f64 = 1.5;
/// The database stays in memory while the working set is at most this share of DuckDB's limit.
const MEMORY_SHARE: f64 = 0.55;
/// With less, DuckDB cannot run the fit.
const MIN_DUCKDB: u64 = 256 * MB;

/// What the caller knows about the machine and the user's settings.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    /// Installed memory in bytes.
    pub physical: u64,
    /// The variables of the environment that start with `SLURM_`.
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Where `/sys` is.
    #[serde(default = "default_root")]
    pub root: String,
    /// CPUs this process may use.
    #[serde(default)]
    pub cpus: Option<u64>,
    /// Memory the process already uses; read from `/proc` if missing.
    #[serde(default)]
    pub used: Option<u64>,
    /// Replaces the detected memory cap.
    #[serde(default)]
    pub cap: Option<u64>,
}

fn default_root() -> String {
    "/".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub machine: Machine,
    pub n_rows: u64,
    pub n_effects: u64,
    pub n_columns: u64,
    pub memory_limit: Option<String>,
    pub threads: Option<u64>,
    pub max_temp_directory_size: Option<String>,
    /// The user chose the database, so it is never replaced by a file.
    #[serde(default)]
    pub has_database: bool,
    /// Directories for a file, best first, with their free bytes; `None` if not known.
    pub scratch: Vec<(String, Option<u64>)>,
}

/// `None` leaves DuckDB's default or the user's setting.
#[derive(Serialize)]
pub struct Plan {
    pub mode: &'static str,
    pub memory_limit: Option<String>,
    pub threads: Option<u64>,
    pub db_name: Option<String>,
    pub temp_directory: Option<String>,
    pub max_temp_directory_size: Option<String>,
    pub cap: u64,
    pub working_set: u64,
    pub reason: String,
}

impl Machine {
    fn number(&self, name: &str) -> u64 {
        self.env.get(name).and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    }

    /// Smallest of the installed memory, the limit of the container and the memory of the Slurm job.
    pub fn memory_cap(&self) -> u64 {
        if let Some(cap) = self.cap {
            return cap;
        }
        let mut cap = self.physical;
        for file in ["sys/fs/cgroup/memory.max", "sys/fs/cgroup/memory/memory.limit_in_bytes"] {
            let text = fs::read_to_string(Path::new(&self.root).join(file)).unwrap_or_default();
            if let Ok(limit) = text.trim().parse::<u64>() {
                if limit > 0 && limit < 1 << 60 {
                    cap = cap.min(limit); // cgroup v1 reports about 2^63 for no limit
                }
            }
        }
        // a request of 0 means all memory of the node
        let per_cpu = self.number("SLURM_MEM_PER_CPU").saturating_mul(self.number("SLURM_CPUS_PER_TASK"));
        for mb in [self.number("SLURM_MEM_PER_NODE"), per_cpu] {
            if mb > 0 {
                cap = cap.min(mb.saturating_mul(MB));
            }
        }
        cap
    }

    fn memory_used(&self) -> u64 {
        self.used.unwrap_or_else(|| {
            // shortcut: 0 where there is no /proc (macOS, Windows); the reserve still covers the interpreter
            let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
            let kb = status.lines().find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix("kB")?.trim().parse().ok());
            kb.unwrap_or(0u64) * 1024
        })
    }

    pub fn threads(&self) -> u64 {
        let found = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
        match self.number("SLURM_CPUS_PER_TASK") {
            0 => self.cpus.unwrap_or(found).max(1),
            n => self.cpus.unwrap_or(found).clamp(1, n),
        }
    }
}

/// Bytes that the tables of a fit take: with fixed effects a copy of the rows, else only rows on
/// their way to the compressed table.
fn working_set(n_rows: u64, n_effects: u64, n_columns: u64) -> u64 {
    let (factor, bytes) = if n_effects == 0 {
        (WORK_POOLED, 8 + 8 * n_columns)
    } else {
        (WORK_EFFECTS, 8 + 12 * n_effects + 8 * n_columns)
    };
    (factor * n_rows as f64 * bytes as f64) as u64
}

pub fn plan(request: &PlanRequest) -> Result<Plan> {
    let cap = request.machine.memory_cap();
    let reserve = (512 * MB).max((0.15 * cap as f64) as u64);
    let duck = (0.7 * cap.saturating_sub(request.machine.memory_used()).saturating_sub(reserve) as f64) as u64;
    if duck < MIN_DUCKDB {
        return Err(Error::Message(format!(
            "Only {} MB left for DuckDB after reserving {} MB of the {} MB memory cap; need at least {} MB. \
             Raise the job memory (--mem).",
            duck / MB, reserve / MB, cap / MB, MIN_DUCKDB / MB
        )));
    }
    let work = working_set(request.n_rows, request.n_effects, request.n_columns);
    let limit = match &request.memory_limit {
        Some(text) => parse_bytes(text).ok_or_else(|| Error::Message(format!("cannot read the memory limit {text:?}")))? as u64,
        None => duck,
    };
    let need_file = work as f64 > MEMORY_SHARE * limit as f64 && !request.has_database;
    // DuckDB's default stays unless the memory is capped or a file is needed
    let set_limit = request.memory_limit.is_none() && (cap < request.machine.physical || need_file);
    let need_disk = if need_file { (1.5 * work as f64) as u64 } else { (1.1 * work.saturating_sub(limit) as f64) as u64 };

    let (mut db_name, mut temp_directory, mut max_temp) = (None, None, None);
    if need_disk > 0 {
        let found = request.scratch.iter().find(|(_, free)| free.is_none_or(|free| free >= need_disk));
        let Some((directory, free)) = found else {
            let tried: Vec<String> =
                request.scratch.iter().map(|(d, free)| format!("{d} ({} GB free)", free.unwrap_or(0) / GB)).collect();
            return Err(Error::Message(format!(
                "The fit needs about {} GB of scratch disk but no directory has it: {}. Set OMNIREG_SCRATCH, \
                 pass cache_dir or db_name, or reduce the data.",
                need_disk / GB, tried.join("; ")
            )));
        };
        let id = RandomState::new().hash_one((std::process::id(), Instant::now()));
        let base = Path::new(directory).join(format!("omnireg_{}_{id:016x}", std::process::id())).to_string_lossy().into_owned();
        if need_file {
            db_name = Some(format!("{base}.db"));
            temp_directory = Some(format!("{base}.db.tmp"));
        } else {
            temp_directory = Some(format!("{base}.tmp"));
        }
        if let (None, Some(free)) = (&request.max_temp_directory_size, *free) {
            let room = free - work.min(free / 4) - GB.min(free / 10);
            max_temp = Some(format!("{}MB", room / MB));
        }
    }
    let threads = request.threads.is_none().then(|| request.machine.threads().min(limit / (512 * MB)).max(1));
    let mode = if need_file { "file" } else { "memory" };
    Ok(Plan {
        mode,
        memory_limit: set_limit.then(|| format!("{}MB", duck / MB)),
        threads,
        db_name,
        temp_directory,
        max_temp_directory_size: max_temp,
        cap,
        working_set: work,
        reason: format!(
            "working set {} MB vs DuckDB limit {} MB (cap {} MB) -> {mode}",
            work / MB, limit / MB, cap / MB
        ),
    })
}
