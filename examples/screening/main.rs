//
// Project : RustED (风荷)
// File    : examples/screening/main.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the exact signatures of the screening modes in time-resolved
//           X-ray absorption and scattering
//

//! The screening modes of a photo-doped cluster in time-resolved X-ray
//! absorption and scattering, by exact diagonalization: the single-site
//! benchmarks of `atomic`, then the clusters of `cluster`. The tables
//! are written to `examples/screening/data/` of the crate, with the
//! checks in `checks.tsv`, those of `--verify` in `checks_verify.tsv`; the
//! program fails when a check does not pass.
//!
//! Run it in release: `cargo run --release --example screening`; with
//! `--verify` only the convergence run of `cluster::verify` is made.
//! `--skip cluster/variant` leaves that variant out, for one the library
//! cannot take yet; the skipped variant is named on the output.

mod atomic;
mod cluster;
mod model;
mod spectra;
mod tables;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use crate::tables::Tables;

use crate::tables::{f, s};

/// The start of the run, the origin of the seconds of the checks.
static START: OnceLock<Instant> = OnceLock::new();

/// A check: a value that must not exceed its limit.
pub struct Check {
    /// The name of the check.
    pub name: String,

    /// The value of the check.
    pub value: f64,

    /// The limit of the value.
    pub limit: f64,

    /// The seconds passed since the start of the run when the check was made.
    pub seconds: f64,
}

impl Check {
    /// The check of the `value` against the `limit`.
    pub fn new(name: String, value: f64, limit: f64) -> Check {
        Check {
            name,
            value,
            limit,
            seconds: START.get_or_init(Instant::now).elapsed().as_secs_f64(),
        }
    }

    /// The value is finite and does not exceed the limit.
    pub fn passed(&self) -> bool {
        self.value.is_finite() && self.value <= self.limit
    }
}

/// The directory of the tables, `examples/screening/data` of the crate.
fn data() -> std::io::Result<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("screening")
        .join("data");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// The variants `--skip cluster/variant` leaves out, in the order of
/// the command line.
///
/// # Errors
/// Returns an error for a `--skip` without the name of a variant.
fn skipped() -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut skipped = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg != "--skip" {
            continue;
        }
        let name = args
            .next()
            .ok_or("--skip wants the name of a variant, cluster/variant")?;
        skipped.push(name);
    }
    Ok(skipped)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    START.get_or_init(Instant::now);
    let skip = skipped()?;
    let tables = Tables::new(&data()?)?;
    let (checks, table) = if std::env::args().any(|arg| arg == "--verify") {
        (cluster::verify(&tables)?, "checks_verify")
    } else {
        let mut checks = atomic::run(&tables)?;
        checks.extend(cluster::run(&tables, &skip)?);
        (checks, "checks")
    };
    report(&tables, &checks, table)?;
    if checks.iter().any(|check| !check.passed()) {
        return Err("a check failed".into());
    }
    Ok(())
}

/// Print the checks and write them to the table `name` with the seconds
/// passed since the start of the run.
fn report(tables: &Tables, checks: &[Check], name: &str) -> std::io::Result<()> {
    let mut table = tables.open(name, &["check", "value", "limit", "passed", "seconds"])?;
    for check in checks {
        println!(
            "{} {:10.3e} <= {:10.3e} {:8.1}s  {}",
            if check.passed() { "ok    " } else { "FAILED" },
            check.value,
            check.limit,
            check.seconds,
            check.name
        );
        table.row(&[
            s(&check.name),
            f(check.value),
            f(check.limit),
            s(if check.passed() { "yes" } else { "no" }),
            f(check.seconds),
        ])?;
    }
    Ok(())
}
