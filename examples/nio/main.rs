//
// Project : RustED (风荷)
// File    : examples/nio/main.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the multiplet RIXS of NiO by exact diagonalization: the single
//           ion, then the two nickel sites of a bond
//

//! The multiplet RIXS of NiO with the full `3d` and `2p` shells, by exact
//! diagonalization: the single-ion model of the published spectra first,
//! then two nickel sites on a bond. The tables are written under
//! `examples/nio/data/` of the crate; the program fails when a check
//! does not pass. Without an argument, or with `--check-model`, the
//! checks of the single-ion model alone run and the checks go to
//! `checks.tsv`; with `--single-ion` its static spectra run as well and
//! the checks go to `checks_single_ion.tsv`; with `--exciton` the spectra
//! of the charge-transfer exciton run and the checks go to
//! `checks_exciton.tsv`. With `--pair` the two nickel sites of a bond
//! with one bridging ligand orbital are computed and the checks go to
//! `checks_pair.tsv`; with `--cluster` the single ion beside a second
//! nickel site on the bond, its sigma ligand orbital hopping to the
//! second site, and the checks go to `checks_cluster.tsv`. The options `--f2dd`, `--delta` and `--ten-dq`
//! replace a parameter of table S1 by a sensitivity value in eV, for
//! `--single-ion` and `--exciton` alone; the tables then go to a
//! directory named after the options under `data/`. Run it in release:
//! `cargo run --release --example nio -- --single-ion`.

mod adapted;
mod assignment;
mod checks;
mod cluster;
mod cluster_checks;
mod cluster_levels;
mod model;
mod pair;
mod pair_checks;
mod pair_spectra;
mod spectra;
mod tables;

use std::path::{Path, PathBuf};

use crate::model::Parameters;

use crate::tables::Tables;

use crate::checks::{report, start};

use crate::model::overridden;

/// The usage line.
const USAGE: &str = "usage: nio [--check-model | --single-ion | --exciton | --pair | --cluster] \
     [--f2dd <eV>] [--delta <eV>] [--ten-dq <eV>]";

/// The directory of the tables, `examples/nio/data` of the crate.
fn data() -> std::io::Result<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("nio")
        .join("data");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    start();
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let (mut p, mut names): (Parameters, Vec<String>) = (Parameters::merzoni(), Vec::new());
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} needs a value in eV: {USAGE}"))?;
        let number: f64 = value
            .parse()
            .map_err(|_| format!("{flag} needs a number in eV, found `{value}`"))?;
        let name = flag.trim_start_matches('-');
        p = overridden(&p, name, number)
            .ok_or_else(|| format!("unknown option `{flag}`: {USAGE}"))?;
        if !number.is_finite() || number <= 0.0 {
            return Err(format!("{flag} needs a positive number in eV, found `{value}`").into());
        }
        names.push(format!("{name}_{number}"));
    }
    if !names.is_empty() && mode != "--single-ion" && mode != "--exciton" {
        return Err(format!("the options need --single-ion or --exciton: {USAGE}").into());
    }
    let dir = match (names.is_empty(), mode == "--exciton") {
        (true, _) => data()?,
        (false, false) => data()?.join(names.join("_")),
        (false, true) => data()?.join(format!("exciton_{}", names.join("_"))),
    };
    let tables = Tables::new(&dir)?;
    let (checks, name) = if mode == "--single-ion" {
        (checks::single_ion(&tables, p)?, "checks_single_ion")
    } else if mode == "--exciton" {
        (checks::exciton(&tables, p)?, "checks_exciton")
    } else if mode == "--pair" {
        (pair_checks::pair(&tables)?, "checks_pair")
    } else if mode == "--cluster" {
        (cluster_checks::cluster(&tables)?, "checks_cluster")
    } else if mode.is_empty() || mode == "--check-model" {
        (checks::model(&tables)?, "checks")
    } else {
        return Err(format!("unknown mode `{mode}`: {USAGE}").into());
    };
    report(&tables, &checks, name)?;
    if checks.iter().any(|check| !check.passed()) {
        return Err("a check failed".into());
    }
    Ok(())
}
