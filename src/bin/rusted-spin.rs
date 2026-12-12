//
// Project : RustED (风荷)
// File    : src/bin/rusted-spin.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the low-energy levels and the spin correlations of a
//           Heisenberg chain or ring
//

//! The spin-1/2 Heisenberg chain or ring, with XXZ bonds and a field
//! along `S^z`: the lowest levels with their degeneracy and the gap, by
//! Lanczos in the sectors of `S^z`, and the correlations `<S_0 . S_r>`
//! of the ground level.
//!
//! `rusted-spin --help` lists the keys.

mod common;

use std::process::ExitCode;

use fir::complex::Complex;
use rusted::{BlockBasis, Charge, Elem, Expr, FactorId, Heisenberg, LanczosOpts, Sector, Term};

use rusted::{diagonalize_lowest, heisenberg_model};

use common::{Key, Kind, key, parse, usage};

/// The keys of the program.
const KEYS: &[Key] = &[
    key("lattice", Kind::Text, Some("chain"), "chain or ring"),
    key("sites", Kind::Int, Some("8"), "the spin-1/2 sites"),
    key("j", Kind::Float, Some("1.0"), "the exchange of a bond"),
    key(
        "delta",
        Kind::Float,
        Some("1.0"),
        "the anisotropy of a bond: 1 the isotropic chain, 0 the XX one",
    ),
    key("field", Kind::Float, Some("0.0"), "the field along S^z"),
    key(
        "levels",
        Kind::Int,
        Some("4"),
        "the lowest levels written, the ground one first",
    ),
    key(
        "states",
        Kind::Int,
        Some("16"),
        "the lowest eigenpairs taken from every sector of S^z",
    ),
    key(
        "degeneracy",
        Kind::Float,
        Some("1e-9"),
        "the relative distance of two energies of one level",
    ),
    key(
        "tol",
        Kind::Float,
        Some("1e-10"),
        "the residual of the Lanczos eigenpairs",
    ),
    key(
        "max-iter",
        Kind::Int,
        Some("400"),
        "the largest Krylov dimension",
    ),
];

/// The line about the program.
const ABOUT: &str = "The spin-1/2 Heisenberg chain or ring: the lowest levels with their degeneracy and the gap, by Lanczos in the sectors of S^z, and the correlations <S_0 . S_r> of the ground level.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted-spin: {message}");
            ExitCode::FAILURE
        }
    }
}

/// `S_i . S_j`, the isotropic coupling of the sites `i` and `j`.
fn dot(i: FactorId, j: FactorId) -> Expr {
    Expr::from_terms(vec![
        Term::new(Complex::ONE, vec![Elem::Sz(i), Elem::Sz(j)]),
        Term::new(Complex::from(0.5), vec![Elem::Splus(i), Elem::Sminus(j)]),
        Term::new(Complex::from(0.5), vec![Elem::Sminus(i), Elem::Splus(j)]),
    ])
}

/// The program on the command line.
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(settings) = parse(KEYS, &args)? else {
        print!("{}", usage("rusted-spin", KEYS, ABOUT));
        return Ok(());
    };
    let at_least = |name: &str, least: i64| -> Result<usize, String> {
        let found = settings.integer(name)?;
        if found < least {
            return Err(format!("--{name} is at least {least}, got {found}"));
        }
        Ok(found as usize)
    };
    let (sites, levels, states, max_iter) = (
        at_least("sites", 2)?,
        at_least("levels", 1)?,
        at_least("states", 1)?,
        at_least("max-iter", 1)?,
    );
    let (j, delta, field) = (
        settings.real("j")?,
        settings.real("delta")?,
        settings.real("field")?,
    );
    let (degeneracy, tol) = (settings.real("degeneracy")?, settings.real("tol")?);
    if degeneracy < 0.0 {
        return Err(format!("--degeneracy is not negative, got {degeneracy}"));
    }
    if tol <= 0.0 {
        return Err(format!("--tol is positive, got {tol}"));
    }
    // the message of an error of the library
    let message = |error: rusted::Error| error.to_string();
    let mut bonds: Vec<(usize, usize, f64, f64)> =
        (0..sites - 1).map(|i| (i, i + 1, j, delta)).collect();
    match settings.text("lattice")? {
        "chain" => {}
        "ring" => bonds.push((sites - 1, 0, j, delta)),
        other => {
            return Err(format!("--lattice is chain or ring, got {other:?}"));
        }
    }
    let model = heisenberg_model(&Heisenberg {
        sites: vec![1; sites],
        bonds,
        field,
    })
    .map_err(message)?;
    println!(
        "# rusted-spin: lattice {} sites {sites} j {j} delta {delta} field {field} levels {levels} states {states} degeneracy {degeneracy} tol {tol} max-iter {max_iter}",
        settings.text("lattice")?
    );
    println!("# level: index, energy, degeneracy, gap from the ground level");
    println!("# correlation: the distance r, <S_0 . S_r> of the ground level");
    // the sectors of twice `S^z`, from `-sites` to `sites`
    let blocks: Vec<BlockBasis> = (0..=sites)
        .map(|k| {
            Sector::new(&model.space, &[Charge::Sz(2 * k as isize - sites as isize)])
                .map(BlockBasis::Fock)
        })
        .collect::<Result<_, _>>()
        .map_err(message)?;
    let lowest = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &LanczosOpts {
            n_eigen: states,
            max_iter,
            tol,
            start: None,
            ..Default::default()
        },
    )
    .map_err(message)?;
    // the eigenvalues of every sector, ascending, the ones of one level
    // merged
    let mut energies: Vec<f64> = lowest
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    energies.sort_by(f64::total_cmp);
    let mut distinct: Vec<(f64, usize)> = Vec::new();
    for energy in energies {
        match distinct.last_mut() {
            Some((found, count)) if energy - *found <= degeneracy * (1.0 + energy.abs()) => {
                *count += 1;
            }
            _ => distinct.push((energy, 1)),
        }
    }
    for (k, (energy, count)) in distinct.iter().enumerate().take(levels) {
        println!(
            "level {k} {energy:.15e} {count} {:.15e}",
            energy - distinct[0].0
        );
    }
    // the correlations of the ground level, the site 0 with the site `r`
    let ground = lowest
        .ground_level(&model.hamiltonian, degeneracy)
        .map_err(message)?;
    for r in 0..sites {
        // `S . S = s (s + 1)` on the site itself
        let correlation = if r == 0 {
            0.75
        } else {
            lowest
                .expectation(&ground, &dot(FactorId::new(0), FactorId::new(r)))
                .map_err(message)?
                .re
        };
        println!("correlation {r} {correlation:.15e}");
    }
    Ok(())
}
