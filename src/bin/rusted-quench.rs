//
// Project : RustED (风荷)
// File    : src/bin/rusted-quench.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the expectation value of an operator after a quench of the
//           Hubbard atom or dimer
//

//! The Hubbard atom or dimer in thermal equilibrium at the inverse
//! temperature `beta`, quenched at `t = 0` from the interaction `u0` to
//! `u1`: `<O(t)>` of the double occupancy, of the particle number or of
//! the energy on a grid of times.
//!
//! `rusted-quench --help` lists the keys.

mod common;

use std::process::ExitCode;

use fir::complex::Complex;
use rusted::{BlockBasis, Charge, DiagOpts, Elem, Expr, FactorId, Model, RealTime, Sector, Term};

use rusted::{hubbard_atom, hubbard_dimer, uniform_grid};

use common::{Key, Kind, key, parse, usage};

/// The keys of the program.
const KEYS: &[Key] = &[
    key("model", Kind::Text, Some("dimer"), "atom or dimer"),
    key("t", Kind::Float, Some("0.5"), "the hopping of the dimer"),
    key(
        "u0",
        Kind::Float,
        Some("0.0"),
        "the interaction before the quench",
    ),
    key(
        "u1",
        Kind::Float,
        Some("1.0"),
        "the interaction after the quench",
    ),
    key("mu", Kind::Float, Some("0.0"), "the chemical potential"),
    key("beta", Kind::Float, Some("5.0"), "the inverse temperature"),
    key(
        "observable",
        Kind::Text,
        Some("double"),
        "double for the double occupancy, number for the particle number, energy for the Hamiltonian after the quench",
    ),
    key("t-max", Kind::Float, Some("10.0"), "the last time"),
    key(
        "n-t",
        Kind::Int,
        Some("101"),
        "the points of the time grid, from 0",
    ),
];

/// The line about the program.
const ABOUT: &str = "The Hubbard atom or dimer quenched from the interaction u0 to u1: <O(t)> of the double occupancy, the particle number or the energy on a grid of times, by the full spectrum.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted-quench: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The program on the command line.
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(settings) = parse(KEYS, &args)? else {
        print!("{}", usage("rusted-quench", KEYS, ABOUT));
        return Ok(());
    };
    let (t, u0, u1, mu, beta, t_max) = (
        settings.real("t")?,
        settings.real("u0")?,
        settings.real("u1")?,
        settings.real("mu")?,
        settings.real("beta")?,
        settings.real("t-max")?,
    );
    let n_t = settings.integer("n-t")?;
    if n_t < 2 {
        return Err(format!("--n-t is at least 2, got {n_t}"));
    }
    let n_t = n_t as usize;
    if beta <= 0.0 {
        return Err(format!("--beta is positive, got {beta}"));
    }
    if t_max <= 0.0 {
        return Err(format!("--t-max is positive, got {t_max}"));
    }
    // the message of an error of the library
    let message = |error: rusted::Error| error.to_string();
    // the model at the interaction `u`: the same before and after the quench
    let make = |u: f64| -> Result<Model, String> {
        match settings.text("model")? {
            "atom" => hubbard_atom(u, mu),
            "dimer" => hubbard_dimer(t, u, mu),
            other => return Err(format!("--model is atom or dimer, got {other:?}")),
        }
        .map_err(message)
    };
    let before = make(u0)?;
    let after = make(u1)?;
    // the observable: the modes `2 i + s` of the site `i`
    let sites = after.space.n_factors() / 2;
    let observable = match settings.text("observable")? {
        "double" => Expr::from_terms(
            (0..sites)
                .map(|i| {
                    Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Number(FactorId::new(2 * i)),
                            Elem::Number(FactorId::new(2 * i + 1)),
                        ],
                    )
                })
                .collect(),
        ),
        "number" => Expr::from_terms(
            (0..2 * sites)
                .map(|m| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(m))]))
                .collect(),
        ),
        "energy" => after.hamiltonian.clone(),
        other => {
            return Err(format!(
                "--observable is double, number or energy, got {other:?}"
            ));
        }
    };
    println!(
        "# rusted-quench: model {} t {t} u0 {u0} u1 {u1} mu {mu} beta {beta} observable {} t-max {t_max} n-t {n_t}",
        settings.text("model")?,
        settings.text("observable")?
    );
    println!("# expectation: time, the real and the imaginary part of <O(t)>");
    // the sectors of the particle number
    let blocks: Vec<BlockBasis> = (0..after.space.n_factors() + 1)
        .map(|k| Sector::new(&after.space, &[Charge::NFermion(k)]).map(BlockBasis::Fock))
        .collect::<Result<_, _>>()
        .map_err(message)?;
    let evolution = RealTime::quench_constant(
        &before.hamiltonian,
        &after.hamiltonian,
        &after.space,
        &blocks,
        beta,
        &DiagOpts::default(),
    )
    .map_err(message)?;
    let grid = uniform_grid(0.0, t_max, n_t).map_err(message)?;
    let values = evolution.expectation(&observable, &grid).map_err(message)?;
    for (&time, value) in grid.iter().zip(&values) {
        println!(
            "expectation {time:.15e} {:.15e} {:.15e}",
            value.re, value.im
        );
    }
    Ok(())
}
