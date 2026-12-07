//
// Project : RustED (风荷)
// File    : src/bin/rusted-dmft.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop for the Hubbard model on the
//           Bethe lattice at half filling
//

//! The single-band Hubbard model on the Bethe lattice at half filling:
//! the loop starts from the non-interacting Weiss field, solves the
//! impurity on a finite bath at every iteration and updates the Weiss
//! field to `t^2 G`, as `examples/bethe_dmft.rs` does. Every iteration
//! is written with its residual, then the occupations after the loop.
//!
//! `rusted-dmft --help` lists the keys.

mod common;

use std::process::ExitCode;

use rusted::{
    BathMethod, Complex, DmftOpts, Elem, Expr, Factor, FactorId, FullSpectrum, ImpurityInput,
    Matrix, SolverMode, Space, Spin,
};

use rusted::{bethe_delta, bethe_dmft, iomega, uniform_grid};

use common::{Key, Kind, key, parse, usage};

/// The keys of the program.
const KEYS: &[Key] = &[
    key("u", Kind::Float, Some("3.0"), "the Hubbard interaction"),
    key("t", Kind::Float, Some("1.0"), "the hopping of the lattice"),
    key("beta", Kind::Float, Some("20.0"), "the inverse temperature"),
    key(
        "n",
        Kind::Int,
        Some("64"),
        "the Matsubara points of the Weiss field",
    ),
    key("levels", Kind::Int, Some("3"), "the bath levels per spin"),
    key(
        "max-iter",
        Kind::Int,
        Some("60"),
        "the iterations of the loop at most",
    ),
    key(
        "tolerance",
        Kind::Float,
        Some("1e-8"),
        "the relative change of the Weiss field at convergence",
    ),
    key(
        "mixing",
        Kind::Float,
        Some("0.5"),
        "the weight of the new Weiss field in the update",
    ),
    key(
        "memory",
        Kind::Int,
        Some("0"),
        "the iterations the Broyden mixing remembers, none for 0",
    ),
];

/// The line about the program.
const ABOUT: &str = "The Hubbard model on the Bethe lattice at half filling: the dynamical mean-field loop with the full-spectrum impurity solver on a finite bath.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted-dmft: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The loop on the command line.
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(settings) = parse(KEYS, &args)? else {
        print!("{}", usage("rusted-dmft", KEYS, ABOUT));
        return Ok(());
    };
    let (u, t, beta) = (
        settings.real("u")?,
        settings.real("t")?,
        settings.real("beta")?,
    );
    let at_least = |name: &str, least: i64| -> Result<usize, String> {
        let found = settings.integer(name)?;
        if found < least {
            return Err(format!("--{name} is at least {least}, got {found}"));
        }
        Ok(found as usize)
    };
    let (n, levels, max_iter) = (
        at_least("n", 1)?,
        at_least("levels", 1)?,
        at_least("max-iter", 1)?,
    );
    let memory = at_least("memory", 0)?;
    let (tolerance, mixing) = (settings.real("tolerance")?, settings.real("mixing")?);
    // the impurity: one orbital of two spins, at half filling
    let mu = u / 2.0;
    let space = Space::new(vec![
        Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        },
        Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Down,
        },
    ])
    .map_err(|error| error.to_string())?;
    let ids = [FactorId::new(0), FactorId::new(1)];
    // the non-interacting Weiss field of the Bethe lattice
    let delta: Vec<Matrix> = (0..n)
        .map(|k| {
            let mut matrix = Matrix::zeros_shape(2, 2);
            let z = Complex::new(0.0, iomega(beta, k as i64));
            for a in 0..2 {
                matrix.set(a, a, bethe_delta(z, mu, t));
            }
            matrix
        })
        .collect();
    let grid = uniform_grid(-2.0 * t, 2.0 * t, levels).map_err(|error| error.to_string())?;
    let h_int = Expr::new(
        Complex::from(u),
        vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
    );
    let input = ImpurityInput {
        omega: &[],
        eta: 0.0,
        bath: BathMethod::Grid,
        space: &space,
        modes: &ids,
        delta_iw: &delta,
        delta_tau: &[],
        taus: &[],
        grid: &grid,
        beta,
        mu,
        h_int,
        mode: SolverMode::Spectrum,
        ensemble: &[],
    };
    let opts = DmftOpts {
        max_iter,
        tolerance,
        mixing,
        memory,
    };
    let history = bethe_dmft(&input, t, &FullSpectrum, &opts).map_err(|error| error.to_string())?;
    println!(
        "# rusted-dmft: u {u} t {t} beta {beta} n {n} levels {levels} max-iter {max_iter} tolerance {tolerance} mixing {mixing} memory {memory}"
    );
    println!("# iteration: index, residual of the Weiss field, residual of the bath, occupations");
    println!("# occupation: the occupations after the loop");
    for (k, step) in history.steps.iter().enumerate() {
        let occupations: Vec<String> = step
            .occupations
            .iter()
            .map(|value| format!("{value:.15e}"))
            .collect();
        println!(
            "iteration {k} {:.15e} {:.15e} {}",
            step.residual,
            step.bath,
            occupations.join(" ")
        );
    }
    println!("converged {}", history.converged);
    println!("iterations {}", history.steps.len());
    if let Some(last) = history.steps.last() {
        let occupations: Vec<String> = last
            .occupations
            .iter()
            .map(|value| format!("{value:.15e}"))
            .collect();
        println!("occupation {}", occupations.join(" "));
    }
    Ok(())
}
