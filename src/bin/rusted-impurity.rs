//
// Project : RustED (风荷)
// File    : src/bin/rusted-impurity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermodynamics and the single-particle Green's function
//           of a Hubbard or Kanamori atom or cluster
//

//! The Hubbard atom, dimer or chain, or the Kanamori atom, in thermal
//! equilibrium: the thermodynamic quantities, the occupations, the
//! Green's function `G(tau)` and `G(i omega)` and the spectral function
//! of every mode, one column per mode.
//!
//! `rusted-impurity --help` lists the keys.

mod common;

use std::process::ExitCode;

use fir::complex::Complex;
use rusted::{
    BlockBasis, Charge, DiagOpts, FactorId, KanamoriParams, LehmannOpts, Sector, ThermalState,
};

use rusted::{
    diagonalize, hubbard_atom, hubbard_chain, hubbard_dimer, iomega, kanamori_cluster,
    lehmann_single, uniform_grid,
};

use common::{Key, Kind, key, parse, usage};

/// The keys of the program.
const KEYS: &[Key] = &[
    key(
        "model",
        Kind::Text,
        Some("atom"),
        "atom, dimer, chain or kanamori",
    ),
    key(
        "u",
        Kind::Float,
        Some("4.0"),
        "the intra-orbital interaction",
    ),
    key(
        "t",
        Kind::Float,
        Some("0.5"),
        "the hopping of the dimer and the chain",
    ),
    key("mu", Kind::Float, Some("2.0"), "the chemical potential"),
    key("sites", Kind::Int, Some("3"), "the sites of the chain"),
    key(
        "orbitals",
        Kind::Int,
        Some("3"),
        "the orbitals of the Kanamori atom",
    ),
    key(
        "up",
        Kind::Float,
        Some("3.0"),
        "the inter-orbital interaction of the Kanamori atom",
    ),
    key(
        "j",
        Kind::Float,
        Some("0.6"),
        "the Hund coupling of the Kanamori atom",
    ),
    key("beta", Kind::Float, Some("10.0"), "the inverse temperature"),
    key(
        "n-tau",
        Kind::Int,
        Some("21"),
        "the points of G(tau), from 0 to beta",
    ),
    key(
        "n-iw",
        Kind::Int,
        Some("32"),
        "the Matsubara points of G(i omega), from 0",
    ),
    key(
        "omega-min",
        Kind::Float,
        Some("-6.0"),
        "the first frequency of the spectral function",
    ),
    key(
        "omega-max",
        Kind::Float,
        Some("6.0"),
        "the last frequency of the spectral function",
    ),
    key(
        "n-omega",
        Kind::Int,
        Some("121"),
        "the points of the spectral function",
    ),
    key(
        "eta",
        Kind::Float,
        Some("0.1"),
        "the broadening of the retarded Green's function",
    ),
];

/// The line about the program.
const ABOUT: &str = "The Hubbard atom, dimer or chain, or the Kanamori atom: the thermodynamic quantities, the occupations, G(tau), G(i omega) and the spectral function of every mode, by the full spectrum.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted-impurity: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The numbers in a fixed format, one text per number.
fn row(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.15e}"))
        .collect::<Vec<String>>()
        .join(" ")
}

/// The numbers in a fixed format, the real and the imaginary part of
/// every one.
fn complex_row(values: &[Complex]) -> String {
    values
        .iter()
        .flat_map(|z| [format!("{:.15e}", z.re), format!("{:.15e}", z.im)])
        .collect::<Vec<String>>()
        .join(" ")
}

/// The program on the command line.
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(settings) = parse(KEYS, &args)? else {
        print!("{}", usage("rusted-impurity", KEYS, ABOUT));
        return Ok(());
    };
    let (u, t, mu, beta) = (
        settings.real("u")?,
        settings.real("t")?,
        settings.real("mu")?,
        settings.real("beta")?,
    );
    let at_least = |name: &str, least: i64| -> Result<usize, String> {
        let found = settings.integer(name)?;
        if found < least {
            return Err(format!("--{name} is at least {least}, got {found}"));
        }
        Ok(found as usize)
    };
    let (sites, orbitals) = (at_least("sites", 1)?, at_least("orbitals", 1)?);
    let (n_tau, n_iw, n_omega) = (
        at_least("n-tau", 2)?,
        at_least("n-iw", 1)?,
        at_least("n-omega", 2)?,
    );
    let (omega_min, omega_max, eta) = (
        settings.real("omega-min")?,
        settings.real("omega-max")?,
        settings.real("eta")?,
    );
    if beta <= 0.0 {
        return Err(format!("--beta is positive, got {beta}"));
    }
    if eta <= 0.0 {
        return Err(format!("--eta is positive, got {eta}"));
    }
    if omega_max <= omega_min {
        return Err(format!(
            "--omega-max is above --omega-min, got {omega_max} and {omega_min}"
        ));
    }
    // the message of an error of the library
    let message = |error: rusted::Error| error.to_string();
    let model = match settings.text("model")? {
        "atom" => hubbard_atom(u, mu),
        "dimer" => hubbard_dimer(t, u, mu),
        "chain" => hubbard_chain(sites, t, u, mu),
        "kanamori" => kanamori_cluster(&KanamoriParams {
            mu,
            ..KanamoriParams::uniform(orbitals, u, settings.real("up")?, settings.real("j")?)
        }),
        other => {
            return Err(format!(
                "--model is atom, dimer, chain or kanamori, got {other:?}"
            ));
        }
    }
    .map_err(message)?;
    println!(
        "# rusted-impurity: model {} u {u} t {t} mu {mu} beta {beta}",
        settings.text("model")?
    );
    println!("# occupation: per mode");
    println!("# g_tau: tau, then G(tau) per mode");
    println!(
        "# g_iw: Matsubara index, frequency, then the real and the imaginary part of G(i omega) per mode"
    );
    println!("# a_omega: frequency, then the spectral function per mode");
    // the thermal state on the sectors of the particle number
    let modes: Vec<FactorId> = (0..model.space.n_factors()).map(FactorId::new).collect();
    let blocks: Vec<BlockBasis> = (0..=modes.len())
        .map(|k| Sector::new(&model.space, &[Charge::NFermion(k)]).map(BlockBasis::Fock))
        .collect::<Result<_, _>>()
        .map_err(message)?;
    let dense = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts::default(),
    )
    .map_err(message)?;
    let state = ThermalState::new(dense, beta).map_err(message)?;
    println!("energy {:.15e}", state.energy());
    println!("free {:.15e}", state.free_energy().map_err(message)?);
    println!("entropy {:.15e}", state.entropy());
    println!("heat {:.15e}", state.heat_capacity());
    println!("ln-partition {:.15e}", state.ln_partition_function());
    let occupations: Result<Vec<f64>, _> = modes.iter().map(|&mode| state.n(mode)).collect();
    println!("occupation {}", row(&occupations.map_err(message)?));
    // a column per mode
    let opts = LehmannOpts {
        channels: modes.iter().map(|&mode| (mode, mode)).collect(),
        ..LehmannOpts::default()
    };
    let lehmann = lehmann_single(&state, opts.clone()).map_err(message)?;
    let taus = uniform_grid(0.0, beta, n_tau).map_err(message)?;
    let omega = uniform_grid(omega_min, omega_max, n_omega).map_err(message)?;
    let ns: Vec<i64> = (0..n_iw).map(|n| n as i64).collect();
    let mut in_time: Vec<Vec<f64>> = Vec::with_capacity(modes.len());
    let mut on_matsubara: Vec<Vec<Complex>> = Vec::with_capacity(modes.len());
    let mut spectral: Vec<Vec<f64>> = Vec::with_capacity(modes.len());
    for a in 0..modes.len() {
        in_time.push(
            lehmann
                .tau(a, a, &taus)
                .map_err(message)?
                .iter()
                .map(|z| z.re)
                .collect(),
        );
        let list = lehmann.term_list(a, a, &opts).map_err(message)?;
        on_matsubara.push(list.iomega(&ns));
        spectral.push(list.spectral_function(&omega, eta).map_err(message)?);
    }
    for (k, &tau) in taus.iter().enumerate() {
        let values: Vec<f64> = in_time.iter().map(|column| column[k]).collect();
        println!("g_tau {tau:.15e} {}", row(&values));
    }
    for n in 0..n_iw {
        let values: Vec<Complex> = on_matsubara.iter().map(|column| column[n]).collect();
        println!(
            "g_iw {n} {:.15e} {}",
            iomega(beta, n as i64),
            complex_row(&values)
        );
    }
    for (k, &w) in omega.iter().enumerate() {
        let values: Vec<f64> = spectral.iter().map(|column| column[k]).collect();
        println!("a_omega {w:.15e} {}", row(&values));
    }
    Ok(())
}
