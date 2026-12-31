//
// Project : RustED (风荷)
// File    : src/cli/impurity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermodynamics and the single-particle Green's function
//           of a Hubbard or Kanamori atom or cluster, or of an impurity
//           with its bath and its phonon
//

//! The Hubbard atom, dimer or chain, the Kanamori atom, or an impurity
//! with bath levels and a phonon (`--model impurity`), in thermal
//! equilibrium: the thermodynamic quantities, the occupations, the
//! Green's function `G(tau)` and `G(i omega)` and the spectral function
//! of every fermionic mode, one column per mode, and the number of the
//! phonon.
//!
//! `rusted impurity --help` lists the keys.

use fir::complex::Complex;

use fir::math::{iomega, linspace};

use crate::cli::{Key, Kind, Settings};
use rusted::blocks::BlockBasis;
use rusted::diagonalization::DiagonalizationOpts;
use rusted::greens::LehmannOpts;
use rusted::hilbert::{Charge, Factor, FactorId, Sector};
use rusted::models::{BathLevel, Kanamori, LocalHamiltonian, Model, PhononCoupling, PhononSpec};
use rusted::operators::{Elem, Expr};
use rusted::thermal::ThermalState;

use crate::cli::errors::message;
use crate::cli::{key, parse, usage};
use rusted::diagonalization::diagonalize;
use rusted::greens::lehmann_single;
use rusted::models::{
    hubbard_atom, hubbard_chain, hubbard_dimer, impurity_model, kanamori_cluster,
};

/// The keys of the program.
const KEYS: &[Key] = &[
    key(
        "model",
        Kind::Text,
        Some("atom"),
        "atom, dimer, chain, kanamori or impurity",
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
        "u-prime",
        Kind::Float,
        Some("3.0"),
        "the inter-orbital interaction of the Kanamori atom",
    ),
    key(
        "j",
        Kind::Float,
        Some("0.6"),
        "the Hund coupling of the Kanamori atom and of the impurity",
    ),
    key(
        "delta",
        Kind::Float,
        Some("0.0"),
        "the crystal field of the impurity",
    ),
    key(
        "bz",
        Kind::Float,
        Some("0.0"),
        "the Zeeman field of the impurity",
    ),
    key(
        "kanamori",
        Kind::Bool,
        Some("false"),
        "the full Kanamori interaction of the impurity, the density-density one otherwise",
    ),
    key(
        "eps-up",
        Kind::Float,
        Some("0.0"),
        "the crystal field of the spin-up mode of the single-band impurity",
    ),
    key(
        "eps-down",
        Kind::Float,
        Some("0.0"),
        "the crystal field of the spin-down mode of the single-band impurity",
    ),
    key(
        "bath",
        Kind::List,
        Some(""),
        "the bath levels of the impurity, one mode:eps:v per entry: its impurity mode, its energy and its hybridization",
    ),
    key(
        "phonon-nph",
        Kind::Int,
        Some("0"),
        "the levels of the phonon, 0 for none, else at least 2",
    ),
    key(
        "phonon-omega",
        Kind::Float,
        Some("1.0"),
        "the frequency of the phonon",
    ),
    key(
        "phonon-g",
        Kind::Float,
        Some("0.0"),
        "the coupling of the phonon to the total impurity density",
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
const ABOUT: &str = "The Hubbard atom, dimer or chain, the Kanamori atom, or an impurity with bath levels and a phonon: the thermodynamic quantities, the occupations, G(tau), G(i omega) and the spectral function of every fermionic mode, by the full spectrum.";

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

/// The bath levels `mode:eps:v` of the `texts`, the impurity mode
/// `mode`, the energy `eps` and the hybridization `v`.
fn bath(texts: &[String]) -> Result<Vec<BathLevel>, String> {
    texts
        .iter()
        .map(|text| {
            let refuse = || format!("a bath level is mode:eps:v, got {text:?}");
            let mut parts = text.split(':').map(str::trim);
            let mode = parts.next().and_then(|part| part.parse::<usize>().ok());
            let eps = parts.next().and_then(|part| part.parse::<f64>().ok());
            let v = parts.next().and_then(|part| part.parse::<f64>().ok());
            let whole = parts.next().is_none();
            match (mode, eps, v, whole) {
                (Some(imp_mode), Some(eps), Some(v), true) if eps.is_finite() && v.is_finite() => {
                    Ok(BathLevel { imp_mode, eps, v })
                }
                _ => Err(refuse()),
            }
        })
        .collect()
}

/// The impurity density coupled to the displacement by `--phonon-g`.
fn density_couplings(orbitals: usize, lambda: f64) -> Vec<PhononCoupling> {
    (0..2 * orbitals)
        .map(|mode| PhononCoupling {
            ops: vec![(mode, true), (mode, false)],
            lambda,
        })
        .collect()
}

/// The model of `--model`: the Hubbard atom, dimer or chain, the Kanamori
/// atom, or the impurity with its bath levels and its phonon, from `u`,
/// `t` and `mu`, the sites of the chain and the orbitals of the Kanamori
/// atom and of the impurity.
fn model(
    settings: &Settings,
    u: f64,
    t: f64,
    mu: f64,
    sites: usize,
    orbitals: usize,
) -> Result<Model, String> {
    match settings.text("model")? {
        "atom" => hubbard_atom(u, mu),
        "dimer" => hubbard_dimer(t, u, mu),
        "chain" => hubbard_chain(sites, t, u, mu),
        "kanamori" => kanamori_cluster(&Kanamori {
            mu,
            ..Kanamori::uniform(orbitals, u, settings.real("u-prime")?, settings.real("j")?)
        }),
        "impurity" => {
            let (j, delta, bz) = (
                settings.real("j")?,
                settings.real("delta")?,
                settings.real("bz")?,
            );
            let kanamori = settings.flag("kanamori")?;
            let ham = match orbitals {
                1 => LocalHamiltonian::SingleBand {
                    mu,
                    u,
                    eps_up: settings.real("eps-up")?,
                    eps_down: settings.real("eps-down")?,
                },
                2 if kanamori => LocalHamiltonian::TwoBandKanamori {
                    mu,
                    u,
                    j,
                    delta,
                    bz,
                },
                2 => LocalHamiltonian::TwoBand {
                    mu,
                    u,
                    j,
                    delta,
                    bz,
                },
                3 if kanamori => LocalHamiltonian::ThreeBandKanamori {
                    mu,
                    u,
                    j,
                    delta,
                    bz,
                },
                3 => LocalHamiltonian::ThreeBand {
                    mu,
                    u,
                    j,
                    delta,
                    bz,
                },
                _ => {
                    return Err(format!(
                        "--orbitals is 1, 2 or 3 for the impurity, got {orbitals}"
                    ));
                }
            };
            let levels = bath(settings.list("bath")?)?;
            let phonon = match settings.integer("phonon-nph")? {
                0 => None,
                nph if nph >= 2 => {
                    let omega = settings.real("phonon-omega")?;
                    if omega <= 0.0 {
                        return Err(format!("--phonon-omega is positive, got {omega}"));
                    }
                    Some(PhononSpec {
                        nph: nph as usize,
                        omega,
                        couplings: density_couplings(ham.n_orbitals(), settings.real("phonon-g")?),
                    })
                }
                nph => {
                    return Err(format!("--phonon-nph is 0 or at least 2, got {nph}"));
                }
            };
            impurity_model(&ham, &levels, phonon.as_ref())
        }
        other => {
            return Err(format!(
                "--model is atom, dimer, chain, kanamori or impurity, got {other:?}"
            ));
        }
    }
    .map_err(message)
}

/// The program on the command line `args`.
pub fn run(args: &[String]) -> Result<(), String> {
    let Some(settings) = parse(KEYS, args)? else {
        print!("{}", usage("rusted impurity", KEYS, ABOUT));
        return Ok(());
    };
    let (u, t, mu, beta) = (
        settings.real("u")?,
        settings.real("t")?,
        settings.real("mu")?,
        settings.real("beta")?,
    );
    let (sites, orbitals) = (
        settings.at_least("sites", 1)?,
        settings.at_least("orbitals", 1)?,
    );
    let (n_tau, n_iw, n_omega) = (
        settings.at_least("n-tau", 2)?,
        settings.at_least("n-iw", 1)?,
        settings.at_least("n-omega", 2)?,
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
    let model = model(&settings, u, t, mu, sites, orbitals)?;
    println!(
        "# rusted impurity: model {} u {u} t {t} mu {mu} beta {beta}",
        settings.text("model")?
    );
    println!("# occupation: per mode");
    // the phonon, if any: the bosonic factor
    let phonon = (0..model.space.n_factors())
        .map(FactorId::new)
        .find(|&id| matches!(model.space.factor(id), Factor::Boson { .. }));
    if phonon.is_some() {
        println!("# phonon: <b^dag b>");
    }
    println!("# g_tau: tau, then G(tau) per mode");
    println!(
        "# g_iw: Matsubara index, frequency, then the real and the imaginary part of G(i omega) per mode"
    );
    println!("# a_omega: frequency, then the spectral function per mode");
    // the thermal state on the sectors of the fermion number, a column per
    // fermionic mode
    let modes: Vec<FactorId> = (0..model.space.n_factors())
        .map(FactorId::new)
        .filter(|&id| matches!(model.space.factor(id), Factor::Fermion { .. }))
        .collect();
    let blocks: Vec<BlockBasis> = (0..=modes.len())
        .map(|k| Sector::new(&model.space, &[Charge::NFermion(k)]).map(BlockBasis::Fock))
        .collect::<Result<_, _>>()
        .map_err(message)?;
    let dense = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagonalizationOpts::default(),
    )
    .map_err(message)?;
    let state = ThermalState::new(dense, beta).map_err(message)?;
    println!("energy {:.15e}", state.energy());
    println!("free {:.15e}", state.free_energy().map_err(message)?);
    println!("entropy {:.15e}", state.entropy());
    println!("heat {:.15e}", state.heat_capacity());
    println!("ln-partition {:.15e}", state.ln_partition_function());
    let occupations: Result<Vec<f64>, _> =
        modes.iter().map(|&mode| state.occupation(mode)).collect();
    println!("occupation {}", row(&occupations.map_err(message)?));
    if let Some(boson) = phonon {
        let number = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
        let found = state.expectation(&number).map_err(message)?;
        println!("phonon {:.15e}", found.re);
    }
    // a column per mode
    let opts = LehmannOpts {
        channels: modes.iter().map(|&mode| (mode, mode)).collect(),
        ..LehmannOpts::default()
    };
    let lehmann = lehmann_single(&state, opts).map_err(message)?;
    let taus = linspace(0.0, beta, n_tau);
    let omega = linspace(omega_min, omega_max, n_omega);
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
        let list = lehmann.terms(a, a, &Default::default()).map_err(message)?;
        on_matsubara.push(list.imfreq(&ns).map_err(message)?);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// With two phonon levels the only off-diagonal element of a row is
    /// the displacement matrix element, equal to g times the particle count.
    #[test]
    fn phonon_g_couples_to_the_total_impurity_density() {
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: 0.0,
            eps_up: 0.0,
            eps_down: 0.0,
        };
        let g = 0.375;
        let phonon = PhononSpec {
            nph: 2,
            omega: 1.0,
            couplings: density_couplings(ham.n_orbitals(), g),
        };
        let model = impurity_model(&ham, &[], Some(&phonon)).expect("model");
        for n in 0..=2 {
            let sector = Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector");
            let h = model
                .hamiltonian
                .assemble(&model.space, &sector, &sector, 0.0)
                .expect("matrix");
            for a in 0..sector.len() {
                let coupling: Complex = (0..sector.len())
                    .filter(|&b| a != b)
                    .map(|b| h.get(a, b))
                    .sum();
                assert_eq!(coupling, Complex::from(g * n as f64), "{n} particles");
            }
        }
    }
}
