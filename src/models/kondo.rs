//
// Project : RustED (风荷)
// File    : src/models/kondo.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Kondo model of a localized spin coupled to a bath of
//           fermions, and the spin-boson model
//

use serde::{Deserialize, Serialize};

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::complex::Complex;
use crate::error::Error;
use crate::models::Model;
use crate::ops::{Elem, Expr};

use crate::ops::constant;

/// The parameters of a Kondo model: a localized spin coupled by the
/// exchange `j_h` to the spin of the electrons on the bath site
/// `impurity`, the bath being a cluster of non-interacting sites.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kondo {
    /// Twice the spin `S` of the localized spin.
    pub spin: usize,

    /// The bath site the localized spin couples to.
    pub impurity: usize,

    /// The Kondo coupling `j_h`: the term is `j_h S . s`.
    pub j_h: f64,

    /// The onsite energy of every bath site.
    pub epsilon: Vec<f64>,

    /// The hopping `(i, j, t)` between the bath sites `i` and `j`, the
    /// term being `t (c^dag_i c_j + c^dag_j c_i)` for both spins.
    pub hopping: Vec<(usize, usize, f64)>,

    /// The chemical potential `mu` of the bath: the term `- mu N`.
    pub mu: f64,
}

/// The parameters of a spin-boson model: a localized spin `S` with the
/// coupling `lambda_k` of every bosonic mode to `S^z`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpinBoson {
    /// Twice the spin `S` of the localized spin.
    pub spin: usize,

    /// The maximal retained occupation number of every bosonic mode.
    pub n_max: usize,

    /// The frequency `omega_k` of every bosonic mode.
    pub omega: Vec<f64>,

    /// The coupling `lambda_k` of every bosonic mode to `S^z`.
    pub lambda: Vec<f64>,
}

/// The Kondo model of the `parameters` on the product of the bath and
/// of the localized spin: the spin orbital `(i, sigma)` of the bath site
/// `i` is the factor `2 i + sigma`, the localized spin the factor
/// `2 sites`, `sites` being the number of bath sites.
///
/// # Errors
/// Returns `Error::InvalidInput` for a bath without a site, for a
/// localized spin coupled to a site outside the bath and for a hopping
/// that is not between two distinct bath sites, and the errors of
/// `Space::new`.
pub fn kondo_model(parameters: &Kondo) -> Result<Model, Error> {
    let sites = parameters.epsilon.len();
    if sites == 0 {
        return Err(Error::InvalidInput(
            "kondo_model: at least one bath site".to_owned(),
        ));
    }
    if parameters.impurity >= sites {
        return Err(Error::InvalidInput(format!(
            "kondo_model: the localized spin couples to the site {}, outside the bath of {sites} sites",
            parameters.impurity
        )));
    }
    for &(i, j, _) in &parameters.hopping {
        if i >= sites || j >= sites || i == j {
            return Err(Error::InvalidInput(format!(
                "kondo_model: the hopping ({i}, {j}) is not between two distinct bath sites"
            )));
        }
    }
    let up = |site: usize| FactorId::new(2 * site);
    let down = |site: usize| FactorId::new(2 * site + 1);
    let mut factors: Vec<Factor> = (0..sites)
        .flat_map(|site| {
            [
                Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                },
                Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Down,
                },
            ]
        })
        .collect();
    factors.push(Factor::Spin {
        site: 0,
        s2: parameters.spin,
    });
    let space = Space::new(factors)?;
    let localized = FactorId::new(2 * sites);
    let mut expr = constant(Complex::ZERO);
    // the bath: `sum_i (epsilon_i - mu) (n_iup + n_idown)`
    for site in 0..sites {
        let level = Complex::from(parameters.epsilon[site] - parameters.mu);
        expr = expr
            + Expr::new(level, vec![Elem::Number(up(site))])
            + Expr::new(level, vec![Elem::Number(down(site))]);
    }
    // `t (c^dag_i c_j + c^dag_j c_i)`
    for &(i, j, t) in &parameters.hopping {
        for (a, b) in [(up(i), up(j)), (down(i), down(j))] {
            expr = expr
                + Expr::new(Complex::from(t), vec![Elem::Create(a), Elem::Annihilate(b)])
                + Expr::new(Complex::from(t), vec![Elem::Create(b), Elem::Annihilate(a)]);
        }
    }
    // `j_h S . s`: `j_h / 2` multiplies `S^z (n_up - n_down)` and the
    // flips `S^+ s^- + S^- s^+` with `s^+ = c^dag_up c_down`
    let (u, d) = (up(parameters.impurity), down(parameters.impurity));
    let half = Complex::from(parameters.j_h / 2.0);
    expr = expr
        + Expr::new(half, vec![Elem::Sz(localized), Elem::Number(u)])
        + Expr::new(half.scale(-1.0), vec![Elem::Sz(localized), Elem::Number(d)])
        + Expr::new(
            half,
            vec![Elem::Splus(localized), Elem::Create(d), Elem::Annihilate(u)],
        )
        + Expr::new(
            half,
            vec![
                Elem::Sminus(localized),
                Elem::Create(u),
                Elem::Annihilate(d),
            ],
        );
    Ok(Model {
        space,
        hamiltonian: expr,
        n_orbitals: 1,
    })
}

/// The spin-boson model of the `parameters`,
/// `sum_k omega_k b^dag_k b_k + sum_k lambda_k S^z (b_k + b^dag_k)`: the
/// bosonic mode `k` is the factor `k`, the localized spin the factor
/// `omega.len()`.
///
/// # Errors
/// Returns `Error::InvalidInput` without a bosonic mode or without one
/// coupling per frequency, and the errors of `Space::new`.
pub fn spin_boson_model(parameters: &SpinBoson) -> Result<Model, Error> {
    let modes = parameters.omega.len();
    if modes == 0 || modes != parameters.lambda.len() {
        return Err(Error::InvalidInput(
            "spin_boson_model: one frequency and one coupling per bosonic mode, at least one mode"
                .to_owned(),
        ));
    }
    let mut factors: Vec<Factor> = (0..modes)
        .map(|k| Factor::Boson {
            site: k,
            orbital: 0,
            n_max: parameters.n_max,
        })
        .collect();
    factors.push(Factor::Spin {
        site: 0,
        s2: parameters.spin,
    });
    let space = Space::new(factors)?;
    let localized = FactorId::new(modes);
    let mut expr = constant(Complex::ZERO);
    for k in 0..modes {
        let mode = FactorId::new(k);
        let coupling = Complex::from(parameters.lambda[k]);
        expr = expr
            + Expr::new(Complex::from(parameters.omega[k]), vec![Elem::Number(mode)])
            + Expr::new(coupling, vec![Elem::Sz(localized), Elem::Annihilate(mode)])
            + Expr::new(coupling, vec![Elem::Sz(localized), Elem::Create(mode)]);
    }
    Ok(Model {
        space,
        hamiltonian: expr,
        n_orbitals: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{BlockBasis, Charge, Sector};
    use crate::linalg::Matrix;
    use crate::spectrum::{DiagOpts, Diagonalized};

    use crate::linalg::eigh;
    use crate::spectrum::diagonalize;

    /// The sorted eigenvalues of the `expr` on the `blocks` of the
    /// `space`.
    fn spectrum(expr: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized =
            diagonalize(expr, space, blocks, &DiagOpts::default()).expect("diagonalize");
        let mut values: Vec<f64> = diagonalized
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        values.sort_by(f64::total_cmp);
        values
    }

    /// The sorted eigenvalues of the Hamiltonian of the `model` in the
    /// sector of the `charges`.
    fn sector_spectrum(model: &Model, charges: &[Charge]) -> Vec<f64> {
        spectrum(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(
                Sector::new(&model.space, charges).expect("sector"),
            )],
        )
    }

    /// Whether two sorted lists of eigenvalues agree value by value.
    fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
    }

    /// The Kondo dimer, a localized spin `S` and one bath site: without
    /// an electron and with two the electron spin vanishes and the energy
    /// is that of the site; with one electron the two spins `S` and
    /// `1 / 2` take the energies
    /// `(j_h / 2) [J (J + 1) - S (S + 1) - 3 / 4]` of the total spin `J`,
    /// each `2 J + 1` times.
    #[test]
    fn kondo_dimer_follows_the_two_spin_formula() {
        let (epsilon, mu) = (0.7, 0.1);
        for (spin, j_h) in [(1usize, 1.3), (1, -0.8), (2, 2.0), (3, 0.9)] {
            let model = kondo_model(&Kondo {
                spin,
                impurity: 0,
                j_h,
                epsilon: vec![epsilon],
                hopping: Vec::new(),
                mu,
            })
            .expect("model");
            let level = epsilon - mu;
            let found = [
                sector_spectrum(&model, &[Charge::NFermion(0)]),
                sector_spectrum(&model, &[Charge::NFermion(2)]),
            ]
            .concat();
            let mut expected = Vec::new();
            expected.extend(std::iter::repeat_n(0.0, spin + 1));
            expected.extend(std::iter::repeat_n(2.0 * level, spin + 1));
            expected.sort_by(f64::total_cmp);
            assert!(agree(&found, &expected, 1e-12), "{spin} {j_h}: {found:?}");
            let s = spin as f64 / 2.0;
            let mut expected = Vec::new();
            for j2 in (spin.abs_diff(1)..=spin + 1).step_by(2) {
                let j = j2 as f64 / 2.0;
                let energy = level + j_h / 2.0 * (j * (j + 1.0) - s * (s + 1.0) - 0.75);
                expected.extend(std::iter::repeat_n(energy, j2 + 1));
            }
            expected.sort_by(f64::total_cmp);
            let found = sector_spectrum(&model, &[Charge::NFermion(1)]);
            assert_eq!(found.len(), 2 * (spin + 1));
            assert!(agree(&found, &expected, 1e-12), "{spin} {j_h}: {found:?}");
        }
    }

    /// One electron over two bath sites, hopping `t` between them and
    /// coupling by `j_h` to a spin 1/2 on the first one, has the eight
    /// energies `epsilon - mu + j_h / 8 +- sqrt(j_h^2 / 64 + t^2)`, three
    /// times, and
    /// `epsilon - mu - 3 j_h / 8 +- sqrt(9 j_h^2 / 64 + t^2)`: the Kondo
    /// singlet and triplet spread over the bonding and antibonding
    /// states.
    #[test]
    fn one_electron_over_two_sites_has_the_closed_form() {
        let (epsilon, mu) = (0.4, 0.2);
        for (j_h, t) in [(1.0, 0.5), (-2.0, 1.3), (0.7, 0.0), (1.1, 2.0)] {
            let model = kondo_model(&Kondo {
                spin: 1,
                impurity: 0,
                j_h,
                epsilon: vec![epsilon; 2],
                hopping: vec![(0, 1, t)],
                mu,
            })
            .expect("model");
            let triplet = (j_h * j_h / 64.0 + t * t).sqrt();
            let singlet = (9.0 * j_h * j_h / 64.0 + t * t).sqrt();
            let base = epsilon - mu;
            let mut expected = vec![
                base + j_h / 8.0 + triplet,
                base + j_h / 8.0 + triplet,
                base + j_h / 8.0 + triplet,
                base + j_h / 8.0 - triplet,
                base + j_h / 8.0 - triplet,
                base + j_h / 8.0 - triplet,
                base - 3.0 * j_h / 8.0 + singlet,
                base - 3.0 * j_h / 8.0 - singlet,
            ];
            expected.sort_by(f64::total_cmp);
            let found = sector_spectrum(&model, &[Charge::NFermion(1)]);
            assert!(
                agree(&found, &expected, 1e-12),
                "{j_h} {t}: {found:?} vs {expected:?}"
            );
        }
    }

    /// A bath of three sites of which only the first couples to the
    /// spin: the spectrum is the sum of the spectra of the Kondo dimer
    /// on the first site and of the free dimer of the other two.
    #[test]
    fn the_uncoupled_part_of_the_bath_is_free() {
        let (j_h, epsilon, free, t, mu) = (1.3, 0.5, -0.2, 0.8, 0.1);
        let model = kondo_model(&Kondo {
            spin: 1,
            impurity: 0,
            j_h,
            epsilon: vec![epsilon, free, free],
            hopping: vec![(1, 2, t)],
            mu,
        })
        .expect("model");
        // the Kondo dimer on the first site: 0, 1 and 2 electrons
        let level = epsilon - mu;
        let dimer = [
            0.0,
            0.0,
            level - 3.0 * j_h / 4.0,
            level + j_h / 4.0,
            level + j_h / 4.0,
            level + j_h / 4.0,
            2.0 * level,
            2.0 * level,
        ];
        // the free dimer: the sums of the one-particle energies over
        // every subset of its four spin orbitals
        let one = [free - mu + t, free - mu + t, free - mu - t, free - mu - t];
        let mut expected = Vec::new();
        for subset in 0..16usize {
            let energy: f64 = (0..4)
                .filter(|&k| ((subset >> k) & 1) == 1)
                .map(|k| one[k])
                .sum();
            expected.extend(dimer.iter().map(|&e| e + energy));
        }
        expected.sort_by(f64::total_cmp);
        let sector = Sector::new(&model.space, &[]).expect("sector");
        let found = spectrum(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
        );
        assert_eq!(found.len(), 128);
        assert!(agree(&found, &expected, 1e-12), "{found:?}");
    }

    /// The eigenvalues of the dense matrix of the spin-boson model built
    /// from the boson matrix elements `b |n> = sqrt(n) |n - 1>`, a block
    /// of the occupations of every value of `S^z`.
    fn reference(spin: usize, n_max: usize, omega: &[f64], lambda: &[f64]) -> Vec<f64> {
        let modes = omega.len();
        let side = n_max + 1;
        let dim = side.pow(modes as u32);
        let index = |occupations: &[usize]| -> usize {
            occupations
                .iter()
                .rev()
                .fold(0, |index, &n| index * side + n)
        };
        let mut values = Vec::new();
        for v in 0..=spin {
            let m = v as f64 - spin as f64 / 2.0;
            let mut a = Matrix::zeros_shape(dim, dim);
            for column in 0..dim {
                let mut rest = column;
                let mut occupations = Vec::with_capacity(modes);
                for _ in 0..modes {
                    occupations.push(rest % side);
                    rest /= side;
                }
                let diagonal: f64 = omega
                    .iter()
                    .zip(&occupations)
                    .map(|(&w, &n)| w * n as f64)
                    .sum();
                a.set(column, column, Complex::from(diagonal));
                for k in 0..modes {
                    let coupling = Complex::from(lambda[k] * m);
                    if occupations[k] < n_max {
                        let mut target = occupations.clone();
                        target[k] += 1;
                        let entry = coupling.scale(((occupations[k] + 1) as f64).sqrt());
                        a.set(index(&target), column, entry);
                    }
                    if occupations[k] > 0 {
                        let mut target = occupations.clone();
                        target[k] -= 1;
                        let entry = coupling.scale((occupations[k] as f64).sqrt());
                        a.set(index(&target), column, entry);
                    }
                }
            }
            values.extend(eigh(&a).expect("eigh").0);
        }
        values.sort_by(f64::total_cmp);
        values
    }

    /// The spin-boson model has the spectrum of the dense matrix built
    /// from the boson matrix elements, for spins 1/2 and 1 and for one
    /// and two bosonic modes.
    #[test]
    fn spin_boson_matches_the_dense_reference() {
        for (spin, n_max) in [(1usize, 4usize), (2, 3), (1, 2)] {
            for (omega, lambda) in [(vec![1.1], vec![0.7]), (vec![1.1, 0.6], vec![0.7, -0.4])] {
                let model = spin_boson_model(&SpinBoson {
                    spin,
                    n_max,
                    omega: omega.clone(),
                    lambda: lambda.clone(),
                })
                .expect("model");
                let sector = Sector::new(&model.space, &[]).expect("sector");
                let found = spectrum(
                    &model.hamiltonian,
                    &model.space,
                    &[BlockBasis::Fock(sector)],
                );
                let expected = reference(spin, n_max, &omega, &lambda);
                assert_eq!(found.len(), expected.len());
                assert!(agree(&found, &expected, 1e-12), "{spin} {n_max}: {found:?}");
            }
        }
    }

    /// A bath without a site, a localized spin coupled outside the bath,
    /// a hopping that is not between two distinct bath sites, a
    /// spinless localized spin, bosonic modes without one coupling per
    /// frequency and a truncation to a single level are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let kondo = Kondo {
            spin: 1,
            impurity: 0,
            j_h: 1.0,
            epsilon: vec![0.0],
            hopping: Vec::new(),
            mu: 0.0,
        };
        let mut model = kondo.clone();
        model.epsilon = Vec::new();
        assert!(matches!(kondo_model(&model), Err(Error::InvalidInput(_))));
        for changes in 0..4 {
            let mut model = kondo.clone();
            match changes {
                0 => model.impurity = 1,
                1 => model.hopping = vec![(0, 0, 1.0)],
                2 => model.hopping = vec![(0, 1, 1.0)],
                _ => model.spin = 0,
            }
            assert!(matches!(kondo_model(&model), Err(Error::InvalidInput(_))));
        }
        let boson = SpinBoson {
            spin: 1,
            n_max: 2,
            omega: vec![1.0],
            lambda: vec![0.3],
        };
        let mut model = boson.clone();
        model.lambda = Vec::new();
        assert!(matches!(
            spin_boson_model(&model),
            Err(Error::InvalidInput(_))
        ));
        for changes in 0..2 {
            let mut model = boson.clone();
            match changes {
                0 => {
                    model.omega = Vec::new();
                    model.lambda = Vec::new();
                }
                _ => model.n_max = 0,
            }
            assert!(matches!(
                spin_boson_model(&model),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The parameters are JSON and come back.
    #[test]
    fn the_parameters_are_json() {
        let model = Kondo {
            spin: 2,
            impurity: 1,
            j_h: 0.5,
            epsilon: vec![0.0],
            hopping: vec![(1, 2, 1.0)],
            mu: 0.0,
        };
        let json = serde_json::to_string(&model).expect("serialize");
        let back: Kondo = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, model);
        let boson = SpinBoson {
            spin: 1,
            n_max: 4,
            omega: vec![0.5],
            lambda: vec![0.1],
        };
        let json = serde_json::to_string(&boson).expect("serialize");
        let back: SpinBoson = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, boson);
    }
}
