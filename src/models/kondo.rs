//
// Project : RustED (风荷)
// File    : src/models/kondo.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Kondo impurity and Kondo lattice models
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::error::Error;
use crate::models::{Hopping, Lattice, Model};
use crate::ops::{Elem, Expr, Term};

use crate::models::lattice::{at, bond_terms, chemical_potential, fermions};
use crate::ops::constant;

/// The parameters of a Kondo model: a localized spin coupled by the
/// exchange `j_h` to the spin of the electrons on the bath site
/// `impurity`, the bath being a cluster of non-interacting sites.
#[derive(Clone, Debug, PartialEq)]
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

/// The Kondo lattice: the itinerant electrons of `hopping` on the
/// sites of the lattice, a localized spin `1/2` on every site and the
/// coupling `j_k sum_i s_i . S_i`, with `- mu N`. The spin `s` of the
/// site `i` is the mode `2 i + s`, the localized spin of the site `i`
/// the factor `2 n + i`, `n` the number of sites.
/// A shell of `hopping.t` of the amplitude zero and a coupling `j_k` of zero
/// write no term.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take,
/// and the errors of `Lattice::neighbours` and of `Space::new`.
pub fn kondo_lattice(
    lattice: &Lattice,
    hopping: &Hopping,
    j_k: f64,
    mu: f64,
) -> Result<Model, Error> {
    let sites = lattice.sites();
    let mut factors = fermions(sites);
    factors.extend((0..sites).map(|site| Factor::Spin { site, s2: 1 }));
    let space = Space::new(factors)?;
    let mut terms = bond_terms(lattice, hopping, "kondo_lattice", 0, 0.0, 0)?.terms;
    terms.extend(chemical_potential(sites, mu));
    for site in 0..sites {
        let localized = FactorId::new(2 * sites + site);
        let (up, down) = (at(site, 0), at(site, 1));
        // a coupling zero gives four terms of the coefficient zero a
        // site: left out
        if j_k != 0.0 {
            let half = Complex::from(j_k / 2.0);
            terms.push(Term::new(half, vec![Elem::Sz(localized), Elem::Number(up)]));
            terms.push(Term::new(
                half.scale(-1.0),
                vec![Elem::Sz(localized), Elem::Number(down)],
            ));
            terms.push(Term::new(
                half,
                vec![
                    Elem::Splus(localized),
                    Elem::Create(down),
                    Elem::Annihilate(up),
                ],
            ));
            terms.push(Term::new(
                half,
                vec![
                    Elem::Sminus(localized),
                    Elem::Create(up),
                    Elem::Annihilate(down),
                ],
            ));
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Sector};
    use crate::dense::Matrix;
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::symmetry::BlockBasis;

    use crate::diagonalization::diagonalize;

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

    /// The dense Hamiltonian of the model on the sector of the charges.
    fn block(model: &Model, charges: &[Charge]) -> Matrix {
        let sector = Sector::new(&model.space, charges).expect("sector");
        model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble")
    }

    /// The largest distance between two matrices.
    fn distance(a: &Matrix, b: &Matrix) -> f64 {
        (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| (a.get(i, j) - b.get(i, j)).abs()))
            .fold(0.0, f64::max)
    }

    /// The Kondo lattice of one site is the Kondo model of one bath
    /// site; with two sites it is the model written by hand.
    #[test]
    fn kondo_lattice_is_the_kondo_model() {
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let one = Lattice::chain(1, false).expect("lattice");
        let built = kondo_lattice(&one, &hopping, 0.4, 0.0).expect("model");
        let model = kondo_model(&Kondo {
            spin: 1,
            impurity: 0,
            j_h: 0.4,
            epsilon: vec![0.0],
            hopping: vec![],
            mu: 0.0,
        })
        .expect("model");
        assert!(distance(&block(&built, &[]), &block(&model, &[])) < 1e-14);

        let two = Lattice::chain(2, false).expect("lattice");
        let built = kondo_lattice(&two, &hopping, 0.4, 0.0).expect("model");
        let mut hand = Vec::new();
        for spin in 0..2 {
            let (a, b) = (at(0, spin), at(1, spin));
            hand.push(Term::new(
                Complex::ONE,
                vec![Elem::Create(a), Elem::Annihilate(b)],
            ));
            hand.push(Term::new(
                Complex::ONE,
                vec![Elem::Create(b), Elem::Annihilate(a)],
            ));
        }
        for site in 0..2 {
            let (localized, up, down) = (FactorId::new(4 + site), at(site, 0), at(site, 1));
            let half = Complex::from(0.2);
            hand.push(Term::new(half, vec![Elem::Sz(localized), Elem::Number(up)]));
            hand.push(Term::new(
                half.scale(-1.0),
                vec![Elem::Sz(localized), Elem::Number(down)],
            ));
            hand.push(Term::new(
                half,
                vec![
                    Elem::Splus(localized),
                    Elem::Create(down),
                    Elem::Annihilate(up),
                ],
            ));
            hand.push(Term::new(
                half,
                vec![
                    Elem::Sminus(localized),
                    Elem::Create(up),
                    Elem::Annihilate(down),
                ],
            ));
        }
        let mut factors = fermions(2);
        factors.extend((0..2).map(|site| Factor::Spin { site, s2: 1 }));
        let model = Model {
            space: Space::new(factors).expect("space"),
            hamiltonian: Expr::from_terms(hand),
            n_orbitals: 1,
        };
        assert!(distance(&block(&built, &[]), &block(&model, &[])) < 1e-14);
    }

    /// A zero coupling leaves out its terms, and an unsupported flux
    /// is rejected.
    #[test]
    fn kondo_lattice_zero_coupling_and_invalid_flux() {
        let ring = Lattice::chain(4, true).expect("ring");
        let sites = ring.sites();
        let bonds = ring.neighbours(0).expect("bonds").len();
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let free = kondo_lattice(&ring, &hopping, 0.0, 0.0).expect("no coupling");
        let kondo = kondo_lattice(&ring, &hopping, 1.0, 0.0).expect("Kondo");
        assert_eq!(free.hamiltonian.terms.len(), 4 * bonds);
        assert_eq!(kondo.hamiltonian.terms.len(), 4 * bonds + 4 * sites);

        let honeycomb = Lattice::honeycomb(3, 3, [true; 2]).expect("lattice");
        let flux = Hopping {
            t: vec![1.0],
            flux: 0.25,
        };
        assert!(matches!(
            kondo_lattice(&honeycomb, &flux, 0.4, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A bath without a site, a localized spin coupled outside the bath,
    /// a hopping that is not between two distinct bath sites and a
    /// spinless localized spin are rejected.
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
    }
}
