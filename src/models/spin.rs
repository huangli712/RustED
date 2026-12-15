//
// Project : RustED (风荷)
// File    : src/models/spin.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Heisenberg model of spin-`S` sites with XXZ bonds
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space};
use crate::error::Error;
use crate::models::Model;
use crate::ops::{Elem, Expr, Term};

/// The parameters of a Heisenberg model: spin-`S` sites with XXZ
/// bonds, in a field along `S^z`.
#[derive(Clone, Debug, PartialEq)]
pub struct Heisenberg {
    /// Twice the spin of every site, `S_i = sites[i] / 2`.
    pub sites: Vec<usize>,

    /// The bonds `(i, j, j_ex, delta)` between the sites `i` and `j`,
    /// each contributing
    /// `j_ex [ delta S_i^z S_j^z + (S_i^+ S_j^- + S_i^- S_j^+) / 2 ]`:
    /// the isotropic exchange `j_ex S_i . S_j` for `delta = 1`, the
    /// `XX` coupling for `delta = 0` and the Ising one for a large
    /// `delta`.
    pub bonds: Vec<(usize, usize, f64, f64)>,

    /// The field `h` along `S^z`, the term `h sum_i S_i^z`.
    pub field: f64,
}

/// The Heisenberg model of the `parameters`: the site `i` is the spin
/// `Factor::Spin` number `i`. The model has no fermions, its
/// `n_orbitals` being `0`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a model without a site and for a
/// bond that is not between two distinct sites, and the errors of
/// `Space::new`.
pub fn heisenberg_model(parameters: &Heisenberg) -> Result<Model, Error> {
    let sites = &parameters.sites;
    if sites.is_empty() {
        return Err(Error::InvalidInput(
            "heisenberg_model: at least one site".to_owned(),
        ));
    }
    for &(i, j, _, _) in &parameters.bonds {
        if i >= sites.len() || j >= sites.len() || i == j {
            return Err(Error::InvalidInput(format!(
                "heisenberg_model: the bond ({i}, {j}) is not between two distinct sites"
            )));
        }
    }
    let ids: Vec<FactorId> = (0..sites.len()).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .enumerate()
            .map(|(site, _)| Factor::Spin {
                site,
                s2: sites[site],
            })
            .collect(),
    )?;
    let mut terms = Vec::new();
    for &(i, j, j_ex, delta) in &parameters.bonds {
        let flip = Complex::from(j_ex / 2.0);
        terms.push(Term::new(
            Complex::from(j_ex * delta),
            vec![Elem::Sz(ids[i]), Elem::Sz(ids[j])],
        ));
        terms.push(Term::new(
            flip,
            vec![Elem::Splus(ids[i]), Elem::Sminus(ids[j])],
        ));
        terms.push(Term::new(
            flip,
            vec![Elem::Sminus(ids[i]), Elem::Splus(ids[j])],
        ));
    }
    if parameters.field != 0.0 {
        let field = Complex::from(parameters.field);
        for &id in &ids {
            terms.push(Term::new(field, vec![Elem::Sz(id)]));
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Sector;
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::testing::agree;

    use crate::diagonalization::diagonalize;

    use super::super::exchange::Exchange;
    use crate::models::Lattice;

    use super::super::exchange::heisenberg_lattice;

    /// The sorted eigenvalues of the Hamiltonian of the `model` on its
    /// whole space.
    fn spectrum(model: &Model) -> Vec<f64> {
        let sector = Sector::new(&model.space, &[]).expect("sector");
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut values: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        values.sort_by(f64::total_cmp);
        values
    }

    /// The energies
    /// `E_J = (j_ex / 2) [J (J + 1) - S_1 (S_1 + 1) - S_2 (S_2 + 1)]`
    /// of two spins of twice the spins `s1` and `s2` coupled by the
    /// exchange `j_ex`: the one of every total spin `J` between
    /// `|S_1 - S_2|` and `S_1 + S_2` in steps of one, taken `2 J + 1`
    /// times, ascending.
    fn coupled(s1: usize, s2: usize, j_ex: f64) -> Vec<f64> {
        let (a, b) = (s1 as f64 / 2.0, s2 as f64 / 2.0);
        let mut values = Vec::new();
        for j2 in (s1.abs_diff(s2)..=s1 + s2).step_by(2) {
            let big = j2 as f64 / 2.0;
            let energy = j_ex / 2.0 * (big * (big + 1.0) - a * (a + 1.0) - b * (b + 1.0));
            values.extend(std::iter::repeat_n(energy, j2 + 1));
        }
        values.sort_by(f64::total_cmp);
        values
    }

    /// Two spins of equal or different lengths take the energies of
    /// the total spin, each with its degeneracy `2 J + 1`.
    #[test]
    fn two_spins_take_the_energies_of_the_total_spin() {
        for (s1, s2) in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 1), (1, 4)] {
            for j_ex in [1.0, -2.0, 0.7] {
                let model = heisenberg_model(&Heisenberg {
                    sites: vec![s1, s2],
                    bonds: vec![(0, 1, j_ex, 1.0)],
                    field: 0.0,
                })
                .expect("model");
                assert_eq!(model.space.dim(), (s1 + 1) * (s2 + 1));
                let values = spectrum(&model);
                assert!(
                    agree(&values, &coupled(s1, s2, j_ex), 1e-12),
                    "{s1} {s2} {j_ex}: {values:?}"
                );
            }
        }
    }

    /// The spin-1/2 dimer `J S_1 . S_2`: the singlet at `-3 J / 4` and
    /// the triplet at `J / 4`.
    #[test]
    fn spin_half_dimer() {
        let j = 1.3;
        let dimer = heisenberg_model(&Heisenberg {
            sites: vec![1, 1],
            bonds: vec![(0, 1, j, 1.0)],
            field: 0.0,
        })
        .expect("model");
        let (singlet, triplet) = (-3.0 * j / 4.0, j / 4.0);
        assert!(agree(
            &spectrum(&dimer),
            &[singlet, triplet, triplet, triplet],
            1e-12
        ));
    }

    /// The sorted energies of the spin-1/2 dimer with the exchange
    /// `j`, the anisotropy `delta` and the field `h`: `j delta / 4 +- h`
    /// on the parallel spins and `- j delta / 4 +- j / 2` on the
    /// antiparallel ones.
    fn dimer(j: f64, delta: f64, h: f64) -> Vec<f64> {
        let mut values = vec![
            j * delta / 4.0 + h,
            j * delta / 4.0 - h,
            -j * delta / 4.0 + j / 2.0,
            -j * delta / 4.0 - j / 2.0,
        ];
        values.sort_by(f64::total_cmp);
        values
    }

    /// The spin-1/2 dimer takes these energies for any anisotropy:
    /// the isotropic one, the `XX` one (`- j / 2`, twice `0`, `j / 2`)
    /// and a near Ising one. A spin `S` in the field `h` has the
    /// energies `h m`.
    #[test]
    fn xxz_dimer_in_a_field_and_a_spin_in_a_field() {
        for (j, delta, h) in [
            (2.0, 0.5, 0.3),
            (1.0, 1.0, 0.0),
            (1.3, 0.0, 0.0),
            (1.3, 3.0, 0.0),
        ] {
            let model = heisenberg_model(&Heisenberg {
                sites: vec![1, 1],
                bonds: vec![(0, 1, j, delta)],
                field: h,
            })
            .expect("model");
            let expected = dimer(j, delta, h);
            assert!(
                agree(&spectrum(&model), &expected, 1e-12),
                "{j} {delta} {h}: {expected:?}"
            );
        }
        for (s2, h) in [(3, 0.7), (4, -1.5)] {
            let lone = heisenberg_model(&Heisenberg {
                sites: vec![s2],
                bonds: Vec::new(),
                field: h,
            })
            .expect("model");
            let mut expected: Vec<f64> =
                (0..=s2).map(|v| h * (v as f64 - s2 as f64 / 2.0)).collect();
            expected.sort_by(f64::total_cmp);
            assert!(agree(&spectrum(&lone), &expected, 1e-12), "{expected:?}");
        }
    }

    /// A model without a site and a bond that is not between two
    /// distinct sites are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let empty = Heisenberg {
            sites: Vec::new(),
            bonds: Vec::new(),
            field: 0.0,
        };
        assert!(matches!(
            heisenberg_model(&empty),
            Err(Error::InvalidInput(_))
        ));
        for bond in [(0, 0, 1.0, 1.0), (0, 2, 1.0, 1.0), (3, 1, 1.0, 1.0)] {
            let model = Heisenberg {
                sites: vec![1, 1],
                bonds: vec![bond],
                field: 0.0,
            };
            assert!(
                matches!(heisenberg_model(&model), Err(Error::InvalidInput(_))),
                "{bond:?}"
            );
        }
        let ring = Lattice::chain(4, true).expect("lattice");
        assert!(matches!(
            heisenberg_lattice(
                &ring,
                &Exchange {
                    j: vec![1.0],
                    delta: vec![],
                    dm: vec![0.0],
                    field: 0.0,
                }
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The Heisenberg ring is the Heisenberg model with the same bonds,
    /// isotropic and anisotropic, in a field.
    #[test]
    fn heisenberg_ring_is_the_model() {
        let lattice = Lattice::chain(6, true).expect("lattice");
        let bonds = |j: f64, delta: f64| -> Vec<(usize, usize, f64, f64)> {
            (0..6).map(|i| (i, (i + 1) % 6, j, delta)).collect()
        };
        let built = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![1.0],
                delta: vec![1.0],
                dm: vec![0.0],
                field: 0.0,
            },
        )
        .expect("model");
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 6],
            bonds: bonds(1.0, 1.0),
            field: 0.0,
        })
        .expect("model");
        assert!(agree(&spectrum(&built), &spectrum(&model), 1e-14));

        // the same exchange, anisotropy and field on both sides
        let built = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![1.0],
                delta: vec![2.0],
                dm: vec![0.0],
                field: 0.3,
            },
        )
        .expect("model");
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 6],
            bonds: bonds(1.0, 2.0),
            field: 0.3,
        })
        .expect("model");
        assert!(agree(&spectrum(&built), &spectrum(&model), 1e-14));
    }
}
