//
// Project : RustED (风荷)
// File    : src/models/model.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a preset model: its space, its modes and its Hamiltonian; the
//           modes of the one-orbital cluster and the checks of the builders
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, Spin};
use crate::operators::{Elem, Expr, Term};

/// A preset model: `n_orbitals` orbitals per site. In a cluster the
/// spin-orbital `(site, orbital, spin)` is the factor
/// `2 (site n_orbitals + orbital) + spin` (`spin` 0 up, 1 down); an
/// impurity model lists the up orbitals before the down ones.
/// `Model::mode_of` finds the mode in either layout.
#[derive(Clone)]
pub struct Model {
    /// The Hilbert space.
    pub space: Space,

    /// The Hamiltonian.
    pub hamiltonian: Expr,

    /// Orbitals per site.
    pub n_orbitals: usize,
}

impl Model {
    /// The mode of `site`, `orbital` and `spin`: the factor carrying
    /// these labels, the numbering of a cluster when the space holds no
    /// such mode.
    pub fn mode_of(&self, site: usize, orbital: usize, spin: Spin) -> FactorId {
        (0..self.space.n_factors())
            .map(FactorId::new)
            .find(|&id| {
                matches!(
                    self.space.factor(id),
                    Factor::Fermion {
                        site: s,
                        orbital: o,
                        spin: sp,
                    } if *s == site && *o == orbital && *sp == spin
                )
            })
            // the numbering of the cluster, formed for a mode the space
            // does not hold
            .unwrap_or_else(|| {
                let cluster =
                    2 * (site * self.n_orbitals + orbital) + usize::from(spin == Spin::Down);
                FactorId::new(cluster)
            })
    }

    /// The mode of the first orbital of `site` with the spin `spin`.
    pub fn mode(&self, site: usize, spin: Spin) -> FactorId {
        self.mode_of(site, 0, spin)
    }
}

/// The factors of `sites` sites with one mode of each spin, the mode
/// `2 * site + spin`.
pub(super) fn fermions(sites: usize) -> Vec<Factor> {
    (0..2 * sites)
        .map(|index| Factor::Fermion {
            site: index / 2,
            orbital: 0,
            spin: if index % 2 == 0 { Spin::Up } else { Spin::Down },
        })
        .collect()
}

/// The mode of the spin `spin` on the site `site`, the spin `0` up and
/// `1` down.
pub(super) fn at(site: usize, spin: usize) -> FactorId {
    FactorId::new(2 * site + spin)
}

/// The terms of `- mu N` over the `sites` sites.
pub(super) fn chemical_potential(sites: usize, mu: f64) -> Vec<Term> {
    let mut terms = Vec::new();
    if mu != 0.0 {
        for site in 0..sites {
            for spin in 0..2 {
                terms.push(Term::new(
                    Complex::from(-mu),
                    vec![Elem::Number(at(site, spin))],
                ));
            }
        }
    }
    terms
}

/// Check the bonds of a builder: every bond `(i, j)` between two
/// distinct of the `n` `what` (sites, bath sites, site-orbitals), the
/// errors naming `caller`.
pub(super) fn check_bonds(
    bonds: impl IntoIterator<Item = (usize, usize)>,
    n: usize,
    what: &str,
    caller: &str,
) -> Result<(), Error> {
    for (i, j) in bonds {
        if i >= n || j >= n || i == j {
            return Err(Error::InvalidInput(format!(
                "{caller}: the bond ({i}, {j}) is not between two distinct {what}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::models::LocalHamiltonian;

    use crate::models::impurity_model;

    /// `Model::mode_of` finds the impurity modes by their labels: with
    /// two orbitals the down modes follow the up ones instead of being
    /// interleaved with them as in a cluster.
    #[test]
    fn mode_of_finds_the_modes_of_two_orbitals() {
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: 2.0,
            j: 0.0,
            delta: 0.0,
            bz: 0.0,
        };
        let model = impurity_model(&ham, &[], None).expect("model");
        for orbital in 0..2 {
            for spin in [Spin::Up, Spin::Down] {
                let id = model.mode_of(0, orbital, spin);
                assert_eq!(
                    *model.space.factor(id),
                    Factor::Fermion {
                        site: 0,
                        orbital,
                        spin
                    }
                );
            }
        }
        assert_eq!(model.mode_of(0, 0, Spin::Down).index(), 2);
    }

    /// The labels are matched before any numbering is formed: the
    /// largest site index of a stored mode does not overflow on the way.
    #[test]
    fn mode_of_matches_a_large_label() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: usize::MAX,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: usize::MAX,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        let model = Model {
            space,
            hamiltonian: Expr::from_terms(Vec::new()),
            n_orbitals: 1,
        };
        assert_eq!(model.mode_of(usize::MAX, 0, Spin::Up), FactorId::new(0));
        assert_eq!(model.mode_of(usize::MAX, 0, Spin::Down), FactorId::new(1));
    }
}
