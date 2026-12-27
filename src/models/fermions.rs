//
// Project : RustED
// File    : src/models/fermions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two spin orbitals per site and their chemical potential
//

use fir::complex::Complex;

use crate::hilbert::{Factor, FactorId, Spin};
use crate::operators::{Elem, Term};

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
