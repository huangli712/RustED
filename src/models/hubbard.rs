//
// Project : RustED (风荷)
// File    : src/models/hubbard.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hubbard cluster and its chain, atom and dimer special
//           cases
//

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::complex::Complex;
use crate::error::Error;
use crate::models::Model;
use crate::ops::{Elem, Expr, Term};

/// A Hubbard cluster of `n_sites` sites with one orbital per site, in
/// the form of the Feynman reference: the spin-orbital `(i, sigma)`
/// is the mode `2 i + sigma` (`sigma` 0 up, 1 down) and
/// `K = sum_i eps_i n_i + sum_i U_i n_iup n_idn - mu N
/// + sum_(i,j,t) t sum_sigma (c^dag_is c_js + c^dag_js c_is)`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty cluster, lists of the
/// wrong lengths or a bond that is not between two distinct sites, and
/// the errors of `Space::new`.
pub fn hubbard_cluster(
    n_sites: usize,
    eps: &[f64],
    hopping: &[(usize, usize, f64)],
    u: &[f64],
    mu: f64,
) -> Result<Model, Error> {
    if n_sites == 0 {
        return Err(Error::InvalidInput(
            "hubbard_cluster: at least one site".to_owned(),
        ));
    }
    if eps.len() != n_sites || u.len() != n_sites {
        return Err(Error::InvalidInput(format!(
            "hubbard_cluster: one eps and one U per site, got {} and {} for {n_sites} sites",
            eps.len(),
            u.len()
        )));
    }
    for &(i, j, _) in hopping {
        if i >= n_sites || j >= n_sites || i == j {
            return Err(Error::InvalidInput(format!(
                "hubbard_cluster: the bond ({i}, {j}) is not between two distinct sites"
            )));
        }
    }
    let ids: Vec<FactorId> = (0..2 * n_sites).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .map(|id| Factor::Fermion {
                site: id.index() / 2,
                orbital: 0,
                spin: if id.index() % 2 == 0 {
                    Spin::Up
                } else {
                    Spin::Down
                },
            })
            .collect(),
    )?;
    let at = |site: usize, spin: usize| ids[2 * site + spin];
    let mut terms = Vec::new();
    for site in 0..n_sites {
        for spin in 0..2 {
            terms.push(Term::new(
                Complex::from(eps[site] - mu),
                vec![Elem::Number(at(site, spin))],
            ));
        }
        terms.push(Term::new(
            Complex::from(u[site]),
            vec![Elem::Number(at(site, 0)), Elem::Number(at(site, 1))],
        ));
    }
    for &(i, j, t) in hopping {
        for (src, dst) in [(j, i), (i, j)] {
            for spin in 0..2 {
                terms.push(Term::new(
                    Complex::from(t),
                    vec![Elem::Create(at(dst, spin)), Elem::Annihilate(at(src, spin))],
                ));
            }
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
}

/// A chain of `n_sites` Hubbard sites with the nearest-neighbour
/// hopping amplitude `t`, the interaction `u` and the chemical
/// potential `mu` (see `hubbard_cluster`).
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_chain(n_sites: usize, t: f64, u: f64, mu: f64) -> Result<Model, Error> {
    let eps = vec![0.0; n_sites];
    let us = vec![u; n_sites];
    let bonds: Vec<(usize, usize, f64)> = (0..n_sites.saturating_sub(1))
        .map(|i| (i, i + 1, t))
        .collect();
    hubbard_cluster(n_sites, &eps, &bonds, &us, mu)
}

/// The Hubbard atom on one site with the interaction `u` and the
/// chemical potential `mu`.
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_atom(u: f64, mu: f64) -> Result<Model, Error> {
    hubbard_chain(1, 0.0, u, mu)
}

/// The Hubbard dimer with the hopping amplitude `t`, the interaction
/// `u` and the chemical potential `mu`.
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_dimer(t: f64, u: f64, mu: f64) -> Result<Model, Error> {
    hubbard_chain(2, t, u, mu)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Sector;

    /// The cluster equals a hand-written expression, entry by entry.
    #[test]
    fn cluster_matches_a_hand_written_expression() {
        let (t, u, mu) = (0.4, 1.3, -0.2);
        let dimer = hubbard_dimer(t, u, mu).expect("dimer");
        let m = |site: usize, spin: Spin| dimer.mode(site, spin);
        let hand = Expr::from_terms(vec![
            Term::new(
                Complex::from(u),
                vec![Elem::Number(m(0, Spin::Up)), Elem::Number(m(0, Spin::Down))],
            ),
            Term::new(
                Complex::from(u),
                vec![Elem::Number(m(1, Spin::Up)), Elem::Number(m(1, Spin::Down))],
            ),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(0, Spin::Up))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(0, Spin::Down))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(1, Spin::Up))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(1, Spin::Down))]),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(1, Spin::Up)),
                    Elem::Annihilate(m(0, Spin::Up)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(0, Spin::Up)),
                    Elem::Annihilate(m(1, Spin::Up)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(1, Spin::Down)),
                    Elem::Annihilate(m(0, Spin::Down)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(0, Spin::Down)),
                    Elem::Annihilate(m(1, Spin::Down)),
                ],
            ),
        ]);
        let all = Sector::new(&dimer.space, &[]).expect("sector");
        let a = dimer
            .hamiltonian
            .transitions(&dimer.space, &all, &all, 0.0)
            .expect("table");
        let b = hand
            .transitions(&dimer.space, &all, &all, 0.0)
            .expect("table");
        assert_eq!(a.entries().len(), b.entries().len());
        for (x, y) in a.entries().iter().zip(b.entries()) {
            assert_eq!((x.row, x.col), (y.row, y.col));
            let tol = 1e-15 * (1.0 + x.value.abs());
            assert!((x.value - y.value).abs() <= tol, "{x:?} vs {y:?}");
        }
        assert_eq!(dimer.mode(1, Spin::Down).index(), 3);
    }

    /// Inconsistent parameters are rejected.
    #[test]
    fn rejects_inconsistent_parameters() {
        for bad in [
            hubbard_cluster(0, &[], &[], &[], 0.0),
            hubbard_cluster(2, &[0.0], &[], &[1.0, 1.0], 0.0),
            hubbard_cluster(2, &[0.0, 0.0], &[(0, 0, 1.0)], &[1.0, 1.0], 0.0),
            hubbard_cluster(2, &[0.0, 0.0], &[(0, 5, 1.0)], &[1.0, 1.0], 0.0),
        ] {
            assert!(matches!(bad, Err(Error::InvalidInput(_))));
        }
    }
}
