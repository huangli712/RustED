//
// Project : RustED (风荷)
// File    : src/models/kanamori.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the rotationally invariant Kanamori interaction of a
//           multi-orbital cluster, in the form of the Feynman reference
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, Spin};
use crate::models::Model;
use crate::operators::{Elem, Expr, Term};

use crate::models::model::check_bonds;

/// The parameters of a Kanamori cluster: `n_sites` sites with
/// `n_orbitals` orbitals each, the site-orbital `m = site n_orbitals + o`.
#[derive(Clone, Debug)]
pub struct Kanamori {
    /// Number of sites.
    pub n_sites: usize,

    /// Orbitals per site.
    pub n_orbitals: usize,

    /// The on-site energies, per site-orbital.
    pub eps: Vec<f64>,

    /// The hoppings `(m, m', t)` between distinct site-orbitals.
    pub hopping: Vec<(usize, usize, f64)>,

    /// The intra-orbital `U`, per site-orbital.
    pub u: Vec<f64>,

    /// The inter-orbital `U'`, per site-orbital.
    pub u_prime: Vec<f64>,

    /// The Hund `J`, per site-orbital.
    pub j: Vec<f64>,

    /// The chemical potential.
    pub mu: f64,
}

impl Kanamori {
    /// A one-site cluster with `n_orbitals` orbitals, the uniform
    /// couplings `u`, `u_prime` and `j`, and no one-body part.
    pub fn uniform(n_orbitals: usize, u: f64, u_prime: f64, j: f64) -> Kanamori {
        Kanamori {
            n_sites: 1,
            n_orbitals,
            eps: vec![0.0; n_orbitals],
            hopping: Vec::new(),
            u: vec![u; n_orbitals],
            u_prime: vec![u_prime; n_orbitals],
            j: vec![j; n_orbitals],
            mu: 0.0,
        }
    }
}

/// A cluster with the Kanamori interaction, in the form of the Feynman
/// reference: the spin-orbital `(m, sigma)` is the mode
/// `2 m + sigma`; the one-body part `sum_m eps_m n_m - mu N` and the
/// hoppings `t (c^dag_m's c_ms + h.c.)`; the interaction
/// `sum_m U_m n_mup n_mdn` and, between the orbitals `m < m'` of a
/// site (the averages of their `U'` and `J`),
/// `(U' - J)(n_mup n_m'up + n_mdn n_m'dn) + U'(n_mup n_m'dn + n_mdn n_m'up)
/// - J (S^+_m S^-_m' + S^-_m S^+_m') + J (P^dag_mm' + P_mm')`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty cluster, lists of the
/// wrong lengths or a bond that is not between two distinct
/// site-orbitals, and the errors of `Space::new`.
pub fn kanamori_cluster(parameters: &Kanamori) -> Result<Model, Error> {
    let (n_sites, n_orbital) = (parameters.n_sites, parameters.n_orbitals);
    let n = n_sites * n_orbital;
    if n_sites == 0 || n_orbital == 0 {
        return Err(Error::InvalidInput(
            "kanamori_cluster: at least one site and one orbital".to_owned(),
        ));
    }
    let lengths = [
        ("eps", parameters.eps.len()),
        ("u", parameters.u.len()),
        ("u_prime", parameters.u_prime.len()),
        ("j", parameters.j.len()),
    ];
    for (name, len) in lengths {
        if len != n {
            return Err(Error::InvalidInput(format!(
                "kanamori_cluster: one {name} per site-orbital, got {len} for {n}"
            )));
        }
    }
    check_bonds(
        parameters.hopping.iter().map(|&(i, j, _)| (i, j)),
        n,
        "site-orbitals",
        "kanamori_cluster",
    )?;
    let space = Space::new(
        (0..2 * n)
            .map(|k| Factor::Fermion {
                site: (k / 2) / n_orbital,
                orbital: (k / 2) % n_orbital,
                spin: if k % 2 == 0 { Spin::Up } else { Spin::Down },
            })
            .collect(),
    )?;
    let at = |m: usize, spin: usize| FactorId::new(2 * m + spin);
    let number = |coef: f64, modes: &[usize]| {
        Term::new(
            Complex::from(coef),
            modes
                .iter()
                .map(|&a| Elem::Number(FactorId::new(a)))
                .collect(),
        )
    };

    let mut terms = Vec::new();
    for m in 0..n {
        for spin in 0..2 {
            terms.push(number(parameters.eps[m] - parameters.mu, &[2 * m + spin]));
        }
        terms.push(number(parameters.u[m], &[2 * m, 2 * m + 1]));
    }
    for site in 0..n_sites {
        for o in 0..n_orbital {
            let m = site * n_orbital + o;
            for o2 in o + 1..n_orbital {
                let m2 = site * n_orbital + o2;
                let u_prime = 0.5 * (parameters.u_prime[m] + parameters.u_prime[m2]);
                let j = 0.5 * (parameters.j[m] + parameters.j[m2]);
                terms.push(number(u_prime - j, &[2 * m, 2 * m2]));
                terms.push(number(u_prime - j, &[2 * m + 1, 2 * m2 + 1]));
                terms.push(number(u_prime, &[2 * m, 2 * m2 + 1]));
                terms.push(number(u_prime, &[2 * m + 1, 2 * m2]));
                terms.extend(offdiag(at(m, 0), at(m, 1), at(m2, 0), at(m2, 1), j));
            }
        }
    }
    for &(i, j, t) in &parameters.hopping {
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
        n_orbitals: n_orbital,
    })
}

/// The spin-flip and pair-hopping terms of the Kanamori interaction
/// between the orbitals of the modes `(au, ad)` and `(bu, bd)`, up and
/// down, with the Hund's coupling `j`:
/// `- j (S^+_a S^-_b + S^-_a S^+_b) + j (P^dag_ab + P_ab)`.
fn offdiag(au: FactorId, ad: FactorId, bu: FactorId, bd: FactorId, j: f64) -> [Term; 4] {
    let pair = |z: f64, ops: [Elem; 4]| Term::new(Complex::from(z), ops.to_vec());
    [
        pair(
            -j,
            [
                Elem::Create(au),
                Elem::Annihilate(ad),
                Elem::Create(bd),
                Elem::Annihilate(bu),
            ],
        ),
        pair(
            -j,
            [
                Elem::Create(bu),
                Elem::Annihilate(bd),
                Elem::Create(ad),
                Elem::Annihilate(au),
            ],
        ),
        pair(
            j,
            [
                Elem::Create(au),
                Elem::Create(ad),
                Elem::Annihilate(bd),
                Elem::Annihilate(bu),
            ],
        ),
        pair(
            j,
            [
                Elem::Create(bu),
                Elem::Create(bd),
                Elem::Annihilate(ad),
                Elem::Annihilate(au),
            ],
        ),
    ]
}

/// The spin-flip and pair-hopping terms of the Kanamori interaction on
/// `norb` orbitals with the Hund's coupling `j`, the modes of an
/// impurity: the orbital `a` the modes `a` up and `norb + a` down.
pub(super) fn kanamori_offdiag_terms(norb: usize, j: f64) -> Vec<Term> {
    let mut out = Vec::new();
    for a in 0..norb {
        for b in a + 1..norb {
            let (au, ad, bu, bd) = (
                FactorId::new(a),
                FactorId::new(norb + a),
                FactorId::new(b),
                FactorId::new(norb + b),
            );
            out.extend(offdiag(au, ad, bu, bd, j));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::Sector;

    use crate::models::hubbard_cluster;

    /// Largest distance between the two expressions on the full space.
    fn distance(a: &Model, b: &Model) -> f64 {
        // The orbital and site labels can differ for the same mode ordering.
        let left = Sector::new(&a.space, &[]).expect("sector");
        let right = Sector::new(&b.space, &[]).expect("sector");
        assert_eq!(left.states(), right.states());
        let x = a
            .hamiltonian
            .transitions(&a.space, &left, &left, 0.0)
            .expect("table");
        let y = b
            .hamiltonian
            .transitions(&b.space, &right, &right, 0.0)
            .expect("table");
        assert_eq!(x.entries().len(), y.entries().len());
        x.entries()
            .iter()
            .zip(y.entries())
            .map(|(p, q)| {
                assert_eq!((p.row, p.col), (q.row, q.col));
                (p.value - q.value).abs()
            })
            .fold(0.0, f64::max)
    }

    /// The two-orbital cluster equals the hand-written Kanamori form
    /// with ordered orbital pairs.
    #[test]
    fn cluster_matches_a_hand_written_expression() {
        let (u, up, j) = (2.0, 1.2, 0.3);
        let cluster = kanamori_cluster(&Kanamori::uniform(2, u, up, j)).expect("cluster");
        let at = |m: usize, s: usize| FactorId::new(2 * m + s);
        let mut hand = Vec::new();
        for m in 0..2 {
            hand.push(Term::new(
                Complex::from(u),
                vec![Elem::Number(at(m, 0)), Elem::Number(at(m, 1))],
            ));
        }
        for a in 0..2 {
            hand.push(Term::new(
                Complex::from(-j),
                vec![Elem::Number(at(0, a)), Elem::Number(at(1, a))],
            ));
            for b in 0..2 {
                hand.push(Term::new(
                    Complex::from(up),
                    vec![Elem::Number(at(0, a)), Elem::Number(at(1, b))],
                ));
            }
        }
        for (m, mp) in [(0, 1), (1, 0)] {
            hand.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 1)),
                    Elem::Create(at(mp, 0)),
                    Elem::Annihilate(at(m, 0)),
                    Elem::Annihilate(at(mp, 1)),
                ],
            ));
            hand.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 0)),
                    Elem::Create(at(m, 1)),
                    Elem::Annihilate(at(mp, 1)),
                    Elem::Annihilate(at(mp, 0)),
                ],
            ));
        }
        let hand = Model {
            space: cluster.space.clone(),
            hamiltonian: Expr::from_terms(hand),
            n_orbitals: 2,
        };
        assert!(distance(&cluster, &hand) < 1e-14);
        assert_eq!(cluster.mode_of(0, 1, Spin::Down).index(), 3);
    }

    /// With `U' = J = 0` the Kanamori cluster is the Hubbard cluster.
    #[test]
    fn kanamori_reduces_to_the_hubbard_cluster() {
        let eps = [0.1, -0.2];
        let hopping = [(0, 1, 0.4)];
        let u = [1.5, 0.7];
        let mu = 0.25;
        let parameters = Kanamori {
            n_sites: 1,
            n_orbitals: 2,
            eps: eps.to_vec(),
            hopping: hopping.to_vec(),
            u: u.to_vec(),
            u_prime: vec![0.0; 2],
            j: vec![0.0; 2],
            mu,
        };
        let kanamori = kanamori_cluster(&parameters).expect("cluster");
        let hubbard = hubbard_cluster(2, &eps, &hopping, &u, mu).expect("cluster");
        assert!(distance(&kanamori, &hubbard) < 1e-13);
    }

    /// Inconsistent parameters are refused.
    #[test]
    fn inconsistent_parameters_are_refused() {
        let bad = Kanamori {
            n_sites: 0,
            ..Kanamori::uniform(2, 1.0, 0.8, 0.2)
        };
        assert!(kanamori_cluster(&bad).is_err());
        let mut bad = Kanamori::uniform(2, 1.0, 0.8, 0.2);
        bad.j.pop();
        assert!(kanamori_cluster(&bad).is_err());
        let mut bad = Kanamori::uniform(2, 1.0, 0.8, 0.2);
        bad.hopping.push((1, 1, 0.5));
        assert!(kanamori_cluster(&bad).is_err());
    }

    /// The spin-flip and pair-hopping terms are the hand-written
    /// strings and come in Hermitian pairs.
    #[test]
    fn kanamori_offdiag_terms_are_the_strings() {
        let (au, ad, bu, bd) = (
            FactorId::new(0),
            FactorId::new(2),
            FactorId::new(1),
            FactorId::new(3),
        );
        let terms = kanamori_offdiag_terms(2, 0.4);
        assert_eq!(terms.len(), 4);
        assert_eq!(
            terms[0].ops,
            vec![
                Elem::Create(au),
                Elem::Annihilate(ad),
                Elem::Create(bd),
                Elem::Annihilate(bu)
            ]
        );
        assert_eq!(terms[0].coef.at(0.0), Complex::from(-0.4));
        assert_eq!(
            terms[1].ops,
            terms[0]
                .ops
                .iter()
                .rev()
                .map(Elem::dagger)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            terms[2].ops,
            vec![
                Elem::Create(au),
                Elem::Create(ad),
                Elem::Annihilate(bd),
                Elem::Annihilate(bu)
            ]
        );
        assert_eq!(terms[2].coef.at(0.0), Complex::from(0.4));
        assert_eq!(
            terms[3].ops,
            terms[2]
                .ops
                .iter()
                .rev()
                .map(Elem::dagger)
                .collect::<Vec<_>>()
        );
        assert_eq!(kanamori_offdiag_terms(3, 0.4).len(), 12);
    }
}
