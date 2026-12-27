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

/// The parameters of a Kanamori cluster: `n_sites` sites with
/// `n_orbitals` orbitals each, the site-orbital `m = site n_orbitals + o`.
#[derive(Clone, Debug)]
pub struct KanamoriParams {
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
    pub up: Vec<f64>,

    /// The Hund `J`, per site-orbital.
    pub j: Vec<f64>,

    /// The chemical potential.
    pub mu: f64,
}

impl KanamoriParams {
    /// A one-site cluster with `n_orbitals` orbitals, the uniform
    /// couplings `u`, `up` and `j`, and no one-body part.
    pub fn uniform(n_orbitals: usize, u: f64, up: f64, j: f64) -> KanamoriParams {
        KanamoriParams {
            n_sites: 1,
            n_orbitals,
            eps: vec![0.0; n_orbitals],
            hopping: Vec::new(),
            u: vec![u; n_orbitals],
            up: vec![up; n_orbitals],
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
pub fn kanamori_cluster(params: &KanamoriParams) -> Result<Model, Error> {
    let (n_sites, n_orbital) = (params.n_sites, params.n_orbitals);
    let n = n_sites * n_orbital;
    if n_sites == 0 || n_orbital == 0 {
        return Err(Error::InvalidInput(
            "kanamori_cluster: at least one site and one orbital".to_owned(),
        ));
    }
    let lengths = [
        ("eps", params.eps.len()),
        ("u", params.u.len()),
        ("up", params.up.len()),
        ("j", params.j.len()),
    ];
    for (name, len) in lengths {
        if len != n {
            return Err(Error::InvalidInput(format!(
                "kanamori_cluster: one {name} per site-orbital, got {len} for {n}"
            )));
        }
    }
    for &(i, j, _) in &params.hopping {
        if i >= n || j >= n || i == j {
            return Err(Error::InvalidInput(format!(
                "kanamori_cluster: the bond ({i}, {j}) is not between two distinct site-orbitals"
            )));
        }
    }
    let ids: Vec<FactorId> = (0..2 * n).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .map(|id| Factor::Fermion {
                site: (id.index() / 2) / n_orbital,
                orbital: (id.index() / 2) % n_orbital,
                spin: if id.index() % 2 == 0 {
                    Spin::Up
                } else {
                    Spin::Down
                },
            })
            .collect(),
    )?;
    let at = |m: usize, spin: usize| ids[2 * m + spin];
    let number = |coef: f64, modes: &[usize]| {
        Term::new(
            Complex::from(coef),
            modes.iter().map(|&a| Elem::Number(ids[a])).collect(),
        )
    };
    let product = |coef: f64, ops: [(bool, usize); 4]| {
        Term::new(
            Complex::from(coef),
            ops.iter()
                .map(|&(create, a)| {
                    if create {
                        Elem::Create(ids[a])
                    } else {
                        Elem::Annihilate(ids[a])
                    }
                })
                .collect(),
        )
    };

    let mut terms = Vec::new();
    for m in 0..n {
        for spin in 0..2 {
            terms.push(number(params.eps[m] - params.mu, &[2 * m + spin]));
        }
        terms.push(number(params.u[m], &[2 * m, 2 * m + 1]));
    }
    for site in 0..n_sites {
        for o in 0..n_orbital {
            let m = site * n_orbital + o;
            for o2 in o + 1..n_orbital {
                let m2 = site * n_orbital + o2;
                let up = 0.5 * (params.up[m] + params.up[m2]);
                let j = 0.5 * (params.j[m] + params.j[m2]);
                terms.push(number(up - j, &[2 * m, 2 * m2]));
                terms.push(number(up - j, &[2 * m + 1, 2 * m2 + 1]));
                terms.push(number(up, &[2 * m, 2 * m2 + 1]));
                terms.push(number(up, &[2 * m + 1, 2 * m2]));
                terms.push(product(
                    -j,
                    [
                        (true, 2 * m),
                        (false, 2 * m + 1),
                        (true, 2 * m2 + 1),
                        (false, 2 * m2),
                    ],
                ));
                terms.push(product(
                    -j,
                    [
                        (true, 2 * m + 1),
                        (false, 2 * m),
                        (true, 2 * m2),
                        (false, 2 * m2 + 1),
                    ],
                ));
                terms.push(product(
                    j,
                    [
                        (true, 2 * m),
                        (true, 2 * m + 1),
                        (false, 2 * m2 + 1),
                        (false, 2 * m2),
                    ],
                ));
                terms.push(product(
                    j,
                    [
                        (true, 2 * m2),
                        (true, 2 * m2 + 1),
                        (false, 2 * m + 1),
                        (false, 2 * m),
                    ],
                ));
            }
        }
    }
    for &(i, j, t) in &params.hopping {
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

/// The spin-flip and pair-hopping terms of the Kanamori interaction on
/// `norb` orbitals with the Hund's coupling `j`.
pub fn kanamori_offdiag_terms(norb: usize, j: f64) -> Vec<Term> {
    let product = |z: f64, ops: [(usize, bool); 4]| {
        Term::new(
            Complex::from(z),
            ops.iter()
                .map(|&(mode, cre)| {
                    let id = FactorId::new(mode);
                    if cre {
                        Elem::Create(id)
                    } else {
                        Elem::Annihilate(id)
                    }
                })
                .collect(),
        )
    };
    let mut out = Vec::new();
    for a in 0..norb {
        for b in a + 1..norb {
            let (au, ad, bu, bd) = (a, norb + a, b, norb + b);
            out.push(product(
                -j,
                [(au, true), (ad, false), (bd, true), (bu, false)],
            ));
            out.push(product(
                -j,
                [(bu, true), (bd, false), (ad, true), (au, false)],
            ));
            out.push(product(
                j,
                [(au, true), (ad, true), (bd, false), (bu, false)],
            ));
            out.push(product(
                j,
                [(bu, true), (bd, true), (ad, false), (au, false)],
            ));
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
        let cluster = kanamori_cluster(&KanamoriParams::uniform(2, u, up, j)).expect("cluster");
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
    fn reduces_to_the_hubbard_cluster() {
        let eps = [0.1, -0.2];
        let hopping = [(0, 1, 0.4)];
        let u = [1.5, 0.7];
        let mu = 0.25;
        let params = KanamoriParams {
            n_sites: 1,
            n_orbitals: 2,
            eps: eps.to_vec(),
            hopping: hopping.to_vec(),
            u: u.to_vec(),
            up: vec![0.0; 2],
            j: vec![0.0; 2],
            mu,
        };
        let kanamori = kanamori_cluster(&params).expect("cluster");
        let hubbard = hubbard_cluster(2, &eps, &hopping, &u, mu).expect("cluster");
        assert!(distance(&kanamori, &hubbard) < 1e-13);
    }

    /// Inconsistent parameters are rejected.
    #[test]
    fn rejects_inconsistent_parameters() {
        let bad = KanamoriParams {
            n_sites: 0,
            ..KanamoriParams::uniform(2, 1.0, 0.8, 0.2)
        };
        assert!(kanamori_cluster(&bad).is_err());
        let mut bad = KanamoriParams::uniform(2, 1.0, 0.8, 0.2);
        bad.j.pop();
        assert!(kanamori_cluster(&bad).is_err());
        let mut bad = KanamoriParams::uniform(2, 1.0, 0.8, 0.2);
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
