//
// Project : RustED (风荷)
// File    : src/operators/spin.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : spin operator constructors as expressions
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::operators::{Elem, Expr, Term};

use crate::operators::constant;

/// The `S^z` operator of the spin `site`.
pub fn spin_sz(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sz(site)])
}

/// The raising operator `S^+` of the spin `site`.
pub fn spin_splus(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Splus(site)])
}

/// The lowering operator `S^-` of the spin `site`.
pub fn spin_sminus(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sminus(site)])
}

/// The exchange `S_i . S_j` of two distinct spin sites `i` and `j`,
/// `S_i^z S_j^z + (S_i^+ S_j^- + S_i^- S_j^+) / 2`.
pub fn spin_dot(i: FactorId, j: FactorId) -> Expr {
    let half = Complex::from(0.5);
    Expr::new(Complex::ONE, vec![Elem::Sz(i), Elem::Sz(j)])
        + Expr::new(half, vec![Elem::Splus(i), Elem::Sminus(j)])
        + Expr::new(half, vec![Elem::Sminus(i), Elem::Splus(j)])
}

/// Twice the spin of the `site` of the `space`, which must be a spin
/// site.
pub(crate) fn spin_of(space: &Space, site: FactorId) -> Result<usize, Error> {
    if site.index() < space.n_factors()
        && let Factor::Spin { s2, .. } = space.factor(site)
    {
        return Ok(*s2);
    }
    Err(Error::InvalidInput(format!(
        "spin_of: the factor {site:?} is not a spin site"
    )))
}

/// The square of the total spin of the `sites` of the `space`,
/// `sum_i s_i (s_i + 1) + 2 sum_{i < j} S_i . S_j`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a site that is not a spin site.
pub fn spin_total_squared(space: &Space, sites: &[FactorId]) -> Result<Expr, Error> {
    let mut isotropic = 0.0;
    for &site in sites {
        let s = spin_of(space, site)? as f64 / 2.0;
        isotropic += s * (s + 1.0);
    }
    let mut expr = constant(Complex::from(isotropic));
    for (a, &i) in sites.iter().enumerate() {
        for &j in &sites[a + 1..] {
            expr = expr + spin_dot(i, j).scale(Complex::from(2.0));
        }
    }
    Ok(expr)
}

/// Reserve both fermion modes for one spin, in either coupling tree.
pub(crate) fn take_spin_pair(
    space: &Space,
    taken: &mut [bool],
    (up, down): (FactorId, FactorId),
    caller: &str,
) -> Result<(), Error> {
    for id in [up, down] {
        space.check_fermion(id, caller)?;
        if taken[id.index()] {
            return Err(Error::InvalidInput(format!(
                "{caller}: the mode {} lies in two pairs",
                id.index()
            )));
        }
        taken[id.index()] = true;
    }
    Ok(())
}

/// The spin sites in factor order and the fermion modes taken by the
/// pairs. Both the coupled basis and its Casimir use these objects.
pub(crate) fn coupled_spins(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
    caller: &str,
) -> Result<(Vec<FactorId>, Vec<bool>), Error> {
    let mut taken = vec![false; space.n_factors()];
    for &pair in pairs {
        take_spin_pair(space, &mut taken, pair, caller)?;
    }
    let sites: Vec<_> = (0..space.n_factors())
        .map(FactorId::new)
        .filter(|&id| matches!(space.factor(id), Factor::Spin { .. }))
        .collect();
    if pairs.is_empty() && sites.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: there is no spin to couple"
        )));
    }
    Ok((sites, taken))
}

/// Total spin squared of all spin sites and the specified fermion pairs.
/// An empty or doubly occupied pair is a singlet. For distinct objects
/// the cross term is `2 Sz_i Sz_j + S_i^+ S_j^- + S_i^- S_j^+`.
pub(crate) fn coupled_spin_squared(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
) -> Result<Expr, Error> {
    let (sites, _) = coupled_spins(space, pairs, "build_blocks")?;
    let mut terms = Vec::new();
    for &(up, down) in pairs {
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(up)]));
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(down)]));
        terms.push(Term::new(
            Complex::from(-1.5),
            vec![Elem::Number(up), Elem::Number(down)],
        ));
    }
    let half = Complex::from(0.5);
    for (i, &(up, down)) in pairs.iter().enumerate() {
        for &(up_j, down_j) in &pairs[i + 1..] {
            for (mode, z) in [(up, half), (down, -half)] {
                terms.push(Term::new(z, vec![Elem::Number(mode), Elem::Number(up_j)]));
                terms.push(Term::new(
                    -z,
                    vec![Elem::Number(mode), Elem::Number(down_j)],
                ));
            }
            for (a, b, c, d) in [(up, down, down_j, up_j), (down, up, up_j, down_j)] {
                terms.push(Term::new(
                    Complex::ONE,
                    vec![
                        Elem::Create(a),
                        Elem::Annihilate(b),
                        Elem::Create(c),
                        Elem::Annihilate(d),
                    ],
                ));
            }
        }
        for &site in &sites {
            terms.push(Term::new(
                Complex::ONE,
                vec![Elem::Number(up), Elem::Sz(site)],
            ));
            terms.push(Term::new(
                -Complex::ONE,
                vec![Elem::Number(down), Elem::Sz(site)],
            ));
            for (a, b, flip) in [
                (up, down, Elem::Sminus(site)),
                (down, up, Elem::Splus(site)),
            ] {
                terms.push(Term::new(
                    Complex::ONE,
                    vec![Elem::Create(a), Elem::Annihilate(b), flip],
                ));
            }
        }
    }
    let mut total = Expr::from_terms(terms);
    if !sites.is_empty() {
        total = total + spin_total_squared(space, &sites)?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::{Sector, Spin};

    use crate::dense::eigh;

    /// The total spin squared on two spin-1/2 sites has eigenvalues `0`
    /// (singlet) and `2` (triplet), and non-spin factors are rejected.
    #[test]
    fn spin_operators_and_total_squared() {
        let space = Space::new(vec![
            Factor::Spin { site: 0, s2: 1 },
            Factor::Spin { site: 1, s2: 1 },
        ])
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let sites = [FactorId::new(0), FactorId::new(1)];
        let s2 = spin_total_squared(&space, &sites).expect("total spin");
        let block = s2.assemble(&space, &sector, &sector, 0.0).expect("block");
        let mut evals = eigh(&block).expect("eigh").0;
        evals.sort_by(f64::total_cmp);
        for (found, expected) in evals.iter().zip([0.0, 2.0, 2.0, 2.0]) {
            assert!((found - expected).abs() < 1e-12, "{found} vs {expected}");
        }

        let mixed = Space::new(vec![
            Factor::Spin { site: 0, s2: 1 },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("space");
        assert!(matches!(
            spin_total_squared(&mixed, &[FactorId::new(0), FactorId::new(1)]),
            Err(Error::InvalidInput(_))
        ));
    }
}
