//
// Project : RustED (风荷)
// File    : src/operators/spin.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : spin operator constructors as expressions
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr};

use crate::hilbert::check_distinct;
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

/// The square of the total spin of the distinct `sites` of the `space`,
/// `sum_i s_i (s_i + 1) + 2 sum_{i < j} S_i . S_j`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a site that is not a spin site or
/// that is named twice.
pub fn spin_total_squared(space: &Space, sites: &[FactorId]) -> Result<Expr, Error> {
    check_distinct(sites, "spin_total_squared")?;
    let mut isotropic = 0.0;
    for &site in sites {
        let s = space.check_spin(site, "spin_total_squared")? as f64 / 2.0;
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

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::{Factor, Spin};

    use crate::dense::eigh;
    use crate::testing::whole_sector;

    /// The total spin squared on two spin-1/2 sites has eigenvalues `0`
    /// (singlet) and `2` (triplet), and non-spin factors are refused.
    #[test]
    fn the_total_spin_squared_of_two_spin_half_sites_has_the_eigenvalues_0_and_2() {
        let space = Space::new(vec![
            Factor::Spin { site: 0, s2: 1 },
            Factor::Spin { site: 1, s2: 1 },
        ])
        .expect("space");
        let sector = whole_sector(&space);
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
        assert_eq!(
            spin_total_squared(&mixed, &[FactorId::new(0), FactorId::new(1)])
                .unwrap_err()
                .to_string(),
            "invalid input: spin_total_squared: the factor FactorId(1) is not a spin site"
        );
        assert_eq!(
            spin_total_squared(&space, &[FactorId::new(1), FactorId::new(1)])
                .unwrap_err()
                .to_string(),
            "invalid input: spin_total_squared: the factor FactorId(1) is named twice"
        );
    }
}
