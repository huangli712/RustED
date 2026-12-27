//
// Project : RustED (风荷)
// File    : src/operators/coulomb.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Coulomb interaction of atomic shells as an expression
//

use fir::complex::Complex;

use crate::atomic::CoulombTensor;
use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::operators::{Elem, Expr, Term};

/// The expression `1 / 2 sum U_{ijkl} c_i^dag c_j^dag c_l c_k` of the
/// tensor `u` on the `orbitals`, one spin orbital of the tensor per
/// orbital.
///
/// # Errors
/// Returns `Error::InvalidInput` when the number of orbitals differs
/// from the order of the tensor, an orbital is outside `space` or is
/// not a fermion, or the tensor holds an element that is not finite.
pub fn coulomb_expr(
    space: &Space,
    u: &CoulombTensor,
    orbitals: &[FactorId],
) -> Result<Expr, Error> {
    let n = u.order;
    if n == 0 || u.u.len() != n.pow(4) {
        return Err(Error::InvalidInput(format!(
            "coulomb_expr: the tensor holds {} elements for an order {n}",
            u.u.len()
        )));
    }
    if orbitals.len() != n {
        return Err(Error::InvalidInput(format!(
            "coulomb_expr: {} orbitals for a tensor of order {n}",
            orbitals.len()
        )));
    }
    for orbital in orbitals {
        if orbital.index() >= space.n_factors() {
            return Err(Error::InvalidInput(format!(
                "coulomb_expr: the orbital {} is outside the space, which has {}",
                orbital.index(),
                space.n_factors()
            )));
        }
        if !matches!(space.factor(*orbital), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "coulomb_expr: the orbital {} is not a fermion",
                orbital.index()
            )));
        }
    }
    if u.u.iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(
            "coulomb_expr: the tensor has a non-finite element".to_owned(),
        ));
    }
    let mut terms = Vec::new();
    for i in 0..n {
        for j in 0..n {
            // `c_i^dag c_i^dag` vanishes
            if i == j {
                continue;
            }
            for k in 0..n {
                for l in 0..n {
                    // `c_l c_l` vanishes
                    if k == l {
                        continue;
                    }
                    let value = u.u[((i * n + j) * n + k) * n + l];
                    if value == Complex::ZERO {
                        continue;
                    }
                    terms.push(Term::new(
                        value.scale(0.5),
                        vec![
                            Elem::Create(orbitals[i]),
                            Elem::Create(orbitals[j]),
                            Elem::Annihilate(orbitals[l]),
                            Elem::Annihilate(orbitals[k]),
                        ],
                    ));
                }
            }
        }
    }
    Ok(Expr::from_terms(terms).normalize(space))
}
