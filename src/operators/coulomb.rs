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

use crate::hilbert::check_distinct;

impl Expr {
    /// The expression `1 / 2 sum U_{ijkl} c_i^dag c_j^dag c_l c_k` of the
    /// tensor `u` on the `orbitals`, one spin orbital of the tensor per
    /// orbital.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the number of orbitals differs
    /// from the order of the tensor, or an orbital is outside `space`, is
    /// not a fermion or is named twice.
    pub fn from_coulomb(
        space: &Space,
        u: &CoulombTensor,
        orbitals: &[FactorId],
    ) -> Result<Expr, Error> {
        let n = u.order();
        if orbitals.len() != n {
            return Err(Error::InvalidInput(format!(
                "Expr::from_coulomb: {} orbitals for a tensor of order {n}",
                orbitals.len()
            )));
        }
        for orbital in orbitals {
            if orbital.index() >= space.n_factors() {
                return Err(Error::InvalidInput(format!(
                    "Expr::from_coulomb: the orbital {} is outside the space, which has {}",
                    orbital.index(),
                    space.n_factors()
                )));
            }
            if !matches!(space.factor(*orbital), Factor::Fermion { .. }) {
                return Err(Error::InvalidInput(format!(
                    "Expr::from_coulomb: the orbital {} is not a fermion",
                    orbital.index()
                )));
            }
        }
        check_distinct(orbitals, "Expr::from_coulomb")?;
        let elements = u.elements();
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
                        let value = elements[((i * n + j) * n + k) * n + l];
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
        Ok(Expr::from_terms(terms).canonical_form(space))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::modes;

    /// `from_coulomb` refuses a wrong number of orbitals, an orbital
    /// outside the space and an orbital named twice.
    #[test]
    fn bad_orbitals_are_refused() {
        let (space, ids) = modes(4);
        let tensor = CoulombTensor::from_kanamori(2, 1.0, 1.0, 0.0).expect("tensor");
        assert!(Expr::from_coulomb(&space, &tensor, &ids[..3]).is_err());
        assert!(Expr::from_coulomb(&space, &tensor, &[FactorId::new(9); 4]).is_err());
        let twice = [ids[0], ids[1], ids[0], ids[2]];
        assert_eq!(
            Expr::from_coulomb(&space, &tensor, &twice)
                .expect_err("an orbital named twice")
                .to_string(),
            "invalid input: Expr::from_coulomb: the factor FactorId(0) is named twice"
        );
    }
}
