//
// Project : RustED (风荷)
// File    : src/operators/one_body.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a one-body operator read from its matrix
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::hilbert::check_distinct;
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr, Term};

impl Expr {
    /// The one-body operator `sum_ab h_ab c_a^dag c_b` on the `modes`,
    /// one term per non-zero element of the `modes x modes` matrix `h`:
    /// a complex hopping, a spin-orbit coupling or an off-diagonal
    /// hybridization given as a matrix. The expression is Hermitian
    /// with `h`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `h` is not square with one row
    /// per mode, holds a non-finite element or names a mode outside
    /// `space` or twice.
    pub fn from_one_body(space: &Space, modes: &[FactorId], h: &DenseMat) -> Result<Expr, Error> {
        let n = modes.len();
        if h.nrows() != n || h.ncols() != n {
            return Err(Error::InvalidInput(format!(
                "Expr::from_one_body: the matrix is {}x{}, there are {n} modes",
                h.nrows(),
                h.ncols()
            )));
        }
        if h.as_slice().iter().any(|z| !z.is_finite()) {
            return Err(Error::InvalidInput(
                "Expr::from_one_body: the matrix has a non-finite element".to_owned(),
            ));
        }
        for mode in modes {
            if mode.index() >= space.n_factors() {
                return Err(Error::InvalidInput(format!(
                    "Expr::from_one_body: the mode {} is outside the space, which has {}",
                    mode.index(),
                    space.n_factors()
                )));
            }
        }
        check_distinct(modes, "Expr::from_one_body")?;
        let terms = (0..n)
            .flat_map(|a| (0..n).map(move |b| (a, b)))
            .filter_map(|(a, b)| {
                let value = h.get(a, b);
                (value != Complex::ZERO).then(|| {
                    Term::new(
                        value,
                        vec![Elem::Create(modes[a]), Elem::Annihilate(modes[b])],
                    )
                })
            })
            .collect();
        Ok(Expr::from_terms(terms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::{Charge, FactorId, Sector};

    use crate::testing::fermions;

    /// `from_one_body` is the operator `sum h_ab c_a^dag c_b`: one term
    /// per non-zero element, Hermitian with the matrix, its block on the
    /// one-particle sector the matrix itself, its block on the whole
    /// space the hand-written sum, a complex hopping and an
    /// off-diagonal element included.
    #[test]
    fn from_one_body_is_the_matrix_on_one_particle() {
        let space = fermions(4);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let h = DenseMat::from_vec(
            4,
            4,
            vec![
                Complex::from(0.5),
                Complex::new(0.0, 0.7),
                Complex::ZERO,
                Complex::from(-0.2),
                Complex::new(0.0, -0.7),
                Complex::from(0.3),
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::ONE,
                Complex::from(-0.4),
                Complex::ZERO,
                Complex::from(-0.2),
                Complex::ZERO,
                Complex::ZERO,
                Complex::from(1.0),
            ],
        );
        let one = Expr::from_one_body(&space, &ids, &h).expect("expression");
        let non_zero = h.as_slice().iter().filter(|z| **z != Complex::ZERO).count();
        assert_eq!(one.terms().len(), non_zero);
        let all = Sector::new(&space, &[]).expect("sector");
        one.check_hermitian(&space, &all, 0.0).expect("Hermitian");
        let n1 = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let block = one.assemble(&space, &n1, &n1, 0.0).expect("block");
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(block.get(i, j), h.get(i, j), "({i}, {j})");
            }
        }
        let hand = ids
            .iter()
            .enumerate()
            .flat_map(|(a, create)| {
                ids.iter()
                    .enumerate()
                    .map(move |(b, kill)| (a, b, *create, *kill))
            })
            .filter(|(a, b, _, _)| h.get(*a, *b) != Complex::ZERO)
            .fold(Expr::from_terms(Vec::new()), |sum, (a, b, create, kill)| {
                sum + Expr::new(
                    h.get(a, b),
                    vec![Elem::Create(create), Elem::Annihilate(kill)],
                )
            });
        assert_eq!(
            one.assemble(&space, &all, &all, 0.0)
                .expect("block")
                .as_slice(),
            hand.assemble(&space, &all, &all, 0.0)
                .expect("block")
                .as_slice()
        );
        assert!(
            Expr::from_one_body(&space, &ids, &DenseMat::zeros(3)).is_err(),
            "not one row per mode"
        );
        let mut nan = h.clone();
        nan.set(2, 1, Complex::new(f64::NAN, 0.0));
        assert!(
            Expr::from_one_body(&space, &ids, &nan).is_err(),
            "not finite"
        );
        assert!(
            Expr::from_one_body(&space, &[FactorId::new(9)], &DenseMat::zeros(1)).is_err(),
            "a mode outside the space"
        );
        let twice = [ids[0], ids[1], ids[0]];
        assert_eq!(
            Expr::from_one_body(&space, &twice, &DenseMat::zeros(3))
                .expect_err("a mode named twice")
                .to_string(),
            "invalid input: Expr::from_one_body: the factor FactorId(0) is named twice"
        );
    }
}
