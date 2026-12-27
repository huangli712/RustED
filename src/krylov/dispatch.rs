//
// Project : RustED (风荷)
// File    : src/krylov/dispatch.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dispatch of deflated searches to the Lanczos or Davidson method
//

use fir::complex::Complex;

use crate::error::Error;
use crate::krylov::eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};

use crate::krylov::davidson::davidson_deflated;
use crate::krylov::lanczos::deflated;

/// The search by the eigensolver of `opts`: the Lanczos method of
/// `deflated`, or the block Davidson method with the `diagonal` of the
/// operator on the block.
///
/// # Errors
/// Returns the errors of `deflated` and of `davidson_deflated`, and
/// `Error::InvalidInput` for `EigenMethod::Davidson` without a diagonal.
pub(crate) fn solve<F>(
    dim: usize,
    matvec: F,
    diagonal: Option<&[f64]>,
    opts: &EigensolverOpts,
    deflate: &[Vec<Complex>],
) -> Result<Eigenpairs, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    match opts.method {
        EigenMethod::Lanczos => deflated(dim, matvec, opts, deflate),
        EigenMethod::Davidson => match diagonal {
            Some(diagonal) => davidson_deflated(dim, matvec, diagonal, opts, deflate),
            None => Err(Error::InvalidInput(
                "lanczos: the Davidson method needs the diagonal of the operator".to_owned(),
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};
    use fir::sparse::Csr;

    use crate::hilbert::{Charge, Sector};
    use crate::models::KanamoriParams;

    use crate::krylov::davidson::tests::{
        assert_lowest, dense_lowest, diagonal_of, diagonal_of_sparse, sparse,
    };
    use crate::krylov::{davidson, lanczos};
    use crate::models::kanamori_cluster;
    use crate::testing::{hermitian, product_by};

    /// A block of the Kanamori atom, a strong diagonal: five orbitals at
    /// five electrons and `Sz = 1/2`, 100 states.
    fn kanamori() -> Csr {
        let model = kanamori_cluster(&KanamoriParams::uniform(5, 4.0, 2.0, 1.0)).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NFermion(5), Charge::Sz2(1)]).expect("sector");
        let csr = sparse(&model, &sector);
        assert_eq!(csr.nrows(), 100);
        csr
    }

    /// The lowest eigenpairs of random Hermitian matrices are the dense
    /// ones within `1e-9`, the residuals within the tolerance, and the
    /// eigenvalues those of the Lanczos search within `1e-9`: the order
    /// 200 with one and four pairs and blocks of one to three vectors.
    #[test]
    fn matches_the_dense_spectrum_and_lanczos() {
        let n = 200;
        let a = hermitian(n, false, &mut Xorshift64::new(77));
        let diagonal = diagonal_of(&a);
        let expected = dense_lowest(&a, 4);
        let tol = 1e-10;
        for (n_eigen, block) in [(1usize, 1usize), (1, 2), (1, 3), (4, 1), (4, 2), (4, 3)] {
            let opts = EigensolverOpts {
                n_eigen,
                davidson_block_size: block,
                tolerance: tol,
                ..Default::default()
            };
            let found = davidson(n, product_by(&a), &diagonal, &opts).expect("davidson");
            assert_lowest(&found, &expected[..n_eigen], &product_by(&a), tol);
            let by_lanczos = solve(
                n,
                product_by(&a),
                None,
                &EigensolverOpts {
                    method: EigenMethod::Lanczos,
                    ..opts.clone()
                },
                &[],
            )
            .expect("lanczos");
            for (x, y) in found.eigenvalues().iter().zip(by_lanczos.eigenvalues()) {
                assert!((x - y).abs() <= 1e-9, "block {block}: {x} against {y}");
            }
        }
    }

    /// A block of the Kanamori atom, five orbitals at five electrons and
    /// `Sz = 1/2`: four pairs from the start vector of the seed 11, the
    /// dense eigenvalues within `1e-9` and those of the Lanczos search.
    #[test]
    fn the_kanamori_block() {
        let csr = kanamori();
        let dim = csr.nrows();
        let expected = dense_lowest(&csr.to_dense(), 4);
        let diagonal = diagonal_of_sparse(&csr);
        let mut rng = Xorshift64::new(11);
        let start: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let opts = EigensolverOpts {
            n_eigen: 4,
            davidson_block_size: 2,
            tolerance: 1e-10,
            start: Some(start),
            ..Default::default()
        };
        let matvec = |x: &[Complex]| Ok(csr.mat_vec(x));
        let found = davidson(dim, matvec, &diagonal, &opts).expect("davidson");
        assert_lowest(&found, &expected, &matvec, opts.tolerance);
        let by_lanczos = solve(
            dim,
            matvec,
            None,
            &EigensolverOpts {
                method: EigenMethod::Lanczos,
                ..opts
            },
            &[],
        )
        .expect("lanczos");
        for (x, y) in found.eigenvalues().iter().zip(by_lanczos.eigenvalues()) {
            assert!((x - y).abs() <= 1e-9, "{x} against {y}");
        }
    }

    /// Unusable requests: a diagonal of another length, a block of no
    /// vector, the public `lanczos` and `solve` without a diagonal asked
    /// for the Davidson method, a product of another length, a diagonal
    /// that is not finite.
    #[test]
    fn refusals() {
        let a = hermitian(4, true, &mut Xorshift64::new(1));
        let diagonal = diagonal_of(&a);
        let as_davidson = EigensolverOpts {
            method: EigenMethod::Davidson,
            ..Default::default()
        };
        let message = |found: Result<Eigenpairs, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("{other:?}"),
        };
        assert!(
            message(davidson(
                4,
                product_by(&a),
                &diagonal[..3],
                &Default::default()
            ))
            .starts_with("davidson: the diagonal has 3 elements")
        );
        assert!(
            message(davidson(
                4,
                product_by(&a),
                &diagonal,
                &EigensolverOpts {
                    davidson_block_size: 0,
                    ..Default::default()
                }
            ))
            .starts_with("davidson: a round of the Davidson method")
        );
        assert!(
            message(lanczos(4, product_by(&a), &as_davidson))
                .starts_with("lanczos: the Davidson method needs the diagonal")
        );
        assert!(
            message(solve(4, product_by(&a), None, &as_davidson, &[]))
                .starts_with("lanczos: the Davidson method needs the diagonal")
        );
        // a product of another length is refused, not truncated
        let short = |_: &[Complex]| Ok(vec![Complex::ZERO; 3]);
        assert!(
            message(davidson(4, short, &diagonal, &Default::default()))
                .starts_with("davidson: the product returns 3 elements")
        );
        // a diagonal that is not finite is not converged
        let mut bad = diagonal.clone();
        bad[2] = f64::NAN;
        assert!(matches!(
            davidson(4, product_by(&a), &bad, &Default::default()),
            Err(Error::NotConverged {
                residual,
                ..
            }) if residual == f64::INFINITY
        ));
    }
}
