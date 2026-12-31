//
// Project : RustED (风荷)
// File    : src/krylov/dispatch.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dispatch of deflated searches to the Lanczos or Davidson method
//

use fir::complex::Complex;

use crate::error::Error;
use crate::krylov::eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};

use crate::krylov::davidson;
use crate::krylov::lanczos;

/// The search by the eigensolver of `opts`: the Lanczos method of
/// `lanczos::deflated`, or the block Davidson method with the `diagonal`
/// of the operator on the block.
///
/// # Errors
/// Returns the errors of `lanczos::deflated` and of `davidson::deflated`,
/// and `Error::InvalidInput` for `EigenMethod::Davidson` without a
/// diagonal.
pub(crate) fn dispatch<F>(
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
        EigenMethod::Lanczos => lanczos::deflated(dim, matvec, opts, deflate),
        EigenMethod::Davidson => match diagonal {
            Some(diagonal) => davidson::deflated(dim, matvec, diagonal, opts, deflate),
            None => Err(Error::InvalidInput(
                "dispatch: the Davidson method needs the diagonal of the operator".to_owned(),
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::testing::{diagonal_of, hermitian, product_by};

    /// The request reaches the method of the options: the result of
    /// `dispatch` is the one of the entry of the method, for the Lanczos
    /// method without a diagonal and for the Davidson one with it.
    #[test]
    fn dispatch_passes_the_request_to_the_method() {
        let a = hermitian(20, false, &mut Xorshift64::new(3));
        let diagonal = diagonal_of(&a);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..Default::default()
        };
        assert_eq!(
            dispatch(20, product_by(&a), None, &opts, &[]).expect("Lanczos"),
            lanczos(20, product_by(&a), &opts).expect("lanczos")
        );
        let as_davidson = EigensolverOpts {
            method: EigenMethod::Davidson,
            ..opts
        };
        assert_eq!(
            dispatch(20, product_by(&a), Some(&diagonal), &as_davidson, &[]).expect("Davidson"),
            davidson(20, product_by(&a), &diagonal, &as_davidson).expect("davidson")
        );
    }

    /// The Davidson method needs the diagonal: without one the dispatch
    /// refuses the request, and the public `lanczos` refuses the method.
    #[test]
    fn the_davidson_method_needs_the_diagonal() {
        let a = hermitian(4, true, &mut Xorshift64::new(1));
        let as_davidson = EigensolverOpts {
            method: EigenMethod::Davidson,
            ..Default::default()
        };
        let message = |found: Result<Eigenpairs, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("{other:?}"),
        };
        assert!(
            message(dispatch(4, product_by(&a), None, &as_davidson, &[]))
                .starts_with("dispatch: the Davidson method needs the diagonal")
        );
        assert!(
            message(lanczos(4, product_by(&a), &as_davidson))
                .starts_with("lanczos: the Davidson method needs the diagonal")
        );
    }
}
