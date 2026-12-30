//
// Project : RustED (风荷)
// File    : src/krylov/product.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator products, their dimension checks and the checks of a
//           Krylov space and its start vector
//

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::error::Error;

/// The product of an operator: `matvec(x)` is `H x`.
pub(crate) type Product<'a> = dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error> + 'a;

/// The product `matvec(x)` of an operator, refused unless it holds one
/// amplitude per component of `x`: a certification pairs the product
/// with its vector component by component, so a shorter one would
/// truncate its residual and an empty one make it vanish, and a
/// recurrence takes the product for its next vector. `caller` names
/// the search in the error.
pub(super) fn image<F>(matvec: &F, x: &[Complex], caller: &str) -> Result<Vec<Complex>, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error> + ?Sized,
{
    let product = matvec(x)?;
    if product.len() != x.len() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the product returns {} elements on a space of dimension {}",
            product.len(),
            x.len()
        )));
    }
    Ok(product)
}

/// Refuse an empty space; the `caller` names the entry in the error.
///
/// # Errors
/// Returns `Error::InvalidInput` when `dim` is zero.
pub(super) fn check_space(caller: &str, dim: usize) -> Result<(), Error> {
    if dim == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the space has the dimension 0"
        )));
    }
    Ok(())
}

/// Refuse a start vector that does not hold one finite, non-zero
/// amplitude per state of a space of `dim` states: a recurrence
/// normalizes it into its first vector. The `caller` names the entry in
/// the error.
///
/// # Errors
/// Returns `Error::InvalidInput` when `start` has another length than
/// `dim`, or is zero or not finite.
pub(super) fn check_start(caller: &str, dim: usize, start: &[Complex]) -> Result<(), Error> {
    if start.len() != dim {
        return Err(Error::InvalidInput(format!(
            "{caller}: the start vector has {} elements on a space of dimension {dim}",
            start.len()
        )));
    }
    if start.iter().any(|z| !z.is_finite()) || slice_norm(start) == 0.0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the start vector must be finite and non-zero"
        )));
    }
    Ok(())
}
