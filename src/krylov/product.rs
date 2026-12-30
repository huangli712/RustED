//
// Project : RustED (风荷)
// File    : src/krylov/product.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator products and their dimension checks
//

use fir::complex::Complex;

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
