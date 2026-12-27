//
// Project : RustED (风荷)
// File    : src/spectral/grid.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : validation of frequency and inverse-temperature grids for spectral calculations
//

use crate::error::Error;

/// Refuse unusable frequencies.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite.
pub(crate) fn check_frequency(caller: &str, omega: &[f64]) -> Result<(), Error> {
    if omega.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one frequency is needed"
        )));
    }
    if omega.iter().any(|omega| !omega.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the frequencies must be finite"
        )));
    }
    Ok(())
}

/// Reject unusable inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an inverse temperature that is not
/// usable.
pub(crate) fn check_betas(caller: &str, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one inverse temperature is needed"
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the inverse temperatures must be finite and non-negative"
        )));
    }
    Ok(())
}
