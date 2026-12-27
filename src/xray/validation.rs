//
// Project : RustED
// File    : src/xray/validation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shared checks of spectroscopy grids and options
//

use crate::error::Error;
use crate::lineshape::Broadening;

/// A grid is usable: at least one value, all finite.
pub(super) fn check_grid(grid: &[f64], what: &str) -> Result<(), Error> {
    if grid.is_empty() {
        return Err(Error::InvalidInput(format!("the grid of {what} is empty")));
    }
    if grid.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "a value of the grid of {what} is not finite"
        )));
    }
    Ok(())
}

/// The options the spectra share are usable: a finite edge, a cutoff
/// in `[0, 1)` and a broadening of finite positive width.
pub(super) fn check_common(edge: f64, cutoff: f64, broadening: Broadening) -> Result<(), Error> {
    if !edge.is_finite() {
        return Err(Error::InvalidInput("the edge is not finite".to_owned()));
    }
    if !cutoff.is_finite() || !(0.0..1.0).contains(&cutoff) {
        return Err(Error::InvalidInput(
            "the cutoff lies in `[0, 1)`".to_owned(),
        ));
    }
    let checked = |what: &str, width: f64| -> Result<(), Error> {
        if !width.is_finite() || width <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "the {what} of the broadening must be finite and positive, got {width}"
            )));
        }
        Ok(())
    };
    match broadening {
        Broadening::Lorentzian(eta) => checked("half width", eta)?,
        Broadening::Gaussian(sigma) => checked("standard deviation", sigma)?,
        Broadening::Voigt { sigma, gamma } => {
            checked("standard deviation", sigma)?;
            checked("half width", gamma)?;
        }
    }
    Ok(())
}
