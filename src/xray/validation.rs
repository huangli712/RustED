//
// Project : RustED (风荷)
// File    : src/xray/validation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shared checks of spectroscopy grids and options
//

use crate::error::Error;
use crate::lineshape::Broadening;

use crate::lineshape::check_broadening;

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
/// in `[0, 1)` and a broadening of finite positive width, the widths
/// named as `check_broadening` names them under `xray`.
pub(super) fn check_common(edge: f64, cutoff: f64, broadening: Broadening) -> Result<(), Error> {
    if !edge.is_finite() {
        return Err(Error::InvalidInput("the edge is not finite".to_owned()));
    }
    if !cutoff.is_finite() || !(0.0..1.0).contains(&cutoff) {
        return Err(Error::InvalidInput(
            "the cutoff lies in `[0, 1)`".to_owned(),
        ));
    }
    check_broadening("xray", broadening)
}
