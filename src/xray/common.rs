//
// Project : RustED (风荷)
// File    : src/xray/common.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : what the spectra share: the curves on grids of energies, the
//           checks of the options and the lines a thermal state feeds a spectrum
//

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::ops::Expr;
use crate::thermal::ThermalState;

use crate::lineshape::line;

/// A spectrum on a grid of energies.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralCurve {
    /// The energies of the grid, as they were given.
    pub omega: Vec<f64>,

    /// The intensity at each energy of the grid.
    pub intensity: Vec<f64>,
}

/// A spectrum on a grid of incident energies and energy losses.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralCurve2D {
    /// The incident photon energies, as they were given.
    pub omega_in: Vec<f64>,

    /// The energy losses, the incident energy minus the outgoing one,
    /// as they were given.
    pub loss: Vec<f64>,

    /// The intensity `intensity[i][j]` at the incident energy
    /// `omega_in[i]` and the energy loss `loss[j]`.
    pub intensity: Vec<Vec<f64>>,
}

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

/// The lines of the transitions from the `initial` thermal state under
/// the `operator` to the eigenstates of `final_spectrum`: their position
/// `edge + E_f - E_m` on the energy axis and their integrated intensity
/// `p_m |<f| D |m>|^2`, in the order of the initial blocks, the target
/// blocks, the initial states and the final states. The populations are
/// those of the `ThermalState`: a masked state weighs nothing, a state
/// of a population below `cutoff` is left out, and a line of zero
/// intensity is not a line. The absorption, the photoemission and the
/// vibronic spectra sum the lines with their line shapes.
///
/// # Errors
/// Returns the errors of `Diagonalized::cross` for an operator that maps
/// an initial state outside the blocks of `final_spectrum`.
pub(super) fn collect(
    initial: &ThermalState,
    final_spectrum: &Diagonalized,
    operator: &Expr,
    edge: f64,
    cutoff: f64,
) -> Result<Vec<(f64, f64)>, Error> {
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut lines = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        for (q, matrix) in first.cross(final_spectrum, operator, p, 0.0)? {
            let target = &final_spectrum.blocks()[q];
            for (m, &weight) in initial.weights(p).iter().enumerate() {
                let population = weight / z;
                if population < cutoff {
                    continue;
                }
                for (n, &energy) in target.evals.iter().enumerate() {
                    let intensity = matrix.get(n, m).abs_sqr() * population;
                    if intensity == 0.0 {
                        continue;
                    }
                    lines.push((edge + energy - block.evals[m], intensity));
                }
            }
        }
    }
    Ok(lines)
}

/// The intensity at every energy of the `omega` grid: the `lines`, by
/// their position, their integrated intensity and their line shape,
/// summed with their line shapes.
pub(super) fn broaden(omega: &[f64], lines: &[(f64, f64, Broadening)]) -> Vec<f64> {
    omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(position, intensity, shape)| intensity * line(shape, omega - position))
                .sum()
        })
        .collect()
}
