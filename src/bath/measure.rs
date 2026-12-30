//
// Project : RustED (风荷)
// File    : src/bath/measure.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a positive measure on a grid of energies, shared by the
//           discretizations of a hybridization function into a bath: the
//           grid, the relative weight of a datum, the imaginary-time
//           kernel and the hybridization function of the measure
//

use fir::complex::Complex;

use crate::error::Error;

/// Whether the `grid` is finite, increasing and not empty.
pub(super) fn check_grid(grid: &[f64]) -> Result<(), Error> {
    if grid.is_empty()
        || grid.iter().any(|&eps| !eps.is_finite())
        || grid.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(Error::InvalidInput(
            "bath: the grid must be finite, increasing and not empty".to_owned(),
        ));
    }
    Ok(())
}

/// The weight of a datum of the `magnitude`: a relative error, `1` for
/// a vanishing datum.
pub(super) fn relative_weight(magnitude: f64) -> f64 {
    if magnitude > 0.0 {
        1.0 / magnitude
    } else {
        1.0
    }
}

/// `- exp(-eps tau) / (1 + exp(-beta eps))`, the kernel of the
/// imaginary-time hybridization function.
pub(super) fn kernel(eps: f64, tau: f64, beta: f64) -> f64 {
    let up = eps * tau;
    let down = -eps * (beta - tau);
    let high = up.max(down);
    -(-high).exp() / (1.0 + (down.min(up) - high).exp())
}

/// The hybridization function `sum_k w_k / (z - eps_k)` of the measure.
pub(super) fn measure(weights: &[f64], grid: &[f64], z: Complex) -> Complex {
    weights
        .iter()
        .zip(grid)
        .fold(Complex::ZERO, |acc, (&w, &eps)| {
            acc + Complex::from(w) / (z - Complex::from(eps))
        })
}
