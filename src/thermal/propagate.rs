//
// Project : RustED (风荷)
// File    : src/thermal/propagate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shifted Krylov exponentials and spectral weights of a start vector
//

use fir::complex::Complex;

use crate::assembly::Action;
use crate::error::Error;
use crate::krylov::{LanczosBasis, Tridiagonalization};
use crate::thermal::storage::BasisStorage;

use crate::krylov::{tridiagonalize_deflated, tridiagonalize_free};
use crate::vector::project_out;

/// The spectral measure and optional imaginary-time vectors of one start.
pub(super) struct PropagatedStart {
    /// The lowest Ritz value.
    pub(super) shift: f64,

    /// The Ritz values and their spectral weights.
    values: Vec<f64>,
    weights: Vec<f64>,

    /// `e^{-beta (H - shift) / 2} |r>` in the order of the temperatures.
    pub(super) psis: Vec<Vec<Complex>>,
}

impl PropagatedStart {
    /// Each Ritz energy and its Boltzmann-weighted spectral mass.
    pub(super) fn spectrum(&self, beta: f64) -> impl Iterator<Item = (f64, f64)> {
        self.values
            .iter()
            .zip(&self.weights)
            .map(move |(&theta, &weight)| (theta, weight * (-beta * (theta - self.shift)).exp()))
    }
}

/// Propagate on the complement of `low` (the whole block for TPQ).
/// Without `halves` only the spectral measure is needed, so the free
/// recurrence does not need a second pass.
pub(super) fn propagate(
    action: &Action,
    start: &[Complex],
    krylov: usize,
    path: BasisStorage,
    low: &[Vec<Complex>],
    halves: Option<&[f64]>,
) -> Result<PropagatedStart, Error> {
    let dim = action.dim();
    let (values, weights, psis) = match path {
        BasisStorage::Basis => {
            let matvec = |x: &[Complex]| action.apply(x);
            let space: LanczosBasis = tridiagonalize_deflated(dim, &matvec, start, krylov, low)?;
            let (values, weights) = space.spectral_measure()?;
            let psis = match halves {
                Some(times) => space.exp_minus(times, values[0])?,
                None => Vec::new(),
            };
            (values, weights, psis)
        }
        BasisStorage::Free => {
            // Use the same deflated product in both passes of the recurrence.
            let matvec = |x: &[Complex]| -> Result<Vec<Complex>, Error> {
                let mut y = action.apply(x)?;
                project_out(&mut y, low);
                project_out(&mut y, low);
                Ok(y)
            };
            let space: Tridiagonalization = tridiagonalize_free(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let psis = match halves {
                Some(times) => space.exp_minus(dim, &matvec, start, times, values[0])?,
                None => Vec::new(),
            };
            (values, weights, psis)
        }
    };
    Ok(PropagatedStart {
        shift: values[0],
        values,
        weights,
        psis,
    })
}
