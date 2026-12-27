//
// Project : RustED (风荷)
// File    : src/spectral/lehmann.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : energy shifts, masked thermal weights and imaginary-time traces
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::diagonalization::Diagonalized;

/// Energies of a block relative to the minimum over all blocks.
pub(crate) fn shifted_energies(diag: &Diagonalized, block: usize) -> Vec<f64> {
    diag.blocks()[block]
        .evals
        .iter()
        .map(|e| e - diag.emin)
        .collect()
}

/// Unnormalized Boltzmann weights of shifted energies, zero at masked states.
pub(crate) fn masked_weights(beta: f64, energies: &[f64], masked: &[bool]) -> Vec<f64> {
    energies
        .iter()
        .zip(masked)
        .map(|(&e, &mask)| if mask { 0.0 } else { (-beta * e).exp() })
        .collect()
}

/// Add one connected block pair in row order without regrouping the sum.
/// Only a trace origin can be masked. The sign and normalization belong
/// to the observable, not to this kernel.
pub(crate) fn accumulate_tau(
    sum: &mut Complex,
    kernel: &DenseMat,
    rows: &[f64],
    cols: &[f64],
    row_masked: &[bool],
    beta: f64,
    tau: f64,
) {
    // `e^{-tau E_n}` of every column, and the kernel row by row
    let columns: Vec<f64> = cols.iter().map(|en| (-tau * en).exp()).collect();
    let width = columns.len();
    for (m, em) in rows.iter().enumerate() {
        // a masked state is no origin of a trace
        if row_masked[m] {
            continue;
        }
        let row = (-(beta - tau) * em).exp();
        if row == 0.0 {
            continue;
        }
        let mut acc = Complex::ZERO;
        let line = &kernel.as_slice()[m * width..(m + 1) * width];
        for (z, &column) in line.iter().zip(&columns) {
            acc += z.scale(column);
        }
        *sum += acc.scale(row);
    }
}
