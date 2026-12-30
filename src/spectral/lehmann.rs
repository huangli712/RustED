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

/// `(w_b - w_a) / (E_a - E_b + i omega)`, with `delta = E_a - E_b`
/// and `weight = max(w_a, w_b)`. Starting from the larger Boltzmann
/// weight keeps the exponential decaying even if the other weight is
/// zero. At zero frequency, take the small-gap limit before dividing.
pub(crate) fn boltzmann_quotient(beta: f64, delta: f64, omega: f64, weight: f64) -> Complex {
    let x = beta * delta.abs();
    let loss = -(-x).exp_m1();
    if omega == 0.0 && x <= 1.0 {
        let relative = if x == 0.0 { 1.0 } else { loss / x };
        return Complex::from(beta * weight * relative);
    }
    Complex::from(weight * loss.copysign(delta)) / Complex::new(delta, omega)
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

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::atom_blocks;

    /// The energies are shifted by the minimum over all the blocks, and
    /// the weights are the Boltzmann factors of the shifted energies,
    /// one at infinite temperature and zero at a masked state.
    #[test]
    fn the_weights_are_those_of_the_shifted_energies() {
        let diag = atom_blocks(1.0, 0.0);
        assert_eq!(diag.emin, 0.0);
        assert_eq!(shifted_energies(&diag, 1), [0.0, 0.0]);
        assert_eq!(shifted_energies(&diag, 2), [1.0]);
        let diag = atom_blocks(1.0, 0.5);
        assert_eq!(diag.emin, -0.5);
        assert_eq!(shifted_energies(&diag, 0), [0.5]);
        assert_eq!(shifted_energies(&diag, 1), [0.0, 0.0]);
        assert_eq!(shifted_energies(&diag, 2), [0.5]);

        assert_eq!(
            masked_weights(0.0, &[0.0, 1.0, 2.0], &[false; 3]),
            [1.0, 1.0, 1.0]
        );
        assert_eq!(
            masked_weights(2.0, &[0.0, 1.0], &[true, false]),
            [0.0, (-2.0f64).exp()]
        );
    }

    /// The quotient is `(w_b - w_a) / (E_a - E_b + i omega)` for the
    /// Boltzmann weights `w` of the unshifted energies, with the larger
    /// one given; at zero energy difference and zero frequency it is
    /// the limit `beta w`, and it is continuous in the frequency.
    #[test]
    fn the_boltzmann_quotient_is_the_difference_over_the_denominator() {
        let beta = 2.0;
        for (ea, eb) in [
            (0.3f64, 0.0),
            (0.0, 0.3),
            (1.0, 0.0),
            (0.0, 1.0),
            (-0.2, 0.7),
            (0.0, 0.0),
        ] {
            let (wa, wb) = ((-beta * ea).exp(), (-beta * eb).exp());
            let (delta, weight) = (ea - eb, wa.max(wb));
            for omega in [-3.0, -0.5, 0.0, 0.5, 3.0] {
                let found = boltzmann_quotient(beta, delta, omega, weight);
                if delta == 0.0 && omega == 0.0 {
                    assert_eq!(found, Complex::from(beta * weight));
                    continue;
                }
                let expected = Complex::from(wb - wa) / Complex::new(delta, omega);
                let scale = expected.abs().max(1e-300);
                assert!(
                    (found - expected).abs() <= 1e-12 * scale,
                    "E_a {ea}, E_b {eb}, omega {omega}: {found} against {expected}"
                );
            }
        }
        // the small-gap limit at zero frequency is the continuous one,
        // real, and the denominator turns the phase as `1 / (x + i omega)`
        let (ea, eb) = (0.3, 0.0);
        let weight = 1.0;
        let limit = boltzmann_quotient(beta, ea - eb, 0.0, weight);
        let near = boltzmann_quotient(beta, ea - eb, 1e-10, weight);
        assert!(((near - limit).abs() / limit.abs()) < 1e-9);
        assert_eq!(limit.im, 0.0);
        assert!(boltzmann_quotient(beta, ea - eb, 0.5, weight).im < 0.0);
        assert!(boltzmann_quotient(beta, ea - eb, -0.5, weight).im > 0.0);
    }

    /// The imaginary-time trace is the double sum of the kernel with
    /// `e^{-(beta - tau) E_m}` on the rows and `e^{-tau E_n}` on the
    /// columns, a masked row being no origin of the trace.
    #[test]
    fn accumulate_tau_is_the_trace_of_the_two_exponentials() {
        let kernel = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(1.0, -1.0),
                Complex::new(0.5, 2.0),
                Complex::new(-0.25, 0.75),
                Complex::from(2.0),
            ],
        );
        let (rows, cols) = ([0.1f64, 0.4], [0.0, 0.7]);
        let (beta, tau) = (1.5f64, 0.6);
        let trace = |row_masked: &[bool]| {
            let mut sum = Complex::ZERO;
            for (m, (&em, &masked)) in rows.iter().zip(row_masked).enumerate() {
                if masked {
                    continue;
                }
                let row = (-(beta - tau) * em).exp();
                let mut acc = Complex::ZERO;
                for (n, &en) in cols.iter().enumerate() {
                    acc += kernel.get(m, n).scale((-tau * en).exp());
                }
                sum += acc.scale(row);
            }
            sum
        };
        for row_masked in [&[false, false], &[true, false], &[false, true]] {
            let mut sum = Complex::ZERO;
            accumulate_tau(&mut sum, &kernel, &rows, &cols, row_masked, beta, tau);
            assert_eq!(sum, trace(row_masked), "masked {row_masked:?}");
        }
        // the sum accumulates: two calls give twice one
        let mut twice = Complex::ZERO;
        accumulate_tau(&mut twice, &kernel, &rows, &cols, &[false; 2], beta, tau);
        accumulate_tau(&mut twice, &kernel, &rows, &cols, &[false; 2], beta, tau);
        assert_eq!(twice, trace(&[false; 2]).scale(2.0));
    }
}
