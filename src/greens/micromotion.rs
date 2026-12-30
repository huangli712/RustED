//
// Project : RustED (风荷)
// File    : src/greens/micromotion.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : photon-resolved annihilation operators and occupations over
//           one period of a driven Hamiltonian
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::greens::modes::FloquetModes;
use crate::greens::state::FloquetPopulation;
use crate::realtime::{FloquetPeriod, FloquetSpectrum};

/// The Fourier components and the occupations at the step times, per mode.
pub(super) struct Micromotion {
    /// Per mode, per photon index `n + photons`, the matrix `m^{(n)}_{BA}`
    /// of rows `B` and columns `A`.
    pub(super) components: Vec<Vec<DenseMat>>,

    /// Per mode, the occupation `<c^dag c>` at every step time of the
    /// period.
    pub(super) instants: Vec<Vec<f64>>,
}

/// Resolve the micromotion and the occupations in the same walk of the period.
///
/// # Errors
/// Returns the errors of the walk of the period.
pub(super) fn micromotion(
    drive: &FloquetPeriod<'_>,
    found: &FloquetSpectrum,
    modes: &FloquetModes,
    state: &FloquetPopulation,
    ops: &[DenseMat],
) -> Result<Micromotion, Error> {
    let dim = found.states.nrows();
    let steps = drive.n_steps();
    let count = modes.indices.len();
    let mut components: Vec<Vec<DenseMat>> = ops
        .iter()
        .map(|_| (0..count).map(|_| DenseMat::zeros(dim)).collect())
        .collect();
    let mut instants: Vec<Vec<f64>> = vec![vec![0.0; steps]; ops.len()];
    if !ops.is_empty() {
        drive.walk(&found.states, |k, x, _| {
            let (phase, factors) = modes.phases(k as f64 * found.dt);
            for (a, op) in ops.iter().enumerate() {
                // `[B, A]` is `<u_B(t)| c |u_A(t)>`
                let d = x.adjoint().matmul(&op.matmul(x));
                // the occupation `<c^dag c>(t)>` over the state, the
                // coherences of a multiplet included
                let mut occupation = Complex::ZERO;
                for &(alpha, alpha_prime) in &state.pairs {
                    let mut sum = Complex::ZERO;
                    for beta in 0..dim {
                        sum += d.get(beta, alpha_prime).conj() * d.get(beta, alpha);
                    }
                    occupation += state.density.get(alpha, alpha_prime) * sum;
                }
                instants[a][k] = occupation.re;
                for (alpha, &phase_a) in phase.iter().enumerate() {
                    for (beta, &phase_b) in phase.iter().enumerate() {
                        let m = phase_a * phase_b.conj() * d.get(beta, alpha);
                        for (slot, &factor) in factors.iter().enumerate() {
                            let held = components[a][slot].get(beta, alpha);
                            components[a][slot].set(beta, alpha, held + factor * m);
                        }
                    }
                }
            }
        })?;
    }
    let scale = 1.0 / steps as f64;
    for mode in &mut components {
        for matrix in mode.iter_mut() {
            *matrix = matrix.scaled(Complex::from(scale));
        }
    }
    Ok(Micromotion {
        components,
        instants,
    })
}
