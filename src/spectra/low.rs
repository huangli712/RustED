//
// Project : RustED (风荷)
// File    : src/spectra/low.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function over the low states of a
//           block, the deterministic limit of the finite-temperature
//           Lanczos method
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::Expr;
use crate::sampling::{Call, Dynamics, DynamicsLowOpts, Engine, Limits, SampleEstimate};

use crate::blocks::check_blocks;
use crate::diagonalization::diagonalize_thermal;
use crate::sampling::{
    check_betas, check_broadening, check_frequency, check_krylov, check_whole, start_spectra,
};

/// The dynamical correlation function of the operators `a` and `b` over
/// the low states of the Hamiltonian `h` on the `blocks` of `space`, at
/// every inverse temperature of `betas` and every frequency of `omega`,
/// in their order: the function of `dynamics_zero` with the states `|n>`
/// the low states `diagonalize_thermal` keeps, at the largest inverse
/// temperature, and the weights
/// `p_n = e^{-beta e_n} / Z_kept`, `e_n` the energy above the lowest
/// one kept. Only the kept subspace is traced: what the enumeration left
/// out is left out, its `bound` telling how much that may weigh.
///
/// The blocks `a` and `b` map a block of the low states into must be
/// among the `blocks`; `norm` is `sum_n p_n <w_n|v_n>`; the errors are
/// zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for what
/// `dynamics_zero` refuses, for no inverse temperature or one that is
/// not finite and non-negative, and the errors of `diagonalize_thermal`;
/// `Error::CapacityExceeded` when a Krylov basis does not fit
/// `opts.budget`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsLowOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_low";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_whole(CALLER, &opts.lanczos)?;
    // the low states with their energies above the lowest one kept
    let largest = betas.iter().copied().fold(0.0, f64::max);
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        largest,
        opts.cutoff,
        opts.max_states,
        &opts.lanczos,
    )?;
    let states: Vec<(usize, Vec<Complex>, f64)> = found
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .evals
                .iter()
                .zip(&block.evecs)
                .map(move |(&energy, state)| (b, state.clone(), energy))
        })
        .collect();
    let energies: Vec<f64> = found
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    let raised = b.map(|b| b.dagger());
    let engine = Engine::enumerated(opts.krylov, opts.broadening, opts.terminator, opts.budget);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let spectra = start_spectra(&call, blocks, a, raised.as_ref(), &states)?;
    // the weights of the low states at every inverse temperature, their
    // energies above the lowest one kept
    let mut value = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for &beta in betas {
        let weights: Vec<f64> = energies
            .iter()
            .map(|energy| (-beta * (energy - found.emin)).exp())
            .collect();
        let kept: f64 = weights.iter().sum();
        let mut at = vec![Complex::ZERO; omega.len()];
        let mut trace = Complex::ZERO;
        for (spectrum, &weight) in spectra.iter().zip(&weights) {
            // the weight of a state over the kept subspace
            for (x, &y) in at.iter_mut().zip(&spectrum.value) {
                *x += y.scale(weight / kept);
            }
            trace += spectrum.weight.scale(weight / kept);
        }
        value.push(at);
        norm.push(SampleEstimate {
            mean: trace.re,
            error: 0.0,
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error: vec![vec![0.0; omega.len()]; betas.len()],
        norm,
    })
}
