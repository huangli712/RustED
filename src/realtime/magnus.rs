//
// Project : RustED (风荷)
// File    : src/realtime/magnus.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the evolution under a driven Hamiltonian by the fourth-order
//           commutator-free Magnus rule, with the step refinement
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::realtime::{OperatorEvolution, OperatorEvolutionOpts, TrackSpec};

use crate::realtime::drive::halving_error;

/// The square root of `3`.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// The nodes of the two-point Gauss rule on a step.
pub(super) const NODES: (f64, f64) = (0.5 - SQRT_3 / 6.0, 0.5 + SQRT_3 / 6.0);

/// The weights of the two-point Gauss rule on a step, those of the
/// commutator-free fourth-order Magnus rule.
pub(super) const WEIGHTS: (f64, f64) = ((3.0 - 2.0 * SQRT_3) / 6.0, (3.0 + 2.0 * SQRT_3) / 6.0);

/// The step Hamiltonians of the commutator-free fourth-order Magnus
/// rule for the driven Hamiltonian `h(t)`: the step `k` of the `nt` steps
/// of width `dt`, `t_k = k dt`, is two half steps of the constant
/// Hamiltonians
///
/// * `((3 + 2 sqrt 3) h(t_k + c_1 dt) + (3 - 2 sqrt 3) h(t_k + c_2 dt)) / 6`,
/// * `((3 - 2 sqrt 3) h(t_k + c_1 dt) + (3 + 2 sqrt 3) h(t_k + c_2 dt)) / 6`,
///
/// each acting over `dt / 2`, `c_1 = 1 / 2 - sqrt 3 / 6` and
/// `c_2 = 1 / 2 + sqrt 3 / 6` the nodes of the two-point Gauss rule: a
/// rule of fourth order in `dt`, the two Hamiltonians Hermitian and
/// their sequence of `2 nt` steps the one `OperatorEvolution::piecewise`
/// takes with the step `dt / 2`. The coefficients of `h(t)` are frozen
/// at the nodes: a coefficient that is itself a function of the time is
/// read there and held. The first half step is a stage of the rule: an
/// evolution storing the operators after it, as `OperatorEvolution::piecewise`
/// on the sequence does, holds values of the second order at the times
/// `t_k + dt / 2`; `drive_fourth_order` stores at the steps `t_k` alone.
pub fn fourth_order_steps(nt: usize, dt: f64, h: impl Fn(f64) -> Expr) -> Vec<Expr> {
    let ((c1, c2), (a, b)) = (NODES, WEIGHTS);
    (0..nt)
        .flat_map(|k| {
            let t = k as f64 * dt;
            let (t1, t2) = (t + c1 * dt, t + c2 * dt);
            let (h1, h2) = (h(t1).freeze(t1), h(t2).freeze(t2));
            [
                h1.clone().scale(Complex::from(b)) + h2.clone().scale(Complex::from(a)),
                h1.scale(Complex::from(a)) + h2.scale(Complex::from(b)),
            ]
        })
        .collect()
}

/// The evolution of the thermal state of `h0` under the driven
/// Hamiltonian `h(t)` for the `nt` steps of width `opts.dt` by the
/// commutator-free fourth-order Magnus rule of `fourth_order_steps`: a
/// rule of fourth order in `opts.dt`, two half steps a step whose stage
/// is not stored, so that the evolution returned has the step `opts.dt`
/// and `nt` steps, its times `t_n = n opts.dt`, every value stored of
/// the fourth order.
///
/// # Errors
/// Returns the errors of `OperatorEvolution::piecewise`, among them
/// `Error::CapacityExceeded` when the stored operator blocks exceed
/// the budget of `opts`.
pub fn drive_fourth_order(
    h0: &Expr,
    h: impl Fn(f64) -> Expr,
    nt: usize,
    space: &Space,
    blocks: &[BlockBasis],
    tracked: TrackSpec<Expr>,
    opts: &OperatorEvolutionOpts,
) -> Result<OperatorEvolution, Error> {
    let steps = fourth_order_steps(nt, opts.dt, h);
    let halves = OperatorEvolutionOpts {
        dt: opts.dt / 2.0,
        ..*opts
    };
    OperatorEvolution::strided(h0, &steps, space, blocks, tracked, &halves, 2)
}

/// The evolution of the drive by the fourth-order rule of
/// `drive_fourth_order`, its step halved until the `halving_error` of
/// the tracked observables between the last two evolutions falls below
/// the `tolerance`, at most `doublings` times, the total time `nt dt`
/// kept: the finer evolution of the last pair and the error between the
/// pair. A tolerance that is not met leaves the finest evolution and
/// the error of its pair, which is infinite when `doublings` is zero;
/// with no tracked observable the error is zero from the first halving
/// on.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `tolerance` that is not finite
/// and non-negative and for no step, and the errors of
/// `drive_fourth_order` and of `halving_error`.
#[allow(clippy::too_many_arguments)]
pub fn drive_refined(
    h0: &Expr,
    h: impl Fn(f64) -> Expr,
    nt: usize,
    tolerance: f64,
    doublings: usize,
    space: &Space,
    blocks: &[BlockBasis],
    tracked: TrackSpec<Expr>,
    opts: &OperatorEvolutionOpts,
) -> Result<(OperatorEvolution, f64), Error> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidInput(
            "drive_refined: the tolerance must be finite and non-negative".to_owned(),
        ));
    }
    if nt == 0 {
        return Err(Error::InvalidInput(
            "drive_refined: at least one step is needed".to_owned(),
        ));
    }
    let total = opts.dt * nt as f64;
    let coarse = drive_fourth_order(h0, &h, nt, space, blocks, tracked, opts)?;
    let (mut coarse, mut steps, mut error) = (coarse, nt, f64::INFINITY);
    for _ in 0..doublings {
        steps *= 2;
        let finer = OperatorEvolutionOpts {
            dt: total / steps as f64,
            ..*opts
        };
        let fine = drive_fourth_order(h0, &h, steps, space, blocks, tracked, &finer)?;
        error = halving_error(&coarse, &fine)?;
        if error <= tolerance {
            return Ok((fine, error));
        }
        coarse = fine;
    }
    Ok((coarse, error))
}
