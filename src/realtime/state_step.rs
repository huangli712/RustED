//
// Project : RustED (风荷)
// File    : src/realtime/state_step.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : freeze a Hamiltonian at the start of a step and propagate
//           a state vector while tracking the largest norm error
//

use fir::complex::Complex;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::PropagatorOpts;
use crate::operators::Expr;

use crate::krylov::exp_iht;

/// The frozen Hamiltonian of the step `k` on the block `basis`.
///
/// # Errors
///
/// Returns the errors of `Action::on_block`.
pub(super) fn step_action<'a>(
    space: &Space,
    steps: &[Expr],
    dt: f64,
    k: usize,
    basis: &'a BlockBasis,
) -> Result<Action<'a>, Error> {
    let frozen = steps[k].clone().freeze(k as f64 * dt);
    Action::on_block(space, &frozen, basis, true)
}

/// `e^{-i h dt}` applied to `psi`, `action` the Hamiltonian of the step
/// on its block; the diagnostic of the propagator joins `norm_error`.
///
/// # Errors
///
/// Returns the errors of `exp_iht`.
pub(super) fn advance(
    psi: &[Complex],
    action: &Action<'_>,
    dt: f64,
    opts: &PropagatorOpts,
    norm_error: &mut f64,
) -> Result<Vec<Complex>, Error> {
    let found = exp_iht(psi.len(), |x| action.apply(x), psi, &[dt], opts)?;
    *norm_error = norm_error.max(found.norm_error);
    Ok(found.vectors.into_iter().next().expect("one time"))
}
