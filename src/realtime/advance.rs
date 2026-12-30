//
// Project : RustED (风荷)
// File    : src/realtime/advance.rs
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

use crate::krylov::propagate;

/// Freeze time-dependent terms at the start of the step. A constant
/// expression and its precomputed table can be borrowed unchanged.
///
/// # Errors
///
/// Returns the errors of `Action::on_block_within`.
pub(super) fn step_action<'a>(
    space: &Space,
    expr: &Expr,
    time: f64,
    basis: &'a BlockBasis,
    peak: usize,
    resident: usize,
) -> Result<Action<'a>, Error> {
    let frozen;
    let h = if expr.is_time_dependent() {
        frozen = expr.frozen_at(time);
        &frozen
    } else {
        expr
    };
    Action::on_block_within(space, h, basis, true, peak, resident, true)
}

/// `e^{-i h dt}` applied to `psi`, `action` the Hamiltonian of the step
/// on its block; the diagnostic of the propagator joins `norm_error`.
///
/// # Errors
///
/// Returns the errors of `propagate`.
pub(super) fn advance(
    psi: &[Complex],
    action: &Action<'_>,
    dt: f64,
    opts: &PropagatorOpts,
    norm_error: &mut f64,
) -> Result<Vec<Complex>, Error> {
    let found = propagate(psi.len(), |x| action.apply(x), psi, &[dt], opts)?;
    *norm_error = norm_error.max(found.norm_error);
    found.vectors.into_iter().next().ok_or_else(|| {
        Error::InvalidInput("propagate: missing state at the end of the step".to_owned())
    })
}
