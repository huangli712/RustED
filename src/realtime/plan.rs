//
// Project : RustED (风荷)
// File    : src/realtime/plan.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : propagation paths and peak storage of a two-time evolution
//

use std::mem::{size_of, size_of_val};
use std::ptr::eq;

use fir::complex::Complex;

use crate::assembly::{Action, BlockTransition};
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::PropagatorOpts;
use crate::operators::{Entry, Expr};
use crate::realtime::estimate::{RatioMoments, TwoTimeEstimate};
use crate::realtime::options::{TwoTimeOpts, TwoTimePair, TwoTimeStart};
use crate::thermal::InitialEnsemble;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};
use crate::realtime::options::NAME;

use crate::assembly::jump_of;
use crate::budget::{dense_bytes, ensure, uncountable};
use crate::realtime::advance::step_action;

/// One earlier operator, its image block and the paths back to the state.
pub(super) struct PropagationGroup<'a> {
    pub(super) to: usize,
    pub(super) ket: BlockTransition<'a>,
    pub(super) bras: Vec<(usize, BlockTransition<'a>)>,
}

/// Initial preparation and propagation share the room beside the ensemble
/// and jumps. Only propagation also holds the time grid and the results.
pub(super) struct TwoTimePlan<'a> {
    pub(super) groups: Vec<PropagationGroup<'a>>,
    pub(super) recorded: usize,
    pub(super) tau: usize,
    pub(super) initial_budget: usize,
    step_budget: usize,
    opts: TwoTimeOpts,
}

impl<'a> TwoTimePlan<'a> {
    pub(super) fn build(
        space: &'a Space,
        steps: &[Expr],
        blocks: &'a [BlockBasis],
        start: &TwoTimeStart<'_>,
        pairs: &[TwoTimePair<'a>],
        stride: usize,
        opts: &TwoTimeOpts,
    ) -> Result<Self, Error> {
        let recorded = steps.len() / stride + 1;
        let tau = opts.tau_max.unwrap_or(recorded - 1);
        if tau >= recorded {
            return Err(Error::InvalidInput(format!(
                "{NAME}: tau_max must be below the {recorded} recorded times, got {tau}"
            )));
        }
        let state = &blocks[0];
        let (resident, history) = storage(state.len(), start, pairs.len(), recorded, tau)
            .ok_or(uncountable(opts.budget))?;
        let mut room = remaining(opts.budget, resident)?;
        let low = low_workspace(state.len(), start);
        let initial = match start {
            TwoTimeStart::Thermal { beta, krylov, .. } if *beta > 0.0 => {
                InitialEnsemble::sample_workspace(state, *krylov, room)?
            }
            _ => low,
        };
        let minimum = if opts.krylov == 0 { 16 } else { opts.krylov };
        let freeze = steps.iter().map(freeze_bytes).max().unwrap_or(0);
        let step = |block: &BlockBasis| {
            step_workspace(block, minimum).max(freeze.saturating_add(dense_bytes(
                block.len(),
                1,
                1,
            )))
        };
        let mut work = step(state);
        let peak = |work| initial.max(history.saturating_add(work));
        remaining(room, peak(work))?;

        // Build one ket per reference, charging it before any of its bras.
        // No operator may use the allowance of one already retained.
        let mut groups = Vec::with_capacity(pairs.len());
        for (i, pair) in pairs.iter().enumerate() {
            if pairs[..i].iter().any(|other| eq(pair.y, other.y)) {
                continue;
            }
            let allowance = remaining(room, peak(work))?;
            let ket = jump_of(NAME, space, blocks, 0, pair.y, room, allowance)?;
            let Some(to) = ket.target(0) else { continue };
            let image = &blocks[to];
            // Both block vectors and the intermediate sector vectors can
            // coexist during a jump, even for a diagonal-only request.
            let jump = [
                state.len(),
                image.len(),
                state.sector().len(),
                image.sector().len(),
            ]
            .into_iter()
            .fold(0usize, usize::saturating_add);
            let mut needed = work.max(dense_bytes(jump, 1, 1));
            if tau > 0 {
                needed = needed.max(step(image));
            }
            let mut left = remaining(room, ket.bytes())?;
            remaining(left, peak(needed))?;
            let same = pairs
                .iter()
                .enumerate()
                .filter(|(_, other)| eq(pair.y, other.y));
            let mut bras = Vec::with_capacity(same.clone().count());
            for (p, other) in same {
                let allowance = remaining(left, peak(needed))?;
                let bra = jump_of(NAME, space, blocks, to, other.x, left, allowance)?;
                if bra.target(to) == Some(0) {
                    left = remaining(left, bra.bytes())?;
                    remaining(left, peak(needed))?;
                    bras.push((p, bra));
                }
            }
            if !bras.is_empty() {
                room = left;
                work = needed;
                groups.push(PropagationGroup { to, ket, bras });
            }
        }
        Ok(Self {
            groups,
            recorded,
            tau,
            initial_budget: remaining(room, low)?,
            step_budget: remaining(room, history)?,
            opts: *opts,
        })
    }

    /// Freeze only time-dependent terms. Borrow constant expressions,
    /// including their precomputed transition tables, without cloning them.
    pub(super) fn step<'b>(
        &self,
        space: &Space,
        expr: &Expr,
        time: f64,
        basis: &'b BlockBasis,
    ) -> Result<(Action<'b>, PropagatorOpts), Error> {
        let input = dense_bytes(basis.len(), 1, 1);
        let peak = remaining(self.step_budget, input.saturating_add(freeze_bytes(expr)))?;
        let minimum = if self.opts.krylov == 0 {
            16
        } else {
            self.opts.krylov
        };
        let resident = remaining(self.step_budget, step_workspace(basis, minimum))?;
        let action = step_action(space, expr, time, basis, peak, resident)?;
        let room = remaining(self.step_budget, action.bytes())?;
        // The adaptive propagator caps its ladder by budget / vector bytes.
        // Never let a later rung exceed the space for its small matrix.
        let mut k = if self.opts.krylov == 0 { 256 } else { minimum };
        while k > minimum && step_workspace(basis, k) > room {
            k /= 2;
        }
        let mut budget = remaining(room, step_overhead(basis, k))?;
        if self.opts.krylov == 0 {
            budget = budget.min(input.saturating_mul(k));
        }
        Ok((
            action,
            PropagatorOpts {
                krylov: self.opts.krylov,
                tolerance: self.opts.tolerance,
                budget,
            },
        ))
    }
}

/// Charge checked byte counts, refusing impossible vector capacities even
/// with an unlimited caller budget.
fn remaining(budget: usize, bytes: usize) -> Result<usize, Error> {
    if bytes > isize::MAX as usize {
        return Err(uncountable(budget));
    }
    ensure(bytes, budget)?;
    Ok(budget - bytes)
}

/// One triangular array including the row and pair descriptors.
fn grid_bytes<T>(recorded: usize, tau: usize, pairs: usize) -> Option<usize> {
    let width = tau.checked_add(1)?;
    let triangle = width.checked_mul(tau)? / 2;
    let count = recorded.checked_mul(width)?.checked_sub(triangle)?;
    count
        .checked_mul(size_of::<T>())?
        .checked_add(recorded.checked_mul(size_of::<Vec<T>>())?)?
        .checked_add(size_of::<Vec<Vec<T>>>())?
        .checked_mul(pairs)
}

/// All samples remain resident. Their propagated histories are needed one
/// at a time. Charge the complete low-state limit before enumeration.
fn storage(
    dim: usize,
    start: &TwoTimeStart<'_>,
    pairs: usize,
    recorded: usize,
    tau: usize,
) -> Option<(usize, usize)> {
    let vector = dim
        .checked_mul(size_of::<Complex>())?
        .checked_add(size_of::<Vec<Complex>>())?;
    let (count, sampled) = match start {
        TwoTimeStart::Thermal { samples, .. } => (*samples, true),
        TwoTimeStart::States(list) => (list.len(), false),
        TwoTimeStart::Low { max_states, .. } => (dim.min(*max_states), false),
    };
    let draw = vector.checked_add((1 + usize::from(sampled)) * size_of::<f64>())?;
    let groups =
        pairs.checked_mul(size_of::<PropagationGroup>() + size_of::<(usize, BlockTransition)>())?;
    let resident = count.checked_mul(draw)?.checked_add(groups)?;
    let mut history = recorded
        .checked_mul(vector.checked_add(size_of::<f64>())?)?
        .checked_add(grid_bytes::<TwoTimeEstimate>(recorded, tau, pairs)?)?;
    if sampled && count > 1 {
        history = history.checked_add(grid_bytes::<RatioMoments>(recorded, tau, pairs)?)?;
    }
    Some((resident, history))
}

/// The low-state enumerator builds its own Fock action under the dense
/// limit. Bound its table construction by the term applications, including
/// conversion buffers, and reserve the deflation vectors beside the solver.
fn low_workspace(dim: usize, start: &TwoTimeStart<'_>) -> usize {
    let TwoTimeStart::Low {
        h0,
        max_states,
        eigensolver,
        ..
    } = start
    else {
        return 0;
    };
    let applications = dim.saturating_mul(h0.terms().len());
    let table = applications
        .saturating_mul(6 * size_of::<Entry>())
        .saturating_add(dim.saturating_add(1).saturating_mul(3 * size_of::<usize>()))
        .min(DENSE_BUDGET);
    let k = dim.min(eigensolver.max_basis);
    let known = dim.min(*max_states);
    table
        .saturating_add(dense_bytes(k, k, EIGH_COPIES + 1))
        .saturating_add(dense_bytes(dim, known.saturating_add(2), 1))
        .saturating_add(known.saturating_mul(2 * size_of::<Vec<Complex>>() + 4 * size_of::<f64>()))
}

/// A frozen time-dependent expression owns its terms and their products.
fn freeze_bytes(expr: &Expr) -> usize {
    if !expr.is_time_dependent() {
        return 0;
    }
    expr.terms()
        .iter()
        .fold(size_of_val(expr.terms()), |sum, term| {
            sum.saturating_add(size_of_val(term.ops.as_slice()))
        })
}

/// Beside `propagate`'s own vector allowance: one input vector, the small
/// eigensystem and the two sector vectors a projected product needs.
fn step_overhead(block: &BlockBasis, krylov: usize) -> usize {
    let dim = block.len();
    let k = dim.min(krylov);
    let lifted = match block {
        BlockBasis::Fock(_) => 0,
        BlockBasis::Projected(_) => dense_bytes(block.sector().len(), 1, 2),
    };
    dense_bytes(dim, 1, 1)
        .saturating_add(dense_bytes(k, k, EIGH_COPIES + 1))
        .saturating_add(lifted)
}

/// Include the five recurrence/output vectors and the output coordinates.
fn step_workspace(block: &BlockBasis, krylov: usize) -> usize {
    step_overhead(block, krylov)
        .saturating_add(dense_bytes(block.len(), 1, 5))
        .saturating_add(dense_bytes(krylov.min(block.len()), 1, 1))
}
