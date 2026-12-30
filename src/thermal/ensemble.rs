//
// Project : RustED (风荷)
// File    : src/thermal/ensemble.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : initial states and trace weights for real-time propagation
//

use std::slice::from_ref;

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;
use crate::thermal::TpqOpts;
use crate::thermal::storage::BasisStorage;

use crate::budget::{dense_bytes, ensure, uncountable};
use crate::diagonalization::diagonalize_thermal;
use crate::krylov::{check_krylov, small_problem};
use crate::sampling::gaussian_start;
use crate::thermal::propagate::propagate;
use crate::thermal::storage::sample_peak;

/// States to propagate and their normalized weights.
pub(crate) struct InitialEnsemble {
    pub(crate) states: Vec<Vec<Complex>>,
    pub(crate) weights: Vec<f64>,

    /// For a sampled trace, the weights with the largest draw omitted.
    /// That draw is placed first. All other deletions are well conditioned.
    pub(crate) without_first: Vec<f64>,

    /// The omitted weight bound and the stopping flag of a low-state sum.
    pub(crate) bound: f64,
    pub(crate) capped: bool,
}

impl InitialEnsemble {
    /// Minimum workspace of one imaginary-time step, before building
    /// the operator. The free recurrence also needs its thermal image.
    pub(crate) fn sample_workspace(
        basis: &BlockBasis,
        krylov: usize,
        budget: usize,
    ) -> Result<usize, Error> {
        let krylov = krylov.min(basis.len());
        let lifted = match basis {
            BlockBasis::Projected(_) => dense_bytes(basis.sector().len(), 1, 2),
            BlockBasis::Fock(_) => 0,
        };
        BasisStorage::Free
            .bytes(basis.len(), krylov, 1, 1)
            .checked_add(small_problem(krylov)?)
            .and_then(|bytes| bytes.checked_add(lifted))
            .ok_or(uncountable(budget))
    }

    /// Gaussian probes on one block. The caller has already charged the
    /// resident ensemble; `opts.budget` is for one imaginary-time step.
    pub(crate) fn sampled(
        space: &Space,
        basis: &BlockBasis,
        h0: &Expr,
        beta: f64,
        opts: &TpqOpts,
    ) -> Result<Self, Error> {
        if !beta.is_finite() || beta < 0.0 || opts.samples == 0 {
            return Err(Error::InvalidInput(
                "thermal ensemble: expected a finite non-negative beta and at least one sample"
                    .to_owned(),
            ));
        }
        check_krylov("thermal ensemble", opts.krylov)?;
        let dim = basis.len();
        let krylov = opts.krylov.min(dim);
        let step = if beta == 0.0 {
            None
        } else {
            let minimum = Self::sample_workspace(basis, krylov, opts.budget)?;
            ensure(minimum, opts.budget)?;
            let action = Action::on_block_within(
                space,
                h0,
                basis,
                true,
                opts.budget,
                opts.budget - minimum,
                true,
            )?;
            let room = opts
                .budget
                .checked_sub(action.bytes())
                .ok_or(uncountable(opts.budget))?;
            let peak = |path| sample_peak(&action, krylov, path, 1, 1).ok_or(uncountable(room));
            let path = if peak(BasisStorage::Basis)? <= room {
                BasisStorage::Basis
            } else {
                ensure(peak(BasisStorage::Free)?, room)?;
                BasisStorage::Free
            };
            Some((action, path))
        };

        let mut states = Vec::with_capacity(opts.samples);
        let mut weights = Vec::with_capacity(opts.samples);
        let mut shifts = Vec::with_capacity(opts.samples);
        for r in 0..opts.samples {
            let start = gaussian_start(opts.seed, 0, r, dim, &[]);
            let Some((action, path)) = &step else {
                states.push(start);
                weights.push(0.0);
                shifts.push(0.0);
                continue;
            };
            let mut draw = propagate(action, &start, krylov, *path, &[], Some(&[beta / 2.0]))?;
            let shift = draw.shift;
            let mut vector = draw.psis.pop().ok_or_else(|| {
                Error::InvalidInput("thermal ensemble: missing propagated vector".to_owned())
            })?;
            // Keep the norm in the trace, not in the propagated state.
            let norm = slice_norm(&vector);
            if !shift.is_finite() || !norm.is_finite() || !norm.recip().is_finite() {
                return Err(Error::InvalidInput(
                    "thermal ensemble: invalid shifted thermal state".to_owned(),
                ));
            }
            for z in &mut vector {
                *z = z.scale(norm.recip());
            }
            states.push(vector);
            weights.push(2.0 * norm.ln());
            shifts.push(shift);
        }
        let first = trace_weights(&mut weights, &mut shifts, beta);
        states.swap(0, first);
        Ok(Self {
            states,
            weights,
            without_first: shifts,
            bound: 0.0,
            capped: false,
        })
    }

    /// A restricted thermal trace on the retained eigenstates.
    pub(crate) fn low(
        space: &Space,
        basis: &BlockBasis,
        h0: &Expr,
        beta: f64,
        cutoff: f64,
        max_states: usize,
        eigensolver: &EigensolverOpts,
    ) -> Result<Self, Error> {
        if matches!(basis, BlockBasis::Projected(_)) {
            return Err(Error::InvalidInput(
                "thermal ensemble: the low states need a Fock sector".to_owned(),
            ));
        }
        let found = diagonalize_thermal(
            h0,
            space,
            from_ref(basis),
            beta,
            cutoff,
            max_states,
            eigensolver,
        )?;
        let block = found.blocks.into_iter().next().ok_or_else(|| {
            Error::InvalidInput("thermal ensemble: no state of the block is kept".to_owned())
        })?;
        let weights = block
            .evals
            .iter()
            .map(|e| (-beta * (e - found.emin)).exp() / found.z_kept)
            .collect();
        Ok(Self {
            states: block.evecs.into_boxed_slice().into_vec(),
            weights,
            without_first: Vec::new(),
            bound: found.bound,
            capped: found.capped,
        })
    }
}

/// Convert log squared norms and local shifts to normalized trace weights
/// `||v_r||^2 exp(-beta (s_r - s_min)) / Z`. Reuse the shifts for the
/// leave-largest-out weights, on their own energy scale: even when every
/// other weight underflows in the full sum this denominator stays positive.
fn trace_weights(weights: &mut [f64], shifts: &mut [f64], beta: f64) -> usize {
    let reference = shifts.iter().copied().fold(f64::INFINITY, f64::min);
    let score = |i: usize| weights[i] - beta * (shifts[i] - reference);
    let mut first = 0;
    for i in 1..weights.len() {
        if score(i) > score(first) {
            first = i;
        }
    }
    let max = score(first);
    weights.swap(0, first);
    shifts.swap(0, first);
    let rest = shifts[1..].iter().copied().fold(f64::INFINITY, f64::min);
    let rest_max = weights[1..]
        .iter()
        .zip(&shifts[1..])
        .map(|(log, shift)| log - beta * (shift - rest))
        .fold(f64::NEG_INFINITY, f64::max);
    weights[0] = 1.0;
    shifts[0] = 0.0;
    for i in 1..weights.len() {
        let (log, shift) = (weights[i], shifts[i]);
        weights[i] = (log - beta * (shift - reference) - max).exp();
        shifts[i] = (log - beta * (shift - rest) - rest_max).exp();
    }
    let total: f64 = weights.iter().sum();
    let tail: f64 = shifts.iter().sum();
    for weight in weights {
        *weight /= total;
    }
    for weight in &mut shifts[1..] {
        *weight /= tail;
    }
    first
}
