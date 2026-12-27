//
// Project : RustED (风荷)
// File    : src/thermal/tpq_reduce.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reduction of the propagated blocks to the
//           thermodynamics of the canonical thermal pure quantum states
//

use std::mem::size_of;

use crate::error::Error;
use crate::sampling::SampleEstimate;
use crate::thermal::tpq_block::TpqBlock;

use crate::budget::uncountable;
use crate::sampling::{stratified, stratum_totals};
use crate::thermal::thermodynamics::{quantities, rescaled};

/// The estimates at one inverse temperature.
pub(super) struct ThermodynamicRow {
    /// `Z e^{beta E_0}`.
    pub(super) partition: SampleEstimate,

    /// `U`.
    pub(super) energy: SampleEstimate,

    /// `F`.
    pub(super) free: SampleEstimate,

    /// `S`.
    pub(super) entropy: SampleEstimate,

    /// `C`.
    pub(super) heat: SampleEstimate,

    /// `<O>` of every observable.
    pub(super) observables: Vec<SampleEstimate>,
}

/// The estimates at every inverse temperature: the reference energy
/// `E_0`, the lowest Ritz value met; the sums of every block rescaled to
/// it, each quantity with the standard error of the stratified Jackknife
/// when the start vectors are sampled ones, zero with the unit vectors of
/// the basis. The `held` bytes the call keeps are counted beside the rows
/// of the reduction, one inverse temperature at a time, and the outputs,
/// within the `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no state is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
pub(super) fn reduce_tpq(
    betas: &[f64],
    observables: usize,
    held: usize,
    limit: usize,
    sampled: bool,
    data: &[TpqBlock],
) -> Result<Vec<ThermodynamicRow>, Error> {
    let e_0 = data
        .iter()
        .flat_map(|block| &block.draws)
        .map(|draw| draw.shift)
        .fold(f64::INFINITY, f64::min);
    if !e_0.is_finite() {
        return Err(Error::InvalidInput(
            "canonical_tpq: the blocks hold no state".to_owned(),
        ));
    }
    let width = observables + 4;
    let count = data
        .iter()
        .try_fold(0usize, |n, block| n.checked_add(block.draws.len()))
        .ok_or(uncountable(limit))?;
    // the rows of one inverse temperature, and the outputs
    let row = width
        .checked_mul(8)
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>()))
        .ok_or(uncountable(limit))?;
    let rows = count.checked_mul(row).ok_or(uncountable(limit))?;
    let outputs = betas
        .len()
        .checked_mul((observables + 5) * size_of::<SampleEstimate>())
        .ok_or(uncountable(limit))?;
    let needed = held
        .checked_add(rows)
        .and_then(|n| n.checked_add(outputs))
        .ok_or(uncountable(limit))?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let base = vec![0.0; width];
    let mut found = Vec::with_capacity(betas.len());
    for (j, &beta) in betas.iter().enumerate() {
        // every start vector rescaled to the reference energy
        let scaled: Vec<(f64, Vec<Vec<f64>>)> = data
            .iter()
            .filter(|block| !block.draws.is_empty())
            .map(|block| (block.dim as f64, rescaled(&block.draws, j, beta, e_0)))
            .collect();
        let strata: Vec<(f64, &[Vec<f64>])> = scaled
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        // the totals, their quantities, then the Jackknife over the strata
        let totals = stratum_totals(&base, &strata);
        let of = |t: &[f64]| quantities(beta, e_0, t);
        let values = of(&totals);
        let variances = if sampled {
            stratified(&base, &strata, of)
        } else {
            vec![0.0; values.len()]
        };
        let estimate = |q: usize| SampleEstimate {
            mean: values[q],
            error: variances[q].sqrt(),
        };
        let expectations: Vec<SampleEstimate> = (0..observables).map(|o| estimate(4 + o)).collect();
        found.push(ThermodynamicRow {
            partition: estimate(0),
            energy: estimate(1),
            free: SampleEstimate {
                mean: e_0 - values[0].ln() / beta,
                error: variances[0].sqrt() / (beta * values[0]),
            },
            entropy: estimate(3),
            heat: estimate(2),
            observables: expectations,
        });
    }
    Ok(found)
}
