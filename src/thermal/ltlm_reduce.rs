//
// Project : RustED (风荷)
// File    : src/thermal/ltlm_reduce.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reduction of the propagated blocks to the
//           thermodynamics of the low-temperature Lanczos method
//

use std::mem::size_of;

use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;
use crate::sampling::SampleEstimate;
use crate::thermal::estimate::ThermodynamicEstimate;
use crate::thermal::ltlm_block::LtlmBlock;

use crate::budget::uncountable;
use crate::sampling::{stratified, stratum_totals};
use crate::thermal::thermodynamics::{quantities, rescaled};

/// The rows and the share of the low states at every inverse temperature:
/// the sums shifted by the reference energy, summed as `ltlm` sums them,
/// every quantity with the standard error of the stratified Jackknife.
/// The `held` bytes the call keeps are counted beside the rows of the
/// reduction, one inverse temperature at a time, and the outputs, within
/// the `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no state is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
pub(super) fn reduce_ltlm(
    betas: &[f64],
    observables: usize,
    held: usize,
    limit: usize,
    low: Option<&ThermalSpectrum>,
    data: &[LtlmBlock],
) -> Result<(Vec<ThermodynamicEstimate>, Vec<SampleEstimate>), Error> {
    // the reference energy: the lowest energy of the enumeration over
    // every block, the lowest Ritz value met without an enumeration
    let e_ref = low.map_or_else(
        || {
            data.iter()
                .flat_map(|block| &block.draws)
                .map(|draw| draw.shift)
                .fold(f64::INFINITY, f64::min)
        },
        |low| low.emin,
    );
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "ltlm: the blocks hold no state".to_owned(),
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
        .checked_mul(size_of::<ThermodynamicEstimate>() + size_of::<SampleEstimate>())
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
    let mut results = Vec::with_capacity(betas.len());
    let mut shares = Vec::with_capacity(betas.len());
    for (j, &beta) in betas.iter().enumerate() {
        // the exact part, and the start vectors of every block rescaled to
        // the reference energy
        let mut base = vec![0.0; width];
        let mut kept_rows: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
        for block in data {
            for state in &block.kept {
                let weight = (-beta * (state.energy - e_ref)).exp();
                let mut row = vec![weight, weight * state.hamiltonian, weight * state.square];
                row.extend(state.observables.iter().map(|&value| weight * value));
                row.push(weight);
                for (total, &value) in base.iter_mut().zip(row.iter()) {
                    *total += value;
                }
            }
            if block.draws.is_empty() {
                continue;
            }
            kept_rows.push((
                block.complement as f64,
                rescaled(&block.draws, j, beta, e_ref),
            ));
        }
        let strata: Vec<(f64, &[Vec<f64>])> = kept_rows
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        // the totals, their quantities, then the Jackknife over the strata
        let totals = stratum_totals(&base, &strata);
        let of = |t: &[f64]| quantities(beta, e_ref, t);
        let found = of(&totals);
        let variances = stratified(&base, &strata, of);
        let estimate = |q: usize| SampleEstimate {
            mean: found[q],
            error: variances[q].sqrt(),
        };
        let free = if beta == 0.0 {
            None
        } else {
            Some(SampleEstimate {
                mean: e_ref - found[0].ln() / beta,
                error: variances[0].sqrt() / (beta * found[0]),
            })
        };
        let values: Vec<SampleEstimate> = (0..observables).map(|o| estimate(4 + o)).collect();
        results.push(ThermodynamicEstimate {
            beta,
            emin: e_ref,
            partition: estimate(0),
            energy: estimate(1),
            free,
            entropy: estimate(3),
            heat: estimate(2),
            observables: values,
        });
        shares.push(estimate(4 + observables));
    }
    Ok((results, shares))
}
