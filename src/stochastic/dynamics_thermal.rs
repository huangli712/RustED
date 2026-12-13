//
// Project : RustED (风荷)
// File    : src/stochastic/dynamics_thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the correlation functions at a finite temperature: the
//           estimate cut into shards and merged again, and the
//           low-temperature correction
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::Shard;
use crate::ops::Expr;

use crate::budget::DENSE_BUDGET;

use crate::diagonalization::diagonalize_thermal;

use super::Estimate;

use super::{stratified, uncountable};

use super::dynamics::{Call, Dynamics, DynamicsOpts, Sample};

use super::dynamics::{check, check_betas, check_whole, counted, spectra, take_blocks};

/// One shard's share of a finite-temperature correlation function, what
/// `dynamics_thermal_part` returns and `dynamics_merge` takes: the
/// shard, the inverse temperatures, the frequencies, the list of every
/// block of the input, and what every start vector the shard took adds,
/// in the order of the blocks and of the start vectors.
///
/// `dynamics_merge` checks that the parts of a run agree on the inverse
/// temperatures, on the frequencies and on the blocks, and that every
/// start vector of every block comes exactly once; that they come of one
/// Hamiltonian, one operator and one seed is for the caller to make
/// sure of.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsPart {
    /// The shard the part is one of.
    shard: Shard,

    /// The inverse temperatures of the estimate.
    betas: Vec<f64>,

    /// The frequencies of the estimate.
    omega: Vec<f64>,

    /// Every block of the input, in its order.
    blocks: Vec<Manifest>,

    /// What the start vectors of the shard add, by block and by number
    /// of the start vector.
    pub(super) samples: Vec<Sample>,
}

/// One block of the complete list of the input as every part names it:
/// with the inverse temperatures and the frequencies, the identity of
/// the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Manifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block, none for a block
    /// without a state.
    count: usize,
}

/// Every block of the input as a part names it.
fn manifest_of(blocks: &[BlockBasis], samples: usize) -> Vec<Manifest> {
    blocks
        .iter()
        .map(|basis| Manifest {
            dim: basis.len(),
            count: if basis.is_empty() { 0 } else { samples },
        })
        .collect()
}

/// The correlation function at every inverse temperature from what the
/// start vectors add: every start vector rescaled to the reference
/// energy, the lowest Ritz value met, and weighted by `D_b / R_b`; the
/// ratios of the numerators to the denominators, with the standard
/// errors of the stratified Jackknife over the start vectors. The `held`
/// bytes the call keeps are counted beside the rows of the reduction,
/// one inverse temperature at a time, and the outputs, within the
/// `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no start vector is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
fn reduce(
    caller: &str,
    betas: &[f64],
    omega: &[f64],
    held: usize,
    limit: usize,
    dims: &[usize],
    samples: &[&Sample],
) -> Result<Dynamics, Error> {
    // the reference energy: the lowest Ritz value met
    let e_0 = samples
        .iter()
        .map(|sample| sample.lines.shift)
        .fold(f64::INFINITY, f64::min);
    if !e_0.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the blocks hold no start vector"
        )));
    }
    let width = omega.len();
    // the rows of one inverse temperature, and the outputs
    let row = counted(
        limit,
        width
            .checked_add(2)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(size_of::<Vec<f64>>() + size_of::<&Sample>())),
    )?;
    let outputs = counted(
        limit,
        width
            .checked_mul(size_of::<Complex>() + size_of::<f64>())
            .and_then(|n| n.checked_add(size_of::<Estimate>()))
            .and_then(|n| n.checked_mul(betas.len())),
    )?;
    let needed = counted(
        limit,
        row.checked_mul(samples.len())
            .and_then(|rows| rows.checked_add(outputs))
            .and_then(|n| n.checked_add(held)),
    )?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let mut value = Vec::with_capacity(betas.len());
    let mut error = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        // every start vector rescaled to the reference energy, by block
        let mut scaled: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
        let mut last = usize::MAX;
        for sample in samples {
            let scale = (-beta * (sample.lines.shift - e_0)).exp();
            let row = sample.lines.rows[k]
                .iter()
                .map(|&x| scale * x)
                .collect::<Vec<f64>>();
            if sample.b != last {
                scaled.push((dims[sample.b] as f64, Vec::new()));
                last = sample.b;
            }
            let block = scaled.len() - 1;
            scaled[block].1.push(row);
        }
        let strata: Vec<(f64, &[Vec<f64>])> = scaled
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let base = vec![0.0; width + 2];
        let mut totals = base.clone();
        for (weight, rows) in &strata {
            for row in rows.iter() {
                for (total, &x) in totals.iter_mut().zip(row.iter()) {
                    *total += weight / rows.len() as f64 * x;
                }
            }
        }
        // the numerators over the denominator
        let z = totals[width + 1];
        let of =
            |t: &[f64]| -> Vec<f64> { t[..=width].iter().map(|&x| x / t[width + 1]).collect() };
        let variances = stratified(&base, &strata, of);
        value.push(
            totals[..width]
                .iter()
                .map(|&x| Complex::from(x / z))
                .collect(),
        );
        error.push(variances[..width].iter().map(|v| v.sqrt()).collect());
        norm.push(Estimate {
            mean: totals[width] / z,
            error: variances[width].sqrt(),
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error,
        norm,
    })
}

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
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses, for
/// no inverse temperature or one that is not finite and non-negative,
/// and the errors of `diagonalize_thermal`; `Error::CapacityExceeded`
/// when a Krylov basis does not fit `opts.budget`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_low";
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_whole(CALLER, opts)?;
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
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let spectra = spectra(&call, blocks, a, raised.as_ref(), &states)?;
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
        norm.push(Estimate {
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

/// The self-correlation of the operator `a` over the states of the
/// `blocks` of `space` at every inverse temperature of `betas` and every
/// frequency of `omega`, in their order, by the finite-temperature
/// Lanczos method in its spectral form:
///
/// `C_aa(omega) = sum_b (D_b / R_b) sum_r sum_{ij} Re[
/// <r|i> <i|a^dag|j~> <j~| a r> ] e^{-beta (eps_i - s_r)}
/// L_eta(omega - (eps~_j - eps_i)) / Z`,
///
/// with `Z` the same sum without the amplitudes and the Lorentzian, over
/// `R_b` Gaussian start vectors `|r>` of every block; `|i>` the Ritz
/// vectors of the Krylov space of `|r>`, of the energies `eps_i` and
/// `s_r` the lowest of them, `|j~>` those of the Krylov space of
/// `a|r>`, of the energies `eps~_j`, in the block `a` maps the block
/// into. With complete Krylov spaces the integral of the spectrum is
/// `<a^dag a>` over the thermal state, `norm` its estimate; the trace
/// runs over the `blocks` given.
///
/// Every start vector is tridiagonalized once in each of the two
/// blocks, at most `opts.krylov` vectors, and the two bases are kept:
/// there is no path without a stored basis. A block `a` maps to nothing
/// adds its denominators alone. The standard errors are the stratified
/// Jackknife of `ltlm`; a block of fewer than two start vectors gives
/// none. `a` need not be Hermitian, and no Hermiticity is checked.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses beyond
/// the shard, for no inverse temperature or one that is not finite and
/// non-negative, no sample, and the errors of the operators;
/// `Error::CapacityExceeded` when the two bases of a sample do not fit
/// `opts.budget`, or a sample beside what the call holds.
pub fn dynamics_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    omega: &[f64],
    opts: &DynamicsOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_thermal";
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts)?;
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, |_, _| true)?;
    let dims: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
    let gathered: Vec<&Sample> = samples.iter().collect();
    reduce(
        CALLER,
        betas,
        omega,
        size_of::<Sample>() * samples.len(),
        limits.total,
        &dims,
        &gathered,
    )
}

/// One shard of `dynamics_thermal`: the start vectors of the `(block,
/// sample)` pairs the `shard` holds among those of the complete input,
/// a non-empty block at the position `b` and the start vector number
/// `i` when `shard.holds(b + i)`. Every start vector is that of
/// `dynamics_thermal` for the same `(seed, b, i)`, bit for bit, so that
/// `dynamics_merge` of the parts of every shard gives the estimate of
/// `dynamics_thermal` itself. Only the blocks the shard takes a start
/// vector of are built.
///
/// The part keeps the numerators and the denominators of every start
/// vector it took: the caller holds that memory.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number, and the errors of
/// `dynamics_thermal`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    omega: &[f64],
    opts: &DynamicsOpts,
    shard: Shard,
) -> Result<DynamicsPart, Error> {
    const CALLER: &str = "dynamics_thermal_part";
    if shard.count == 0 || shard.index >= shard.count {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the shard {} of {} shards",
            shard.index, shard.count
        )));
    }
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts)?;
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, |b, i| shard.holds(b + i))?;
    Ok(DynamicsPart {
        shard,
        betas: betas.to_vec(),
        omega: omega.to_vec(),
        blocks: manifest_of(blocks, opts.samples),
        samples,
    })
}

/// Refuse a call without start vectors.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when `samples` is zero.
fn check_samples(caller: &str, opts: &DynamicsOpts) -> Result<(), Error> {
    if opts.samples == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one sample is needed"
        )));
    }
    Ok(())
}

/// The estimate of `dynamics_thermal` from the `parts` of its shards:
/// the parts checked, spliced back in the order of the blocks and of the
/// start vectors, and summed as `dynamics_thermal` sums them. With the
/// parts of every shard of one call the result is that of the call
/// itself, bit for bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures, on the frequencies or
/// on the blocks of the input, when two parts are the same shard, when
/// the number of a shard is not below their number, when a part holds a
/// start vector outside the list of the blocks or not one of its own
/// shard's, when the start vectors of a block are not all here or come
/// twice, or when what a start vector adds is not a finite row per
/// inverse temperature. The parts must come of one Hamiltonian, one
/// operator and one seed: that is for the caller to make sure of.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts and the outputs do not fit the dense budget.
pub fn dynamics_merge(parts: &[DynamicsPart]) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_merge";
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(format!("{CALLER}: no part to merge")));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count == 0 || part.shard.index >= part.shard.count {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is the shard {} of {} shards, the index of a shard is \
                 below their number",
                part.shard.index, part.shard.count
            )));
        }
        if part.shard.count != first.shard.count {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is one of {} shards, the first part of {}",
                part.shard.count, first.shard.count
            )));
        }
        let other = if part.betas != first.betas {
            Some("other inverse temperatures than the first part".to_owned())
        } else if part.omega != first.omega {
            Some("other frequencies than the first part".to_owned())
        } else if part.blocks.len() != first.blocks.len() {
            Some(format!(
                "{} blocks against {}",
                part.blocks.len(),
                first.blocks.len()
            ))
        } else {
            part.blocks
                .iter()
                .zip(&first.blocks)
                .enumerate()
                .find(|(_, (one, other))| one != other)
                .map(|(b, (one, other))| {
                    format!(
                        "the block {b} of {} states, {} start vectors against {}, {}",
                        one.dim, one.count, other.dim, other.count
                    )
                })
        };
        if let Some(other) = other {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} was taken on {other}"
            )));
        }
    }
    for (k, part) in parts.iter().enumerate() {
        if parts[..k]
            .iter()
            .any(|other| other.shard.index == part.shard.index)
        {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is the shard {} of {} a second time",
                part.shard.index, part.shard.count
            )));
        }
    }
    // the rows of the reduction of all the parts and the outputs: within
    // the dense budget, checked before the samples are read
    let width = first.omega.len();
    let count: usize = parts
        .iter()
        .try_fold(0usize, |n, part| n.checked_add(part.samples.len()))
        .ok_or(uncountable(DENSE_BUDGET))?;
    let reduction = width
        .checked_add(2)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>() + size_of::<&Sample>()))
        .and_then(|n| n.checked_mul(count))
        .and_then(|n| {
            width
                .checked_mul(size_of::<Complex>() + size_of::<f64>())
                .and_then(|m| m.checked_add(size_of::<Estimate>()))
                .and_then(|m| m.checked_mul(first.betas.len()))
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(uncountable(DENSE_BUDGET))?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    for (k, part) in parts.iter().enumerate() {
        for (n, sample) in part.samples.iter().enumerate() {
            // the samples of a part come in the order of the blocks and
            // of the start vectors
            if n > 0 {
                let before = &part.samples[n - 1];
                if before.b > sample.b || (before.b == sample.b && before.i >= sample.i) {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the samples of the part {k} are not in the order of the blocks \
                         and of the start vectors, from the sample {n}"
                    )));
                }
            }
            let Some(block) = part.blocks.get(sample.b) else {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a sample of the block {}, the input has {} \
                     blocks",
                    sample.b,
                    part.blocks.len()
                )));
            };
            if sample.i >= block.count {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds the start vector {} of the block {}, which has \
                     {}",
                    sample.i, sample.b, block.count
                )));
            }
            if !part
                .shard
                .holds(sample.b % part.shard.count + sample.i % part.shard.count)
            {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k}, the shard {} of {}, holds the start vector {} of the \
                     block {}, not one of its own",
                    part.shard.index, part.shard.count, sample.i, sample.b
                )));
            }
            if !sample.lines.shift.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a start vector of the block {} whose Ritz value \
                     is not finite",
                    sample.b
                )));
            }
            if sample.lines.rows.len() != part.betas.len() {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a start vector of the block {} with {} rows for \
                     {} inverse temperatures",
                    sample.b,
                    sample.lines.rows.len(),
                    part.betas.len()
                )));
            }
            for row in &sample.lines.rows {
                if row.len() != width + 2 {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the part {k} holds a start vector of the block {} with a row of \
                         {} numbers for {} frequencies",
                        sample.b,
                        row.len(),
                        width
                    )));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the part {k} holds a start vector of the block {} with a row \
                         that is not finite",
                        sample.b
                    )));
                }
            }
        }
    }
    // every block with start vectors: the samples of the parts put in
    // the order of the numbers of the start vectors, each one exactly
    // once; the blocks whose start vectors are not all here named together
    let mut gathered: Vec<&Sample> = Vec::new();
    let mut missing = Vec::new();
    for (b, block) in first.blocks.iter().enumerate() {
        if block.count == 0 {
            continue;
        }
        let mut merged: Vec<&Sample> = parts
            .iter()
            .flat_map(|part| part.samples.iter().filter(|sample| sample.b == b))
            .collect();
        merged.sort_by_key(|sample| sample.i);
        let numbers: Vec<usize> = merged.iter().map(|sample| sample.i).collect();
        let absent: Vec<usize> = (0..block.count)
            .filter(|i| numbers.binary_search(i).is_err())
            .collect();
        if !absent.is_empty() {
            let told = if absent.len() == block.count {
                ", none of them is here".to_owned()
            } else if absent.len() <= 16 {
                format!(", the numbers {absent:?}")
            } else {
                format!(", the first is {}", absent[0])
            };
            missing.push(format!(
                "the block {b} misses {} of its {} start vectors{told}",
                absent.len(),
                block.count
            ));
        }
        gathered.extend(merged);
    }
    if !missing.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the start vectors are not all here: {}",
            missing.join(", ")
        )));
    }
    let dims: Vec<usize> = first.blocks.iter().map(|block| block.dim).collect();
    reduce(
        CALLER,
        &first.betas,
        &first.omega,
        size_of::<&Sample>(),
        DENSE_BUDGET,
        &dims,
        &gathered,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::models::{Heisenberg, Model};
    use crate::ops::Elem;

    use crate::models::heisenberg_model;

    use crate::iterative::LanczosOpts;

    use super::super::dynamics::dynamics_zero;

    /// The frequencies from `first` to `last` by the step `step`, the
    /// last one included.
    fn grid(first: f64, last: f64, step: f64) -> Vec<f64> {
        let count = ((last - first) / step).round() as usize + 1;
        (0..count).map(|n| first + step * n as f64).collect()
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites of the exchange
    /// `1`, open or a `ring`, in the `field` on `S^z`.
    fn chain(sites: usize, field: f64, ring: bool) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..if ring { sites } else { sites - 1 })
                .map(|i| (i, (i + 1) % sites, 1.0, 1.0))
                .collect(),
            field,
        })
        .expect("model")
    }

    /// `S^z` of the site `site`.
    fn sz(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
    }

    /// `S^+` of the site `site`.
    fn splus(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
    }

    /// What cannot be taken is refused, with the name of the function
    /// first: no frequency or one that is not finite, a broadening that
    /// is not positive, no Krylov vector, a shard in the Lanczos
    /// options, no inverse temperature or one that is negative, no
    /// sample, an invalid shard, and a part that another part
    /// contradicts, that repeats a shard, that holds a start vector not
    /// its own, that is not finite or whose start vectors are not all
    /// here.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(even.len(), 20);
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 1.0, 0.1);
        let opts = DynamicsOpts::default();
        let refused = |found: Result<Dynamics, Error>, message: &str| match found {
            Err(Error::InvalidInput(found)) if found == message => {}
            other => panic!("{other:?}, wanted {message:?}"),
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[], &opts),
            "dynamics_zero: at least one frequency is needed",
        );
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[0.0, f64::NAN], &opts),
            "dynamics_zero: the frequencies must be finite",
        );
        for (broadening, told) in [(0.0, "0"), (-0.1, "-0.1")] {
            refused(
                dynamics_zero(
                    h,
                    space,
                    &blocks,
                    &a,
                    None,
                    &omega,
                    &DynamicsOpts {
                        broadening,
                        ..opts.clone()
                    },
                ),
                &format!("dynamics_zero: the broadening must be finite and positive, got {told}"),
            );
        }
        refused(
            dynamics_zero(
                h,
                space,
                &blocks,
                &a,
                None,
                &omega,
                &DynamicsOpts {
                    krylov: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_zero: at least one Krylov vector is needed",
        );
        let sharded = DynamicsOpts {
            lanczos: LanczosOpts {
                shard: Some(Shard::new(0, 2).expect("shard")),
                ..LanczosOpts::default()
            },
            ..opts.clone()
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &omega, &sharded),
            "dynamics_zero: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_low(h, space, &blocks, &[], &a, None, &omega, &opts),
            "dynamics_low: at least one inverse temperature is needed",
        );
        refused(
            dynamics_low(h, space, &blocks, &[2.0, -1.0], &a, None, &omega, &opts),
            "dynamics_low: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_low(h, space, &blocks, &[2.0], &a, None, &omega, &sharded),
            "dynamics_low: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[], &a, &omega, &opts),
            "dynamics_thermal: at least one inverse temperature is needed",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[f64::INFINITY], &a, &omega, &opts),
            "dynamics_thermal: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                &omega,
                &DynamicsOpts {
                    samples: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_thermal: at least one sample is needed",
        );
        // the shard of a part
        let invalid = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[2.0],
            &a,
            &omega,
            &opts,
            Shard { index: 2, count: 2 },
        )
        .expect_err("refused");
        assert!(
            matches!(
                &invalid,
                Error::InvalidInput(message) if message == "dynamics_thermal_part: the shard 2 of \
                                                            2 shards"
            ),
            "{invalid:?}"
        );
        // the target block not in the list
        refused(
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts),
            "dynamics_zero: the block the operator maps the block 0 into is not among the blocks",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[2.0], &splus(0), &omega, &opts),
            "dynamics_thermal: the block the operator maps the block 0 into is not among the \
             blocks",
        );

        // the parts
        refused(dynamics_merge(&[]), "dynamics_merge: no part to merge");
        let opts = DynamicsOpts {
            samples: 4,
            ..opts.clone()
        };
        let part = |index: usize| {
            dynamics_thermal_part(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                &omega,
                &opts,
                Shard::new(index, 2).expect("shard"),
            )
            .expect("part")
        };
        let (first, second) = (part(0), part(1));
        dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        refused(
            dynamics_merge(std::slice::from_ref(&first)),
            "dynamics_merge: the start vectors are not all here: the block 0 misses 2 of its 4 \
             start vectors, the numbers [1, 3]",
        );
        refused(
            dynamics_merge(&[first.clone(), first.clone()]),
            "dynamics_merge: the part 1 is the shard 0 of 2 a second time",
        );
        let mut other = second.clone();
        other.omega[0] += 0.5;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other frequencies than the first part",
        );
        let mut other = second.clone();
        other.betas[0] = 3.0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other inverse temperatures than the first \
             part",
        );
        let mut other = second.clone();
        other.blocks[0].dim += 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on the block 0 of 21 states, 4 start vectors \
             against 20, 4",
        );
        let mut other = second.clone();
        other.shard = Shard { index: 1, count: 3 };
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 is one of 3 shards, the first part of 2",
        );
        let mut other = second.clone();
        other.samples[0].i = 0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1, the shard 1 of 2, holds the start vector 0 of the block \
             0, not one of its own",
        );
        let mut other = second.clone();
        other.samples[0].i = 4;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds the start vector 4 of the block 0, which has 4",
        );
        let mut other = second.clone();
        other.samples[0].b = 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a sample of the block 1, the input has 1 blocks",
        );
        let mut other = second.clone();
        other.samples[0].lines.shift = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 whose Ritz value is \
             not finite",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows.clear();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with 0 rows for 1 \
             inverse temperatures",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0].pop();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row of 22 \
             numbers for 21 frequencies",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0][0] = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row that is not \
             finite",
        );
        let mut other = second.clone();
        other.samples.swap(0, 1);
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the samples of the part 1 are not in the order of the blocks and of \
             the start vectors, from the sample 1",
        );
    }
}
