//
// Project : RustED (风荷)
// File    : src/stochastic/ftlm_shard.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the finite-temperature Lanczos method cut into shards: the
//           part a shard takes, the estimate merged from the parts and
//           the tail of the spectral mass
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::Shard;
use crate::ops::{Action, Expr};

use crate::budget::DENSE_BUDGET;

use crate::iterative::{tridiagonalize, tridiagonalize_free};

use super::{Held, Limits, Path};

use super::{over, path, sample_peak, small_problem, uncountable};

#[cfg(test)]
use super::block::at_once;

use super::ftlm::{Call, Contribution, Estimate, Ftlm, FtlmOpts, Progression, Run, Start, Whole};

use super::ftlm::{assemble, check, note, per_sample, samples_of, start_of, take_block};

/// One start vector of a sharded estimate, as a part keeps it: the
/// position `b` of its block in the complete list of the blocks, its
/// number `i` among the start vectors of the block, and what it adds to
/// the traces.
#[derive(Clone, Debug, PartialEq)]
struct Sample {
    /// The position of the block in the complete list of the blocks.
    b: usize,

    /// The number of the start vector among those of the block.
    i: usize,

    /// The lowest Ritz value of the start vector and its traces.
    contribution: Contribution,
}

/// One block of the complete list of the input of an estimate as every
/// part of the run names it: with the inverse temperatures and the
/// number of the observables, the identity of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Manifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block, none for a block
    /// without a state.
    count: usize,

    /// The kind of the start vectors.
    start: Start,
}

/// One shard's share of a finite-temperature Lanczos estimate, what
/// `ftlm_part` returns and `ftlm_merge` takes: the shard, the inverse
/// temperatures, the manifest of every block of the input, and the
/// contribution of every start vector the shard took, in the order of
/// the blocks and of the start vectors.
///
/// `ftlm_merge` checks that the parts of a run agree on the inverse
/// temperatures and on the blocks, and that every start vector of every
/// block comes exactly once; that they come of one Hamiltonian, one set
/// of observables and one seed is for the caller to make sure of.
#[derive(Clone, Debug, PartialEq)]
pub struct FtlmPart {
    /// The shard the part is one of.
    shard: Shard,

    /// The inverse temperatures of the estimate.
    betas: Vec<f64>,

    /// The number of the observables.
    observables: usize,

    /// Every block of the input, in its order.
    blocks: Vec<Manifest>,

    /// What the start vectors of the shard add to the traces, by block
    /// and by number of the start vector.
    samples: Vec<Sample>,
}

/// What `ftlm_tail` measures: the threshold of every block, the shift
/// `e_ref` with the denominator `z_kept` of the enumeration the
/// thresholds come from, and the inverse temperature.
#[derive(Clone, Copy)]
pub(super) struct Tail<'a> {
    /// The largest eigenvalue kept in every block, or below its lowest
    /// one when it kept none.
    pub(super) above: &'a [f64],

    /// The shift `e_ref` and the denominator `z_kept`.
    pub(super) reference: (f64, f64),

    /// The inverse temperature.
    pub(super) beta: f64,
}

/// The parts of a run spliced back: every block with start vectors with
/// its entry in the manifest and its samples, by their numbers.
struct Gathered<'a> {
    /// The inverse temperatures.
    betas: &'a [f64],

    /// The number of the observables.
    observables: usize,

    /// Every block with start vectors: its entry in the manifest and its
    /// samples, by their numbers.
    blocks: Vec<(&'a Manifest, Vec<&'a Sample>)>,
}

/// The blocks of a run as `assemble` visits them: every block once, its
/// samples in their order.
pub(super) trait Source<'a> {
    /// Hand every block to the `visitor`: its number of states, whether
    /// its samples are sampled ones, and its contributions.
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    );
}

impl<'a> Source<'a> for Gathered<'a> {
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    ) {
        for (block, samples) in &self.blocks {
            let sampled = block.start == Start::Random;
            visitor(
                block.dim,
                sampled,
                &mut samples.iter().map(|sample| &sample.contribution),
            );
        }
    }
}

/// One shard of `ftlm`: the start vectors of the `(block, sample)` pairs
/// the `shard` holds among those of the complete input, a non-empty
/// block at the position `b` and the start vector number `i` when
/// `(b + i) % shard.count == shard.index`. Every start vector is the one
/// of `ftlm` for the same `(seed, b, i)`, bit for bit, and the operators
/// of a block are represented as `ftlm` represents them, so that
/// `ftlm_merge` of the parts of every shard gives the estimate of `ftlm`
/// itself. Only the blocks the shard takes a start vector of are built.
/// The memory is accounted as `ftlm` accounts it, for the contributions
/// and the samples of the shard and by the layout of the records of the
/// part.
///
/// The part keeps the traces of every start vector it took: the
/// caller holds that memory.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number, and the errors of `ftlm`.
pub fn ftlm_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    shard: Shard,
) -> Result<FtlmPart, Error> {
    part_within(
        &Call {
            h,
            space,
            betas,
            observables,
            opts,
            limits: Limits::new(opts.budget)?,
            table: true,
        },
        blocks,
        shard,
    )
}

/// `ftlm_part` within the `call`: its shard judged first, it does not
/// come through the options; the blocks the shard takes a start vector
/// of taken one by one, the bytes of the part held from its manifest on;
/// the transition tables kept as the call without shards would keep
/// them; the records of the samples admitted before they are reserved.
///
/// # Errors
/// Returns the errors of `ftlm_part`.
fn part_within(call: &Call<'_>, blocks: &[BlockBasis], shard: Shard) -> Result<FtlmPart, Error> {
    let Call {
        h: _,
        space: _,
        betas,
        observables,
        opts,
        limits,
        table: _,
    } = *call;
    if shard.count == 0 || shard.index >= shard.count {
        return Err(Error::InvalidInput(format!(
            "ftlm_part: the shard {} of {} shards",
            shard.index, shard.count
        )));
    }
    check(opts, betas)?;
    // the identity of the run: every block of the input, its number of
    // start vectors and the kind of the start
    let manifest: Vec<Manifest> = blocks
        .iter()
        .map(|basis| Manifest {
            dim: basis.len(),
            count: samples_of(basis.len(), opts),
            start: opts.start,
        })
        .collect();
    // what the part holds from the start: its manifest, the records of
    // its blocks and its inverse temperatures
    let kept = size_of::<Manifest>()
        .checked_add(size_of::<(usize, Progression, Vec<Contribution>)>())
        .and_then(|n| n.checked_mul(blocks.len()))
        .and_then(|n| n.checked_add(betas.len().checked_mul(size_of::<f64>())?))
        .ok_or(uncountable(limits.total))?;
    let mut data: Vec<(usize, Progression, Vec<Contribution>)> = Vec::with_capacity(blocks.len());
    let mut held = Held { resident: 0, kept };
    let mut whole = Whole {
        resident: 0,
        kept: size_of::<(usize, bool, Vec<Contribution>)>()
            .checked_mul(blocks.len())
            .ok_or(uncountable(limits.total))?,
    };
    let mut count = 0usize;
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let samples = Progression::of(b, manifest[b].count, shard);
        if samples.count > 0 {
            let (_, contributions) =
                take_block(call, basis, b, samples, &mut held, Some(&mut whole))?;
            count = count
                .checked_add(samples.count)
                .ok_or(uncountable(limits.total))?;
            data.push((b, samples, contributions));
        }
        // the call without shards keeps the contributions of every
        // sample of the block once it is passed
        whole.kept += per_sample(betas.len(), observables.len())
            .and_then(|per| per.checked_mul(manifest[b].count))
            .ok_or(uncountable(limits.total))?;
    }
    // the records of the shard beside the contributions of its blocks:
    // admitted before they are reserved
    let records = size_of::<Sample>()
        .checked_mul(count)
        .ok_or(uncountable(limits.total))?;
    let needed = held
        .kept
        .checked_add(records)
        .ok_or(uncountable(limits.total))?;
    if needed > limits.total {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit: limits.total,
        });
    }
    let mut samples = Vec::with_capacity(count);
    for (b, progression, contributions) in data {
        samples.extend(
            contributions
                .into_iter()
                .enumerate()
                .map(|(k, contribution)| Sample {
                    b,
                    i: progression.at(k),
                    contribution,
                }),
        );
    }
    Ok(FtlmPart {
        shard,
        betas: betas.to_vec(),
        observables: observables.len(),
        blocks: manifest,
        samples,
    })
}

/// The estimate of `ftlm` from the `parts` of its shards: the parts
/// checked, spliced back in the order of the blocks and of the start
/// vectors, and summed as `ftlm` sums them. With the parts of every
/// shard of one call the result is that of the call itself, bit for
/// bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures or on the blocks of
/// the input (their dimensions, their numbers of start vectors, the kind
/// of the start and the number of the observables), when two parts are
/// the same shard, when the number of a shard is not below their number,
/// when a part holds a start vector outside the list of the blocks or
/// not one of its own shard's, when a start vector of a block is missing
/// (the shards are not all there) or comes twice, when the traces do
/// not have a row per inverse temperature of `3 + observables` finite
/// numbers, or when no start vector is met at all. The parts must come
/// of one Hamiltonian, one set of observables and one seed: that is for
/// the caller to make sure of.
///
/// The rows of the reduction are held beside the parts, within the dense
/// budget alone.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts, the covariance and the outputs do not fit the dense budget.
pub fn ftlm_merge(parts: &[FtlmPart]) -> Result<Vec<Ftlm>, Error> {
    let mut gathered = gather(parts)?;
    let Gathered {
        betas, observables, ..
    } = &gathered;
    assemble(
        betas,
        *observables,
        0,
        size_of::<&Sample>(),
        DENSE_BUDGET,
        &mut gathered,
    )
}

/// The `parts` of one run checked and spliced back, the checks of
/// `ftlm_merge`.
///
/// # Errors
/// Returns the errors of `ftlm_merge`.
fn gather(parts: &[FtlmPart]) -> Result<Gathered<'_>, Error> {
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(
            "ftlm_merge: no part to merge".to_owned(),
        ));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count == 0 || part.shard.index >= part.shard.count {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is the shard {} of {} shards, the index of a shard is below their number",
                part.shard.index, part.shard.count
            )));
        }
        if part.shard.count != first.shard.count {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is one of {} shards, the first part of {}",
                part.shard.count, first.shard.count
            )));
        }
        if part.betas != first.betas {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} was taken at other inverse temperatures than the first part"
            )));
        }
        let other = if part.observables != first.observables {
            Some(format!(
                "{} observables against {}",
                part.observables, first.observables
            ))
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
                        "the block {b} of {} states, {} start vectors of {:?} against {}, {} and {:?}",
                        one.dim, one.count, one.start, other.dim, other.count, other.start
                    )
                })
        };
        if let Some(other) = other {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} was taken on other blocks than the first part: {other}"
            )));
        }
    }
    for (k, part) in parts.iter().enumerate() {
        if parts[..k]
            .iter()
            .any(|other| other.shard.index == part.shard.index)
        {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is the shard {} of {} a second time",
                part.shard.index, part.shard.count
            )));
        }
    }
    // the rows of the reduction of all the parts, the covariance and the
    // outputs: within the dense budget, checked before the samples are
    let width = first.observables + 3;
    let reduction = parts
        .iter()
        .try_fold(0usize, |sum, part| sum.checked_add(part.samples.len()))
        .and_then(|count| {
            width
                .checked_mul(8)?
                .checked_add(size_of::<Vec<f64>>())?
                .checked_add(size_of::<&Sample>())?
                .checked_mul(count)
        })
        .and_then(|n| n.checked_add(width.checked_mul(width)?.checked_mul(8)?))
        .and_then(|n| n.checked_add(first.betas.len().checked_mul(size_of::<Ftlm>())?))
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
                        "ftlm_merge: the samples of the part {k} are not in the order of the blocks and of the start vectors, from the sample {n}"
                    )));
                }
            }
            let Some(block) = part.blocks.get(sample.b) else {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a sample of the block {}, the input has {} blocks",
                    sample.b,
                    part.blocks.len()
                )));
            };
            if sample.i >= block.count {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds the start vector {} of the block {}, which has {}",
                    sample.i, sample.b, block.count
                )));
            }
            if (sample.b % part.shard.count + sample.i % part.shard.count) % part.shard.count
                != part.shard.index
            {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k}, the shard {} of {}, holds the start vector {} of the block {}, not one of its own",
                    part.shard.index, part.shard.count, sample.i, sample.b
                )));
            }
            if !sample.contribution.shift.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a start vector of the block {} whose Ritz value is not finite",
                    sample.b
                )));
            }
            if sample.contribution.rows.len() != part.betas.len() {
                return Err(Error::InvalidInput(format!(
                    "ftlm_merge: the part {k} holds a sample of the block {} with {} rows of traces for {} inverse temperatures",
                    sample.b,
                    sample.contribution.rows.len(),
                    part.betas.len()
                )));
            }
            for row in &sample.contribution.rows {
                if row.len() != width {
                    return Err(Error::InvalidInput(format!(
                        "ftlm_merge: the part {k} holds a sample of the block {} with a trace of {} numbers for {} observables",
                        sample.b,
                        row.len(),
                        first.observables
                    )));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "ftlm_merge: the part {k} holds a sample of the block {} with a trace that is not finite",
                        sample.b
                    )));
                }
            }
        }
    }
    // every block with start vectors: the runs of the parts put in the
    // order of the numbers of the start vectors, each one exactly once;
    // the blocks whose start vectors are not all here named together
    let mut blocks = Vec::new();
    let mut missing = Vec::new();
    for (b, block) in first.blocks.iter().enumerate() {
        // a block without a state has no start vector to find
        if block.count == 0 {
            continue;
        }
        // the samples of the block in every part: one run each, by the
        // order of the parts, then by their numbers
        let runs: Vec<(usize, usize)> = parts
            .iter()
            .map(|part| {
                (
                    part.samples.partition_point(|sample| sample.b < b),
                    part.samples.partition_point(|sample| sample.b <= b),
                )
            })
            .collect();
        let mut merged: Vec<&Sample> = parts
            .iter()
            .zip(&runs)
            .flat_map(|(part, &(next, end))| part.samples[next..end].iter())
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
        blocks.push((block, merged));
    }
    if !missing.is_empty() {
        return Err(Error::InvalidInput(format!(
            "ftlm_merge: the start vectors are not all here: {}",
            missing.join(", ")
        )));
    }
    Ok(Gathered {
        betas: &first.betas,
        observables: first.observables,
        blocks,
    })
}

/// The spectral mass above the thresholds, a diagnostic of what a
/// partial thermal enumeration left out:
/// `sum_p sum_{E_j > above[p]} e^{-beta (E_j - e_ref)} / z_kept`,
/// estimated over the start vectors of the blocks as `ftlm` does, the
/// block applied through its transition table when it fits the budget,
/// on the fly otherwise, one start vector at a time on a large block,
/// with its standard error. `reference` is the shift `e_ref` and the
/// denominator `z_kept`, those of the `PartialThermal` the thresholds
/// come from: `above[p]` the largest eigenvalue the enumeration kept in
/// the block `p`, or below its lowest one when it kept none. The
/// comparison with the `bound` of the enumeration holds only when the
/// degenerate cluster at a threshold is kept as a whole; the standard
/// error covers the sampling alone and not the bias a Krylov dimension
/// below the dimension of a block gives to a step function.
///
/// The tail is not cut into shards: it takes the blocks it is given in
/// one call.
///
/// # Errors
/// Returns the errors of `ftlm`, and `Error::InvalidInput` for a
/// threshold list of another length than the blocks and a reference that
/// is not finite with a positive denominator.
pub fn ftlm_tail(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    above: &[f64],
    reference: (f64, f64),
    beta: f64,
    opts: &FtlmOpts,
) -> Result<Estimate, Error> {
    tail_as(
        h,
        space,
        blocks,
        Tail {
            above,
            reference,
            beta,
        },
        opts,
        true,
    )
}

/// `ftlm_tail` with the transition-table representation refused
/// when `table` is false.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
fn tail_as(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    table: bool,
) -> Result<Estimate, Error> {
    tail_within(
        h,
        space,
        blocks,
        tail,
        opts,
        Run {
            limits: Limits::new(opts.budget)?,
            table,
        },
    )
}

/// `tail_as` within the `limits` of the whole call. Every block is
/// reduced and released before the next one is built, so only the
/// operator of the block under way and its masses are held; the masses
/// of the block are `count` numbers.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
pub(super) fn tail_within(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    run: Run,
) -> Result<Estimate, Error> {
    let Run { limits, table } = run;
    let Tail {
        above,
        reference,
        beta,
    } = tail;
    let (e_ref, z_kept) = reference;
    check(opts, &[beta])?;
    if above.len() != blocks.len() {
        return Err(Error::InvalidInput(format!(
            "ftlm_tail: {} thresholds for {} blocks",
            above.len(),
            blocks.len()
        )));
    }
    if !e_ref.is_finite() || !z_kept.is_finite() || z_kept <= 0.0 {
        return Err(Error::InvalidInput(
            "ftlm_tail: the reference must be finite with a positive denominator".to_owned(),
        ));
    }
    let mut held = Held::default();
    let mut total = 0.0f64;
    let mut variance = 0.0f64;
    for (b, (basis, &threshold)) in blocks.iter().zip(above).enumerate() {
        if basis.is_empty() {
            continue;
        }
        // the Hamiltonian of the block: the samples and the operator of
        // the block passed are released
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, table)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let dim = action.dim();
        let count = match opts.start {
            Start::Random => opts.samples,
            Start::Basis => dim,
        };
        let krylov = opts.krylov.min(dim);
        small_problem(krylov)?;
        let path = path(dim, krylov, 1, 0, opts.budget)?;
        let peak = sample_peak(&action, krylov, path, 1, 0).ok_or(uncountable(limits.total))?;
        if peak > limits.total {
            return Err(Error::CapacityExceeded {
                requested: peak,
                limit: limits.total,
            });
        }
        let at_once = held.admit(
            count.checked_mul(8).ok_or(uncountable(limits.total))?,
            peak,
            opts.budget,
            limits,
        )?;
        let start = |i: usize| start_of(opts.start, dim, opts.seed, b, i);
        let masses = if action.rows_parallel() {
            // the product of the rows of the block takes the threads: the
            // start vectors one at a time, outside the pools of `over`
            note(path, 1);
            (0..count)
                .map(|i| mass(&action, &start(i), krylov, path, threshold, e_ref, beta))
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            note(path, at_once);
            over(count, at_once, |i| {
                mass(&action, &start(i), krylov, path, threshold, e_ref, beta)
            })?
        };
        let gain = dim as f64 / count as f64;
        total += gain * masses.iter().sum::<f64>();
        if opts.start == Start::Random && count > 1 {
            let mean = masses.iter().sum::<f64>() / count as f64;
            variance += gain * gain * count as f64 / (count as f64 - 1.0)
                * masses.iter().map(|m| (m - mean).powi(2)).sum::<f64>();
        }
        drop(action);
        held.resident -= action_bytes;
    }
    Ok(Estimate {
        mean: total / z_kept,
        error: variance.max(0.0).sqrt() / z_kept,
    })
}

/// The spectral mass of the `start` vector of a block above the
/// `threshold`, by the `path` of the block.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`
/// and of `eigh`.
fn mass(
    action: &Action,
    start: &[Complex],
    krylov: usize,
    path: Path,
    threshold: f64,
    e_ref: f64,
    beta: f64,
) -> Result<f64, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    let (values, weights) = match path {
        Path::Basis => tridiagonalize(dim, &matvec, start, krylov)?.spectral_measure()?,
        Path::Free => tridiagonalize_free(dim, &matvec, start, krylov)?.spectral_measure()?,
    };
    Ok(values
        .iter()
        .copied()
        .zip(weights)
        .filter(|&(theta, _)| theta > threshold)
        .map(|(theta, weight)| weight * (-beta * (theta - e_ref)).exp())
        .sum::<f64>())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector, Spin};
    use crate::blocks::{BlockBasis, Translation};
    use crate::diagonalization::DiagOpts;
    use crate::iterative::Shard;
    use crate::ops::{Action, Allocations, Elem, Term};
    use crate::symmetry::Method;

    use crate::ops::PARALLEL_ROWS;

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_chain;
    use crate::ops::{allocations, forget_allocations};
    use crate::symmetry::build_blocks;

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{fock_blocks, ring_symmetries, ring_translation};

    use super::super::ftlm::{DISPATCHED, ftlm, ftlm_as, ftlm_within};

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// The given `value` is within `1e-11` relative of `expected`.
    fn close(value: f64, expected: f64, what: &str) {
        let missed = (value - expected).abs();
        assert!(
            missed <= 1e-11 * (1.0 + expected.abs()),
            "{what}: {value} against {expected}"
        );
    }

    /// The tail is the dense mass above the thresholds: exact with the
    /// unit basis vectors, within four standard errors with random starts
    /// of a complete Krylov space; a short Krylov space biases the step
    /// function, the estimate stays a finite positive mass.
    #[test]
    fn the_tail_is_the_dense_mass_above_the_thresholds() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let beta = 2.0;
        // the thresholds and the dense mass: above the lowest distinct level of every block
        let mut above = Vec::new();
        let (mut z, mut mass) = (0.0f64, 0.0f64);
        let mut e_ref = f64::INFINITY;
        let mut levels = Vec::new();
        for basis in &blocks {
            let sector = basis.sector();
            let e = if sector.is_empty() {
                Vec::new()
            } else {
                eigh(&h.assemble(&space, sector, sector, 0.0).expect("assemble"))
                    .expect("eigh")
                    .0
            };
            e_ref = e_ref.min(e.first().copied().unwrap_or(f64::INFINITY));
            levels.push(e);
        }
        for e in &levels {
            for &energy in e.iter() {
                z += (-beta * (energy - e_ref)).exp();
            }
            above.push(match e.iter().position(|energy| *energy > e[0] + 1e-8) {
                // between two distinct levels
                Some(k) => 0.5 * (e[k - 1] + e[k]),
                None => f64::INFINITY,
            });
        }
        for (e, &threshold) in levels.iter().zip(&above) {
            for &energy in e.iter().filter(|&&energy| energy > threshold) {
                mass += (-beta * (energy - e_ref)).exp();
            }
        }
        let expected = mass / z;
        let exact = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                start: Start::Basis,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        close(exact.mean, expected, "the tail");
        assert_eq!(exact.error, 0.0);
        let sampled = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 16,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        let missed = (sampled.mean - expected).abs();
        assert!(
            missed <= 4.0 * sampled.error,
            "{missed} against the bar {}",
            sampled.error
        );
        let short = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 3,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        assert!(
            short.mean.is_finite() && short.mean >= 0.0,
            "{}",
            short.mean
        );
    }

    /// Through the entries the rows path and the transition table give
    /// the same sums and the same tail: the unit vectors of the sectors of
    /// one and two fermions with the full Krylov dimension, the
    /// thresholds halfway between the two lowest levels of every sector.
    #[test]
    fn the_rows_path_and_the_table_give_the_same_sums() {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[1..=2].to_vec();
        let opts = FtlmOpts {
            start: Start::Basis,
            krylov: usize::MAX,
            ..FtlmOpts::default()
        };
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let observables = [number(&space), current];
        let betas = [0.0, 1.0, 5.0];
        let table = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, true).expect("table");
        let rows = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, false).expect("rows");
        for (x, y) in table.iter().zip(&rows) {
            for (a, b) in [
                (x.partition.mean, y.partition.mean),
                (x.energy.mean, y.energy.mean),
                (x.entropy.mean, y.entropy.mean),
                (x.heat.mean, y.heat.mean),
            ] {
                assert!((a - b).abs() <= 1e-10 * a.abs(), "{a} against {b}");
            }
            for (x, y) in x.observables.iter().zip(&y.observables) {
                assert!((x.mean - y.mean).abs() <= 1e-10 * x.mean.abs());
            }
        }

        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above: Vec<f64> = dense
            .blocks
            .iter()
            .map(|block| (block.evals[0] + block.evals[1]) / 2.0)
            .collect();
        let reference = (table[2].emin, table[2].partition.mean);
        let x = tail_as(
            &h,
            &space,
            &blocks,
            Tail {
                above: &above,
                reference,
                beta: 5.0,
            },
            &opts,
            true,
        )
        .expect("table");
        let y = tail_as(
            &h,
            &space,
            &blocks,
            Tail {
                above: &above,
                reference,
                beta: 5.0,
            },
            &opts,
            false,
        )
        .expect("rows");
        assert!((x.mean - y.mean).abs() <= 1e-9 * x.mean.abs());
        assert!((x.error - y.error).abs() <= 1e-9 * x.error.abs());
    }

    /// The path and the number of samples at a time of every block whose
    /// samples were started since the last `forget`.
    fn dispatched() -> Vec<(Path, usize)> {
        DISPATCHED.with(|dispatched| dispatched.borrow().clone())
    }

    /// Forget the blocks dispatched and the allocations started so far.
    fn forget() {
        DISPATCHED.with(|dispatched| dispatched.borrow_mut().clear());
        forget_allocations();
    }

    /// The bytes of the sparse matrix of `expr` on the `sector`, built
    /// with ample allowances.
    fn table_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
        Action::within(space, expr, sector, true, usize::MAX, usize::MAX, true)
            .expect("table")
            .bytes()
    }

    /// The sector of three up and three down fermions of the 6-site
    /// Hubbard ring, 400 states, with its Hamiltonian and two
    /// observables: the number of fermions and a current of complex
    /// matrix elements.
    fn ring() -> (Space, Expr, BlockBasis, [Expr; 2]) {
        let model = hubbard_chain(6, 1.0, 4.0, 2.0).expect("chain");
        let block = BlockBasis::Fock(
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector"),
        );
        assert_eq!(block.sector().len(), 400);
        let (a, b) = (model.mode(0, Spin::Up), model.mode(1, Spin::Up));
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let observables = [number(&model.space), current];
        (model.space, model.hamiltonian, block, observables)
    }

    /// A block whose Krylov bases do not fit the budget takes the free
    /// recurrence: on the ring sector with `krylov = 30`, the unit basis
    /// vectors and two observables, the sums, the expectation values and
    /// the tail are those of the stored bases within `1e-9` relative; a
    /// budget that holds neither the bases nor the vectors of the
    /// recurrence is refused.
    #[test]
    fn the_free_recurrence_agrees_with_the_stored_bases() {
        let (space, h, block, observables) = ring();
        let blocks = [block];
        let (betas, krylov, dim) = ([0.0, 1.0, 5.0], 30, 400);
        let free = (5 + betas.len() + observables.len()) * dim * size_of::<Complex>();
        let opts = |budget: usize| FtlmOpts {
            start: Start::Basis,
            krylov,
            budget,
            ..FtlmOpts::default()
        };
        let basis = krylov * dim * size_of::<Complex>();
        forget();
        let stored = ftlm_as(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts(DENSE_BUDGET),
            true,
        )
        .expect("stored");
        assert_eq!(
            dispatched(),
            vec![(Path::Basis, at_once(basis, DENSE_BUDGET))]
        );
        forget();
        let found =
            ftlm_as(&h, &space, &blocks, &betas, &observables, &opts(free), true).expect("free");
        assert_eq!(dispatched(), vec![(Path::Free, 1)]);
        let relative = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * a.abs(), "{a} against {b}");
        for (x, y) in stored.iter().zip(&found) {
            relative(x.partition.mean, y.partition.mean);
            relative(x.energy.mean, y.energy.mean);
            relative(x.entropy.mean, y.entropy.mean);
            relative(x.heat.mean, y.heat.mean);
            for (x, y) in x.observables.iter().zip(&y.observables) {
                relative(x.mean, y.mean);
            }
        }

        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above = [0.5 * (dense.blocks[0].evals[0] + dense.blocks[0].evals[1])];
        let reference = (stored[2].emin, stored[2].partition.mean);
        let tail = Tail {
            above: &above,
            reference,
            beta: 5.0,
        };
        let x = tail_as(&h, &space, &blocks, tail, &opts(DENSE_BUDGET), true).expect("stored");
        let y = tail_as(
            &h,
            &space,
            &blocks,
            tail,
            &opts(5 * dim * size_of::<Complex>()),
            true,
        )
        .expect("free");
        relative(x.mean, y.mean);
        relative(x.error, y.error);

        let err = ftlm_as(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts(free - 1),
            true,
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            }
        );
    }

    /// `ftlm_tail` reduces and releases every block: with the total limit
    /// of exactly one block's operator, masses and sample, two identical
    /// blocks both pass; with nothing to construct with, the first
    /// Hamiltonian is refused before any buffer.
    #[test]
    fn the_tail_releases_every_block() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let sector = fock_blocks(&space)[3].sector().clone();
        let blocks = [BlockBasis::Fock(sector.clone()), BlockBasis::Fock(sector)];
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let peak = sample_peak(&action, 20, Path::Basis, 1, 0).expect("peak");
        let resident = table_bytes(&space, &h, blocks[0].sector());
        let limits = Limits {
            total: resident + 2 * 2 * 8 + peak,
            resident: DENSE_BUDGET,
        };
        let tail = Tail {
            above: &[f64::INFINITY, f64::INFINITY],
            reference: (0.0, 1.0),
            beta: 1.0,
        };
        forget();
        tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("both blocks");
        assert_eq!(dispatched().len(), 2);

        forget();
        let err = tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            Run {
                limits: Limits {
                    total: 0,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert!(matches!(err, Error::CapacityExceeded { limit: 0, .. }));
        assert_eq!(allocations(), Allocations::default());
    }

    /// The given `value` is within `1e-9` relative of `expected`.
    fn within_relative(value: f64, expected: f64, what: &str) {
        assert!(
            (value - expected).abs() <= 1e-9 * value.abs(),
            "{what}: {value} against {expected}"
        );
    }

    /// The rows path against the transition table on the 400-state
    /// sector of the ring, below `PARALLEL_ROWS` so through `over`: the
    /// sums of `ftlm` and the estimate of `ftlm_tail` are within `1e-9`
    /// relative of the table on the same start vectors.
    #[test]
    fn the_rows_path_gives_the_sums_of_the_table() {
        let (space, h, block, observables) = ring();
        let blocks = [block];
        let betas = [0.0, 1.0, 5.0];
        let opts = FtlmOpts {
            samples: 7,
            krylov: 40,
            ..FtlmOpts::default()
        };
        assert!(blocks[0].sector().len() < PARALLEL_ROWS);
        let rows = Action::within(
            &space,
            &h,
            blocks[0].sector(),
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(!rows.rows_parallel());
        let table = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, true).expect("table");
        forget();
        let found = ftlm_as(&h, &space, &blocks, &betas, &observables, &opts, false).expect("rows");
        // through `over`: as many start vectors at a time as the budget
        // holds samples of the peak of one
        let peak = sample_peak(&rows, 40, Path::Basis, 3, 2).expect("peak");
        assert_eq!(
            dispatched(),
            vec![(Path::Basis, at_once(peak, DENSE_BUDGET))]
        );
        for (x, y) in table.iter().zip(&found) {
            within_relative(x.partition.mean, y.partition.mean, "Z");
            within_relative(x.energy.mean, y.energy.mean, "E");
            within_relative(x.entropy.mean, y.entropy.mean, "S");
            within_relative(x.heat.mean, y.heat.mean, "C");
        }

        // the tail, its threshold halfway between the two lowest dense
        // levels, far from the Ritz values
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let above = [0.5 * (dense.blocks[0].evals[0] + dense.blocks[0].evals[1])];
        let reference = (table[2].emin, table[2].partition.mean);
        let tail = Tail {
            above: &above,
            reference,
            beta: 5.0,
        };
        let x = tail_as(&h, &space, &blocks, tail, &opts, true).expect("table");
        let y = tail_as(&h, &space, &blocks, tail, &opts, false).expect("rows");
        within_relative(x.mean, y.mean, "the tail");
        within_relative(x.error, y.error, "the error of the tail");
    }

    /// The model of the shards: the 4-site Hubbard chain and the sectors
    /// of 1, 2 and 3 particles, of 8, 28 and 56 states.
    fn chain_of_shards() -> (Space, Expr, Vec<BlockBasis>) {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = (1..=3)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        assert_eq!(
            blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [8, 28, 56]
        );
        (space, h, blocks)
    }

    /// The parts of the shards `0..count` of `count` of a call.
    fn parts_of(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        betas: &[f64],
        observables: &[Expr],
        opts: &FtlmOpts,
        count: usize,
    ) -> Vec<FtlmPart> {
        (0..count)
            .map(|index| {
                ftlm_part(
                    h,
                    space,
                    blocks,
                    betas,
                    observables,
                    opts,
                    Shard::new(index, count).expect("shard"),
                )
                .expect("part")
            })
            .collect()
    }

    /// The shards of the samples merge into the whole: the estimate of
    /// `ftlm_merge` over the parts of every shard is that of `ftlm`,
    /// every field equal, for random starts of 7 samples in a Krylov
    /// space of the dimension of the blocks and for basis starts, over
    /// one, two, three and seventeen shards, the parts handed over in
    /// another order; in the
    /// data spliced back every start vector of every block comes once,
    /// by its number. One block of four start vectors in two shards: the
    /// four come once each. Parts without a start vector merge with the
    /// others into the whole, alone one is refused: the start vectors
    /// are missing.
    #[test]
    fn the_shards_of_the_samples_merge_into_the_whole() {
        let (space, h, blocks) = chain_of_shards();
        let betas = [0.5, 5.0];
        let observables = [number(&space)];
        // random starts: 7 samples, a Krylov space of the dimension of every block
        let random = FtlmOpts {
            samples: 7,
            krylov: 56,
            ..FtlmOpts::default()
        };
        // basis starts: the 8, 28 and 56 unit vectors of the blocks
        let basis = FtlmOpts {
            start: Start::Basis,
            krylov: 10,
            ..FtlmOpts::default()
        };
        for opts in [&random, &basis] {
            let whole = ftlm(&h, &space, &blocks, &betas, &observables, opts).expect("whole");
            for count in [1usize, 2, 3, 17] {
                let parts = parts_of(&h, &space, &blocks, &betas, &observables, opts, count);
                // the data spliced back: every start vector of every
                // block once, by its number
                let gathered = gather(&parts).expect("gathered");
                let counts: Vec<usize> = gathered
                    .blocks
                    .iter()
                    .map(|(block, samples)| {
                        assert_eq!(samples.len(), block.count);
                        assert_eq!(
                            samples.iter().map(|sample| sample.i).collect::<Vec<_>>(),
                            (0..block.count).collect::<Vec<_>>()
                        );
                        block.count
                    })
                    .collect();
                // the numbers of the start vectors of the blocks: the
                // samples of a random start, the states of the block for
                // a basis start
                let expected = match opts.start {
                    Start::Random => vec![opts.samples; blocks.len()],
                    Start::Basis => blocks.iter().map(BlockBasis::len).collect(),
                };
                assert_eq!(counts, expected);
                assert_eq!(
                    ftlm_merge(&parts).expect("merge"),
                    whole,
                    "{:?}, {count} shards",
                    opts.start
                );
                // the parts in another order
                let mut shuffled = parts.clone();
                shuffled.reverse();
                assert_eq!(ftlm_merge(&shuffled).expect("merge"), whole);
            }
        }
        // one block of four start vectors in two shards
        let opts = FtlmOpts {
            samples: 4,
            krylov: 6,
            ..FtlmOpts::default()
        };
        let one = &blocks[..1];
        let two = parts_of(&h, &space, one, &betas, &observables, &opts, 2);
        assert_eq!(
            two.iter()
                .map(|part| part.samples.len())
                .collect::<Vec<_>>(),
            [2, 2]
        );
        let gathered = gather(&two).expect("gathered");
        assert_eq!(gathered.blocks.len(), 1);
        assert_eq!(
            gathered.blocks[0]
                .1
                .iter()
                .map(|sample| (sample.b, sample.i))
                .collect::<Vec<_>>(),
            [(0, 0), (0, 1), (0, 2), (0, 3)]
        );
        // seventeen shards of the same block: four with a start vector,
        // thirteen without
        let whole = ftlm(&h, &space, one, &betas, &observables, &opts).expect("whole");
        let all = parts_of(&h, &space, one, &betas, &observables, &opts, 17);
        let full: Vec<FtlmPart> = all
            .iter()
            .filter(|part| !part.samples.is_empty())
            .cloned()
            .collect();
        assert_eq!((all.len(), full.len()), (17, 4));
        assert_eq!(ftlm_merge(&all).expect("merge"), whole);
        assert_eq!(ftlm_merge(&full).expect("merge"), whole);
        match ftlm_merge(std::slice::from_ref(&all[4])) {
            Err(Error::InvalidInput(message)) => assert!(
                message
                    .contains("the block 0 misses 4 of its 4 start vectors, none of them is here"),
                "{message}"
            ),
            other => panic!("{other:?}"),
        }
        // a shard of an input without a state: nothing to sum
        let nothing =
            ftlm_part(&h, &space, &[], &betas, &observables, &opts, Shard::whole()).expect("part");
        assert!(nothing.blocks.is_empty() && nothing.samples.is_empty());
        match ftlm_merge(std::slice::from_ref(&nothing)) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("hold no state"), "{message}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// A shard keeps the representation of the whole run. The two
    /// sectors of `S_z = 1` and `S_z = -1` of the 4-site chain, of 28
    /// states each, with limits that hold the transition table of the
    /// second when the block stands alone, but not after the
    /// contributions of the 16 start vectors of the first: the whole run
    /// refuses the table of the second block, as `Action::table_under`
    /// tells under its allowance, and takes the rows path; the second of
    /// two shards holds half of those contributions and its own
    /// allowance would hold the table: it takes the rows path too, as
    /// many adjoints compiled as the whole run, and the parts merge to
    /// the estimate of the whole, bit for bit. The second block alone
    /// under the same limits keeps its table.
    #[test]
    fn the_shards_keep_the_representation_of_the_whole_run() {
        let (space, h, _) = chain_of_shards();
        // the two sectors of 28 states, `S_z = 1` and `S_z = -1`
        let two: Vec<BlockBasis> = fock_blocks(&space)
            .into_iter()
            .filter(|block| block.len() == 28)
            .take(2)
            .collect();
        assert_eq!(two.len(), 2);
        let mut sectors = Vec::new();
        for basis in &two {
            let BlockBasis::Fock(sector) = basis else {
                panic!("a Fock block");
            };
            sectors.push(sector);
        }
        let betas = [0.5];
        let observables = [];
        let opts = FtlmOpts {
            samples: 16,
            krylov: 2,
            ..FtlmOpts::default()
        };
        // the smallest peak allowance the transition table of the block
        // fits
        let (mut low, mut high) = (0usize, 1 << 20);
        while high - low > 1 {
            let middle = (low + high) / 2;
            if Action::table_under(&space, &h, sectors[1], middle, DENSE_BUDGET).expect("under") {
                high = middle;
            } else {
                low = middle;
            }
        }
        let table = high;
        let per = per_sample(betas.len(), observables.len()).expect("bytes");
        let records = size_of::<(usize, bool, Vec<Contribution>)>() * two.len();
        // the whole run before the second block: the records of the
        // blocks and the contributions of the first
        let before = records + 16 * per;
        let limits = Limits {
            total: before + table - 1,
            resident: DENSE_BUDGET,
        };
        // the adjoints the whole run builds, one per block that takes the
        // rows path: a block whose table its allowance before the block
        // does not hold
        let decided = (0..two.len())
            .filter(|&b| {
                !Action::table_under(
                    &space,
                    &h,
                    sectors[b],
                    limits.total - records - b * 16 * per,
                    DENSE_BUDGET,
                )
                .expect("under")
            })
            .count();
        assert!(
            !Action::table_under(&space, &h, sectors[1], limits.total - before, DENSE_BUDGET)
                .expect("under"),
            "the whole run refuses the table of the second block"
        );
        // the second shard holds 8 of the 16 start vectors of the first
        // block: its own allowance before the second block holds the table
        let kept = (size_of::<Manifest>() + size_of::<(usize, Progression, Vec<Contribution>)>())
            * two.len()
            + betas.len() * size_of::<f64>()
            + 8 * per;
        assert!(
            Action::table_under(&space, &h, sectors[1], limits.total - kept, DENSE_BUDGET)
                .expect("under"),
            "the allowance of the shard holds the table"
        );
        forget_allocations();
        let whole = ftlm_within(
            &h,
            &space,
            &two,
            &betas,
            &observables,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("whole");
        let adjoints = allocations().adjoints;
        assert_eq!(adjoints, decided, "the whole run");
        let call = Call {
            h: &h,
            space: &space,
            betas: &betas,
            observables: &observables,
            opts: &opts,
            limits,
            table: true,
        };
        let mut parts = Vec::new();
        for index in 0..2 {
            forget_allocations();
            parts.push(
                part_within(&call, &two, Shard::new(index, 2).expect("shard")).expect("part"),
            );
            assert_eq!(allocations().adjoints, adjoints, "the shard {index}");
        }
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
        // the second block alone under the same limits keeps its table
        forget_allocations();
        let _ = ftlm_within(
            &h,
            &space,
            std::slice::from_ref(&two[1]),
            &betas,
            &observables,
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect("alone");
        assert_eq!(allocations().adjoints, 0, "the block alone");
    }

    /// `ftlm_merge` refuses what it cannot take and tells what is wrong;
    /// `ftlm_part` refuses a shard built through its fields, without
    /// shards or with an index beyond their number.
    #[test]
    fn merge_refuses_what_it_cannot_take() {
        let (space, h, blocks) = chain_of_shards();
        let betas = [0.5, 5.0];
        let observables = [number(&space)];
        let opts = FtlmOpts {
            samples: 4,
            krylov: 6,
            ..FtlmOpts::default()
        };
        let whole = ftlm(&h, &space, &blocks, &betas, &observables, &opts).expect("whole");
        let parts = parts_of(&h, &space, &blocks, &betas, &observables, &opts, 2);
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
        let refused = |parts: &[FtlmPart], told: &str| match ftlm_merge(parts) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains(told), "{message} does not tell \"{told}\"")
            }
            other => panic!("\"{told}\": {other:?}"),
        };
        let shard = |index: usize, count: usize| Shard::new(index, count).expect("shard");
        // no part at all
        refused(&[], "no part to merge");
        // other inverse temperatures
        let other = ftlm_part(
            &h,
            &space,
            &blocks,
            &[0.5, 4.0],
            &observables,
            &opts,
            shard(1, 2),
        )
        .expect("part");
        refused(&[parts[0].clone(), other], "other inverse temperatures");
        // other blocks: one missing, one of another dimension
        let short = ftlm_part(
            &h,
            &space,
            &blocks[..2],
            &betas,
            &observables,
            &opts,
            shard(1, 2),
        )
        .expect("part");
        refused(&[parts[0].clone(), short], "2 blocks against 3");
        let mut resized = parts[1].clone();
        resized.blocks[0].dim += 1;
        refused(
            &[parts[0].clone(), resized],
            "the block 0 of 9 states, 4 start vectors of Random against 8, 4 and Random",
        );
        // the same shard twice, another number of shards
        refused(
            &[parts[0].clone(), parts[0].clone()],
            "the part 1 is the shard 0 of 2 a second time",
        );
        let of_three = ftlm_part(
            &h,
            &space,
            &blocks,
            &betas,
            &observables,
            &opts,
            shard(1, 3),
        )
        .expect("part");
        refused(
            &[parts[0].clone(), of_three],
            "the part 1 is one of 3 shards, the first part of 2",
        );
        // another kind of start with the same dimensions and numbers: the
        // block of 4 states of the two-site chain
        let (two, h_two) = hubbard(2, 0.5, 1.0, 0.0);
        let one = [BlockBasis::Fock(
            Sector::new(&two, &[Charge::NFermion(1)]).expect("sector"),
        )];
        assert_eq!(one[0].len(), 4);
        let sampled = FtlmOpts {
            samples: 4,
            krylov: 4,
            ..opts.clone()
        };
        let units = FtlmOpts {
            start: Start::Basis,
            krylov: 4,
            ..opts.clone()
        };
        let random = ftlm_part(
            &h_two,
            &two,
            &one,
            &betas,
            &[number(&two)],
            &sampled,
            shard(0, 2),
        )
        .expect("part");
        let basis = ftlm_part(
            &h_two,
            &two,
            &one,
            &betas,
            &[number(&two)],
            &units,
            shard(1, 2),
        )
        .expect("part");
        refused(
            &[random, basis],
            "the block 0 of 4 states, 4 start vectors of Basis against 4, 4 and Random",
        );
        // a shard missing: half of the start vectors of every block
        refused(
            std::slice::from_ref(&parts[0]),
            "the block 0 misses 2 of its 4 start vectors, the numbers [1, 3]",
        );
        // a whole block absent: eight shards of two blocks, the first
        // holds one start vector of the block 0 and none of the block 1
        let eight = parts_of(&h, &space, &blocks[..2], &betas, &observables, &opts, 8);
        assert_eq!(
            eight[0]
                .samples
                .iter()
                .map(|sample| (sample.b, sample.i))
                .collect::<Vec<_>>(),
            [(0, 0)]
        );
        refused(
            std::slice::from_ref(&eight[0]),
            "the block 0 misses 3 of its 4 start vectors, the numbers [1, 2, 3], the block 1 misses 4 of its 4 start vectors, none of them is here",
        );
        // traces: a row missing, a number missing, one that is not finite
        let mut cropped = parts[0].clone();
        cropped.samples[0].contribution.rows.pop();
        refused(
            &[cropped, parts[1].clone()],
            "the block 0 with 1 rows of traces for 2 inverse temperatures",
        );
        let mut narrowed = parts[0].clone();
        narrowed.samples[0].contribution.rows[0].pop();
        refused(
            &[narrowed, parts[1].clone()],
            "the block 0 with a trace of 3 numbers for 1 observables",
        );
        let mut loose = parts[0].clone();
        loose.samples[0].contribution.rows[0][0] = f64::NAN;
        refused(
            &[loose, parts[1].clone()],
            "the block 0 with a trace that is not finite",
        );
        // start vectors outside the list of the blocks, beyond their
        // number, not of the shard, out of order
        let last = parts[0].samples.len() - 1;
        let mut beyond = parts[0].clone();
        beyond.samples[last].b = blocks.len();
        refused(
            &[beyond, parts[1].clone()],
            "a sample of the block 3, the input has 3 blocks",
        );
        let mut extra = parts[0].clone();
        let k = extra
            .samples
            .iter()
            .position(|sample| sample.b == 0 && sample.i == 2)
            .expect("the start vector 2 of the block 0");
        extra.samples[k].i = 4;
        refused(
            &[extra, parts[1].clone()],
            "the start vector 4 of the block 0, which has 4",
        );
        let mut alien = parts[0].clone();
        alien.samples[0].i += 1;
        refused(
            &[alien, parts[1].clone()],
            "the start vector 1 of the block 0, not one of its own",
        );
        let mut twice = parts[0].clone();
        twice.samples.push(twice.samples[0].clone());
        refused(
            &[twice, parts[1].clone()],
            "not in the order of the blocks and of the start vectors",
        );
        // a shard without shards or beyond their number, by its fields
        for shard in [Shard { index: 0, count: 0 }, Shard { index: 3, count: 2 }] {
            match ftlm_part(&h, &space, &blocks, &betas, &observables, &opts, shard) {
                Err(Error::InvalidInput(message)) => assert!(
                    message.contains(&format!(
                        "the shard {} of {} shards",
                        shard.index, shard.count
                    )),
                    "{message}"
                ),
                other => panic!("{other:?}"),
            }
        }
        // a part built through its fields: a shard without shards, a
        // manifest of other numbers
        let mut bad = parts[0].clone();
        bad.shard = Shard { index: 0, count: 0 };
        refused(
            &[bad, parts[1].clone()],
            "the part 0 is the shard 0 of 0 shards",
        );
        let mut bad = parts[0].clone();
        bad.blocks[0].count = 5;
        refused(
            &[bad, parts[1].clone()],
            "the block 0 of 8 states, 4 start vectors of Random against 8, 5 and Random",
        );
    }

    /// On projected blocks the shards give the whole, bit for bit: a
    /// momentum block of `(3, 3)` on the 6-site ring held as orbits, the
    /// singlets of the same sector held as a dense transform, and the
    /// Fock sector `(3, 2)`; random starts of 6 samples, a Krylov space
    /// of 12 vectors, two inverse temperatures and `n_0` as the
    /// observable, in three shards.
    #[test]
    fn the_shards_of_projected_blocks_are_the_whole() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let momentum =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        let singlets =
            build_blocks(space, h, &symmetries, &[Method::Numbers, Method::Su2]).expect("blocks");
        let blocks = vec![
            BlockBasis::Fock(
                Sector::new(space, &[Charge::NUp(3), Charge::NDown(2)]).expect("sector"),
            ),
            BlockBasis::Projected(momentum.projection(1).expect("projection")),
            singlets
                .iter()
                .find(|block| block.len() == 175)
                .cloned()
                .expect("the singlets"),
        ];
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let betas = [0.5, 5.0];
        let opts = FtlmOpts {
            samples: 6,
            krylov: 12,
            ..FtlmOpts::default()
        };
        let whole =
            ftlm(h, space, &blocks, &betas, std::slice::from_ref(&n0), &opts).expect("whole");
        let parts = parts_of(
            h,
            space,
            &blocks,
            &betas,
            std::slice::from_ref(&n0),
            &opts,
            3,
        );
        assert_eq!(ftlm_merge(&parts).expect("merge"), whole);
    }
}
