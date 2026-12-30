//
// Project : RustED (风荷)
// File    : src/thermal/ftlm/merge.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the shards of a finite-temperature Lanczos run spliced back
//           and summed as one estimate
//

use std::mem::size_of;

use crate::error::Error;
use crate::sampling::{ShardLabels, ShardView, StartKind};
use crate::thermal::estimate::ThermodynamicEstimate;
use crate::thermal::ftlm::contribution::Contribution;
use crate::thermal::ftlm::part::{FtlmManifest, FtlmPart, FtlmSample};
use crate::thermal::ftlm::reduce::Source;

use crate::budget::DENSE_BUDGET;

use crate::budget::uncountable;
use crate::sampling::{check_distinct, splice};
use crate::thermal::ftlm::reduce::{assemble, ftlm_reduction_bytes};

/// How `ftlm_merge` names a start vector and its rows.
const FTLM_WORDS: ShardLabels = ShardLabels {
    one: "a sample",
    rows: "rows of traces",
    row: "a trace",
    per: "observables",
};

/// The parts of a run spliced back: every block with start vectors with
/// its entry in the manifest and its samples, by their numbers.
pub(super) struct SplicedRun<'a> {
    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// The number of the observables.
    pub(super) observables: usize,

    /// Every block with start vectors: its entry in the manifest and its
    /// samples, by their numbers.
    pub(super) blocks: Vec<(&'a FtlmManifest, Vec<&'a FtlmSample>)>,
}

impl<'a> Source<'a> for SplicedRun<'a> {
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    ) {
        for (block, samples) in &self.blocks {
            let sampled = block.start == StartKind::Random;
            visitor(
                block.dim,
                sampled,
                &mut samples.iter().map(|sample| &sample.contribution),
            );
        }
    }
}

/// The estimate of `ftlm` from the `parts` of its shards: the parts
/// checked, spliced back in the order of the blocks and of the start
/// vectors, and summed as `ftlm` sums them. With the parts of every
/// shard of one call the result is that of the call itself, bit for
/// bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures, seed, Krylov dimension,
/// vector budget or blocks of the input (their dimensions, their numbers
/// of start vectors, the kind of the start and the number of the
/// observables), when two parts are the same shard, when a part holds a
/// start vector outside the list of the blocks or not one of its own
/// shard's, when a start vector of a block is missing
/// (the shards are not all there) or comes twice, when the traces do
/// not have a row per inverse temperature of `3 + observables` finite
/// numbers, or when no start vector is met at all. The parts must come
/// of one Hamiltonian and one set of observables: that is for the caller
/// to make sure of.
///
/// The rows of the reduction are held beside the parts, within the dense
/// budget alone.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts, the covariance and the outputs do not fit the dense budget.
pub fn ftlm_merge(parts: &[FtlmPart]) -> Result<Vec<ThermodynamicEstimate>, Error> {
    let mut gathered = splice_parts(parts)?;
    let SplicedRun {
        betas, observables, ..
    } = &gathered;
    assemble(
        betas,
        *observables,
        0,
        size_of::<&FtlmSample>(),
        DENSE_BUDGET,
        &mut gathered,
    )
}

/// The `parts` of one run checked and spliced back, the checks of
/// `ftlm_merge`.
///
/// # Errors
/// Returns the errors of `ftlm_merge`.
pub(super) fn splice_parts(parts: &[FtlmPart]) -> Result<SplicedRun<'_>, Error> {
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(
            "ftlm_merge: no part to merge".to_owned(),
        ));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count() != first.shard.count() {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} is one of {} shards, the first part of {}",
                part.shard.count(),
                first.shard.count()
            )));
        }
        if part.betas != first.betas {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} was taken at other inverse temperatures than the first part"
            )));
        }
        if (part.seed, part.krylov, part.budget) != (first.seed, first.krylov, first.budget) {
            return Err(Error::InvalidInput(format!(
                "ftlm_merge: the part {k} differs from the first in seed, Krylov dimension or vector budget"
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
    let counts: Vec<Vec<usize>> = parts
        .iter()
        .map(|part| part.blocks.iter().map(|block| block.count).collect())
        .collect();
    let read: Vec<ShardView<'_, '_, FtlmSample>> = parts
        .iter()
        .zip(&counts)
        .map(|(part, counts)| ShardView {
            shard: part.shard,
            counts,
            samples: &part.samples,
        })
        .collect();
    check_distinct("ftlm_merge", &read)?;
    // the rows of the reduction of all the parts, the covariance and the
    // outputs: within the dense budget, checked before the samples are
    let width = first.observables + 3;
    let count = parts
        .iter()
        .try_fold(0usize, |sum, part| sum.checked_add(part.samples.len()))
        .ok_or(uncountable(DENSE_BUDGET))?;
    let reduction = ftlm_reduction_bytes(
        first.observables,
        first.betas.len(),
        count,
        0,
        size_of::<&FtlmSample>(),
        DENSE_BUDGET,
    )?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    let spliced = splice(
        "ftlm_merge",
        FTLM_WORDS,
        &read,
        first.betas.len(),
        width,
        first.observables,
    )?;
    let blocks = first
        .blocks
        .iter()
        .filter(|block| block.count > 0)
        .zip(spliced)
        .collect();
    Ok(SplicedRun {
        betas: &first.betas,
        observables: first.observables,
        blocks,
    })
}
