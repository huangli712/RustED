//
// Project : RustED (风荷)
// File    : src/dynamics/merge.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : validation and merging of finite-temperature spectrum shards
//

use std::mem::size_of;

use fir::parallel::Shard;

use crate::blocks::BlockBasis;
use crate::dynamics::DynamicalSpectrum;
use crate::dynamics::sampling::IndexedSample;
use crate::error::Error;
use crate::sampling::{Kept, ShardLabels, ShardView};

use crate::budget::DENSE_BUDGET;

use crate::budget::uncountable;
use crate::dynamics::reduction::{dynamics_reduction_bytes, reduce_dynamics};
use crate::sampling::{distinct, splice};

/// How `dynamics_merge` names a start vector and its rows.
const DYNAMICS_WORDS: ShardLabels = ShardLabels {
    one: "a start vector",
    rows: "rows",
    row: "a row",
    per: "frequencies",
};

impl Kept for IndexedSample {
    fn place(&self) -> (usize, usize) {
        (self.b, self.i)
    }

    fn shift(&self) -> f64 {
        self.lines.shift
    }

    fn rows(&self) -> &[Vec<f64>] {
        &self.lines.rows
    }
}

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
    pub(super) shard: Shard,

    /// The inverse temperatures of the estimate.
    pub(super) betas: Vec<f64>,

    /// The frequencies of the estimate.
    pub(super) omega: Vec<f64>,

    /// Every block of the input, in its order.
    pub(super) blocks: Vec<BlockManifest>,

    /// What the start vectors of the shard add, by block and by number
    /// of the start vector.
    pub(super) samples: Vec<IndexedSample>,
}

/// One block of the complete list of the input as every part names it:
/// with the inverse temperatures and the frequencies, the identity of
/// the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockManifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block.
    count: usize,
}

/// Every block of the input as a part names it.
pub(super) fn manifest_of(blocks: &[BlockBasis], samples: usize) -> Vec<BlockManifest> {
    blocks
        .iter()
        .map(|basis| BlockManifest {
            dim: basis.len(),
            count: samples,
        })
        .collect()
}

/// The estimate of `dynamics_thermal` from the `parts` of its shards:
/// the parts checked, spliced back in the order of the blocks and of the
/// start vectors, and summed as `dynamics_thermal` sums them. With the
/// parts of every shard of one call the result is that of the call
/// itself, bit for bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures, on the frequencies or
/// on the blocks of the input, when two parts are the same shard, when a
/// part holds a start vector outside the list of the blocks or not one of
/// its own shard's, when the start vectors of a block are not all here or come
/// twice, or when what a start vector adds is not a finite row per
/// inverse temperature. The parts must come of one Hamiltonian, one
/// operator and one seed: that is for the caller to make sure of.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts and the outputs do not fit the dense budget.
pub fn dynamics_merge(parts: &[DynamicsPart]) -> Result<DynamicalSpectrum, Error> {
    const CALLER: &str = "dynamics_merge";
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(format!("{CALLER}: no part to merge")));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count() != first.shard.count() {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is one of {} shards, the first part of {}",
                part.shard.count(),
                first.shard.count()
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
    let counts: Vec<Vec<usize>> = parts
        .iter()
        .map(|part| part.blocks.iter().map(|block| block.count).collect())
        .collect();
    let read: Vec<ShardView<'_, '_, IndexedSample>> = parts
        .iter()
        .zip(&counts)
        .map(|(part, counts)| ShardView {
            shard: part.shard,
            counts,
            samples: &part.samples,
        })
        .collect();
    let width = first.omega.len();
    distinct(CALLER, &read)?;
    // the imaginary rows beside the real ones: one finite row of the same
    // shape per inverse temperature
    for (k, part) in parts.iter().enumerate() {
        for sample in &part.samples {
            let (b, i) = sample.place();
            let found = &sample.lines.imaginary;
            if found.len() != first.betas.len()
                || found
                    .iter()
                    .any(|row| row.len() != width + 2 || row.iter().any(|x| !x.is_finite()))
            {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds the start vector {i} of the block {b} whose \
                     imaginary rows are not one of {} finite numbers per inverse temperature",
                    width + 2
                )));
            }
        }
    }
    // the rows of the reduction of all the parts and the outputs: within
    // the dense budget, checked before the samples are read
    let count: usize = parts
        .iter()
        .try_fold(0usize, |n, part| n.checked_add(part.samples.len()))
        .ok_or(uncountable(DENSE_BUDGET))?;
    let reduction = dynamics_reduction_bytes(DENSE_BUDGET, width, first.betas.len(), count, 0)?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    let spliced = splice(
        CALLER,
        DYNAMICS_WORDS,
        &read,
        first.betas.len(),
        width + 2,
        width,
    )?;
    let gathered: Vec<&IndexedSample> = spliced.into_iter().flatten().collect();
    let dims: Vec<usize> = first.blocks.iter().map(|block| block.dim).collect();
    reduce_dynamics(
        CALLER,
        &first.betas,
        &first.omega,
        size_of::<&IndexedSample>(),
        DENSE_BUDGET,
        &dims,
        &gathered,
    )
}
#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::grid;

    use crate::dynamics::{DynamicsLowOpts, DynamicsThermalOpts, DynamicsZeroOpts};
    use crate::hilbert::{Charge, Sector};
    use crate::krylov::EigensolverOpts;
    use crate::lineshape::Broadening;

    use super::super::thermal::{dynamics_thermal, dynamics_thermal_part};
    use crate::dynamics::{dynamics_low, dynamics_zero};
    use crate::testing::{chain, splus, sz};

    /// What cannot be taken is refused, with the name of the function
    /// first: no frequency or one that is not finite, a broadening that
    /// is not positive, no Krylov vector, a shard in the Lanczos
    /// options, no inverse temperature or one that is negative, no
    /// sample, and a part that another part
    /// contradicts, that repeats a shard, that holds a start vector not
    /// its own, that is not finite or whose start vectors are not all
    /// here.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(even.len(), 20);
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 1.0, 0.1);
        let opts = DynamicsZeroOpts::default();
        let refused = |found: Result<DynamicalSpectrum, Error>, message: &str| match found {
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
                    &DynamicsZeroOpts {
                        broadening: Broadening::Lorentzian(broadening),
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
                &DynamicsZeroOpts {
                    krylov: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_zero: at least one Krylov vector is needed",
        );
        let sharded = DynamicsZeroOpts {
            eigensolver: EigensolverOpts {
                shard: Some(Shard::new(0, 2)),
                ..EigensolverOpts::default()
            },
            ..opts.clone()
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &omega, &sharded),
            "dynamics_zero: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[],
                &a,
                None,
                &omega,
                &DynamicsLowOpts::default(),
            ),
            "dynamics_low: at least one inverse temperature is needed",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[2.0, -1.0],
                &a,
                None,
                &omega,
                &DynamicsLowOpts::default(),
            ),
            "dynamics_low: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &DynamicsLowOpts {
                    eigensolver: sharded.eigensolver.clone(),
                    ..DynamicsLowOpts::default()
                },
            ),
            "dynamics_low: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: at least one inverse temperature is needed",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[f64::INFINITY],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts {
                    samples: 0,
                    ..DynamicsThermalOpts::default()
                },
            ),
            "dynamics_thermal: at least one sample is needed",
        );
        // the target block not in the list
        refused(
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts),
            "dynamics_zero: the block the operator maps the block 0 into is not among the blocks",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &splus(0),
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: the block the operator maps the block 0 into is not among the \
             blocks",
        );

        // the parts
        refused(dynamics_merge(&[]), "dynamics_merge: no part to merge");
        let opts = DynamicsThermalOpts {
            samples: 4,
            ..DynamicsThermalOpts::default()
        };
        let part = |index: usize| {
            dynamics_thermal_part(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &opts,
                Shard::new(index, 2),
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
        other.shard = Shard::new(1, 3);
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
        // the imaginary rows beside the real ones
        let told = "dynamics_merge: the part 1 holds the start vector 1 of the block 0 whose imaginary rows are not one of 23 finite numbers per inverse temperature";
        let mut other = second.clone();
        other.samples[0].lines.imaginary.clear();
        refused(dynamics_merge(&[first.clone(), other]), told);
        let mut other = second.clone();
        other.samples[0].lines.imaginary[0][0] = f64::NAN;
        refused(dynamics_merge(&[first.clone(), other]), told);
        let mut other = second.clone();
        other.samples.swap(0, 1);
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the samples of the part 1 are not in the order of the blocks and of \
             the start vectors, from the sample 1",
        );
    }
}
