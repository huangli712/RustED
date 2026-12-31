//
// Project : RustED (风荷)
// File    : src/diagonalization/search.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : whole and sharded searches for low-energy and thermal spectra
//

use fir::parallel::Shard;

use crate::blocks::BlockBasis;
use crate::diagonalization::enumeration::ThermalSpectrum;
use crate::diagonalization::lowest::PartialSpectrum;
use crate::diagonalization::retention::RetentionRule;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::diagonalization::enumeration::enumerate;
use crate::diagonalization::lowest::{generic_start, lowest_with_table};

/// Search a specific shard of blocks. Single-block solvers and callers
/// requiring the complete thermal trace take `EigensolverOpts` instead.
/// A sharded search cannot be passed to one of those callers.
///
/// ```compile_fail,E0308
/// use fir::parallel::Shard;
/// use rusted::diagonalization::BlockSearchOpts;
/// use rusted::impurity::LowEnergySolver;
/// let search = BlockSearchOpts { eigensolver: &Default::default(), shard: Shard::new(0, 2) };
/// let _ = LowEnergySolver { eigensolver: search, ..Default::default() };
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, dynamics::DynamicsZeroOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> DynamicsZeroOpts {
///     DynamicsZeroOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, dynamics::DynamicsLowOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> DynamicsLowOpts {
///     DynamicsLowOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, thermal::LtlmOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> LtlmOpts {
///     LtlmOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, transport::ConductivityOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> ConductivityOpts {
///     ConductivityOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BlockSearchOpts<'a> {
    /// Numerical parameters of each single-block search.
    pub eigensolver: &'a EigensolverOpts,
    /// Blocks whose original indices belong to this shard.
    pub shard: Shard,
}

impl<'a> BlockSearchOpts<'a> {
    fn whole(eigensolver: &'a EigensolverOpts) -> Self {
        Self {
            eigensolver,
            shard: Shard::whole(),
        }
    }

    /// Search only the blocks selected by the shard, keeping their order.
    /// Each block has the same pairs as in `diagonalize_lowest`. An empty
    /// shard gives an empty spectrum.
    ///
    /// # Errors
    /// Returns the errors of `diagonalize_lowest`.
    pub fn search_lowest(
        self,
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
    ) -> Result<PartialSpectrum, Error> {
        lowest_with_table(h, space, blocks, (self.eigensolver, self.shard), true)
    }

    /// Enumerate the blocks of the shard alone, using their original
    /// positions to seed the searches. The reference energy, cutoff and
    /// state limit describe this shard, not a portion of a global trace.
    ///
    /// # Errors
    /// Returns the errors of `diagonalize_thermal`, including an empty shard.
    pub fn search_thermal(
        self,
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        cutoff: f64,
        max_states: usize,
    ) -> Result<ThermalSpectrum, Error> {
        let rule = RetentionRule {
            beta,
            cutoff,
            max_states,
        };
        enumerate(
            h,
            space,
            blocks,
            &rule,
            (self.eigensolver, self.shard),
            true,
            &mut generic_start,
        )
    }
}

/// The `opts.n_eigen` lowest eigenpairs of the Hermitian `h` on the
/// `blocks` of `space`, block by block: the block is applied
/// through its transition table when it fits the budget, on the fly
/// otherwise, the Lanczos method on it. Every
/// pair comes with its residual, the certificate the Lanczos method
/// gives: it is a pair of `diagonalize` within that residual. A search
/// reports one Ritz vector per distinct eigenvalue: the partners of a
/// degenerate level come from `PartialSpectrum::ground_level`.
///
/// The projections are independent searches, not a thermal trace: they
/// may overlap. For a subset of the blocks use `BlockSearchOpts::lowest`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no eigenpair is wanted or a
/// block holds no state, `Error::HermiticityViolation` when `h` is not
/// Hermitian on a block, `Error::CapacityExceeded` when `opts.budget`
/// cannot hold the smallest basis the search needs, and the errors of
/// `solve`.
pub fn diagonalize_lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &EigensolverOpts,
) -> Result<PartialSpectrum, Error> {
    BlockSearchOpts::whole(opts).search_lowest(h, space, blocks)
}

/// The thermally relevant eigenpairs of the Hermitian `h` at `beta`.
/// Each search starts from a generic vector orthogonal to the retained
/// states of its block. Apply the block through its transition table
/// when it fits the budget, on the fly otherwise.
/// Probe the lowest level in every block, then merge their
/// ascending sequences of eigenpairs. The retained states are in global
/// energy order, regardless of which block contains the ground state.
/// Only the search in the selected block needs to advance.
///
/// The rule compares the sum of all omitted weights to `cutoff Z_K`,
/// where `Z_K` is the shifted partition sum of the retained states. Each
/// remaining state of a block is charged at its next level, or at its
/// last retained energy when the hard limit prevents another search.
/// Zero cutoff requests every state, even when its weight underflows.
/// A positive cutoff respects degenerate levels. `max_states` is a hard limit;
/// `capped` indicates that it ended the search with states left.
///
/// The bound holds when every search returns the lowest state of its
/// complement, which a generic start vector makes likely but proves
/// neither for a state orthogonal to the start nor for a search that
/// ends before the space is complete: `bound` is a conditional estimate
/// and not a certificate. No start vector can be given here.
///
/// `BlockSearchOpts::thermal` instead enumerates the
/// blocks at the positions it holds in the list given, alone, and the
/// result holds those blocks, in their order, `skipped` pointing into
/// them. The start vectors keep the seeds of the positions in the
/// complete list, so the result is not what a call on these blocks as a
/// list of their own gives, and the reference energy, the omitted
/// weights and the rules of skipping and of the limit couple the blocks
/// of the shard alone: the enumeration of a shard is not a piece of the
/// enumeration without shards. A shard that holds no block is refused, as
/// a list without blocks is, and so is a block without a state.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `beta` that is
/// not finite and non-negative, a `cutoff` that is not finite and in
/// `[0, 1)`, no state allowed, empty or overlapping blocks, or a limit too small
/// for the blocks sharing the ground level;
/// `Error::HermiticityViolation` when `h` is not Hermitian on a block,
/// `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis a search needs, `Error::NotConverged` when a search ends without a
/// pair within `opts.tolerance` of the sparse matrix, and the errors of
/// `solve`.
pub fn diagonalize_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    cutoff: f64,
    max_states: usize,
    opts: &EigensolverOpts,
) -> Result<ThermalSpectrum, Error> {
    BlockSearchOpts::whole(opts).search_thermal(h, space, blocks, beta, cutoff, max_states)
}
