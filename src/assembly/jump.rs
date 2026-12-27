//
// Project : RustED (风荷)
// File    : src/assembly/jump.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the jumps of an operator between the blocks: where the image of a
//           vector lands and how it is carried there
//

use std::sync::OnceLock;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{Action, BlockHamiltonian};
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

/// The largest fraction of its weight the image of an operator may lose
/// when it is restricted to the block it is taken to.
const LOST: f64 = 1e-8;

/// How an operator acts from a block.
pub(crate) enum BlockTransition<'a> {
    /// Into the block itself, a Fock sector the operator maps into
    /// itself.
    Within(Action<'a>),

    /// Into the block at the position `to` of the list, through the
    /// transition table between the two sectors.
    Leaves {
        /// The transition table.
        table: Action<'static>,

        /// The position of the target block.
        to: usize,
    },

    /// To nothing: every application vanishes.
    Vanishes,
}

impl BlockTransition<'_> {
    /// The block the operator maps into, the block itself for one it
    /// maps into itself, none when every application vanishes.
    pub(crate) fn target(&self, source: usize) -> Option<usize> {
        match self {
            BlockTransition::Within(_) => Some(source),
            BlockTransition::Leaves { to, .. } => Some(*to),
            BlockTransition::Vanishes => None,
        }
    }

    /// What the operator holds.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            BlockTransition::Within(action) => action.bytes(),
            BlockTransition::Leaves { table, .. } => table.bytes(),
            BlockTransition::Vanishes => 0,
        }
    }

    /// `x` of the source block under the operator, in its target block.
    /// A block that is not a Fock sector gives its vectors lifted by its
    /// Hamiltonian (`source`), and the image of the operator must lie in
    /// the target block: a restriction that loses of its weight is
    /// refused.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` when the image of the operator leaves the
    /// block it is taken to, and the errors of the lifting of the vector, of
    /// the transition table and of the restriction.
    pub(crate) fn apply(
        &self,
        caller: &str,
        x: &[Complex],
        source: Option<&BlockHamiltonian<'_>>,
        target: &BlockHamiltonian<'_>,
    ) -> Result<Vec<Complex>, Error> {
        self.apply_with(
            caller,
            x,
            source.map(|source| (source.basis, &source.hamiltonian)),
            (target.basis, &target.hamiltonian),
        )
    }

    /// `apply` with the blocks and the operators on them given apart:
    /// `target` the block the image is restricted to with an operator on
    /// it, `source` the block of `x` with an operator on it when it is no
    /// Fock sector, as the operators lifting a vector and restricting one
    /// are those of the blocks. An operator on a Fock block is not asked
    /// for.
    ///
    /// # Errors
    ///
    /// Returns the errors of `apply`.
    pub(crate) fn apply_with(
        &self,
        caller: &str,
        x: &[Complex],
        source: Option<(&BlockBasis, &Action<'_>)>,
        target: (&BlockBasis, &Action<'_>),
    ) -> Result<Vec<Complex>, Error> {
        match self {
            BlockTransition::Within(action) => action.apply(x),
            BlockTransition::Leaves { table, .. } => {
                let image = match source {
                    Some((_, hamiltonian)) => table.apply(&hamiltonian.lift(x)?)?,
                    None => table.apply(x)?,
                };
                let kept = target.1.restrict(&image)?;
                let (whole, part) = (slice_dotc(&image, &image).re, slice_dotc(&kept, &kept).re);
                if part < (1.0 - LOST) * whole {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: the image of the operator leaves the block it is taken to"
                    )));
                }
                Ok(kept)
            }
            BlockTransition::Vanishes => Ok(vec![Complex::ZERO; target.0.len()]),
        }
    }
}

/// How `expr` acts from the block at `source` of the `blocks`: into the
/// block itself when the block is a Fock sector the operator maps into
/// itself, otherwise into the smallest block of the list whose sector
/// holds its whole image, through the transition table between the two
/// sectors; to nothing when every application vanishes. An operator
/// whose image is in none of the blocks is refused, as one whose image
/// spreads over several of them.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when the block the operator maps the block
/// `source` into is not among the `blocks`, and the errors of the operator on
/// the block and of the transition table.
pub(crate) fn jump_of<'a>(
    caller: &str,
    space: &'a Space,
    blocks: &'a [BlockBasis],
    source: usize,
    expr: &'a Expr,
    peak: usize,
    resident: usize,
) -> Result<BlockTransition<'a>, Error> {
    let basis = &blocks[source];
    let sector = basis.sector();
    let fock = matches!(basis, BlockBasis::Fock(_));
    // the image of the sector stays in it: the operator is valid too
    let inside = sector.leaking(space, std::slice::from_ref(expr))? == 0;
    if fock && inside {
        return Ok(BlockTransition::Within(Action::on_block_within(
            space, expr, basis, false, peak, resident, true,
        )?));
    }
    // the blocks that may hold the image, the smallest sector first; a
    // block that is no Fock sector may hold the image of its own sector
    let mut candidates: Vec<usize> = (0..blocks.len())
        .filter(|&to| to != source || !fock)
        .collect();
    candidates.sort_by_key(|&to| (blocks[to].sector().len(), blocks[to].len(), to));
    for to in candidates {
        match expr.transitions(space, sector, blocks[to].sector(), 0.0) {
            // a term maps outside that block
            Err(Error::InvalidInput(_)) => continue,
            Err(error) => return Err(error),
            Ok(table) if table.is_empty() => return Ok(BlockTransition::Vanishes),
            Ok(table) => {
                return Ok(BlockTransition::Leaves {
                    table: Action::Table {
                        matrix: table.to_csr(blocks[to].sector().len(), sector.len()),
                        diagonal: OnceLock::new(),
                    },
                    to,
                });
            }
        }
    }
    Err(Error::InvalidInput(format!(
        "{caller}: the block the operator maps the block {source} into is not among the blocks"
    )))
}
