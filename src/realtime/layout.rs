//
// Project : RustED (风荷)
// File    : src/realtime/layout.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the layout of the blocks of a space and checks of the
//           operator matrices
//

use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, BlockDecomposition, BlockLayout};
use crate::error::Error;
use crate::hilbert::Space;

/// Squared distance below which two step Hamiltonians share their
/// propagator.
const SAME_MATRIX: f64 = 1e-24;

/// The layout of the Fock `blocks`, which must be disjoint and cover
/// `space`: the matrices of the whole space are read through it.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for a
/// block that is not a Fock sector or for blocks that overlap or
/// leave states out.
pub(super) fn fock_layout(blocks: &[BlockBasis], space: &Space) -> Result<BlockLayout, Error> {
    let decomposition = BlockDecomposition::new(space, blocks, "OperatorEvolution")?;
    if blocks
        .iter()
        .any(|block| matches!(block, BlockBasis::Projected(_)))
    {
        return Err(Error::InvalidInput(
            "OperatorEvolution: the blocks must be Fock sectors".to_owned(),
        ));
    }
    decomposition.check_complete(space, "OperatorEvolution")?;
    Ok(BlockLayout::from_decomposition(decomposition))
}

/// The layout of the `blocks`, Fock or projected, whose parents must
/// be disjoint: the union of the parents is the space an evolution
/// runs on, the whole of it or the sectors kept.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for no
/// block at all, for a block listed twice and for blocks whose
/// parents overlap.
pub(super) fn operator_layout(blocks: &[BlockBasis], space: &Space) -> Result<BlockLayout, Error> {
    let decomposition = BlockDecomposition::new(space, blocks, "OperatorEvolution")?;
    if blocks.is_empty() {
        return Err(Error::InvalidInput(
            "OperatorEvolution: at least one block is needed".to_owned(),
        ));
    }
    decomposition.check_orthonormal("OperatorEvolution")?;
    Ok(BlockLayout::from_decomposition(decomposition))
}

/// Whether `a` and `b` are the same matrix within `SAME_MATRIX`.
pub(super) fn same_matrix(a: &DenseMat, b: &DenseMat) -> bool {
    let mut d2 = 0.0f64;
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        d2 += (*x - *y).abs_sqr();
    }
    d2 < SAME_MATRIX
}

/// Whether `a` is a finite `dim x dim` matrix.
pub(super) fn check_matrix(a: &DenseMat, dim: usize, what: &str) -> Result<(), Error> {
    if a.nrows() != dim || a.ncols() != dim {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: {what} is {}x{}, the space has {dim} states",
            a.nrows(),
            a.ncols()
        )));
    }
    check_finite(a, what)
}

/// Whether every element of `a` is finite.
pub(super) fn check_finite(a: &DenseMat, what: &str) -> Result<(), Error> {
    if a.as_slice().iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: {what} has a non-finite element"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::blocks::Projection;
    use crate::hilbert::Factor;

    use crate::testing::whole_sector;

    #[test]
    fn projected_blocks_must_be_orthonormal_but_can_be_incomplete() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 2 }]).expect("spin one");
        let sector = whole_sector(&space);
        let column = |values: &[f64]| {
            BlockBasis::Projected(
                Projection::new(sector.clone(), DenseMat::from_real(3, 1, values))
                    .expect("projection"),
            )
        };
        let first = column(&[1.0, 0.0, 0.0]);
        let second = column(&[0.0, 1.0, 0.0]);
        operator_layout(&[first.clone(), second], &space).expect("two of three states");
        for other in [
            first.clone(),
            column(&[-1.0, 0.0, 0.0]),
            column(&[0.0, 2.0, 0.0]),
        ] {
            assert!(matches!(
                operator_layout(&[first.clone(), other], &space),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
