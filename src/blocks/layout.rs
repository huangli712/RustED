//
// Project : RustED
// File    : src/blocks/layout.rs
// Purpose : the common Fock coordinates of a family of blocks
//

use std::sync::Arc;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::hilbert::{Sector, Space, State};

/// An owned layout for repeated use, with one copy of the index map per
/// parent sector. Multiple projections of a sector share its coordinates.
#[derive(Clone, Debug)]
pub(crate) struct BlockLayout {
    pub(crate) blocks: Vec<BlockBasis>,
    pub(crate) sectors: Vec<Sector>,
    pub(crate) homes: Vec<usize>,
    pub(crate) parents: Vec<Arc<[usize]>>,
    union: Vec<State>,
}

impl BlockLayout {
    /// A spectrum needs just the union, not the owned layout of a history.
    pub(crate) fn union_of<'a>(
        space: &Space,
        blocks: impl Iterator<Item = &'a BlockBasis>,
    ) -> Sector {
        let (sectors, _) = BlockDecomposition::parents_of(blocks);
        Sector::from_sorted(
            space,
            sectors
                .into_iter()
                .flat_map(|sector| sector.states().iter().copied())
                .collect(),
        )
    }

    pub(crate) fn from_decomposition(decomposition: BlockDecomposition<'_>) -> Self {
        let BlockDecomposition {
            blocks,
            sectors,
            homes,
            union,
        } = decomposition;
        let indices: Vec<Arc<[usize]>> = sectors
            .iter()
            .map(|sector| {
                sector
                    .states()
                    .iter()
                    .map(|state| union.partition_point(|s| s < state))
                    .collect()
            })
            .collect();
        let parents = homes
            .iter()
            .map(|&home| Arc::clone(&indices[home]))
            .collect();
        Self {
            blocks: blocks.to_vec(),
            sectors: sectors.into_iter().cloned().collect(),
            homes,
            parents,
            union,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn block_dim(&self, p: usize) -> usize {
        self.blocks[p].len()
    }

    pub(crate) fn dim(&self) -> usize {
        self.union.len()
    }

    pub(crate) fn sector(&self, space: &Space) -> Sector {
        Sector::from_sorted(space, self.union.clone())
    }

    pub(crate) fn is_fock(&self) -> bool {
        self.blocks
            .iter()
            .all(|block| matches!(block, BlockBasis::Fock(_)))
    }

    /// The block `(p, q)` of the matrix `a` on the union between the
    /// parents of the blocks `p` and `q`: the blocks themselves when
    /// they are Fock blocks.
    pub(crate) fn parent_block(&self, a: &DenseMat, p: usize, q: usize) -> DenseMat {
        let mut out = DenseMat::zeros_shape(self.parents[p].len(), self.parents[q].len());
        for (i, &row) in self.parents[p].iter().enumerate() {
            for (j, &col) in self.parents[q].iter().enumerate() {
                out.set(i, j, a.get(row, col));
            }
        }
        out
    }

    /// The matrix on the union of the diagonal blocks of a Fock layout,
    /// whose blocks are their parent sectors: every block of `blocks`
    /// is set at the rows and the columns of its sector.
    pub(crate) fn embed(&self, blocks: &[DenseMat]) -> DenseMat {
        let mut out = DenseMat::zeros(self.dim());
        for (rows, block) in self.parents.iter().zip(blocks) {
            for (i, &row) in rows.iter().enumerate() {
                for (j, &col) in rows.iter().enumerate() {
                    out.set(row, col, block.get(i, j));
                }
            }
        }
        out
    }

    /// Whether the blocks of `a` between different blocks vanish.
    pub(crate) fn is_block_diagonal(&self, a: &DenseMat) -> bool {
        (0..self.len()).all(|p| {
            (0..self.len()).filter(|q| *q != p).all(|q| {
                self.parent_block(a, p, q)
                    .as_slice()
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            })
        })
    }

    /// The pairs of blocks `(p, q)` bridged by `a`.
    pub(crate) fn pattern(&self, a: &DenseMat) -> Vec<(usize, usize)> {
        (0..self.len())
            .flat_map(|p| {
                (0..self.len()).filter_map(move |q| {
                    let zero = self
                        .parent_block(a, p, q)
                        .as_slice()
                        .iter()
                        .all(|z| *z == Complex::ZERO);
                    (!zero).then_some((p, q))
                })
            })
            .collect()
    }
}
