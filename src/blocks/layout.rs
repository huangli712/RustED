//
// Project : RustED
// File    : src/blocks/layout.rs
// Purpose : the common Fock coordinates of a family of blocks
//

use std::sync::Arc;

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

    pub(crate) fn fock(&self) -> bool {
        self.blocks
            .iter()
            .all(|block| matches!(block, BlockBasis::Fock(_)))
    }
}
