//
// Project : RustED
// File    : src/blocks/decomposition.rs
// Purpose : validation of independent blocks and optional space coverage
//

use std::collections::{BTreeMap, HashMap};

use fir::complex::Complex;

use crate::blocks::{BlockBasis, BlockEntries, ProjectionRepr};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};

use crate::blocks::check_blocks;

/// An orthogonal sum of blocks. Independence between blocks, normalized
/// basis vectors within a block, and coverage of the whole space are
/// separate requirements: a calculation can keep just one symmetry sector.
pub(crate) struct BlockDecomposition<'a> {
    pub(super) blocks: &'a [BlockBasis],
    pub(super) sectors: Vec<&'a Sector>,
    pub(super) homes: Vec<usize>,
    pub(super) union: Vec<State>,
}

impl<'a> BlockDecomposition<'a> {
    /// Group blocks by their parent in first-occurrence order without
    /// cloning the sector state lists or projected transforms.
    pub(super) fn parents_of(
        blocks: impl Iterator<Item = &'a BlockBasis>,
    ) -> (Vec<&'a Sector>, Vec<usize>) {
        let mut known = HashMap::new();
        let mut sectors = Vec::new();
        let homes = blocks
            .map(|block| {
                let parent = block.sector();
                *known.entry(parent.states()).or_insert_with(|| {
                    sectors.push(parent);
                    sectors.len() - 1
                })
            })
            .collect();
        (sectors, homes)
    }

    /// Independent blocks suffice for a restricted trace. A single
    /// sector needs no union or comparison with any other block.
    pub(crate) fn check(
        space: &Space,
        blocks: &'a [BlockBasis],
        caller: &str,
    ) -> Result<(), Error> {
        if blocks.len() <= 1 {
            return check_blocks(space, blocks, caller);
        }
        Self::new(space, blocks, caller).map(drop)
    }

    /// Check the parents and the orthogonality of blocks sharing a parent.
    /// The individual transforms may still be general matrices.
    pub(crate) fn new(
        space: &Space,
        blocks: &'a [BlockBasis],
        caller: &str,
    ) -> Result<Self, Error> {
        check_blocks(space, blocks, caller)?;
        let (sectors, homes) = Self::parents_of(blocks.iter());
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); sectors.len()];
        for (i, (block, &home)) in blocks.iter().zip(&homes).enumerate() {
            for &j in &groups[home] {
                if matches!(block, BlockBasis::Fock(_))
                    || matches!(blocks[j], BlockBasis::Fock(_))
                    || blocks[j] == *block
                    || !orthogonal(&blocks[j], block, false)?
                {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: blocks {j} and {i} overlap"
                    )));
                }
            }
            groups[home].push(i);
        }
        let mut union: Vec<_> = sectors
            .iter()
            .flat_map(|parent| parent.states().iter().copied())
            .collect();
        union.sort_unstable();
        if union.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidInput(format!(
                "{caller}: different parent sectors overlap"
            )));
        }
        Ok(Self {
            blocks,
            sectors,
            homes,
            union,
        })
    }

    /// Structured transforms have disjoint, normalized columns by construction.
    pub(crate) fn check_orthonormal(&self, caller: &str) -> Result<(), Error> {
        for (i, block) in self.blocks.iter().enumerate() {
            if let BlockBasis::Projected(projection) = block
                && matches!(projection.kind(), ProjectionRepr::Dense(_))
                && (block.len() > block.sector().len() || !orthogonal(block, block, true)?)
            {
                return Err(Error::InvalidInput(format!(
                    "{caller}: block {i} is not orthonormal"
                )));
            }
        }
        Ok(())
    }

    /// Once the columns are orthonormal, counting them proves completeness
    /// without enumerating any state outside the given sectors.
    pub(crate) fn check_complete(&self, space: &Space, caller: &str) -> Result<(), Error> {
        self.check_orthonormal(caller)?;
        if self.blocks.iter().map(BlockBasis::len).sum::<usize>() != space.dim() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the blocks must be disjoint and cover the space"
            )));
        }
        Ok(())
    }
}

/// Check one column of the Gram matrix at a time, touching only the
/// overlapping supports. An orbit or parity column has few members even
/// when the sector has millions of states.
fn orthogonal(left: &BlockBasis, right: &BlockBasis, same: bool) -> Result<bool, Error> {
    let lhs = BlockEntries::new(left)?;
    let rhs = BlockEntries::new(right)?;
    let mut overlaps = BTreeMap::new();
    for col in 0..right.len() {
        overlaps.clear();
        rhs.column(col, |state, z| {
            lhs.row(state, |row, w| {
                *overlaps.entry(row).or_insert(Complex::ZERO) += w.conj() * z
            });
        });
        if same {
            *overlaps.entry(col).or_insert(Complex::ZERO) -= Complex::ONE;
        }
        if overlaps.values().any(|z| !z.is_finite() || z.abs() > 1e-10) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::blocks::{BlockLayout, Parity, Projection};

    use crate::testing::{images, modes};

    #[test]
    fn complementary_structured_blocks_share_their_parent_without_materializing() {
        let space = modes(3).0;
        let sector = Sector::new(&space, &[]).expect("sector");
        let blocks = [Parity::Even, Parity::Odd].map(|parity| {
            BlockBasis::Projected(Projection::structured(
                sector.clone(),
                ProjectionRepr::Images(Box::new(images(&sector, parity))),
            ))
        });
        let partial = BlockDecomposition::new(&space, &blocks[..1], "test").expect("partial");
        assert!(matches!(
            partial.check_complete(&space, "test"),
            Err(Error::InvalidInput(_))
        ));
        let all = BlockDecomposition::new(&space, &blocks, "test").expect("both parities");
        all.check_complete(&space, "test").expect("complete");
        let layout = BlockLayout::from_decomposition(all);
        assert_eq!(layout.homes, [0, 0]);
        assert_eq!(layout.dim(), sector.len());
        assert!(Arc::ptr_eq(&layout.parents[0], &layout.parents[1]));
        for block in &blocks {
            let BlockBasis::Projected(projection) = block else {
                panic!("projection")
            };
            assert!(projection.dense.get().is_none());
        }
    }
}
