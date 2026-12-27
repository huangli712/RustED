//
// Project : RustED (风荷)
// File    : src/realtime/layout.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the layout of the blocks of a space and checks of the
//           operator matrices
//

use std::sync::OnceLock;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::blocks::check_blocks;

/// Squared distance below which two step Hamiltonians share their
/// propagator.
const SAME_MATRIX: f64 = 1e-24;

/// Relative residual of the image of a basis vector of a block outside
/// the blocks, against one and its largest element, above which an
/// operator is taken to leave the block.
pub(super) const LEFT: f64 = 1e-10;

/// The blocks of the initial state on the union of their parents: the
/// Fock sector of a Fock block is its parent, the projected sector of a
/// projected one; `sectors` holds the parents, each taken once,
/// `homes[p]` the parent of the block `p` among them and `parents[p]`
/// the positions of its states in the union.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// The non-empty blocks, in the order the pairs of a history name
    /// them.
    pub(super) blocks: Vec<BlockBasis>,

    /// The parents, each taken once.
    pub(super) sectors: Vec<Sector>,

    /// The parent of each block, an index in `sectors`.
    pub(super) homes: Vec<usize>,

    /// Positions of the states of the parent of each block in the
    /// union.
    pub(super) parents: Vec<Vec<usize>>,

    /// The states of the union, ascending.
    union: Vec<State>,
}

impl Layout {
    /// The layout of the Fock `blocks`, which must be disjoint and cover
    /// `space`: the matrices of the whole space are read through it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a block without a state, for a
    /// block that is not a Fock sector or for blocks that overlap or
    /// leave states out.
    pub(super) fn new(blocks: &[BlockBasis], space: &Space) -> Result<Layout, Error> {
        check_blocks(blocks, "OperatorEvolution")?;
        if blocks
            .iter()
            .any(|block| matches!(block, BlockBasis::Projected(_)))
        {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the blocks must be Fock sectors".to_owned(),
            ));
        }
        let layout = Self::gathered(blocks);
        if layout.union.as_slice() != Sector::new(space, &[])?.states() || twice(&layout.blocks) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the blocks must be disjoint and cover the space".to_owned(),
            ));
        }
        Ok(layout)
    }

    /// The layout of the `blocks`, Fock or projected, whose parents must
    /// be disjoint: the union of the parents is the space an evolution
    /// runs on, the whole of it or the sectors kept.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a block without a state, for no
    /// block at all, for a block listed twice and for blocks whose
    /// parents overlap.
    pub(super) fn on(blocks: &[BlockBasis]) -> Result<Layout, Error> {
        check_blocks(blocks, "OperatorEvolution")?;
        let layout = Self::gathered(blocks);
        if layout.blocks.is_empty() {
            return Err(Error::InvalidInput(
                "OperatorEvolution: at least one block is needed".to_owned(),
            ));
        }
        // projected blocks may share a parent, a block listed twice may not
        if layout.union.windows(2).any(|pair| pair[0] == pair[1]) || twice(&layout.blocks) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the blocks overlap, a state lying in the parent of two of them"
                    .to_owned(),
            ));
        }
        Ok(layout)
    }

    /// The blocks and the ascending union of their parents, each parent
    /// taken once, checked by no one.
    fn gathered(blocks: &[BlockBasis]) -> Layout {
        let kept: Vec<&BlockBasis> = blocks.iter().collect();
        // the parents, a sector shared by projected blocks taken once
        let mut sectors: Vec<Sector> = Vec::new();
        let mut homes: Vec<usize> = Vec::with_capacity(kept.len());
        for block in &kept {
            let sector = block.sector();
            let home = match sectors
                .iter()
                .position(|done| done.states() == sector.states())
            {
                Some(home) => home,
                None => {
                    sectors.push(sector.clone());
                    sectors.len() - 1
                }
            };
            homes.push(home);
        }
        let mut union: Vec<State> = Vec::new();
        for sector in &sectors {
            union.extend_from_slice(sector.states());
        }
        union.sort_unstable();
        let (blocks, parents): (Vec<BlockBasis>, Vec<Vec<usize>>) = kept
            .into_iter()
            .map(|block| {
                let parent = block
                    .sector()
                    .states()
                    .iter()
                    .map(|&s| union.binary_search(&s).expect("a state of the union"))
                    .collect();
                (block.clone(), parent)
            })
            .unzip();
        Layout {
            blocks,
            sectors,
            homes,
            parents,
            union,
        }
    }

    /// Number of blocks.
    pub(super) fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Dimension of the block `p`.
    pub(super) fn block_dim(&self, p: usize) -> usize {
        self.blocks[p].len()
    }

    /// Number of the states of the union of the parents.
    pub(super) fn dim(&self) -> usize {
        self.union.len()
    }

    /// The sector of the union of the parents.
    pub(super) fn sector(&self) -> Sector {
        Sector::from_sorted(self.union.clone())
    }

    /// Whether every block is a Fock block, its own parent: a matrix on
    /// the union is then read block by block.
    pub(super) fn fock(&self) -> bool {
        self.blocks
            .iter()
            .all(|block| matches!(block, BlockBasis::Fock(_)))
    }

    /// The block `(p, q)` of the matrix `a` on the union between the
    /// parents of the blocks `p` and `q`: the blocks themselves when
    /// they are Fock blocks.
    pub(super) fn block(&self, a: &DenseMat, p: usize, q: usize) -> DenseMat {
        let mut out = DenseMat::zeros_shape(self.parents[p].len(), self.parents[q].len());
        for (i, &row) in self.parents[p].iter().enumerate() {
            for (j, &col) in self.parents[q].iter().enumerate() {
                out.set(i, j, a.get(row, col));
            }
        }
        out
    }

    /// The matrix on the union of the diagonal blocks.
    pub(super) fn embed(&self, blocks: &[DenseMat]) -> DenseMat {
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
    pub(super) fn is_block_diagonal(&self, a: &DenseMat) -> bool {
        (0..self.len()).all(|p| {
            (0..self.len()).filter(|q| *q != p).all(|q| {
                self.block(a, p, q)
                    .as_slice()
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            })
        })
    }

    /// The pairs of blocks `(p, q)` bridged by `a`.
    pub(super) fn pattern(&self, a: &DenseMat) -> Vec<(usize, usize)> {
        (0..self.len())
            .flat_map(|p| {
                (0..self.len()).filter_map(move |q| {
                    let zero = self
                        .block(a, p, q)
                        .as_slice()
                        .iter()
                        .all(|z| *z == Complex::ZERO);
                    (!zero).then_some((p, q))
                })
            })
            .collect()
    }
}

/// Whether two of the non-empty `blocks` are the same block.
fn twice(blocks: &[BlockBasis]) -> bool {
    (0..blocks.len()).any(|p| (p + 1..blocks.len()).any(|q| blocks[p] == blocks[q]))
}

/// The operator that is zero everywhere, through which the lift and the
/// restriction of a block are reached without acting.
pub(super) fn nothing() -> &'static Expr {
    static NOTHING: OnceLock<Expr> = OnceLock::new();
    NOTHING.get_or_init(|| Expr::from_terms(Vec::new()))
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
