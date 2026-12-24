//
// Project : RustED (风荷)
// File    : src/realtime/kernel.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the block structure of a space and the operator blocks read
//           on it
//

use std::sync::OnceLock;

use fir::complex::Complex;

use crate::basis::{Sector, Space, State};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::sparse::Csr;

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
pub(crate) struct Layout {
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
    pub(crate) fn new(blocks: &[BlockBasis], space: &Space) -> Result<Layout, Error> {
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
    pub(super) fn block(&self, a: &Matrix, p: usize, q: usize) -> Matrix {
        let mut out = Matrix::zeros_shape(self.parents[p].len(), self.parents[q].len());
        for (i, &row) in self.parents[p].iter().enumerate() {
            for (j, &col) in self.parents[q].iter().enumerate() {
                out.set(i, j, a.get(row, col));
            }
        }
        out
    }

    /// The matrix on the union of the diagonal blocks.
    pub(super) fn embed(&self, blocks: &[Matrix]) -> Matrix {
        let mut out = Matrix::zeros(self.dim());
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
    pub(super) fn is_block_diagonal(&self, a: &Matrix) -> bool {
        (0..self.len()).all(|p| {
            (0..self.len()).filter(|q| *q != p).all(|q| {
                self.block(a, p, q)
                    .raw()
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            })
        })
    }

    /// The pairs of blocks `(p, q)` bridged by `a`.
    pub(super) fn pattern(&self, a: &Matrix) -> Vec<(usize, usize)> {
        (0..self.len())
            .flat_map(|p| {
                (0..self.len()).filter_map(move |q| {
                    let zero = self
                        .block(a, p, q)
                        .raw()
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
fn nothing() -> &'static Expr {
    static NOTHING: OnceLock<Expr> = OnceLock::new();
    NOTHING.get_or_init(|| Expr::from_terms(Vec::new()))
}

/// The lift and the restriction of the blocks of a layout, through which
/// an operator is read between them from its action on the union.
pub(super) struct Lift<'a> {
    /// The zero operator on every block, which carries the lift and the
    /// restriction of the basis of its block.
    actions: Vec<Action<'a>>,
}

impl<'a> Lift<'a> {
    /// The lift and the restriction of the blocks of the `layout`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block` for the zero operator.
    pub(super) fn new(space: &Space, layout: &'a Layout) -> Result<Lift<'a>, Error> {
        let actions = layout
            .blocks
            .iter()
            .map(|block| Action::on_block(space, nothing(), block, false))
            .collect::<Result<_, Error>>()?;
        Ok(Lift { actions })
    }

    /// The vector `x` of the block `p` lifted to the states of its
    /// parent.
    ///
    /// # Errors
    /// Returns the errors of `Action::lift`.
    pub(super) fn lift(&self, p: usize, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.actions[p].lift(x)
    }

    /// The vector `z` of the states of the parent of the block `p`
    /// restricted to the block.
    ///
    /// # Errors
    /// Returns the errors of `Action::restrict`.
    pub(super) fn restrict(&self, p: usize, z: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.actions[p].restrict(z)
    }
}

/// The blocks of the operator whose sparse matrices from the parents to
/// the union are in `on`, read from the block `q` one basis vector at a
/// time through `on[home of q]`, a column of the union for the states of
/// the parent of `q`: `(p, the block (p, q))` for every block `p` it
/// bridges, the diagonal one alone for `diagonal`, and the largest
/// relative residual of the images of the basis vectors of `q` outside
/// the blocks, `(1 - sum_p T_p T_p^dag) O T_q`, against one and the
/// largest element of an image. An operator leaving the blocks gives a
/// residual above `LEFT`.
///
/// # Errors
/// Returns the errors of `Csr::matvec`, `Lift::lift` and
/// `Lift::restrict`.
pub(super) fn read(
    layout: &Layout,
    lift: &Lift<'_>,
    on: &[Csr],
    q: usize,
    diagonal: bool,
) -> Result<(Vec<(usize, Matrix)>, f64), Error> {
    let width = layout.block_dim(q);
    let mut found: Vec<(usize, Matrix)> = (0..layout.len())
        .filter(|p| !diagonal || *p == q)
        .map(|p| (p, Matrix::zeros_shape(layout.block_dim(p), width)))
        .collect();
    let mut worst = 0.0_f64;
    for j in 0..width {
        let mut unit = vec![Complex::ZERO; width];
        unit[j] = Complex::ONE;
        // the image on the union of a basis vector of `q`
        let lifted = lift.lift(q, &unit)?;
        let image = on[layout.homes[q]].matvec(&lifted)?;
        // what of the image lies in no block
        let mut back = vec![Complex::ZERO; image.len()];
        for (p, block) in found.iter_mut() {
            let states: Vec<Complex> = layout.parents[*p]
                .iter()
                .map(|&position| image[position])
                .collect();
            let part = lift.restrict(*p, &states)?;
            for (i, &z) in part.iter().enumerate() {
                block.set(i, j, z);
            }
            let again = lift.lift(*p, &part)?;
            for (&position, &z) in layout.parents[*p].iter().zip(&again) {
                back[position] += z;
            }
        }
        let largest = image.iter().fold(0.0_f64, |most, z| most.max(z.abs()));
        let residual = image
            .iter()
            .zip(&back)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        worst = worst.max(residual / (1.0 + largest));
    }
    Ok((
        found
            .into_iter()
            .filter(|(_, block)| block.raw().iter().any(|z| *z != Complex::ZERO))
            .collect(),
        worst,
    ))
}

/// Whether `a` and `b` are the same matrix within `SAME_MATRIX`.
pub(super) fn same_matrix(a: &Matrix, b: &Matrix) -> bool {
    let mut d2 = 0.0f64;
    for (x, y) in a.raw().iter().zip(b.raw()) {
        d2 += (*x - *y).abs_sqr();
    }
    d2 < SAME_MATRIX
}

/// Whether `a` is a finite `dim x dim` matrix.
pub(super) fn check_matrix(a: &Matrix, dim: usize, what: &str) -> Result<(), Error> {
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
pub(super) fn check_finite(a: &Matrix, what: &str) -> Result<(), Error> {
    if a.raw().iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: {what} has a non-finite element"
        )));
    }
    Ok(())
}
