//
// Project : RustED (风荷)
// File    : src/realtime/kernel.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the block structure of a space and the propagation of a
//           step: its propagator and the carrier of the fast path
//
use std::borrow::Cow;

use fir::complex::Complex;

use crate::basis::{Sector, Space, State};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// Squared distance below which two step Hamiltonians share their
/// propagator.
const SAME_MATRIX: f64 = 1e-24;

/// The blocks of the initial state inside the whole space: the states
/// of the block `p` are the rows and columns `rows[p]` of the
/// full-space matrices.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    /// Positions of the states of each block.
    pub(super) rows: Vec<Vec<usize>>,
}

impl Layout {
    /// The layout of the non-empty Fock `blocks`, which must be
    /// disjoint and cover `space`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a block that is not a Fock
    /// sector or for blocks that overlap or leave states out.
    pub(super) fn new(blocks: &[BlockBasis], space: &Space) -> Result<Layout, Error> {
        let all = Sector::new(space, &[])?;
        let mut states: Vec<State> = Vec::new();
        for block in blocks {
            let BlockBasis::Fock(_) = block else {
                return Err(Error::InvalidInput(
                    "OperatorEvolution: the blocks must be Fock sectors".to_owned(),
                ));
            };
            states.extend_from_slice(block.sector().states());
        }
        states.sort_unstable();
        if states.as_slice() != all.states() {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the blocks must be disjoint and cover the space".to_owned(),
            ));
        }
        let rows = blocks
            .iter()
            .filter(|block| !block.is_empty())
            .map(|block| {
                block
                    .sector()
                    .states()
                    .iter()
                    .map(|&s| all.position(s).expect("a state of the space"))
                    .collect()
            })
            .collect();
        Ok(Layout { rows })
    }

    /// Number of blocks.
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Dimension of the whole space, the number of stored states.
    pub(super) fn dim(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// The block `(p, q)` of the full-space matrix `a`.
    pub(super) fn block(&self, a: &Matrix, p: usize, q: usize) -> Matrix {
        let mut out = Matrix::zeros_shape(self.rows[p].len(), self.rows[q].len());
        for (i, &row) in self.rows[p].iter().enumerate() {
            for (j, &col) in self.rows[q].iter().enumerate() {
                out.set(i, j, a.get(row, col));
            }
        }
        out
    }

    /// The full-space matrix of the diagonal blocks.
    fn embed(&self, blocks: &[Matrix]) -> Matrix {
        let mut out = Matrix::zeros(self.dim());
        for (rows, block) in self.rows.iter().zip(blocks) {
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

/// The `nsteps` step Hamiltonians of an evolution, produced one at a
/// time by `step(n)` so that only the distinct ones are kept.
pub(super) struct Steps<F> {
    /// Number of steps.
    pub(super) nsteps: usize,

    /// The step Hamiltonian `step(n)`.
    pub(super) step: F,
}

/// The propagator of a distinct step Hamiltonian: block by block when
/// the step Hamiltonian keeps the blocks, that copy alone is kept.
pub(super) enum Propagator {
    /// `exp(-i h dt)` on each block.
    Blocks(Vec<Matrix>),

    /// `exp(-i h dt)` on the whole space.
    Dense(Matrix),
}

impl Propagator {
    /// `exp(-i h dt)` on the whole space: the blocks placed on the
    /// layout.
    fn on(&self, layout: &Layout) -> Cow<'_, Matrix> {
        match self {
            Propagator::Blocks(blocks) => Cow::Owned(layout.embed(blocks)),
            Propagator::Dense(whole) => Cow::Borrowed(whole),
        }
    }
}

/// The cumulative propagator under construction, taken to the
/// eigenbasis of the initial Hamiltonian.
pub(super) enum Carrier {
    /// Block by block while every step so far is block-diagonal:
    /// `X_p = W_p V_p`.
    Diagonal(Vec<Matrix>),

    /// Dense on the whole space, `X = W V`, once a step Hamiltonian
    /// mixes the blocks.
    Dense(Matrix),
}

/// The carrier after the `step`: `U_+ = U U_-`, block by block while
/// both keep the blocks, dense from the first step that mixes them.
pub(super) fn carried(carrier: &Carrier, step: &Propagator, layout: &Layout) -> Carrier {
    match (carrier, step) {
        (Carrier::Diagonal(x), Propagator::Blocks(u)) => {
            Carrier::Diagonal(x.iter().zip(u).map(|(x, u)| u.matmul(x)).collect())
        }
        (Carrier::Diagonal(x), dense) => Carrier::Dense(dense.on(layout).matmul(&layout.embed(x))),
        (Carrier::Dense(x), dense) => Carrier::Dense(dense.on(layout).matmul(x)),
    }
}

/// The cumulative propagator `U_{N-1} ... U_0` of the `nsteps` steps of
/// width `dt` built one at a time by `step(k)`, a matrix on the whole
/// space: the step propagators are accumulated block by block while
/// every step keeps the blocks, densely from the first one that mixes
/// them.
///
/// # Errors
/// Returns `Error::InvalidInput` when the blocks are not disjoint Fock
/// sectors covering the space or a step matrix is of the wrong shape or
/// has a non-finite element, and the errors of `step` and `eigh`.
pub(crate) fn cumulative(
    space: &Space,
    blocks: &[BlockBasis],
    dt: f64,
    nsteps: usize,
    mut step: impl FnMut(usize) -> Result<Matrix, Error>,
) -> Result<Matrix, Error> {
    let layout = Layout::new(blocks, space)?;
    let dim = layout.dim();
    let identity: Vec<Matrix> = layout
        .rows
        .iter()
        .map(|rows| Matrix::identity(rows.len()))
        .collect();
    let mut carrier = Carrier::Diagonal(identity);
    for k in 0..nsteps {
        let m = step(k)?;
        check_matrix(&m, dim, "a step Hamiltonian")?;
        carrier = carried(&carrier, &propagator(&m, dt, &layout)?, &layout);
    }
    Ok(match carrier {
        Carrier::Diagonal(x) => layout.embed(&x),
        Carrier::Dense(x) => x,
    })
}

/// `exp(-i h dt)` for the Hermitian `h` of a step: block by block when
/// `h` is block-diagonal on the layout.
pub(super) fn propagator(a: &Matrix, dt: f64, layout: &Layout) -> Result<Propagator, Error> {
    let spectral = |m: &Matrix| -> Result<Matrix, Error> {
        let (evals, evecs) = eigh(m)?;
        let mut phase = Matrix::zeros(m.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        Ok(evecs.matmul(&phase).matmul(&evecs.adjoint()))
    };
    if !layout.is_block_diagonal(a) {
        return Ok(Propagator::Dense(spectral(a)?));
    }
    let mut blocks = Vec::with_capacity(layout.len());
    for p in 0..layout.len() {
        blocks.push(spectral(&layout.block(a, p, p))?);
    }
    Ok(Propagator::Blocks(blocks))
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
    if a.raw().iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: {what} has a non-finite element"
        )));
    }
    Ok(())
}
