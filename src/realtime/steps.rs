//
// Project : RustED (风荷)
// File    : src/realtime/steps.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the propagation of a step: its Hamiltonian, its propagator and
//           the carrier of the fast path
//

use std::borrow::Cow;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockLayout;
use crate::dense::MatrixExt;
use crate::error::Error;

use crate::budget::{dense_bytes, ensure};
use crate::dense::eigh;
use crate::realtime::layout::{check_finite, check_matrix, same_matrix};

/// The Hamiltonian of a step on the blocks of a layout.
pub(super) enum Step {
    /// The diagonal blocks of a step that keeps the blocks; `whole`
    /// tells whether the matrix on the union stood beside them while
    /// they were read.
    Kept { blocks: Vec<DenseMat>, whole: bool },

    /// The matrix on the union of the blocks, for a step that mixes
    /// them.
    Mixing(DenseMat),
}

impl Step {
    /// The step of the matrix `a` on the union of the Fock blocks of
    /// the `layout`: its diagonal blocks when it keeps the blocks, the
    /// matrix itself when it mixes them.
    pub(super) fn of_matrix(a: DenseMat, layout: &BlockLayout) -> Step {
        if layout.is_block_diagonal(&a) {
            Step::Kept {
                blocks: (0..layout.len())
                    .map(|p| layout.parent_block(&a, p, p))
                    .collect(),
                whole: true,
            }
        } else {
            Step::Mixing(a)
        }
    }

    /// Whether the two steps are the same within `SAME_MATRIX`.
    pub(super) fn same(&self, other: &Step) -> bool {
        match (self, other) {
            (Step::Kept { blocks: one, .. }, Step::Kept { blocks: other, .. }) => {
                one.len() == other.len() && one.iter().zip(other).all(|(x, y)| same_matrix(x, y))
            }
            (Step::Mixing(one), Step::Mixing(other)) => same_matrix(one, other),
            _ => false,
        }
    }

    /// The bytes the step adds to what is kept: its Hamiltonian and its
    /// propagator, the matrix on the union and the blocks, the matrix
    /// on the union twice for one that mixes them, the blocks twice when
    /// no matrix stood beside them.
    pub(super) fn bytes(&self, layout: &BlockLayout) -> usize {
        let whole = dense_bytes(layout.dim(), layout.dim(), 1);
        match self {
            Step::Kept {
                blocks,
                whole: stood,
            } => {
                let blocks: usize = blocks
                    .iter()
                    .map(|block| dense_bytes(block.nrows(), block.ncols(), 1))
                    .fold(0, usize::saturating_add);
                if *stood {
                    whole.saturating_add(blocks)
                } else {
                    blocks.saturating_mul(2)
                }
            }
            Step::Mixing(_) => whole.saturating_mul(2),
        }
    }
}

/// The distinct propagators in order of discovery, and the index of the
/// propagator for each step in time order.
pub(super) struct StepSequence {
    pub(super) distinct: Vec<Propagator>,
    pub(super) which: Vec<usize>,
    pub(super) bytes: usize,
}

/// The `nsteps` step Hamiltonians of an evolution, produced one at a
/// time by `step(n)` so that only the distinct ones are kept.
pub(super) struct Steps<F> {
    /// Number of steps.
    pub(super) nsteps: usize,

    /// The step Hamiltonian `step(n)`.
    pub(super) step: F,
}

impl<F> Steps<F>
where
    F: FnMut(usize) -> Result<Step, Error>,
{
    /// A new Hamiltonian and its propagator must fit beside the history
    /// estimate before the exponential is formed. Discard the Hamiltonians
    /// once the sequence of distinct steps is known.
    pub(super) fn propagators(
        mut self,
        layout: &BlockLayout,
        dt: f64,
        estimate: usize,
        budget: usize,
    ) -> Result<StepSequence, Error> {
        let mut kept: Vec<Step> = Vec::new();
        let mut distinct = Vec::new();
        let mut which = Vec::with_capacity(self.nsteps);
        let mut bytes = 0usize;
        for n in 0..self.nsteps {
            let found = (self.step)(n)?;
            match &found {
                Step::Kept { blocks, .. } => {
                    for block in blocks {
                        check_finite(block, "a block of a step Hamiltonian")?;
                    }
                }
                Step::Mixing(whole) => check_finite(whole, "a step Hamiltonian")?,
            }
            let k = match kept.iter().position(|step| step.same(&found)) {
                Some(k) => k,
                None => {
                    bytes = bytes.saturating_add(found.bytes(layout));
                    ensure(estimate.saturating_add(bytes), budget)?;
                    distinct.push(propagator(&found, dt)?);
                    kept.push(found);
                    distinct.len() - 1
                }
            };
            which.push(k);
        }
        Ok(StepSequence {
            distinct,
            which,
            bytes,
        })
    }
}

/// The propagator of a distinct step Hamiltonian: block by block when
/// the step Hamiltonian keeps the blocks, that copy alone is kept.
pub(super) enum Propagator {
    /// `exp(-i h dt)` on each block.
    Blocks(Vec<DenseMat>),

    /// `exp(-i h dt)` on the whole union.
    Dense(DenseMat),
}

impl Propagator {
    /// `exp(-i h dt)` on the whole union: the blocks placed on the
    /// layout.
    pub(super) fn on_layout(&self, layout: &BlockLayout) -> Cow<'_, DenseMat> {
        match self {
            Propagator::Blocks(blocks) => Cow::Owned(layout.embed(blocks)),
            Propagator::Dense(whole) => Cow::Borrowed(whole),
        }
    }
}

/// The cumulative propagator under construction, taken to the
/// eigenbasis of the initial Hamiltonian.
pub(super) enum EvolutionCarrier {
    /// Block by block while every step so far is block-diagonal:
    /// `X_p = W_p V_p`.
    Diagonal(Vec<DenseMat>),

    /// Dense on the whole union, `X = W V`, once a step Hamiltonian
    /// mixes the blocks.
    Dense(DenseMat),
}

/// The carrier after the `step`: `U_+ = U U_-`, block by block while
/// both keep the blocks, dense from the first step that mixes them.
pub(super) fn carried(
    carrier: &EvolutionCarrier,
    step: &Propagator,
    layout: &BlockLayout,
) -> EvolutionCarrier {
    match (carrier, step) {
        (EvolutionCarrier::Diagonal(x), Propagator::Blocks(u)) => {
            EvolutionCarrier::Diagonal(x.iter().zip(u).map(|(x, u)| u.matmul(x)).collect())
        }
        (EvolutionCarrier::Diagonal(x), dense) => {
            EvolutionCarrier::Dense(dense.on_layout(layout).matmul(&layout.embed(x)))
        }
        (EvolutionCarrier::Dense(x), dense) => {
            EvolutionCarrier::Dense(dense.on_layout(layout).matmul(x))
        }
    }
}

/// The cumulative propagator `U_{N-1} ... U_0` of the `nsteps` steps of
/// width `dt` built one at a time by `step(k)`, a matrix on the whole
/// `space`: the step propagators are accumulated block by block while
/// every step keeps the blocks, densely from the first one that mixes
/// them.
///
/// # Errors
/// Returns `Error::InvalidInput` for a step matrix of the wrong shape
/// or with a non-finite element, and the errors of `step` and `eigh`.
pub(super) fn cumulative(
    layout: &BlockLayout,
    dt: f64,
    nsteps: usize,
    mut step: impl FnMut(usize) -> Result<DenseMat, Error>,
) -> Result<DenseMat, Error> {
    let dim = layout.dim();
    let identity: Vec<DenseMat> = (0..layout.len())
        .map(|p| DenseMat::identity(layout.block_dim(p)))
        .collect();
    let mut carrier = EvolutionCarrier::Diagonal(identity);
    for k in 0..nsteps {
        let m = step(k)?;
        check_matrix(&m, dim, "a step Hamiltonian")?;
        carrier = carried(
            &carrier,
            &propagator(&Step::of_matrix(m, layout), dt)?,
            layout,
        );
    }
    Ok(match carrier {
        EvolutionCarrier::Diagonal(x) => layout.embed(&x),
        EvolutionCarrier::Dense(x) => x,
    })
}

/// `exp(-i h dt)` for the Hamiltonian of a step: block by block when it
/// keeps the blocks, on the whole union when it mixes them.
pub(super) fn propagator(step: &Step, dt: f64) -> Result<Propagator, Error> {
    let spectral = |m: &DenseMat| -> Result<DenseMat, Error> {
        let (evals, evecs) = eigh(m)?;
        let mut phase = DenseMat::zeros(m.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        Ok(evecs.matmul(&phase).matmul(&evecs.adjoint()))
    };
    match step {
        Step::Kept { blocks, .. } => Ok(Propagator::Blocks(
            blocks.iter().map(spectral).collect::<Result<_, Error>>()?,
        )),
        Step::Mixing(a) => Ok(Propagator::Dense(spectral(a)?)),
    }
}
