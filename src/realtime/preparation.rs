//
// Project : RustED (风荷)
// File    : src/realtime/preparation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : prepare the initial Hamiltonian, tracked operators and steps
//           of an operator evolution on a block layout, the projected
//           operators read through the bases of the blocks
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::blocks::{BlockEntries, BlockLayout};
use crate::error::Error;
use crate::hilbert::{FactorId, Sector, Space};
use crate::operators::{Elem, Expr};
use crate::realtime::request::OperatorEvolutionOpts;
use crate::realtime::steps::{Step, Steps};

use crate::assembly::MAX_IMAGE_RESIDUAL;

use crate::assembly::relative_residual;
use crate::realtime::layout::check_matrix;

/// A tracked operator on the blocks of a layout.
pub(super) struct TrackedOperator {
    /// The pairs of blocks `(p, q)` it bridges.
    pub(super) pattern: Vec<(usize, usize)>,

    /// Its block of each pair at time zero, in the order of the pattern.
    pub(super) blocks: Vec<DenseMat>,

    /// Its matrix on the union of the blocks, for the steps that mix
    /// them; `None` once a block is projected.
    pub(super) whole: Option<DenseMat>,
}

/// What an evolution runs on, read from its inputs: the blocks of the
/// initial Hamiltonian, the tracked operators on the blocks and the
/// steps.
pub(super) struct PreparedEvolution<F> {
    /// The initial Hamiltonian, block by block.
    pub(super) h0: Vec<DenseMat>,

    /// The tracked operators.
    pub(super) operators: Vec<TrackedOperator>,

    /// The steps.
    pub(super) steps: Steps<F>,
}

/// Check the step width, inverse temperature and fermionic modes before assembly.
pub(super) fn check_inputs(
    opts: &OperatorEvolutionOpts,
    nsteps: usize,
    space: &Space,
    modes: &[FactorId],
) -> Result<(), Error> {
    let (dt, beta) = (opts.dt, opts.beta);
    if !dt.is_finite() || (nsteps > 0 && dt <= 0.0) {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: dt must be finite and positive when there are steps, got {dt}"
        )));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(Error::InvalidInput(format!(
            "OperatorEvolution: beta must be finite and non-negative, got {beta}"
        )));
    }
    for &mode in modes {
        space.check_fermion(mode, "OperatorEvolution")?;
    }
    Ok(())
}

/// The annihilation operators of the `modes` on the whole space.
pub(super) fn annihilation_operators(
    space: &Space,
    all: &Sector,
    modes: &[FactorId],
) -> Result<Vec<DenseMat>, Error> {
    modes
        .iter()
        .map(|mode| {
            Expr::new(Complex::ONE, vec![Elem::Annihilate(*mode)]).assemble(space, all, all, 0.0)
        })
        .collect()
}

/// The inputs of an evolution prepared from the matrices `h0` and `step(k)`
/// on the union of the Fock blocks of the `layout`, the tracked
/// `operators` on it as well: `OperatorEvolution::piecewise` on Fock
/// blocks and the constructors of caller-defined matrices.
pub(super) fn from_dense(
    h0: &DenseMat,
    operators: Vec<DenseMat>,
    nsteps: usize,
    mut step: impl FnMut(usize) -> Result<DenseMat, Error>,
    layout: &BlockLayout,
) -> Result<PreparedEvolution<impl FnMut(usize) -> Result<Step, Error>>, Error> {
    let dim = layout.dim();
    check_matrix(h0, dim, "the initial Hamiltonian")?;
    if !layout.is_block_diagonal(h0) {
        return Err(Error::InvalidInput(
            "OperatorEvolution: the initial Hamiltonian must be block-diagonal on the blocks"
                .to_owned(),
        ));
    }
    let first: Vec<DenseMat> = (0..layout.len())
        .map(|p| layout.parent_block(h0, p, p))
        .collect();
    let tracked = operators
        .into_iter()
        .map(|c| {
            check_matrix(&c, dim, "a tracked operator")?;
            let pattern = layout.pattern(&c);
            let blocks = pattern
                .iter()
                .map(|&(p, q)| layout.parent_block(&c, p, q))
                .collect();
            Ok(TrackedOperator {
                pattern,
                blocks,
                whole: Some(c),
            })
        })
        .collect::<Result<_, Error>>()?;
    let steps = Steps {
        nsteps,
        step: move |k| Ok(Step::of_matrix(step(k)?, layout)),
    };
    Ok(PreparedEvolution {
        h0: first,
        operators: tracked,
        steps,
    })
}

/// The inputs of an evolution prepared from the expressions `h0`,
/// `h_steps` and the tracked `operators` between the blocks of the
/// `layout`, one of them projected: every operator is a sparse
/// matrix from each parent of the blocks to the `union` of them,
/// read through the bases of the blocks, and must keep the blocks.
pub(super) fn from_projected(
    h0: &Expr,
    h_steps: &[Expr],
    operators: &[&Expr],
    space: &Space,
    union: &Sector,
    layout: &BlockLayout,
    dt: f64,
) -> Result<PreparedEvolution<impl FnMut(usize) -> Result<Step, Error>>, Error> {
    let dim = layout.dim();
    // the sparse matrices of an expression on the union, one from
    // each parent, a column of the union for the states of the parent
    let sparse = move |expr: &Expr, time: f64, what: &str| -> Result<Vec<Csr>, Error> {
        layout
            .sectors
            .iter()
            .map(|sector| {
                let table = expr
                    .transitions(space, sector, union, time)
                    .map_err(|found| match found {
                        Error::InvalidInput(message) => Error::InvalidInput(format!(
                            "OperatorEvolution: {what} maps a state of the blocks outside them: {message}"
                        )),
                        other => other,
                    })?;
                Ok(table.to_csr(dim, sector.len()))
            })
            .collect()
    };
    // the diagonal blocks of an operator that must keep every block
    let kept = move |sparse: &[Csr], what: &str| -> Result<Vec<DenseMat>, Error> {
        let mut blocks = Vec::with_capacity(layout.len());
        for p in 0..layout.len() {
            let (found, left) = read(layout, sparse, p, true)?;
            if left > MAX_IMAGE_RESIDUAL {
                return Err(Error::InvalidInput(format!(
                    "OperatorEvolution: {what} leaves the block {p} of {} states, the residual {left:e}",
                    layout.block_dim(p)
                )));
            }
            let size = layout.block_dim(p);
            blocks.push(
                found
                    .into_iter()
                    .next()
                    .map_or_else(|| DenseMat::zeros(size), |(_, block)| block),
            );
        }
        Ok(blocks)
    };
    let first = sparse(h0, 0.0, "the initial Hamiltonian")?;
    let h0 = kept(&first, "the initial Hamiltonian")?;
    let mut tracked = Vec::with_capacity(operators.len());
    for (k, expr) in operators.iter().enumerate() {
        let tables = sparse(expr, 0.0, &format!("the tracked operator {k}"))?;
        let mut pattern = Vec::new();
        let mut blocks = Vec::new();
        for q in 0..layout.len() {
            let (found, left) = read(layout, &tables, q, false)?;
            if left > MAX_IMAGE_RESIDUAL {
                return Err(Error::InvalidInput(format!(
                    "OperatorEvolution: the tracked operator {k} leaves the blocks from the block {q}, the residual {left:e}"
                )));
            }
            for (p, block) in found {
                pattern.push((p, q));
                blocks.push(block);
            }
        }
        tracked.push(TrackedOperator {
            pattern,
            blocks,
            whole: None,
        });
    }
    let steps = Steps {
        nsteps: h_steps.len(),
        step: move |k: usize| {
            let tables = sparse(&h_steps[k], k as f64 * dt, "a step Hamiltonian")?;
            Ok(Step::Kept {
                blocks: kept(&tables, "a step Hamiltonian")?,
                whole: false,
            })
        },
    };
    Ok(PreparedEvolution {
        h0,
        operators: tracked,
        steps,
    })
}

/// The blocks of the operator whose sparse matrices from the parents to
/// the union are in `on`, read from the block `q` one basis vector at a
/// time through `on[home of q]`, a column of the union for the states of
/// the parent of `q`: `(p, the block (p, q))` for every block `p` it
/// bridges, the diagonal one alone for `diagonal`, and the largest
/// relative residual of the images of the basis vectors of `q` outside
/// the blocks, `(1 - sum_p T_p T_p^dag) O T_q`, against one and the
/// largest element of an image. An operator leaving the blocks gives a
/// residual above `MAX_IMAGE_RESIDUAL`.
///
/// # Errors
/// Returns the errors of the block transforms.
fn read(
    layout: &BlockLayout,
    on: &[Csr],
    q: usize,
    diagonal: bool,
) -> Result<(Vec<(usize, DenseMat)>, f64), Error> {
    let width = layout.block_dim(q);
    let source = BlockEntries::new(&layout.blocks[q])?;
    let mut found = Vec::new();
    for p in (0..layout.len()).filter(|p| !diagonal || *p == q) {
        found.push((p, DenseMat::zeros_shape(layout.block_dim(p), width)));
    }
    let parent = &layout.sectors[layout.homes[q]];
    let mut worst = 0.0_f64;
    for j in 0..width {
        let mut lifted = vec![Complex::ZERO; parent.len()];
        source.column(j, |state, z| {
            if let Some(row) = parent.position(state) {
                lifted[row] = z;
            }
        });
        let image = on[layout.homes[q]].mat_vec(&lifted);
        let mut back = vec![Complex::ZERO; image.len()];
        for (p, block) in &mut found {
            let parent = &layout.parents[*p];
            let states: Vec<_> = parent.iter().map(|&i| image[i]).collect();
            let part = layout.blocks[*p].restrict(&states)?;
            for (i, &z) in part.iter().enumerate() {
                block.set(i, j, z);
            }
            let again = layout.blocks[*p].lift(&part)?;
            for (&i, z) in parent.iter().zip(again) {
                back[i] += z;
            }
        }
        worst = worst.max(relative_residual(image.into_iter().zip(back)));
    }
    Ok((
        found
            .into_iter()
            .filter(|(_, block)| block.as_slice().iter().any(|z| *z != Complex::ZERO))
            .collect(),
        worst,
    ))
}
