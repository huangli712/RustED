//
// Project : RustED (风荷)
// File    : src/realtime/material.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the material of an evolution: the blocks its input is read into
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::basis::{FactorId, Sector, Space};
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::realtime::evolution::OperatorEvolution;
use crate::realtime::request::EvolutionOpts;

use crate::realtime::kernel::{LEFT, Layout, check_matrix};
use crate::realtime::lift::{Lift, read};
use crate::realtime::steps::{Step, Steps};

/// A tracked operator on the blocks of a layout.
pub(super) struct Bridged {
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
pub(super) struct Material<F> {
    /// The initial Hamiltonian, block by block.
    pub(super) h0: Vec<DenseMat>,

    /// The tracked operators.
    pub(super) operators: Vec<Bridged>,

    /// The steps.
    pub(super) steps: Steps<F>,
}

/// Refuse a width of step or an inverse temperature that cannot be.
pub(super) fn check_time(opts: &EvolutionOpts, nsteps: usize) -> Result<(), Error> {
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
    Ok(())
}

impl OperatorEvolution {
    /// The annihilation operators of the `modes` on the whole space.
    pub(super) fn operators(
        space: &Space,
        all: &Sector,
        modes: &[FactorId],
    ) -> Result<Vec<DenseMat>, Error> {
        modes
            .iter()
            .map(|mode| {
                Expr::new(Complex::ONE, vec![Elem::Annihilate(*mode)])
                    .assemble(space, all, all, 0.0)
            })
            .collect()
    }

    /// The material of an evolution from the matrices `h0` and `step(k)`
    /// on the union of the Fock blocks of the `layout`, the tracked
    /// `operators` on it as well: `OperatorEvolution::piecewise` on Fock
    /// blocks and the constructors of caller-defined matrices.
    pub(super) fn dense(
        h0: &DenseMat,
        operators: Vec<DenseMat>,
        nsteps: usize,
        mut step: impl FnMut(usize) -> Result<DenseMat, Error>,
        layout: &Layout,
    ) -> Result<Material<impl FnMut(usize) -> Result<Step, Error>>, Error> {
        let dim = layout.dim();
        check_matrix(h0, dim, "the initial Hamiltonian")?;
        if !layout.is_block_diagonal(h0) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the initial Hamiltonian must be block-diagonal on the blocks"
                    .to_owned(),
            ));
        }
        let first: Vec<DenseMat> = (0..layout.len()).map(|p| layout.block(h0, p, p)).collect();
        let tracked = operators
            .into_iter()
            .map(|c| {
                check_matrix(&c, dim, "a tracked operator")?;
                let pattern = layout.pattern(&c);
                let blocks = pattern
                    .iter()
                    .map(|&(p, q)| layout.block(&c, p, q))
                    .collect();
                Ok(Bridged {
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
        Ok(Material {
            h0: first,
            operators: tracked,
            steps,
        })
    }

    /// The material of an evolution read from the expressions `h0`,
    /// `h_steps` and the tracked `operators` between the blocks of the
    /// `layout`, one of them projected: every operator is a sparse
    /// matrix from each parent of the blocks to the `union` of them,
    /// read between the blocks through the `lift` and the restriction
    /// of the layout, and must keep the blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn projected(
        h0: &Expr,
        h_steps: &[Expr],
        operators: &[&Expr],
        space: &Space,
        union: &Sector,
        layout: &Layout,
        lift: &Lift<'_>,
        dt: f64,
    ) -> Result<Material<impl FnMut(usize) -> Result<Step, Error>>, Error> {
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
                let (found, left) = read(layout, lift, sparse, p, true)?;
                if left > LEFT {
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
                let (found, left) = read(layout, lift, &tables, q, false)?;
                if left > LEFT {
                    return Err(Error::InvalidInput(format!(
                        "OperatorEvolution: the tracked operator {k} leaves the blocks from the block {q}, the residual {left:e}"
                    )));
                }
                for (p, block) in found {
                    pattern.push((p, q));
                    blocks.push(block);
                }
            }
            tracked.push(Bridged {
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
        Ok(Material {
            h0,
            operators: tracked,
            steps,
        })
    }
}
