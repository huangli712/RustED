//
// Project : RustED (风荷)
// File    : src/realtime/evolution.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the evolution of the Heisenberg operators of a piecewise-
//           constant Hamiltonian, and the two-time functions it gives
//

use std::borrow::Cow;

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{FactorId, Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::sparse::Csr;

use crate::budget::DENSE_BUDGET;

use crate::budget::ensure;
use crate::dense::eigh;

use crate::realtime::history::{History, Stored, two_time};
use crate::realtime::kernel::{
    Carrier, LEFT, Layout, Lift, Propagator, Step, Steps, carried, check_finite, check_matrix,
    propagator, read,
};

/// The settings of an evolution.
#[derive(Clone, Copy, Debug)]
pub struct EvolutionOpts {
    /// The width `dt` of a step: the step `k` acts on `[k dt, (k+1) dt)`.
    pub dt: f64,

    /// The inverse temperature of the initial state.
    pub beta: f64,

    /// Budget of the evolution, in bytes: the two-time estimate
    /// `(nsteps + 1) sum D_to D_from 16 + 4 D_max^2 16` of the stored
    /// operators and the working matrices must fit it before the first
    /// step, the operators stored since then at every step, and the
    /// Hamiltonian and the propagator of every distinct step join the
    /// estimate as they are kept, before the propagator is built:
    /// `16 (dim^2 + sum_p d_p^2)` for a step that keeps the blocks,
    /// `32 sum_p d_p^2` for one that keeps projected blocks, `32 dim^2`
    /// for one that mixes them. The steps are not part of
    /// `OperatorEvolution::memory_bytes`.
    pub budget: usize,
}

impl EvolutionOpts {
    /// The settings of the time step `dt` and the inverse temperature
    /// `beta`, with the default budget of 2 GiB.
    pub fn new(dt: f64, beta: f64) -> EvolutionOpts {
        EvolutionOpts {
            dt,
            beta,
            budget: DENSE_BUDGET,
        }
    }
}

/// The operators an `OperatorEvolution` tracks.
#[derive(Debug)]
pub struct TrackSpec<'a, T> {
    /// The modes whose annihilation operators are tracked for the
    /// Green's functions.
    pub modes: &'a [FactorId],

    /// The observables tracked for `OperatorEvolution::expectation` and
    /// `OperatorEvolution::correlator`.
    pub observables: &'a [T],
}

impl<T> Clone for TrackSpec<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TrackSpec<'_, T> {}

impl<T> Default for TrackSpec<'static, T> {
    /// Nothing is tracked.
    fn default() -> TrackSpec<'static, T> {
        TrackSpec {
            modes: &[],
            observables: &[],
        }
    }
}

/// The piecewise-constant evolution `h_steps[k]` of the thermal state
/// of `h0`, step `k` acting on `[t_k, t_{k+1})` with `t_k = k dt`:
/// the tracked annihilation operators and observables in the Heisenberg
/// picture `A(t_n) = W_n^dag A W_n`, `W_n = U_{n-1} ... U_0`,
/// `U_k = exp(-i h_steps[k] dt)`, stored at every `t_n` as the
/// rectangular blocks between connected pairs of the blocks of the
/// initial state, in the eigenbasis of `h0`.
#[derive(Clone, Debug)]
pub struct OperatorEvolution {
    /// The time step.
    dt: f64,

    /// Number of steps.
    nsteps: usize,

    /// The blocks of the initial state.
    layout: Layout,

    /// The smallest eigenvalue the weights are shifted by.
    emin: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The inverse temperature of the initial state.
    beta: f64,

    /// The eigenvalues of the blocks of `h0` shifted by `emin`, per
    /// block.
    shifted: Vec<Vec<f64>>,

    /// The Boltzmann weights of the eigenstates of `h0`, per block.
    weights: Vec<Vec<f64>>,

    /// The tracked annihilation operators.
    modes: Vec<FactorId>,

    /// Whether a step Hamiltonian mixes the blocks, never on a
    /// single block.
    mixed: bool,

    /// Whether the operators were propagated directly,
    /// `A_{n+1} = U^dag A_n U`, on a single block-diagonal step.
    direct_path: bool,

    /// The connected pairs of blocks `(rows block, cols block)`.
    pairs: Vec<(usize, usize)>,

    /// `history[op][n][pair]`: the tracked operator `op` at `t_n`
    /// between the blocks of the pair, in the eigenbasis of `h0`;
    /// `None` where it vanishes. The first `modes.len()` operators
    /// are the tracked annihilation operators, the rest the
    /// observables.
    history: Stored,

    /// Bytes of the stored blocks.
    bytes: usize,
}

/// A tracked operator on the blocks of a layout.
struct Bridged {
    /// The pairs of blocks `(p, q)` it bridges.
    pattern: Vec<(usize, usize)>,

    /// Its block of each pair at time zero, in the order of the pattern.
    blocks: Vec<Matrix>,

    /// Its matrix on the union of the blocks, for the steps that mix
    /// them; `None` once a block is projected.
    whole: Option<Matrix>,
}

/// What an evolution runs on, read from its inputs: the blocks of the
/// initial Hamiltonian, the tracked operators on the blocks and the
/// steps.
struct Material<F> {
    /// The initial Hamiltonian, block by block.
    h0: Vec<Matrix>,

    /// The tracked operators.
    operators: Vec<Bridged>,

    /// The steps.
    steps: Steps<F>,
}

/// Refuse a width of step or an inverse temperature that cannot be.
fn check_time(opts: &EvolutionOpts, nsteps: usize) -> Result<(), Error> {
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
    /// The quench from the thermal state of `h0` to the constant `h1`
    /// for `nt` steps: `OperatorEvolution::piecewise` with `nt` repetitions of
    /// `h1`.
    ///
    /// # Errors
    /// Returns the errors of `OperatorEvolution::piecewise`.
    pub fn quench(
        h0: &Expr,
        h1: &Expr,
        nt: usize,
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let steps: Vec<Expr> = std::iter::repeat_n(h1.clone(), nt).collect();
        Self::piecewise(h0, &steps, space, blocks, tracked, opts)
    }

    /// The piecewise-constant evolution of the thermal state of `h0` on
    /// the `blocks` of `space`: the step `k` Hamiltonian `h_steps[k]`
    /// is evaluated at `t_k = k dt` and acts on `[t_k, t_{k+1})`; the
    /// initial state is thermal at the inverse temperature `beta` of
    /// `opts`. The modes of `tracked` are tracked for the Green's
    /// functions, its observables (evaluated at `t = 0`) for
    /// `OperatorEvolution::expectation`. Identical steps share their
    /// propagator; the steps are assembled one at a time and only the
    /// distinct ones are kept. While every step so far is block-diagonal
    /// the
    /// operators are built block by block from the cumulative
    /// propagator taken to the eigenbasis of `h0`; once a step mixes
    /// the blocks the propagation turns dense. With a single
    /// block-diagonal step the operators are propagated directly, in
    /// the eigenbasis of `h0`, `A_{n+1} = U^dag A_n U`.
    ///
    /// The `blocks` are Fock sectors or the projected blocks of
    /// `build_blocks`, whose parents are disjoint: the evolution runs on
    /// the union of the parents, the whole space or the sectors kept,
    /// and the thermal state is the one of the blocks given. With Fock
    /// blocks alone the operators are matrices on the union, and a step
    /// that mixes the blocks turns the propagation dense. Once a block
    /// is projected every operator is read between the blocks one basis
    /// vector at a time, and `h0`, every step and every tracked operator
    /// must keep the blocks: one whose image leaves them, by more than
    /// `1e-10` of one and its largest element, is refused.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `h0` is not block-diagonal
    /// on the blocks, `dt` or `beta` is not valid, the parents of the
    /// blocks overlap, an operator leaves the blocks or a step mixes
    /// projected blocks, `Error::CapacityExceeded` when the stored
    /// operators or the distinct steps exceed the budget, and the errors
    /// of `Expr::assemble`, `Expr::transitions` and `eigh`.
    pub fn piecewise(
        h0: &Expr,
        h_steps: &[Expr],
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        Self::strided(h0, h_steps, space, blocks, tracked, opts, 1)
    }

    /// `OperatorEvolution::piecewise` storing the operators every
    /// `stride` steps alone, a step of the evolution being `stride`
    /// steps of the kernel: the evolution returned has the step
    /// `stride dt` and `h_steps.len() / stride` steps, the operators
    /// at the times stored being those of any evolution to that time.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for no stride or for steps that are
    /// not a whole number of strides, and the errors of
    /// `OperatorEvolution::piecewise`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn strided(
        h0: &Expr,
        h_steps: &[Expr],
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &EvolutionOpts,
        stride: usize,
    ) -> Result<OperatorEvolution, Error> {
        check_time(opts, h_steps.len())?;
        if stride == 0 || !h_steps.len().is_multiple_of(stride) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the steps must be a whole number of strides".to_owned(),
            ));
        }
        let layout = Layout::on(blocks)?;
        let union = layout.sector();
        let modes: Vec<Expr> = tracked
            .modes
            .iter()
            .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]))
            .collect();
        let operators: Vec<&Expr> = modes.iter().chain(tracked.observables).collect();
        // the materials of the two readings hold steps of different types
        if layout.fock() {
            // the matrices on the union of the blocks, an operator leaving
            // the union refused
            let on = |expr: &Expr, time: f64, what: &str| -> Result<Matrix, Error> {
                expr
                    .transitions(space, &union, &union, time)
                    .map_err(|found| match found {
                        Error::InvalidInput(message) => Error::InvalidInput(format!(
                            "OperatorEvolution: {what} maps a state of the blocks outside them: {message}"
                        )),
                        other => other,
                    })?;
                expr.assemble(space, &union, &union, time)
            };
            let first = on(h0, 0.0, "the initial Hamiltonian")?;
            let operators: Vec<Matrix> = operators
                .iter()
                .map(|expr| on(expr, 0.0, "a tracked operator"))
                .collect::<Result<_, Error>>()?;
            let material = Self::dense(
                &first,
                operators,
                h_steps.len(),
                |k| on(&h_steps[k], k as f64 * opts.dt, "a step Hamiltonian"),
                &layout,
            )?;
            Self::evolve(&layout, material, tracked.modes, opts, true, stride)
        } else {
            let lift = Lift::new(space, &layout)?;
            let material = Self::projected(
                h0, h_steps, &operators, space, &union, &layout, &lift, opts.dt,
            )?;
            Self::evolve(&layout, material, tracked.modes, opts, true, stride)
        }
    }

    /// `OperatorEvolution::piecewise` with caller-defined matrices: `h0`,
    /// `h_steps` and the observables of `tracked` are matrices on the
    /// whole Fock space of `space` (a single block without conserved
    /// quantum numbers, so they may mix particle numbers and spin
    /// projections). The Hamiltonians must be Hermitian, the
    /// observables are arbitrary finite matrices.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a matrix of the wrong shape or
    /// with a non-finite element or `dt` or `beta` not valid,
    /// `Error::CapacityExceeded` when the stored operators or the distinct
    /// steps exceed the budget, and the errors of `Expr::assemble` and `eigh`.
    pub fn piecewise_matrices(
        h0: &Matrix,
        h_steps: &[Matrix],
        space: &Space,
        tracked: TrackSpec<Matrix>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let step = |k: usize| Ok(h_steps[k].clone());
        Self::matrices(h0, h_steps.len(), step, space, tracked, opts)
    }

    /// Build the evolution of `OperatorEvolution::piecewise_matrices` from the
    /// `nsteps` step Hamiltonians `step(k)`.
    fn matrices(
        h0: &Matrix,
        nsteps: usize,
        step: impl FnMut(usize) -> Result<Matrix, Error>,
        space: &Space,
        tracked: TrackSpec<Matrix>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        check_time(opts, nsteps)?;
        let all = Sector::new(space, &[])?;
        let layout = Layout::new(std::slice::from_ref(&BlockBasis::Fock(all.clone())), space)?;
        let mut operators = Self::operators(space, &all, tracked.modes)?;
        operators.extend(tracked.observables.iter().cloned());
        // the steps enter one at a time: only the distinct ones stay
        let material = Self::dense(h0, operators, nsteps, step, &layout)?;
        Self::evolve(&layout, material, tracked.modes, opts, true, 1)
    }

    /// `OperatorEvolution::piecewise_matrices` for a quench: `nt` repetitions of
    /// the step Hamiltonian `h1`.
    ///
    /// # Errors
    /// Returns the errors of `OperatorEvolution::piecewise_matrices`.
    pub fn quench_matrices(
        h0: &Matrix,
        h1: &Matrix,
        nt: usize,
        space: &Space,
        tracked: TrackSpec<Matrix>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let step = |_| Ok(h1.clone());
        Self::matrices(h0, nt, step, space, tracked, opts)
    }

    /// The annihilation operators of the `modes` on the whole space.
    fn operators(space: &Space, all: &Sector, modes: &[FactorId]) -> Result<Vec<Matrix>, Error> {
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
    fn dense(
        h0: &Matrix,
        operators: Vec<Matrix>,
        nsteps: usize,
        mut step: impl FnMut(usize) -> Result<Matrix, Error>,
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
        let first: Vec<Matrix> = (0..layout.len()).map(|p| layout.block(h0, p, p)).collect();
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
    fn projected(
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
                    expr
                        .transitions(space, sector, union, time)
                        .map_err(|found| match found {
                            Error::InvalidInput(message) => Error::InvalidInput(format!(
                                "OperatorEvolution: {what} maps a state of the blocks outside them: {message}"
                            )),
                            other => other,
                        })?
                        .to_csr(dim, sector.len())
                })
                .collect()
        };
        // the diagonal blocks of an operator that must keep every block
        let kept = move |sparse: &[Csr], what: &str| -> Result<Vec<Matrix>, Error> {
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
                        .map_or_else(|| Matrix::zeros(size), |(_, block)| block),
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

    /// Build the evolution of the `material` on the `layout`: `direct`
    /// enables the direct propagation of the operators on a single
    /// distinct block-diagonal step, and the operators are stored every
    /// `stride` steps, a step of the evolution being `stride` steps of
    /// the kernel.
    fn evolve<F>(
        layout: &Layout,
        material: Material<F>,
        modes: &[FactorId],
        opts: &EvolutionOpts,
        direct: bool,
        stride: usize,
    ) -> Result<OperatorEvolution, Error>
    where
        F: FnMut(usize) -> Result<Step, Error>,
    {
        let Material {
            h0,
            operators,
            steps,
        } = material;
        let Steps { nsteps, mut step } = steps;
        // the operators are stored every `stride` steps
        let stored = nsteps / stride;
        let dt = opts.dt;
        let beta = opts.beta;
        for block in &h0 {
            check_finite(block, "a block of the initial Hamiltonian")?;
        }
        for operator in &operators {
            for block in &operator.blocks {
                check_finite(block, "a block of a tracked operator")?;
            }
        }

        let mut basis = Vec::with_capacity(layout.len());
        let mut evals: Vec<Vec<f64>> = Vec::with_capacity(layout.len());
        for block in &h0 {
            let (e, v) = eigh(block)?;
            evals.push(e);
            basis.push(v);
        }
        let emin = evals
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let weights: Vec<Vec<f64>> = evals
            .iter()
            .map(|e| e.iter().map(|&x| (-beta * (x - emin)).exp()).collect())
            .collect();
        let z_shift: f64 = weights.iter().flatten().sum();
        // the shifted eigenvalues stay for the mixed branches
        let shifted: Vec<Vec<f64>> = evals
            .iter()
            .map(|e| e.iter().map(|x| x - emin).collect())
            .collect();

        let patterns: Vec<Vec<(usize, usize)>> =
            operators.iter().map(|c| c.pattern.clone()).collect();
        // The evolution is billed before a step is taken by the two-time
        // estimate: the rectangular blocks the operators bridge at time
        // zero, stored again at every step while the steps keep the
        // block structure, and the working matrices. The Hamiltonian
        // and the propagator of a distinct step join the estimate before
        // the propagator is built.
        let bridged: Vec<(usize, usize)> = patterns
            .iter()
            .flatten()
            .map(|&(p, q)| (layout.block_dim(p), layout.block_dim(q)))
            .collect();
        let estimate = two_time(&bridged, stored);
        ensure(estimate, opts.budget)?;
        let mut held = 0usize;
        let mut distinct: Vec<(Step, Propagator)> = Vec::new();
        let mut which = Vec::with_capacity(nsteps);
        for n in 0..nsteps {
            // the step is dropped unless it is a new one
            let found = step(n)?;
            match &found {
                Step::Kept { blocks, .. } => {
                    for block in blocks {
                        check_finite(block, "a block of a step Hamiltonian")?;
                    }
                }
                Step::Mixing(whole) => check_finite(whole, "a step Hamiltonian")?,
            }
            let k = match distinct.iter().position(|(kept, _)| kept.same(&found)) {
                Some(k) => k,
                None => {
                    held = held.saturating_add(found.bytes(layout));
                    ensure(estimate.saturating_add(held), opts.budget)?;
                    let u = propagator(&found, dt)?;
                    distinct.push((found, u));
                    distinct.len() - 1
                }
            };
            which.push(k);
        }
        let mixed = distinct
            .iter()
            .any(|(_, step)| matches!(step, Propagator::Dense(_)));

        // what the steps keep is taken from the budget of the history
        let mut history = History::new(operators.len(), stored, opts.budget.saturating_sub(held));
        // the blocks of the single block-diagonal propagator of a direct
        // evolution
        let single = match distinct.as_slice() {
            [(_, Propagator::Blocks(blocks))] => Some(blocks),
            _ => None,
        };
        let direct_path = direct && single.is_some();
        if let Some(u) = single.filter(|_| direct) {
            // in the eigenbasis of the initial Hamiltonian, block by
            // block: `A_{n+1} = U^dag A_n U` with `U_p = V_p^dag U_p V_p`
            let rotated: Vec<Matrix> = basis
                .iter()
                .zip(u)
                .map(|(v, u)| v.adjoint().matmul(u).matmul(v))
                .collect();
            let mut current: Vec<Vec<Matrix>> = operators
                .iter()
                .zip(&patterns)
                .map(|(c, pattern)| {
                    pattern
                        .iter()
                        .zip(&c.blocks)
                        .map(|(&(p, q), block)| basis[p].adjoint().matmul(block).matmul(&basis[q]))
                        .collect()
                })
                .collect();
            for n in 0..=nsteps {
                if n % stride == 0 {
                    for (op, blocks) in current.iter().enumerate() {
                        for (&(p, q), part) in patterns[op].iter().zip(blocks) {
                            history.store(op, n / stride, p, q, part.clone())?;
                        }
                    }
                }
                if n < nsteps {
                    for (blocks, pattern) in current.iter_mut().zip(&patterns) {
                        for (&(p, q), part) in pattern.iter().zip(blocks) {
                            *part = rotated[p].adjoint().matmul(part).matmul(&rotated[q]);
                        }
                    }
                }
            }
        } else {
            let mut carrier = Carrier::Diagonal(basis);
            for n in 0..=nsteps {
                if n % stride == 0 {
                    match &carrier {
                        Carrier::Diagonal(x) => {
                            for (op, c) in operators.iter().enumerate() {
                                history.push_blocks(op, n / stride, &c.pattern, &c.blocks, x)?;
                            }
                        }
                        Carrier::Dense(x) => {
                            // a step mixes Fock blocks alone, whose tracked
                            // operators are matrices on the union
                            let xd = x.adjoint();
                            for (op, c) in operators.iter().enumerate() {
                                let whole = c
                                    .whole
                                    .as_ref()
                                    .expect("the matrix of a tracked operator on the union");
                                history.push_dense(
                                    op,
                                    n / stride,
                                    &xd.matmul(whole).matmul(x),
                                    layout,
                                )?;
                            }
                        }
                    }
                }
                if n < nsteps {
                    carrier = carried(&carrier, &distinct[which[n]].1, layout);
                }
            }
        }
        let (pairs, found, bytes) = history.finish();
        Ok(OperatorEvolution {
            dt: dt * stride as f64,
            nsteps: stored,
            layout: layout.clone(),
            emin,
            z_shift,
            beta,
            shifted,
            weights,
            modes: modes.to_vec(),
            mixed,
            direct_path,
            pairs,
            history: found,
            bytes,
        })
    }

    /// The time step.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Number of steps; the times are `t_n = n dt` for `n <= nsteps`.
    pub fn nsteps(&self) -> usize {
        self.nsteps
    }

    /// The smallest eigenvalue of the initial Hamiltonian.
    pub fn energy_min(&self) -> f64 {
        self.emin
    }

    /// `Z_shift`, the sum of the Boltzmann weights of the initial state.
    pub fn shifted_partition_function(&self) -> f64 {
        self.z_shift
    }

    /// The inverse temperature of the initial state.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// The tracked annihilation operators.
    pub fn modes(&self) -> &[FactorId] {
        &self.modes
    }

    /// The block `p` of the initial state: the blocks are in the order
    /// the pairs of the history and of the Green's functions name them.
    pub fn block(&self, p: usize) -> &BlockBasis {
        &self.layout.blocks[p]
    }

    /// Number of the blocks of the initial state.
    pub fn n_blocks(&self) -> usize {
        self.layout.len()
    }

    /// Number of the tracked observables, the indices of
    /// `OperatorEvolution::expectation`.
    pub fn n_observables(&self) -> usize {
        self.history.len() - self.modes.len()
    }

    /// Bytes of the stored Heisenberg operators:
    /// `16 * sum over the stored blocks of rows * columns`.
    pub fn history_bytes(&self) -> usize {
        self.bytes
    }

    /// Bytes of the working matrices of the construction:
    /// `16 * 4 * dim^2` once a step Hamiltonian mixes the blocks;
    /// `16 * (sum_p d_p^2 + 3 * d_max^2)` when the operators are
    /// propagated directly (`A_n`, `A_{n+1}`, the step propagator and
    /// one product per block); otherwise
    /// `16 * (2 * sum_p d_p^2 + 4 * d_max^2)`: the cumulative and the
    /// step propagator block by block, and at most four matrices of the
    /// largest block `d_max` per product.
    pub fn workspace_bytes(&self) -> usize {
        let unit = size_of::<Complex>();
        if self.mixed {
            return 4 * self.layout.dim() * self.layout.dim() * unit;
        }
        let squares: usize = (0..self.layout.len())
            .map(|p| self.layout.block_dim(p).pow(2))
            .sum();
        let dmax = (0..self.layout.len())
            .map(|p| self.layout.block_dim(p))
            .max()
            .unwrap_or(0);
        let (carriers, temporaries) = if self.direct_path { (1, 3) } else { (2, 4) };
        (carriers * squares + temporaries * dmax * dmax) * unit
    }

    /// Bytes of the stored Heisenberg operators plus the working
    /// matrices of the construction.
    pub fn memory_bytes(&self) -> usize {
        self.bytes + self.workspace_bytes()
    }

    /// The stored blocks of the tracked operator `op` at `t_n`.
    fn blocks(&self, op: usize, n: usize) -> Result<&[Option<Matrix>], Error> {
        if op >= self.history.len() {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: there is no operator {op}"
            )));
        }
        if n > self.nsteps {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: the time index {n} is beyond the {} steps",
                self.nsteps
            )));
        }
        Ok(&self.history[op][n])
    }

    /// `sum over the pairs of sum_ij w_ij x_ij conj(y_ij)`, the weight
    /// of the row block or of the column block.
    fn contract(&self, x: &[Option<Matrix>], y: &[Option<Matrix>], column: bool) -> Complex {
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(x), Some(y)) = (&x[k], &y[k]) {
                for (i, &wi) in self.weights[p].iter().enumerate() {
                    for (j, &wj) in self.weights[q].iter().enumerate() {
                        let z = x.get(i, j) * y.get(i, j).conj();
                        acc += z.scale(if column { wj } else { wi });
                    }
                }
            }
        }
        acc
    }

    /// The imaginary time `tau` of the mixed branches, in `[0, beta]`.
    fn check_tau(&self, tau: f64) -> Result<(), Error> {
        if !tau.is_finite() || tau < 0.0 || tau > self.beta {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: tau must lie in [0, beta] = [0, {}], got {tau}",
                self.beta
            )));
        }
        Ok(())
    }

    /// `sum over the pairs of sum_ij x_ij conj(y_ij)` weighted by
    /// `e^{-(beta - tau) e}` on the rows and `e^{-tau e}` on the
    /// columns, the other way round for `transpose`: the kernel of the
    /// mixed branches, `c(t_n)` on the rows and `c^dag` at `t = 0` on
    /// the columns.
    fn mixed(
        &self,
        x: &[Option<Matrix>],
        y: &[Option<Matrix>],
        tau: f64,
        transpose: bool,
    ) -> Complex {
        let weight = |s: f64| -> Vec<Vec<f64>> {
            self.shifted
                .iter()
                .map(|e| e.iter().map(|&e| (-s * e).exp()).collect())
                .collect()
        };
        let (late, early) = (weight(self.beta - tau), weight(tau));
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(x), Some(y)) = (&x[k], &y[k]) {
                let (rows, cols) = if transpose {
                    (&early[p], &late[q])
                } else {
                    (&late[p], &early[q])
                };
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &col) in cols.iter().enumerate() {
                        acc += (x.get(i, j) * y.get(i, j).conj()).scale(row * col);
                    }
                }
            }
        }
        acc
    }

    /// `Tr[rho0 A_1 ... A_m]` of the tracked operators `chain`, each
    /// `(operator, time, dagger)` in the order of the product: the
    /// stored operator at `t_n`, its adjoint for `dagger`. The blocks of
    /// the operators are multiplied along the chains of blocks and
    /// traced, with the weights of the block they return to, over the
    /// chains that close.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty chain, an operator or
    /// a time out of range.
    pub(crate) fn chain(&self, chain: &[(usize, usize, bool)]) -> Result<Complex, Error> {
        if chain.is_empty() {
            return Err(Error::InvalidInput(
                "OperatorEvolution::chain: no operator".to_owned(),
            ));
        }
        // the open chains `(first block, last block, product)`
        let mut open: Vec<(usize, usize, Matrix)> = Vec::new();
        for (position, &(op, n, dagger)) in chain.iter().enumerate() {
            let blocks = self.blocks(op, n)?;
            let mut next: Vec<(usize, usize, Matrix)> = Vec::new();
            for (k, &(p, q)) in self.pairs.iter().enumerate() {
                let Some(block) = &blocks[k] else {
                    continue;
                };
                // the adjoint of a block takes the pair `(q, p)`
                let (rows, cols, part): (usize, usize, Cow<Matrix>) = if dagger {
                    (q, p, Cow::Owned(block.adjoint()))
                } else {
                    (p, q, Cow::Borrowed(block))
                };
                if position == 0 {
                    next.push((rows, cols, part.into_owned()));
                    continue;
                }
                for (first, last, product) in &open {
                    if *last == rows {
                        next.push((*first, cols, product.matmul(&part)));
                    }
                }
            }
            open = next;
        }
        let mut acc = Complex::ZERO;
        for (first, last, product) in &open {
            if first == last {
                for (i, &w) in self.weights[*first].iter().enumerate() {
                    acc += product.get(i, i).scale(w);
                }
            }
        }
        Ok(acc * Complex::from(1.0 / self.z_shift))
    }

    /// The position of the tracked `mode`.
    fn mode_index(&self, mode: FactorId) -> Result<usize, Error> {
        self.modes.iter().position(|&m| m == mode).ok_or_else(|| {
            Error::InvalidInput(format!(
                "OperatorEvolution: the mode {} is not tracked",
                mode.index()
            ))
        })
    }

    /// `G^>(t_n, t_np) = -i Tr[rho0 A(t_n) A^dag(t_np)]` of the tracked
    /// `mode`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_gtr(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.contract(self.blocks(k, n)?, self.blocks(k, np)?, false);
        Ok(value * Complex::new(0.0, -1.0 / self.z_shift))
    }

    /// `G^<(t_n, t_np) = +i Tr[rho0 A^dag(t_np) A(t_n)]` of the tracked
    /// `mode`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_les(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.contract(self.blocks(k, n)?, self.blocks(k, np)?, true);
        Ok(value * Complex::new(0.0, 1.0 / self.z_shift))
    }

    /// `G^R(t_n, t_np) = -i Tr[rho0 {A(t_n), A^dag(t_np)}]` of the
    /// tracked `mode` for `np <= n`, the `t^+` convention at equal
    /// times, and `0` for `np > n`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_ret(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        self.blocks(k, n)?;
        self.blocks(k, np)?;
        if np > n {
            return Ok(Complex::ZERO);
        }
        Ok(self.greens_gtr(mode, n, np)? - self.greens_les(mode, n, np)?)
    }

    /// `G^{t tau}(t_n, tau) = -(1 / Z) Tr[e^{-(beta - tau) H0} c(t_n)
    /// e^{-tau H0} c^dag]` of the tracked `mode`: the real-time branch
    /// `c(t_n)` under the evolution, the imaginary-time one under the
    /// initial Hamiltonian `H0`. Their weights come from the stored
    /// eigenvalues, not from the Boltzmann weights, which may have
    /// underflowed.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked, a
    /// time index beyond the steps or `tau` outside `[0, beta]`.
    pub fn greens_mixed(&self, mode: FactorId, n: usize, tau: f64) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        self.check_tau(tau)?;
        let value = self.mixed(self.blocks(k, n)?, self.blocks(k, 0)?, tau, false);
        Ok(value.scale(-1.0 / self.z_shift))
    }

    /// `G^{tau t}(tau, t_n) = +(1 / Z) Tr[e^{-(beta - tau) H0} c^dag
    /// e^{-tau H0} c(t_n)]` of the tracked `mode`.
    ///
    /// # Errors
    /// Returns the errors of `OperatorEvolution::greens_mixed`.
    pub fn greens_mixed_transpose(
        &self,
        mode: FactorId,
        n: usize,
        tau: f64,
    ) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        self.check_tau(tau)?;
        let value = self.mixed(self.blocks(k, n)?, self.blocks(k, 0)?, tau, true);
        Ok(value.scale(1.0 / self.z_shift))
    }

    /// `<A(t_n)> = Tr[rho0 W_n^dag A W_n]` at `t_n = n dt` of the
    /// observable `index`, an arbitrary finite matrix that need not be
    /// Hermitian.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when there is no such observable
    /// or the time index is beyond the steps.
    pub fn expectation(&self, index: usize, n: usize) -> Result<Complex, Error> {
        let op = self
            .modes
            .len()
            .checked_add(index)
            .filter(|op| *op < self.history.len())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "OperatorEvolution::expectation: there is no observable {index}"
                ))
            })?;
        let blocks = self.blocks(op, n)?;
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(block), true) = (&blocks[k], p == q) {
                for (i, &w) in self.weights[p].iter().enumerate() {
                    acc += block.get(i, i).scale(w);
                }
            }
        }
        Ok(acc * Complex::from(1.0 / self.z_shift))
    }

    /// `<X_1(t_{n_1}) ... X_m(t_{n_m})>` over the initial state, the
    /// observables of `chain` in the order of the product: each
    /// `(observable, time, dagger)` names a tracked observable by the
    /// index it has in `OperatorEvolution::expectation`, at the time
    /// `t_n`, taken as its adjoint for `dagger`. A two-time correlator is
    /// a chain of two, as `<X_1(t_n) X_2(t_np)>`; the Green's functions of
    /// the modes are `OperatorEvolution::greens_gtr` and the others.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty chain, an observable or
    /// a time out of range.
    pub fn correlator(&self, chain: &[(usize, usize, bool)]) -> Result<Complex, Error> {
        if chain.is_empty() {
            return Err(Error::InvalidInput(
                "OperatorEvolution::correlator: no observable".to_owned(),
            ));
        }
        let first = self.modes.len();
        let ops = chain
            .iter()
            .map(|&(index, n, dagger)| {
                let op = first
                    .checked_add(index)
                    .filter(|op| *op < self.history.len());
                op.map(|op| (op, n, dagger)).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "OperatorEvolution::correlator: there is no observable {index}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.chain(&ops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    use crate::basis::{Charge, Factor, Spin};
    use crate::blocks::Projection;
    use crate::greens::LehmannOpts;
    use crate::ops::Term;
    use crate::symmetry::{SymmetryMethod, Translation, build_blocks};

    use crate::greens::lehmann_single;

    use crate::testing::{
        fock_blocks, hermitian, hubbard, hubbard_ring, ring_symmetries, thermal, whole,
    };

    use super::super::history::history;

    /// A space of `n` fermionic modes.
    fn fermions(n: usize) -> Space {
        Space::new(
            (0..n)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }

    /// Three fermionic modes.
    fn space() -> Space {
        fermions(3)
    }

    /// A random complex `n x n` matrix with entries in the unit square.
    fn matrix(n: usize, rng: &mut Xorshift64) -> Matrix {
        let mut a = Matrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                a.set(
                    i,
                    j,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
            }
        }
        a
    }

    /// The Frobenius norm of the commutator `[a, b]`.
    fn commutator(a: &Matrix, b: &Matrix) -> f64 {
        let c = a.matmul(b).sub(&b.matmul(a));
        c.raw().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
    }

    /// `exp(-i h dt)` and its spectrum of the Hermitian `h`.
    fn propagate(h: &Matrix, dt: f64) -> (Matrix, Vec<f64>, Matrix) {
        let (evals, evecs) = eigh(h).expect("eigh");
        let mut phase = Matrix::zeros(h.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        let u = evecs.matmul(&phase).matmul(&evecs.adjoint());
        (u, evals, evecs)
    }

    /// The thermal density matrix of the Hermitian `h0`.
    fn density(h0: &Matrix, beta: f64) -> Matrix {
        let (_, evals, evecs) = propagate(h0, 0.0);
        let emin = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mut rho = Matrix::zeros(h0.nrows());
        for (k, &w) in weights.iter().enumerate() {
            rho.set(k, k, Complex::from(w / z));
        }
        evecs.matmul(&rho).matmul(&evecs.adjoint())
    }

    /// The annihilation operator of the `mode` on the whole space.
    fn annihilate(space: &Space, mode: FactorId) -> Matrix {
        let all = Sector::new(space, &[]).expect("sector");
        Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)])
            .assemble(space, &all, &all, 0.0)
            .expect("c")
    }

    /// Blocks listed twice cover the space between them, but they
    /// overlap: the layout must refuse them instead of counting their
    /// states twice.
    #[test]
    fn blocks_listed_twice_are_rejected() {
        let space = space();
        let block = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let layout = Layout::new(&[block.clone(), block], &space);
        assert!(
            matches!(layout, Err(Error::InvalidInput(_))),
            "a block listed twice was accepted"
        );
    }

    /// Non-commuting random steps on the whole space agree with the
    /// dense matrix products `W_n = U_{n-1} ... U_0`, the observables
    /// with `Tr[rho0 W_n^dag A W_n]`, and the memory follows the
    /// formula of the plan.
    #[test]
    fn noncommuting_steps_match_the_dense_reference() {
        let space = space();
        let mut rng = Xorshift64::new(20261203);
        let h0 = hermitian(8, false, &mut rng);
        let steps = vec![
            hermitian(8, false, &mut rng),
            hermitian(8, false, &mut rng),
            hermitian(8, false, &mut rng),
        ];
        assert!(commutator(&h0, &steps[0]) > 1e-3);
        assert!(commutator(&steps[0], &steps[1]) > 1e-3);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let observable = matrix(8, &mut rng);
        let (dt, beta) = (0.13, 3.0);
        let tracked = TrackSpec {
            modes: &modes,
            observables: std::slice::from_ref(&observable),
        };
        let evo = OperatorEvolution::piecewise_matrices(
            &h0,
            &steps,
            &space,
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");

        let mut w = Matrix::identity(8);
        let mut cumulative = vec![w.clone()];
        for h in &steps {
            w = propagate(h, dt).0.matmul(&w);
            cumulative.push(w.clone());
        }
        let rho = density(&h0, beta);
        for mode in modes {
            let c = annihilate(&space, mode);
            let a: Vec<Matrix> = cumulative
                .iter()
                .map(|w| w.adjoint().matmul(&c).matmul(w))
                .collect();
            for n in 0..=3 {
                for np in 0..=3 {
                    let g = rho.matmul(&a[n]).matmul(&a[np].adjoint()).trace()
                        * Complex::new(0.0, -1.0);
                    let l =
                        rho.matmul(&a[np].adjoint()).matmul(&a[n]).trace() * Complex::new(0.0, 1.0);
                    let r = if np <= n { g - l } else { Complex::ZERO };
                    let gap = (evo.greens_gtr(mode, n, np).expect("gtr") - g).abs();
                    assert!(gap < 1e-13, "G^>({n}, {np}): {gap:.3e}");
                    let gap = (evo.greens_les(mode, n, np).expect("les") - l).abs();
                    assert!(gap < 1e-13, "G^<({n}, {np}): {gap:.3e}");
                    let gap = (evo.greens_ret(mode, n, np).expect("ret") - r).abs();
                    assert!(gap < 1e-13, "G^R({n}, {np}): {gap:.3e}");
                }
                let gap = (evo.greens_ret(mode, n, n).expect("ret") + Complex::new(0.0, 1.0)).abs();
                assert!(gap < 1e-13, "G^R({n}, {n}): {gap:.3e}");
            }
        }
        for (n, w) in cumulative.iter().enumerate() {
            let b = w.adjoint().matmul(&observable).matmul(w);
            let expected = rho.matmul(&b).trace();
            let gap = (evo.expectation(0, n).expect("observable") - expected).abs();
            assert!(gap < 1e-13, "observable at {n}: {gap:.3e}");
        }
        assert_eq!(evo.history_bytes(), 3 * 4 * 64 * size_of::<Complex>());
        assert_eq!(
            evo.memory_bytes(),
            evo.history_bytes() + 6 * 64 * size_of::<Complex>()
        );
        assert_eq!((evo.nsteps(), evo.dt()), (3, dt));
    }

    /// The correlators of the tracked observables are the dense products
    /// `Tr[rho0 X_1(t) ... X_m(t')]`, the adjoint of an operator marked
    /// `dagger`, on non-commuting random steps; an empty chain, an
    /// observable or a time out of range are refused.
    #[test]
    fn correlators_match_the_dense_reference() {
        let space = space();
        let mut rng = Xorshift64::new(20261222);
        let h0 = hermitian(8, false, &mut rng);
        let steps = vec![hermitian(8, false, &mut rng), hermitian(8, false, &mut rng)];
        let modes = [FactorId::new(0)];
        let observables = [matrix(8, &mut rng), matrix(8, &mut rng)];
        let (dt, beta) = (0.13, 3.0);
        let tracked = TrackSpec {
            modes: &modes,
            observables: &observables,
        };
        let evo = OperatorEvolution::piecewise_matrices(
            &h0,
            &steps,
            &space,
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let mut w = Matrix::identity(8);
        let mut cumulative = vec![w.clone()];
        for h in &steps {
            w = propagate(h, dt).0.matmul(&w);
            cumulative.push(w.clone());
        }
        let rho = density(&h0, beta);
        // `X(t_n) = W_n^dag X W_n`
        let at = |x: &Matrix, n: usize| cumulative[n].adjoint().matmul(x).matmul(&cumulative[n]);
        for n in 0..=2 {
            for np in 0..=2 {
                let found = evo
                    .correlator(&[(0, n, false), (1, np, false)])
                    .expect("<X_0 X_1>");
                let expected = rho
                    .matmul(&at(&observables[0], n))
                    .matmul(&at(&observables[1], np))
                    .trace();
                let gap = (found - expected).abs();
                assert!(gap < 1e-13, "<X_0({n}) X_1({np})>: {gap:.3e}");
                let found = evo
                    .correlator(&[(0, n, true), (1, np, true)])
                    .expect("<X_0^dag X_1^dag>");
                let expected = rho
                    .matmul(&at(&observables[0], n).adjoint())
                    .matmul(&at(&observables[1], np).adjoint())
                    .trace();
                let gap = (found - expected).abs();
                assert!(gap < 1e-13, "<X_0^dag({n}) X_1^dag({np})>: {gap:.3e}");
            }
        }
        let found = evo
            .correlator(&[(0, 2, false), (1, 0, true), (0, 1, false)])
            .expect("three operators");
        let expected = rho
            .matmul(&at(&observables[0], 2))
            .matmul(&at(&observables[1], 0).adjoint())
            .matmul(&at(&observables[0], 1))
            .trace();
        let gap = (found - expected).abs();
        assert!(gap < 1e-13, "three operators: {gap:.3e}");
        assert!(matches!(evo.correlator(&[]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            evo.correlator(&[(2, 0, false)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            evo.correlator(&[(0, 3, false)]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A quench to the initial Hamiltonian is the equilibrium Lehmann
    /// representation: `|Delta|^2 <= 1e-18` for every pair of times,
    /// and a conserved observable stays constant.
    #[test]
    fn no_quench_is_the_lehmann_representation() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let (dt, beta, nt) = (0.25, 8.0, 6);
        let modes = [FactorId::new(0), FactorId::new(3)];
        let number = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])]);
        let tracked = TrackSpec {
            modes: &modes,
            observables: std::slice::from_ref(&number),
        };
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            nt,
            &space,
            &blocks,
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: modes.iter().map(|mode| (*mode, *mode)).collect(),
                ..Default::default()
            },
        )
        .expect("lehmann");
        for (k, &mode) in modes.iter().enumerate() {
            for n in 0..=nt {
                for np in 0..=nt {
                    let t = (n as f64 - np as f64) * dt;
                    let g = evo.greens_gtr(mode, n, np).expect("gtr");
                    let expected = lehmann.greens_gtr(k, k, &[t]).expect("gtr")[0];
                    assert!((g - expected).abs_sqr() <= 1e-18, "G^>({n}, {np})");
                    let l = evo.greens_les(mode, n, np).expect("les");
                    let expected = lehmann.greens_les(k, k, &[t]).expect("les")[0];
                    assert!((l - expected).abs_sqr() <= 1e-18, "G^<({n}, {np})");
                    let r = evo.greens_ret(mode, n, np).expect("ret");
                    if np <= n {
                        let expected = lehmann.greens_ret(k, k, &[t]).expect("ret")[0];
                        assert!((r - expected).abs_sqr() <= 1e-18, "G^R({n}, {np})");
                    } else {
                        assert_eq!(r, Complex::ZERO);
                    }
                }
            }
        }
        let occupation = state.n(modes[0]).expect("n");
        for n in 0..=nt {
            let gap = (evo.expectation(0, n).expect("n") - Complex::from(occupation)).abs();
            assert!(gap < 1e-13, "n at {n}: {gap:.3e}");
        }
        let full = (nt + 1) * 3 * space.dim() * space.dim() * size_of::<Complex>();
        assert!(evo.history_bytes() < full / 2, "{}", evo.history_bytes());
    }

    /// Assert that two evolutions give the same Green's functions on
    /// every pair of times.
    fn compare_evolutions(a: &OperatorEvolution, b: &OperatorEvolution, tol: f64) {
        let nt = a.nsteps();
        assert_eq!(b.nsteps(), nt);
        assert_eq!(a.modes(), b.modes());
        for mode in a.modes() {
            for n in 0..=nt {
                for np in 0..=nt {
                    for (x, y) in [
                        (a.greens_gtr(*mode, n, np), b.greens_gtr(*mode, n, np)),
                        (a.greens_les(*mode, n, np), b.greens_les(*mode, n, np)),
                        (a.greens_ret(*mode, n, np), b.greens_ret(*mode, n, np)),
                    ] {
                        let gap = (x.expect("greens") - y.expect("greens")).abs();
                        assert!(gap < tol, "{mode:?} ({n}, {np}): {gap:.3e}");
                    }
                }
            }
        }
    }

    /// On a single block the direct propagation `A_{n+1} = U^dag A_n U`
    /// of a constant step Hamiltonian is the cumulative propagator path
    /// within roundoff (`1e-13`).
    #[test]
    fn fast_path_is_the_cumulative_path() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let (dt, beta, nt) = (0.3, 5.0, 9);
        let modes = [FactorId::new(1), FactorId::new(2)];
        let all = Sector::new(&space, &[]).expect("sector");
        let m0 = h.assemble(&space, &all, &all, 0.0).expect("assemble");
        let operators = OperatorEvolution::operators(&space, &all, &modes).expect("operators");
        let opts = EvolutionOpts::new(dt, beta);
        let layout =
            Layout::new(std::slice::from_ref(&BlockBasis::Fock(all)), &space).expect("layout");
        let material = OperatorEvolution::dense(&m0, operators, nt, |_| Ok(m0.clone()), &layout)
            .expect("material");
        let cumulative = OperatorEvolution::evolve(&layout, material, &modes, &opts, false, 1)
            .expect("cumulative");
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let direct = OperatorEvolution::quench_matrices(&m0, &m0, nt, &space, tracked, &opts)
            .expect("direct");
        assert_eq!(cumulative.pairs, direct.pairs);
        assert_eq!(cumulative.history_bytes(), direct.history_bytes());
        assert_eq!(cumulative.workspace_bytes(), 6 * 256 * size_of::<Complex>());
        assert_eq!(direct.workspace_bytes(), 4 * 256 * size_of::<Complex>());
        compare_evolutions(&cumulative, &direct, 1e-13);
    }

    /// Steps that stay block-diagonal are propagated block by block and
    /// a step that mixes the blocks turns the propagation dense: both
    /// give the dense evolution of the same matrices within `1e-13`.
    #[test]
    fn block_diagonal_steps_match_the_dense_evolution() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let (dt, beta) = (0.2, 6.0);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let all = Sector::new(&space, &[]).expect("sector");
        let pair = |create: usize, annihilate: usize| -> Expr {
            Expr::new(
                Complex::from(0.3),
                vec![
                    Elem::Create(FactorId::new(create)),
                    Elem::Annihilate(FactorId::new(annihilate)),
                ],
            )
        };
        let other = h.clone() + pair(1, 2) + pair(2, 1);
        let mixing = Expr::new(Complex::from(0.2), vec![Elem::Create(FactorId::new(0))])
            + Expr::new(Complex::from(0.2), vec![Elem::Annihilate(FactorId::new(0))]);
        let opts = EvolutionOpts::new(dt, beta);
        let dense = |steps: &[Expr]| -> OperatorEvolution {
            let m0 = h.assemble(&space, &all, &all, 0.0).expect("assemble");
            let steps: Vec<Matrix> = steps
                .iter()
                .map(|s| s.assemble(&space, &all, &all, 0.0).expect("step"))
                .collect();
            let tracked = TrackSpec {
                modes: &modes,
                observables: &[],
            };
            OperatorEvolution::piecewise_matrices(&m0, &steps, &space, tracked, &opts)
                .expect("dense")
        };
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };

        let steps = [other.clone(), h.clone(), other.clone()];
        let blockwise = OperatorEvolution::piecewise(&h, &steps, &space, &blocks, tracked, &opts)
            .expect("blockwise");
        let reference = dense(&steps);
        compare_evolutions(&blockwise, &reference, 1e-13);
        assert!(blockwise.history_bytes() < reference.history_bytes());
        assert!(blockwise.workspace_bytes() < reference.workspace_bytes());

        let steps = [other, mixing, h.clone()];
        let switched = OperatorEvolution::piecewise(&h, &steps, &space, &blocks, tracked, &opts)
            .expect("switched");
        let reference = dense(&steps);
        compare_evolutions(&switched, &reference, 1e-13);
        assert_eq!(switched.workspace_bytes(), 4 * 256 * size_of::<Complex>());
    }
    /// Two non-commuting steps agree with the direct matrix products
    /// `W_1 = U_0` and `W_2 = U_1 U_0` within `1e-14`.
    #[test]
    fn two_noncommuting_steps_match_the_matrix_products() {
        let space = space();
        let mut rng = Xorshift64::new(20261204);
        let h0 = hermitian(8, false, &mut rng);
        let steps = vec![hermitian(8, false, &mut rng), hermitian(8, false, &mut rng)];
        assert!(commutator(&h0, &steps[0]) > 1e-3);
        assert!(commutator(&steps[0], &steps[1]) > 1e-3);
        let modes = [FactorId::new(0), FactorId::new(1)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let (dt, beta) = (0.13, 3.0);
        let evo = OperatorEvolution::piecewise_matrices(
            &h0,
            &steps,
            &space,
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");

        let w1 = propagate(&steps[0], dt).0;
        let w2 = propagate(&steps[1], dt).0.matmul(&w1);
        let rho = density(&h0, beta);
        for mode in modes {
            let c = annihilate(&space, mode);
            let a: Vec<Matrix> = [Matrix::identity(8), w1.clone(), w2.clone()]
                .iter()
                .map(|w| w.adjoint().matmul(&c).matmul(w))
                .collect();
            for (n, np) in [
                (0, 0),
                (1, 0),
                (0, 1),
                (1, 1),
                (2, 0),
                (0, 2),
                (2, 1),
                (1, 2),
                (2, 2),
            ] {
                let g =
                    rho.matmul(&a[n]).matmul(&a[np].adjoint()).trace() * Complex::new(0.0, -1.0);
                let l = rho.matmul(&a[np].adjoint()).matmul(&a[n]).trace() * Complex::new(0.0, 1.0);
                let r = if np <= n { g - l } else { Complex::ZERO };
                for (mine, expected) in [
                    (evo.greens_gtr(mode, n, np), g),
                    (evo.greens_les(mode, n, np), l),
                    (evo.greens_ret(mode, n, np), r),
                ] {
                    let gap = (mine.expect("greens") - expected).abs();
                    assert!(gap < 1e-14, "{mode:?} ({n}, {np}): {gap:.3e}");
                }
            }
        }
    }

    /// The memory gate of the plan: `D = 512`, `N_t = 300` and one
    /// tracked mode take `1,279,262,720` bytes of history and working
    /// matrices, below the accepted peak of 1.24 GiB. Heavy: run it with
    /// `cargo test --release --lib memory_gate -- --ignored --nocapture`
    /// and watch the peak resident size of the process.
    #[test]
    #[ignore = "heavy: D = 512 and 300 steps"]
    fn memory_gate_d512_nt300() {
        let space = fermions(9);
        let mut rng = Xorshift64::new(20261205);
        let h0 = hermitian(512, false, &mut rng);
        let h1 = hermitian(512, false, &mut rng);
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let evo = OperatorEvolution::quench_matrices(
            &h0,
            &h1,
            300,
            &space,
            tracked,
            &EvolutionOpts::new(0.01, 5.0),
        )
        .expect("evolution");
        let history = 301 * 512 * 512 * size_of::<Complex>();
        let workspace = 4 * 512 * 512 * size_of::<Complex>();
        assert_eq!(evo.history_bytes(), history);
        assert_eq!(evo.workspace_bytes(), workspace);
        assert_eq!(evo.memory_bytes(), 1_279_262_720);
        eprintln!(
            "history {history} B, workspace {workspace} B, peak limit {} B",
            1.24 * 1024.0 * 1024.0 * 1024.0
        );
    }

    /// The evolution is billed before the first step by the two-time
    /// estimate: `c` bridges `56` elements among the particle-number
    /// sectors of the dimer, stored at five times, and the working
    /// matrices are those of the largest sector of `6` states. The step
    /// kept joins it before its propagator is built: the Hamiltonian of
    /// `16 x 16` and the propagator block by block, `1 + 16 + 36 + 16 + 1`
    /// elements.
    #[test]
    fn the_two_time_estimate_is_billed_before_the_first_step() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let estimate = 5 * 56 * 16 + 4 * 6 * 6 * 16;
        let step = (16 * 16 + 70) * 16;
        let total = estimate + step;
        let tight = EvolutionOpts {
            budget: total - 1,
            ..EvolutionOpts::new(0.25, 8.0)
        };
        let error = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &tight)
            .expect_err("over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == total && limit == total - 1
        ));
        // the estimate alone does not cover the step
        let former = EvolutionOpts {
            budget: estimate,
            ..EvolutionOpts::new(0.25, 8.0)
        };
        let error = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &former)
            .expect_err("the step is over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == total && limit == estimate
        ));
        let exact = EvolutionOpts {
            budget: total,
            ..EvolutionOpts::new(0.25, 8.0)
        };
        let evo = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &exact)
            .expect("the estimate and the step fit exactly");
        assert_eq!(evo.history_bytes(), 5 * 56 * 16);
    }

    /// Every distinct step is billed once, as it is kept: its Hamiltonian
    /// and its propagator, `16 x 16` each with the dimer as one block. A
    /// step that repeats an earlier one is not billed again.
    #[test]
    fn the_steps_are_billed_as_they_are_kept() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let all = Sector::new(&space, &[]).expect("sector");
        let m0 = h.assemble(&space, &all, &all, 0.0).expect("assemble");
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let mut rng = Xorshift64::new(20261205);
        let (a, b, d) = (
            hermitian(16, false, &mut rng),
            hermitian(16, false, &mut rng),
            hermitian(16, false, &mut rng),
        );
        // four stored times of the `16 x 16` block and the working
        // matrices, then two steps of two `16 x 16` matrices each
        let estimate = 4 * 16 * 16 * 16 + 4 * 16 * 16 * 16;
        let each = 2 * 16 * 16 * 16;
        let opts = EvolutionOpts {
            budget: estimate + 2 * each,
            ..EvolutionOpts::new(0.25, 8.0)
        };
        OperatorEvolution::piecewise_matrices(
            &m0,
            &[a.clone(), b.clone(), a.clone()],
            &space,
            tracked,
            &opts,
        )
        .expect("two distinct steps fit");
        let error = OperatorEvolution::piecewise_matrices(&m0, &[a, b, d], &space, tracked, &opts)
            .expect_err("the third distinct step is over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == estimate + 3 * each && limit == estimate + 2 * each
        ));
    }

    /// The budget is billed by the stored blocks.
    #[test]
    fn budget_is_billed_by_the_stored_blocks() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let tight = EvolutionOpts {
            budget: 1024,
            ..EvolutionOpts::new(0.25, 8.0)
        };
        let error = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &tight)
            .expect_err("over the budget");
        assert!(matches!(error, Error::CapacityExceeded { .. }));
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            4,
            &space,
            &blocks,
            tracked,
            &EvolutionOpts::new(0.25, 8.0),
        )
        .expect("evolution");
        let stored: usize = evo
            .history
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .map(|b| b.nrows() * b.ncols() * size_of::<Complex>())
            .sum();
        assert_eq!(evo.history_bytes(), stored);
    }

    /// Invalid inputs are rejected: an untracked mode, a time index or
    /// an observable out of range, no block at all and blocks a tracked
    /// operator leaves, and an initial Hamiltonian off the blocks.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let opts = EvolutionOpts::new(0.25, 8.0);
        let evo = OperatorEvolution::quench(&h, &h, 2, &space, &blocks, tracked, &opts)
            .expect("evolution");
        assert!(evo.greens_gtr(FactorId::new(1), 0, 0).is_err());
        assert!(evo.greens_les(modes[0], 3, 0).is_err());
        assert!(evo.greens_ret(modes[0], 3, 0).is_err());
        assert_eq!(
            evo.greens_ret(modes[0], 0, 2).expect("later"),
            Complex::ZERO
        );
        assert!(evo.expectation(0, 0).is_err());

        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &[], tracked, &opts).is_err());
        // a block without a state, whichever position it takes
        let empty = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(empty.is_empty());
        for listed in [
            [empty.clone(), blocks[0].clone()],
            [blocks[0].clone(), empty.clone()],
        ] {
            let err = OperatorEvolution::quench(&h, &h, 2, &space, &listed, tracked, &opts)
                .expect_err("the empty block");
            assert!(
                matches!(err, Error::InvalidInput(ref message) if message.starts_with("OperatorEvolution: the block ")),
                "{err:?}"
            );
        }
        let partial = &blocks[..blocks.len() - 1];
        // the sectors kept alone: an annihilation operator stays in them,
        // a creation operator leaves them
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, partial, tracked, &opts).is_ok());
        let raising = [Expr::new(
            Complex::ONE,
            vec![Elem::Create(FactorId::new(0))],
        )];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &raising,
        };
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, partial, tracked, &opts).is_err());

        let mixed = h.clone() + Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        assert!(OperatorEvolution::quench(&mixed, &h, 2, &space, &blocks, tracked, &opts).is_err());
        let zero = EvolutionOpts::new(0.0, 8.0);
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &blocks, tracked, &zero).is_err());
        let cold = EvolutionOpts::new(0.25, -1.0);
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &blocks, tracked, &cold).is_err());

        let bad = Matrix::zeros(3);
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        assert!(OperatorEvolution::piecewise_matrices(&bad, &[], &space, tracked, &opts).is_err());
    }

    /// Blocks projected by the identity of every Fock sector are read
    /// between the blocks one basis vector at a time and give the
    /// evolution of the Fock sectors themselves: the Green's functions
    /// within `1e-13`, the blocks and their number told back.
    #[test]
    fn identity_projections_are_the_fock_sectors() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0), FactorId::new(1)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let opts = EvolutionOpts::new(0.25, 8.0);
        let fock = OperatorEvolution::quench(&h, &h, 3, &space, &blocks, tracked, &opts)
            .expect("the Fock sectors");
        let projected: Vec<BlockBasis> = blocks
            .iter()
            .map(|b| BlockBasis::Projected(Projection::identity(b.sector().clone())))
            .collect();
        let read = OperatorEvolution::quench(&h, &h, 3, &space, &projected, tracked, &opts)
            .expect("the identity projections");
        compare_evolutions(&fock, &read, 1e-13);
        assert_eq!(read.n_blocks(), blocks.len());
        for (p, block) in blocks.iter().enumerate() {
            assert_eq!(read.block(p).sector(), block.sector());
        }
        assert_eq!(read.history_bytes(), fock.history_bytes());
    }

    /// The momentum blocks of the ring of four sites, the projections of
    /// the particle-number sectors on the irreducible representations of
    /// a translation, give the evolution of the Fock sectors under two
    /// distinct steps: the Green's functions of every mode within
    /// `1e-12`, the thermal state the same, a smaller working space.
    #[test]
    fn momentum_blocks_are_the_fock_sectors() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let momenta = build_blocks(
            space,
            h,
            &ring_symmetries(&model, 4),
            &[SymmetryMethod::Numbers, SymmetryMethod::Translation],
        )
        .expect("the momentum blocks");
        assert!(
            momenta
                .iter()
                .all(|block| matches!(block, BlockBasis::Projected(_)))
        );
        let blocks = fock_blocks(space);
        let modes = [FactorId::new(0), FactorId::new(4), FactorId::new(6)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let pushed = h.clone()
            + Expr::from_terms(
                (0..8)
                    .map(|m| Term::new(Complex::from(0.1), vec![Elem::Number(FactorId::new(m))]))
                    .collect(),
            );
        let steps = [h.clone(), pushed, h.clone()];
        let opts = EvolutionOpts::new(0.2, 5.0);
        let fock = OperatorEvolution::piecewise(h, &steps, space, &blocks, tracked, &opts)
            .expect("the Fock sectors");
        let resolved = OperatorEvolution::piecewise(h, &steps, space, &momenta, tracked, &opts)
            .expect("the momentum blocks");
        compare_evolutions(&fock, &resolved, 1e-12);
        assert_eq!(resolved.n_blocks(), momenta.len());
        let z = fock.shifted_partition_function();
        assert!((resolved.shifted_partition_function() - z).abs() <= 1e-12 * z);
        assert!(resolved.workspace_bytes() < fock.workspace_bytes());
    }

    /// The sectors kept alone are the space of the evolution: the
    /// particle-number sector `(1, 1)` of the ring of four sites under a
    /// quench, its thermal state its own, gives the expectations of the
    /// dense reference on that sector within `1e-12`.
    #[test]
    fn the_sectors_kept_alone_are_the_space() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        assert_eq!(sector.len(), 16);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let observables = [
            Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Number(FactorId::new(1)),
                    Elem::Number(FactorId::new(2)),
                ],
            ),
        ];
        let tracked = TrackSpec {
            modes: &[],
            observables: &observables,
        };
        let (dt, beta, nt) = (0.2, 5.0, 6);
        let opts = EvolutionOpts::new(dt, beta);
        let h1 = h.clone() + Expr::new(Complex::from(0.3), vec![Elem::Number(FactorId::new(0))]);
        let evolution = OperatorEvolution::quench(h, &h1, nt, space, &blocks, tracked, &opts)
            .expect("the sector kept alone");
        assert_eq!(evolution.n_blocks(), 1);
        // the dense reference on the sector
        let m0 = h.assemble(space, &sector, &sector, 0.0).expect("h0");
        let m1 = h1.assemble(space, &sector, &sector, 0.0).expect("h1");
        let rho = density(&m0, beta);
        let (u, _, _) = propagate(&m1, dt);
        let mut w = Matrix::identity(sector.len());
        for n in 0..=nt {
            for (k, observable) in observables.iter().enumerate() {
                let o = observable
                    .assemble(space, &sector, &sector, 0.0)
                    .expect("observable");
                let heisenberg = w.adjoint().matmul(&o).matmul(&w);
                let expected = rho.matmul(&heisenberg).trace();
                let found = evolution.expectation(k, n).expect("expectation");
                assert!(
                    (found - expected).abs() <= 1e-12,
                    "the observable {k} at {n}: {found} against {expected}"
                );
            }
            w = u.matmul(&w);
        }
    }

    /// Fock sectors kept alone may be mixed by a step: the sectors of one
    /// down electron of the ring of four sites, a step adding `c^dag + c`
    /// of a mode, give the expectations of the dense reference on their
    /// union within `1e-12`, the propagation dense on the union.
    #[test]
    fn the_sectors_kept_alone_may_be_mixed() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks: Vec<BlockBasis> = (0..=4)
            .map(|up| {
                BlockBasis::Fock(
                    Sector::new(space, &[Charge::NUp(up), Charge::NDown(1)]).expect("sector"),
                )
            })
            .collect();
        let union = Sector::new(space, &[Charge::NDown(1)]).expect("union");
        assert_eq!(
            blocks.iter().map(BlockBasis::len).sum::<usize>(),
            union.len()
        );
        let observables = [Expr::new(
            Complex::ONE,
            vec![Elem::Number(FactorId::new(0))],
        )];
        let tracked = TrackSpec {
            modes: &[],
            observables: &observables,
        };
        let (dt, beta, nt) = (0.2, 5.0, 5);
        let opts = EvolutionOpts::new(dt, beta);
        let open = Expr::from_terms(vec![
            Term::new(Complex::from(0.4), vec![Elem::Create(FactorId::new(0))]),
            Term::new(Complex::from(0.4), vec![Elem::Annihilate(FactorId::new(0))]),
        ]);
        let h1 = h.clone() + open;
        let evolution = OperatorEvolution::quench(h, &h1, nt, space, &blocks, tracked, &opts)
            .expect("the sectors kept alone");
        assert_eq!(
            evolution.workspace_bytes(),
            4 * union.len() * union.len() * size_of::<Complex>()
        );
        // the dense reference on the union
        let m0 = h.assemble(space, &union, &union, 0.0).expect("h0");
        let m1 = h1.assemble(space, &union, &union, 0.0).expect("h1");
        let rho = density(&m0, beta);
        let (u, _, _) = propagate(&m1, dt);
        let mut w = Matrix::identity(union.len());
        for n in 0..=nt {
            let o = observables[0]
                .assemble(space, &union, &union, 0.0)
                .expect("observable");
            let expected = rho.matmul(&w.adjoint().matmul(&o).matmul(&w)).trace();
            let found = evolution.expectation(0, n).expect("expectation");
            assert!(
                (found - expected).abs() <= 1e-12,
                "at {n}: {found} against {expected}"
            );
            w = u.matmul(&w);
        }
    }

    /// A step, the initial Hamiltonian or a tracked operator that leaves
    /// projected blocks is refused: a potential on one site breaks the
    /// translation of the momentum blocks, and an annihilation operator
    /// leaves the momentum blocks of a single particle-number sector.
    #[test]
    fn what_leaves_projected_blocks_is_refused() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, 4);
        let sector = Sector::new(space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let translation = Translation::new(space, &sector, &symmetries.rotation)
            .expect("the translation of the sector");
        let momenta: Vec<BlockBasis> = (0..translation.order())
            .map(|k| BlockBasis::Projected(translation.projection(k).expect("the momentum block")))
            .collect();
        let none = TrackSpec {
            modes: &[],
            observables: &[],
        };
        let opts = EvolutionOpts::new(0.2, 5.0);
        OperatorEvolution::quench(h, h, 2, space, &momenta, none, &opts)
            .expect("the momentum blocks of the sector");
        let tilted =
            h.clone() + Expr::new(Complex::from(0.5), vec![Elem::Number(FactorId::new(0))]);
        let error = OperatorEvolution::quench(&tilted, h, 2, space, &momenta, none, &opts)
            .expect_err("the initial Hamiltonian leaves the blocks");
        assert!(
            matches!(&error, Error::InvalidInput(message) if message.starts_with(
                "OperatorEvolution: the initial Hamiltonian leaves the block"
            )),
            "{error}"
        );
        let error = OperatorEvolution::quench(h, &tilted, 2, space, &momenta, none, &opts)
            .expect_err("a step leaves the blocks");
        assert!(
            matches!(&error, Error::InvalidInput(message) if message.starts_with(
                "OperatorEvolution: a step Hamiltonian leaves the block"
            )),
            "{error}"
        );
        let modes = [FactorId::new(0)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let error = OperatorEvolution::quench(h, h, 2, space, &momenta, tracked, &opts)
            .expect_err("the tracked operator leaves the blocks");
        assert!(
            matches!(&error, Error::InvalidInput(message) if message.contains(
                "maps a state of the blocks outside them"
            )),
            "{error}"
        );
    }

    /// A stride stores the operators every `stride` steps alone: the
    /// evolution of `3` steps taken in the stride `3` over nine steps is
    /// the evolution of `3` steps, its Green's functions equal at the
    /// times they share within `1e-13`, its step tripled. Steps that are
    /// not a whole number of strides, and no stride, are refused.
    #[test]
    fn a_stride_stores_every_stride_steps() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let tracked = TrackSpec {
            modes: &modes,
            observables: &[],
        };
        let nine: Vec<Expr> = std::iter::repeat_n(h.clone(), 9).collect();
        let three: Vec<Expr> = std::iter::repeat_n(h.clone(), 3).collect();
        let plain = OperatorEvolution::piecewise(
            &h,
            &three,
            &space,
            &blocks,
            tracked,
            &EvolutionOpts::new(0.3, 8.0),
        )
        .expect("three steps");
        let strided = OperatorEvolution::strided(
            &h,
            &nine,
            &space,
            &blocks,
            tracked,
            &EvolutionOpts::new(0.1, 8.0),
            3,
        )
        .expect("the stride `3`");
        assert_eq!(strided.nsteps(), 3);
        assert!((strided.dt() - 0.3).abs() < 1e-15);
        assert_eq!(strided.history_bytes(), plain.history_bytes());
        for mode in modes {
            for n in 0..=3 {
                for np in 0..=3 {
                    for (x, y) in [
                        (
                            strided.greens_gtr(mode, n, np),
                            plain.greens_gtr(mode, n, np),
                        ),
                        (
                            strided.greens_les(mode, n, np),
                            plain.greens_les(mode, n, np),
                        ),
                        (
                            strided.greens_ret(mode, n, np),
                            plain.greens_ret(mode, n, np),
                        ),
                    ] {
                        let gap = (x.expect("greens") - y.expect("greens")).abs();
                        assert!(gap < 1e-13, "{mode:?} ({n}, {np}): {gap:.3e}");
                    }
                }
            }
        }
        let told = "invalid input: OperatorEvolution: the steps must be a whole number of strides";
        assert_eq!(
            OperatorEvolution::strided(
                &h,
                &nine[..8],
                &space,
                &blocks,
                tracked,
                &EvolutionOpts::new(0.1, 8.0),
                3
            )
            .expect_err("eight steps")
            .to_string(),
            told
        );
        assert_eq!(
            OperatorEvolution::strided(
                &h,
                &nine,
                &space,
                &blocks,
                tracked,
                &EvolutionOpts::new(0.1, 8.0),
                0
            )
            .expect_err("no stride")
            .to_string(),
            told
        );
    }

    /// `e^{-s (h - E_min)}` of the Hermitian `h`.
    fn decay(h: &Matrix, s: f64) -> Matrix {
        let (e, v) = eigh(h).expect("eigh");
        let emin = e.iter().copied().fold(f64::INFINITY, f64::min);
        let mut phase = Matrix::zeros(e.len());
        for (k, &x) in e.iter().enumerate() {
            phase.set(k, k, Complex::from((-s * (x - emin)).exp()));
        }
        v.matmul(&phase).matmul(&v.adjoint())
    }

    /// The `U` quench of the Hubbard dimer, `U` from 0 to 1.4, the first
    /// mode tracked: the evolution and the dense `h0`, `h1` and `c`.
    fn mixed_dimer(nt: usize, dt: f64, beta: f64) -> (OperatorEvolution, Matrix, Matrix, Matrix) {
        let (space, h0) = hubbard(2, -0.6, 0.0, -0.2);
        let (_, h1) = hubbard(2, -0.6, 1.4, -0.2);
        let mode = FactorId::new(0);
        let evo = OperatorEvolution::quench(
            &h0,
            &h1,
            nt,
            &space,
            &fock_blocks(&space),
            TrackSpec {
                modes: std::slice::from_ref(&mode),
                observables: &[],
            },
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        (
            evo,
            whole(&space, &h0),
            whole(&space, &h1),
            annihilate(&space, mode),
        )
    }

    /// The mixed branches of the `U` quench of the Hubbard dimer are
    /// their dense definition, `c(t_n)` the propagated annihilator and
    /// `c^dag` the static one.
    #[test]
    fn the_mixed_branches_match_the_dense_definition() {
        let (nt, dt, beta) = (5, 0.3, 4.0);
        let (evo, h0, h1, c) = mixed_dimer(nt, dt, beta);
        let mode = FactorId::new(0);
        let z = decay(&h0, beta).trace().re;
        for tau in [0.0, 0.4, beta / 2.0, beta - 0.7, beta] {
            let (late, early) = (decay(&h0, beta - tau), decay(&h0, tau));
            for n in 0..=nt {
                let u = propagate(&h1, n as f64 * dt).0;
                let ct = u.adjoint().matmul(&c).matmul(&u);
                // `-Tr[e^{-(beta - tau) h0} c(t) e^{-tau h0} c^dag] / Z`
                let expected = late
                    .matmul(&ct)
                    .matmul(&early)
                    .matmul(&c.adjoint())
                    .trace()
                    .scale(-1.0 / z);
                let found = evo.greens_mixed(mode, n, tau).expect("mixed");
                let missed = (found - expected).abs();
                assert!(missed <= 1e-12, "G^t-tau({n}, {tau}): {missed}");
                // `Tr[e^{-(beta - tau) h0} c^dag e^{-tau h0} c(t)] / Z`
                let expected = late
                    .matmul(&c.adjoint())
                    .matmul(&early)
                    .matmul(&ct)
                    .trace()
                    .scale(1.0 / z);
                let found = evo.greens_mixed_transpose(mode, n, tau).expect("mixed");
                let missed = (found - expected).abs();
                assert!(missed <= 1e-12, "G^tau-t({n}, {tau}): {missed}");
            }
        }
    }

    /// `G^{t tau}` is `-i G^>` at `tau = 0` and `i G^<` at `tau = beta`;
    /// `G^{tau t}` is `-i G^<` at `tau = 0` and `i G^>` at `tau = beta`.
    #[test]
    fn the_mixed_branches_meet_the_real_time_ones() {
        let (nt, dt, beta) = (5, 0.3, 4.0);
        let (evo, _, _, _) = mixed_dimer(nt, dt, beta);
        let mode = FactorId::new(0);
        let i = Complex::new(0.0, 1.0);
        for n in 0..=nt {
            let gtr = evo.greens_gtr(mode, n, 0).expect("greater");
            let les = evo.greens_les(mode, n, 0).expect("lesser");
            let found = evo.greens_mixed(mode, n, 0.0).expect("mixed");
            let missed = (found + i * gtr).abs();
            assert!(missed <= 1e-12, "t_{n}: {missed}");
            let found = evo.greens_mixed(mode, n, beta).expect("mixed");
            let missed = (found - i * les).abs();
            assert!(missed <= 1e-12, "t_{n}: {missed}");
            let found = evo.greens_mixed_transpose(mode, n, 0.0).expect("mixed");
            let missed = (found + i * les).abs();
            assert!(missed <= 1e-12, "t_{n}: {missed}");
            let found = evo.greens_mixed_transpose(mode, n, beta).expect("mixed");
            let missed = (found - i * gtr).abs();
            assert!(missed <= 1e-12, "t_{n}: {missed}");
        }
    }

    /// At `t = 0` the mixed branches are the imaginary-time Green's
    /// function: `G^{t tau}(0, tau) = G(tau)` and
    /// `G^{tau t}(tau, 0) = -G(beta - tau)`.
    #[test]
    fn at_zero_time_the_mixed_branches_are_lehmann() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let (dt, beta, nt) = (0.25, 8.0, 2);
        let mode = FactorId::new(0);
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            nt,
            &space,
            &fock_blocks(&space),
            TrackSpec {
                modes: std::slice::from_ref(&mode),
                observables: &[],
            },
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let lehmann = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: vec![(mode, mode)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let grid: Vec<f64> = (0..=40).map(|k| beta * k as f64 / 40.0).collect();
        let backward: Vec<f64> = grid.iter().map(|x| beta - x).collect();
        let forward = lehmann.tau(0, 0, &grid).expect("tau");
        let backward = lehmann.tau(0, 0, &backward).expect("tau");
        for (k, &tau) in grid.iter().enumerate() {
            let found = evo.greens_mixed(mode, 0, tau).expect("mixed");
            let missed = (found - forward[k]).abs();
            assert!(missed <= 1e-12, "tau {tau}: {missed}");
            let found = evo.greens_mixed_transpose(mode, 0, tau).expect("mixed");
            let missed = (found + backward[k]).abs();
            assert!(missed <= 1e-12, "tau {tau}: {missed}");
        }
    }

    /// Without a quench the mixed branches are the sums over the
    /// eigenstates of `h0`,
    /// `-(1 / Z) sum e^{-(beta - tau) e_a} |c_ab|^2 e^{-tau e_b} e^{-i (e_a - e_b) t}`,
    /// the two weights exchanged for the transposed branch.
    #[test]
    fn without_a_quench_the_mixed_branches_are_the_spectral_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let (nt, dt, beta) = (6, 0.25, 8.0);
        let mode = FactorId::new(0);
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            nt,
            &space,
            &fock_blocks(&space),
            TrackSpec {
                modes: std::slice::from_ref(&mode),
                observables: &[],
            },
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let (e, v) = eigh(&whole(&space, &h)).expect("eigh");
        let emin = e.iter().copied().fold(f64::INFINITY, f64::min);
        let shifted: Vec<f64> = e.iter().map(|x| x - emin).collect();
        let z: f64 = shifted.iter().map(|x| (-beta * x).exp()).sum();
        let c = v.adjoint().matmul(&annihilate(&space, mode)).matmul(&v);
        for tau in [0.0, 0.9, beta / 2.0, beta] {
            for n in 0..=nt {
                let t = n as f64 * dt;
                // the transposed branch carries `tau` on `a` and `beta - tau` on `b`
                let (mut plain, mut reverse) = (Complex::ZERO, Complex::ZERO);
                for (a, &ea) in shifted.iter().enumerate() {
                    for (b, &eb) in shifted.iter().enumerate() {
                        let kernel = c.get(a, b) * c.get(a, b).conj();
                        // `<a|c(t)|b> = c_ab e^{i (e_a - e_b) t}`
                        let phase = Complex::from_polar(1.0, (ea - eb) * t);
                        plain +=
                            (kernel * phase).scale((-(beta - tau) * ea).exp() * (-tau * eb).exp());
                        reverse +=
                            (kernel * phase).scale((-tau * ea).exp() * (-(beta - tau) * eb).exp());
                    }
                }
                let found = evo.greens_mixed(mode, n, tau).expect("mixed");
                let missed = (found + plain.scale(1.0 / z)).abs();
                assert!(missed <= 1e-12, "t_{n}, tau {tau}: {missed}");
                let found = evo.greens_mixed_transpose(mode, n, tau).expect("mixed");
                let missed = (found - reverse.scale(1.0 / z)).abs();
                assert!(missed <= 1e-12, "t_{n}, tau {tau}: {missed}");
            }
        }
    }

    /// An imaginary time outside `[0, beta]`, an unknown mode and a time
    /// index beyond the steps are refused.
    #[test]
    fn an_imaginary_time_outside_the_interval_is_refused() {
        let (evo, _, _, _) = mixed_dimer(2, 0.3, 4.0);
        let mode = FactorId::new(0);
        assert_eq!(evo.beta(), 4.0);
        assert!(evo.greens_mixed(mode, 0, 4.0).is_ok());
        for tau in [-0.1, 4.1, f64::NAN] {
            assert!(evo.greens_mixed(mode, 0, tau).is_err(), "{tau}");
            assert!(evo.greens_mixed_transpose(mode, 0, tau).is_err(), "{tau}");
        }
        assert!(evo.greens_mixed(FactorId::new(9), 0, 1.0).is_err());
        assert!(evo.greens_mixed(mode, 3, 1.0).is_err());
    }

    /// The two-time gate of the roadmap: one block of `D = 512` on
    /// `N_t = 300` steps takes `1,279,262,720` bytes, below the
    /// accepted peak of 1.24 GiB; on block pairs the history is the
    /// rectangular blocks times the number of times, the working
    /// matrices those of the largest block.
    #[test]
    fn the_two_time_estimates_are_those_of_the_roadmap() {
        assert_eq!(two_time(&[(512, 512)], 300), 1_279_262_720);
        assert!((two_time(&[(512, 512)], 300) as f64) < 1.24 * 1_073_741_824.0);
        assert_eq!(two_time(&[], 300), 0);
        let pairs = [(2, 3), (3, 2), (3, 3)];
        assert_eq!(history(&pairs, 4), 5 * (6 + 6 + 9) * 16);
        assert_eq!(two_time(&pairs, 4), 5 * 21 * 16 + 4 * 9 * 16);
        assert_eq!(
            two_time(&[(usize::MAX, usize::MAX)], usize::MAX),
            usize::MAX
        );
    }
}
