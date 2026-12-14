//
// Project : RustED (风荷)
// File    : src/realtime/evolution.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : piecewise-constant real-time evolution: the Heisenberg
//           operators stored as rectangular block pairs and the
//           two-time Green's functions
//

use std::borrow::Cow;
use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{FactorId, Sector, Space, State};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Elem, Expr};

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense, ensure};
use crate::dense::eigh;

/// Squared distance below which two step Hamiltonians share their
/// propagator.
const SAME_MATRIX: f64 = 1e-24;

/// The stored Heisenberg operators: `stored[op][n][pair]`.
type Stored = Vec<Vec<Vec<Option<Matrix>>>>;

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
    /// `32 dim^2` for one that mixes them. The steps are not part of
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

    /// The observables tracked for `OperatorEvolution::expectation_matrix`.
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

/// The blocks of the initial state inside the whole space: the states
/// of the block `p` are the rows and columns `rows[p]` of the
/// full-space matrices.
#[derive(Clone, Debug)]
struct Layout {
    /// Positions of the states of each block.
    rows: Vec<Vec<usize>>,
}

impl Layout {
    /// The layout of the non-empty Fock `blocks`, which must be
    /// disjoint and cover `space`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a block that is not a Fock
    /// sector or for blocks that overlap or leave states out.
    fn new(blocks: &[BlockBasis], space: &Space) -> Result<Layout, Error> {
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
    fn len(&self) -> usize {
        self.rows.len()
    }

    /// Dimension of the whole space, the number of stored states.
    fn dim(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// The block `(p, q)` of the full-space matrix `a`.
    fn block(&self, a: &Matrix, p: usize, q: usize) -> Matrix {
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
    fn is_block_diagonal(&self, a: &Matrix) -> bool {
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
    fn pattern(&self, a: &Matrix) -> Vec<(usize, usize)> {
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

/// The Heisenberg operators under construction: the blocks found to
/// connect the pairs of blocks, per tracked operator and time.
struct History {
    /// The connected pairs of blocks `(rows block, cols block)`, in
    /// order of discovery.
    pairs: Vec<(usize, usize)>,

    /// `found[op][n][pair]`: the block of the pair at `t_n`, rotated
    /// to the eigenbasis of the initial Hamiltonian.
    found: Stored,

    /// Bytes of the stored blocks.
    bytes: usize,

    /// Budget of the stored blocks.
    limit: usize,
}

impl History {
    /// The empty history of `n_ops` tracked operators on `nsteps + 1`
    /// times with the budget `limit`.
    fn new(n_ops: usize, nsteps: usize, limit: usize) -> History {
        History {
            pairs: Vec::new(),
            found: vec![vec![Vec::new(); nsteps + 1]; n_ops],
            bytes: 0,
            limit,
        }
    }

    /// Store the block `(p, q)` of the tracked operator `op` at `t_n`.
    fn store(
        &mut self,
        op: usize,
        n: usize,
        p: usize,
        q: usize,
        part: Matrix,
    ) -> Result<(), Error> {
        let k = match self.pairs.iter().position(|&x| x == (p, q)) {
            Some(k) => k,
            None => {
                self.pairs.push((p, q));
                for blocks in &mut self.found {
                    for row in blocks.iter_mut().filter(|row| !row.is_empty()) {
                        row.push(None);
                    }
                }
                self.pairs.len() - 1
            }
        };
        self.bytes += dense(part.nrows(), part.ncols(), 1);
        ensure(self.bytes, self.limit)?;
        let row = &mut self.found[op][n];
        row.resize(self.pairs.len(), None);
        row[k] = Some(part);
        Ok(())
    }

    /// Store the non-vanishing blocks of `a`, the tracked operator
    /// `op` at `t_n` on the whole space, already in the eigenbasis of
    /// the initial Hamiltonian.
    fn push_dense(
        &mut self,
        op: usize,
        n: usize,
        a: &Matrix,
        layout: &Layout,
    ) -> Result<(), Error> {
        for (p, rows) in layout.rows.iter().enumerate() {
            for (q, cols) in layout.rows.iter().enumerate() {
                let mut part = Matrix::zeros_shape(rows.len(), cols.len());
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &col) in cols.iter().enumerate() {
                        part.set(i, j, a.get(row, col));
                    }
                }
                if part.raw().iter().all(|z| *z == Complex::ZERO) {
                    continue;
                }
                self.store(op, n, p, q, part)?;
            }
        }
        Ok(())
    }

    /// Store the blocks of the tracked operator `op` at `t_n` between
    /// the pairs of its `pattern`, `X_p^dag c_pq X_q`: `X` is the
    /// cumulative propagator taken to the eigenbasis of the initial
    /// Hamiltonian, so the blocks need no rotation.
    fn push_blocks(
        &mut self,
        op: usize,
        n: usize,
        pattern: &[(usize, usize)],
        c: &Matrix,
        x: &[Matrix],
        layout: &Layout,
    ) -> Result<(), Error> {
        for &(p, q) in pattern {
            let part = x[p].adjoint().matmul(&layout.block(c, p, q)).matmul(&x[q]);
            self.store(op, n, p, q, part)?;
        }
        Ok(())
    }

    /// The connected pairs, the stored blocks and their bytes.
    fn finish(self) -> (Vec<(usize, usize)>, Stored, usize) {
        let pairs = self.pairs;
        let mut found = self.found;
        for blocks in &mut found {
            for row in blocks.iter_mut() {
                row.resize(pairs.len(), None);
            }
        }
        (pairs, found, self.bytes)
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
        let step = |k: usize, all: &Sector| h1.assemble(space, all, all, k as f64 * opts.dt);
        Self::build(h0, nt, step, space, blocks, tracked, opts)
    }

    /// The piecewise-constant evolution of the thermal state of `h0` on
    /// the `blocks` of `space`: the step `k` Hamiltonian `h_steps[k]`
    /// is evaluated at `t_k = k dt` and acts on `[t_k, t_{k+1})`; the
    /// initial state is thermal at the inverse temperature `beta` of
    /// `opts`. The modes of `tracked` are tracked for the Green's
    /// functions, its observables (evaluated at `t = 0`) for
    /// `OperatorEvolution::expectation_matrix`. Identical steps share their
    /// propagator; the steps are assembled one at a time and only the
    /// distinct ones are kept. While every step so far is block-diagonal
    /// the
    /// operators are built block by block from the cumulative
    /// propagator taken to the eigenbasis of `h0`; once a step mixes
    /// the blocks the propagation turns dense. With a single
    /// block-diagonal step the operators are propagated directly, in
    /// the eigenbasis of `h0`, `A_{n+1} = U^dag A_n U`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `h0` is not block-diagonal
    /// on the blocks, `dt` or `beta` is not valid or the blocks are
    /// not disjoint Fock sectors covering the space,
    /// `Error::CapacityExceeded` when the stored operators or the distinct
    /// steps exceed the budget, and the errors of `Expr::assemble` and `eigh`.
    pub fn piecewise(
        h0: &Expr,
        h_steps: &[Expr],
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let step =
            |k: usize, all: &Sector| h_steps[k].assemble(space, all, all, k as f64 * opts.dt);
        Self::build(h0, h_steps.len(), step, space, blocks, tracked, opts)
    }

    /// Build the evolution of `OperatorEvolution::piecewise` from the initial
    /// Hamiltonian `h0` and the `nsteps` step Hamiltonians `step(k)`,
    /// evaluated on the whole Fock space at `t_k = k dt`.
    fn build(
        h0: &Expr,
        nsteps: usize,
        mut step: impl FnMut(usize, &Sector) -> Result<Matrix, Error>,
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &EvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let layout = Layout::new(blocks, space)?;
        let all = Sector::new(space, &[])?;
        let m0 = h0.assemble(space, &all, &all, 0.0)?;
        let mut operators = Self::operators(space, &all, tracked.modes)?;
        for observable in tracked.observables {
            operators.push(observable.assemble(space, &all, &all, 0.0)?);
        }
        // the steps enter one at a time: only the distinct ones stay
        let steps = Steps {
            nsteps,
            step: |k: usize| step(k, &all),
        };
        Self::evolve(layout, &m0, steps, operators, tracked.modes, opts, true)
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
        let all = Sector::new(space, &[])?;
        let layout = Layout::new(std::slice::from_ref(&BlockBasis::Fock(all.clone())), space)?;
        let mut operators = Self::operators(space, &all, tracked.modes)?;
        operators.extend(tracked.observables.iter().cloned());
        // the steps enter one at a time: only the distinct ones stay
        let steps = Steps { nsteps, step };
        Self::evolve(layout, h0, steps, operators, tracked.modes, opts, true)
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

    /// Build the evolution of the `steps`: `direct` enables the direct
    /// propagation of the operators on a single distinct block-diagonal
    /// step.
    fn evolve(
        layout: Layout,
        m0: &Matrix,
        steps: Steps<impl FnMut(usize) -> Result<Matrix, Error>>,
        operators: Vec<Matrix>,
        modes: &[FactorId],
        opts: &EvolutionOpts,
        direct: bool,
    ) -> Result<OperatorEvolution, Error> {
        let Steps { nsteps, mut step } = steps;
        let (dt, beta) = (opts.dt, opts.beta);
        let dim = layout.dim();
        check_matrix(m0, dim, "the initial Hamiltonian")?;
        for operator in &operators {
            check_matrix(operator, dim, "a tracked operator")?;
        }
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

        if !layout.is_block_diagonal(m0) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the initial Hamiltonian must be block-diagonal on the blocks"
                    .to_owned(),
            ));
        }
        let mut basis = Vec::with_capacity(layout.len());
        let mut evals: Vec<Vec<f64>> = Vec::with_capacity(layout.len());
        for p in 0..layout.len() {
            let (e, v) = eigh(&layout.block(m0, p, p))?;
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
            operators.iter().map(|c| layout.pattern(c)).collect();
        // The evolution is billed before a step is taken by the two-time
        // estimate: the rectangular blocks the operators bridge at time
        // zero, stored again at every step while the steps keep the
        // block structure, and the working matrices. The Hamiltonian
        // and the propagator of a distinct step join the estimate before
        // the propagator is built.
        let bridged: Vec<(usize, usize)> = patterns
            .iter()
            .flatten()
            .map(|&(p, q)| (layout.rows[p].len(), layout.rows[q].len()))
            .collect();
        let estimate = two_time(&bridged, nsteps);
        ensure(estimate, opts.budget)?;
        let mut kept = 0usize;
        let mut distinct: Vec<(Matrix, Propagator)> = Vec::new();
        let mut which = Vec::with_capacity(nsteps);
        for n in 0..nsteps {
            // the step matrix is dropped unless it is a new one
            let m = step(n)?;
            check_matrix(&m, dim, "a step Hamiltonian")?;
            let k = match distinct.iter().position(|(x, _)| same_matrix(x, &m)) {
                Some(k) => k,
                None => {
                    // the step and its propagator, block by block when the
                    // step keeps the blocks
                    let bytes =
                        dense(dim, dim, 1).saturating_add(if layout.is_block_diagonal(&m) {
                            (0..layout.len())
                                .map(|p| dense(layout.rows[p].len(), layout.rows[p].len(), 1))
                                .fold(0, usize::saturating_add)
                        } else {
                            dense(dim, dim, 1)
                        });
                    kept = kept.saturating_add(bytes);
                    ensure(estimate.saturating_add(kept), opts.budget)?;
                    let u = propagator(&m, dt, &layout)?;
                    distinct.push((m, u));
                    distinct.len() - 1
                }
            };
            which.push(k);
        }
        let mixed = distinct
            .iter()
            .any(|(_, step)| matches!(step, Propagator::Dense(_)));

        // what the steps keep is taken from the budget of the history
        let mut history = History::new(operators.len(), nsteps, opts.budget.saturating_sub(kept));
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
                        .map(|&(p, q)| {
                            basis[p]
                                .adjoint()
                                .matmul(&layout.block(c, p, q))
                                .matmul(&basis[q])
                        })
                        .collect()
                })
                .collect();
            for n in 0..=nsteps {
                for (op, blocks) in current.iter().enumerate() {
                    for (&(p, q), part) in patterns[op].iter().zip(blocks) {
                        history.store(op, n, p, q, part.clone())?;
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
                match &carrier {
                    Carrier::Diagonal(x) => {
                        for (op, c) in operators.iter().enumerate() {
                            history.push_blocks(op, n, &patterns[op], c, x, &layout)?;
                        }
                    }
                    Carrier::Dense(x) => {
                        let xd = x.adjoint();
                        for (op, c) in operators.iter().enumerate() {
                            history.push_dense(op, n, &xd.matmul(c).matmul(x), &layout)?;
                        }
                    }
                }
                if n < nsteps {
                    carrier = carried(&carrier, &distinct[which[n]].1, &layout);
                }
            }
        }
        let (pairs, found, bytes) = history.finish();
        Ok(OperatorEvolution {
            dt,
            nsteps,
            layout,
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

    /// Number of the tracked observables, the indices of
    /// `OperatorEvolution::expectation_matrix`.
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
        let squares: usize = self
            .layout
            .rows
            .iter()
            .map(|rows| rows.len() * rows.len())
            .sum();
        let dmax = self.layout.rows.iter().map(Vec::len).max().unwrap_or(0);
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
    pub fn expectation_matrix(&self, index: usize, n: usize) -> Result<Complex, Error> {
        let op = self
            .modes
            .len()
            .checked_add(index)
            .filter(|op| *op < self.history.len())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "OperatorEvolution::expectation_matrix: there is no observable {index}"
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
}

/// The `nsteps` step Hamiltonians of an evolution, produced one at a
/// time by `step(n)` so that only the distinct ones are kept.
struct Steps<F> {
    /// Number of steps.
    nsteps: usize,

    /// The step Hamiltonian `step(n)`.
    step: F,
}

/// The propagator of a distinct step Hamiltonian: block by block when
/// the step Hamiltonian keeps the blocks, that copy alone is kept.
enum Propagator {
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
enum Carrier {
    /// Block by block while every step so far is block-diagonal:
    /// `X_p = W_p V_p`.
    Diagonal(Vec<Matrix>),

    /// Dense on the whole space, `X = W V`, once a step Hamiltonian
    /// mixes the blocks.
    Dense(Matrix),
}

/// The carrier after the `step`: `U_+ = U U_-`, block by block while
/// both keep the blocks, dense from the first step that mixes them.
fn carried(carrier: &Carrier, step: &Propagator, layout: &Layout) -> Carrier {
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
fn propagator(a: &Matrix, dt: f64, layout: &Layout) -> Result<Propagator, Error> {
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
fn same_matrix(a: &Matrix, b: &Matrix) -> bool {
    let mut d2 = 0.0f64;
    for (x, y) in a.raw().iter().zip(b.raw()) {
        d2 += (*x - *y).abs_sqr();
    }
    d2 < SAME_MATRIX
}

/// Whether `a` is a finite `dim x dim` matrix.
fn check_matrix(a: &Matrix, dim: usize, what: &str) -> Result<(), Error> {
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

/// The bytes of the history of a two-time evolution of `nsteps` steps
/// on the pairs of connected blocks `(D_to, D_from)`: the rectangular
/// block of every pair is stored at each of the `nsteps + 1` times,
/// `(nsteps + 1) sum D_to D_from 16`.
fn history(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    pairs
        .iter()
        .map(|&(to, from)| dense(to, from, 1))
        .fold(0, usize::saturating_add)
        .saturating_mul(nsteps.saturating_add(1))
}

/// The bytes of a two-time evolution of `nsteps` steps on the pairs
/// of connected blocks `(D_to, D_from)` bridged by the tracked
/// operators, one pair per bridged block and operator: its history and
/// the four working matrices of the order `D_max` of the largest
/// block, `(nsteps + 1) sum D_to D_from 16 + 4 D_max^2 16`. One block
/// of `D = 512` on `N_t = 300` steps takes `1,279,262,720` bytes,
/// below the accepted peak of 1.24 GiB.
fn two_time(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    let largest = pairs
        .iter()
        .flat_map(|&(to, from)| [to, from])
        .max()
        .unwrap_or(0);
    history(pairs, nsteps).saturating_add(dense(largest, largest, 4))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, Spin};
    use crate::blocks::Projection;
    use crate::greens::LehmannOpts;

    use crate::greens::lehmann_single;

    use crate::testing::Rng;

    use crate::testing::{fock_blocks, hermitian, hubbard, thermal};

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
    fn matrix(n: usize, rng: &mut Rng) -> Matrix {
        let mut a = Matrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, Complex::new(rng.next() - 0.5, rng.next() - 0.5));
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
        let mut rng = Rng(20261203);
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
            let gap = (evo.expectation_matrix(0, n).expect("observable") - expected).abs();
            assert!(gap < 1e-13, "observable at {n}: {gap:.3e}");
        }
        assert_eq!(evo.history_bytes(), 3 * 4 * 64 * size_of::<Complex>());
        assert_eq!(
            evo.memory_bytes(),
            evo.history_bytes() + 6 * 64 * size_of::<Complex>()
        );
        assert_eq!((evo.nsteps(), evo.dt()), (3, dt));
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
            let gap = (evo.expectation_matrix(0, n).expect("n") - Complex::from(occupation)).abs();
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
        let cumulative = OperatorEvolution::evolve(
            layout,
            &m0,
            Steps {
                nsteps: nt,
                step: |_| Ok(m0.clone()),
            },
            operators,
            &modes,
            &opts,
            false,
        )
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
        let mut rng = Rng(20261204);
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
        let mut rng = Rng(20261205);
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
        let mut rng = Rng(20261205);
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
    /// an observable out of range, blocks that are projected or do not
    /// cover the space, and an initial Hamiltonian off the blocks.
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
        assert!(evo.expectation_matrix(0, 0).is_err());

        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &[], tracked, &opts).is_err());
        let partial = &blocks[..blocks.len() - 1];
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, partial, tracked, &opts).is_err());
        let projected: Vec<BlockBasis> = blocks
            .iter()
            .map(|b| BlockBasis::Projected(Projection::identity(b.sector().clone())))
            .collect();
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &projected, tracked, &opts).is_err());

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

    /// The matrix of the expression on the whole `space`.
    fn whole(space: &Space, expr: &Expr) -> Matrix {
        let all = Sector::new(space, &[]).expect("sector");
        expr.assemble(space, &all, &all, 0.0).expect("assemble")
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
