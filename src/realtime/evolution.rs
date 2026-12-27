//
// Project : RustED (风荷)
// File    : src/realtime/evolution.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the evolution of the Heisenberg operators of a piecewise-
//           constant Hamiltonian: the type, its constructors and accessors
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{FactorId, Sector, Space};
use crate::operators::{Elem, Expr};
use crate::realtime::block_layout::Layout;
use crate::realtime::history::{History, Stored};
use crate::realtime::operator_request::{OperatorEvolutionOpts, TrackSpec};
use crate::realtime::preparation::{self, PreparedEvolution};
use crate::realtime::steps::{Carrier, Propagator, Step, Steps};

use crate::budget::ensure;
use crate::dense::eigh;
use crate::realtime::block_layout::check_finite;
use crate::realtime::history::two_time;
use crate::realtime::preparation::check_inputs;
use crate::realtime::steps::{carried, propagator};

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
    pub(super) nsteps: usize,

    /// The blocks of the initial state.
    layout: Layout,

    /// The smallest eigenvalue the weights are shifted by.
    emin: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The inverse temperature of the initial state.
    pub(super) beta: f64,

    /// The eigenvalues of the blocks of `h0` shifted by `emin`, per
    /// block.
    pub(super) shifted: Vec<Vec<f64>>,

    /// The Boltzmann weights of the eigenstates of `h0`, per block.
    pub(super) weights: Vec<Vec<f64>>,

    /// The tracked annihilation operators.
    pub(super) modes: Vec<FactorId>,

    /// Whether a step Hamiltonian mixes the blocks, never on a
    /// single block.
    mixed: bool,

    /// Whether the operators were propagated directly,
    /// `A_{n+1} = U^dag A_n U`, on a single block-diagonal step.
    direct_path: bool,

    /// The connected pairs of blocks `(rows block, cols block)`.
    pub(super) pairs: Vec<(usize, usize)>,

    /// `history[op][n][pair]`: the tracked operator `op` at `t_n`
    /// between the blocks of the pair, in the eigenbasis of `h0`;
    /// `None` where it vanishes. The first `modes.len()` operators
    /// are the tracked annihilation operators, the rest the
    /// observables.
    pub(super) history: Stored,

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
        opts: &OperatorEvolutionOpts,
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
    /// on the blocks, `dt` or `beta` is not valid, a mode is not a
    /// fermion, the parents of the blocks overlap, an operator leaves
    /// the blocks or a step mixes projected blocks,
    /// `Error::CapacityExceeded` when the stored
    /// operators or the distinct steps exceed the budget, and the errors
    /// of `Expr::assemble`, `Expr::transitions` and `eigh`.
    pub fn piecewise(
        h0: &Expr,
        h_steps: &[Expr],
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &OperatorEvolutionOpts,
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
    pub(super) fn strided(
        h0: &Expr,
        h_steps: &[Expr],
        space: &Space,
        blocks: &[BlockBasis],
        tracked: TrackSpec<Expr>,
        opts: &OperatorEvolutionOpts,
        stride: usize,
    ) -> Result<OperatorEvolution, Error> {
        check_inputs(opts, h_steps.len(), space, tracked.modes)?;
        if stride == 0 || !h_steps.len().is_multiple_of(stride) {
            return Err(Error::InvalidInput(
                "OperatorEvolution: the steps must be a whole number of strides".to_owned(),
            ));
        }
        let layout = Layout::on(blocks, space)?;
        let union = layout.sector(space);
        let modes: Vec<Expr> = tracked
            .modes
            .iter()
            .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]))
            .collect();
        let operators: Vec<&Expr> = modes.iter().chain(tracked.observables).collect();
        // the two preparations produce steps of different types
        if layout.fock() {
            // the matrices on the union of the blocks, an operator leaving
            // the union refused
            let on = |expr: &Expr, time: f64, what: &str| -> Result<DenseMat, Error> {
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
            let operators: Vec<DenseMat> = operators
                .iter()
                .map(|expr| on(expr, 0.0, "a tracked operator"))
                .collect::<Result<_, Error>>()?;
            let prepared = preparation::dense(
                &first,
                operators,
                h_steps.len(),
                |k| on(&h_steps[k], k as f64 * opts.dt, "a step Hamiltonian"),
                &layout,
            )?;
            Self::evolve(&layout, prepared, tracked.modes, opts, true, stride)
        } else {
            let prepared =
                preparation::projected(h0, h_steps, &operators, space, &union, &layout, opts.dt)?;
            Self::evolve(&layout, prepared, tracked.modes, opts, true, stride)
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
    /// with a non-finite element, a non-fermionic mode or invalid `dt` or `beta`,
    /// `Error::CapacityExceeded` when the stored operators or the distinct
    /// steps exceed the budget, and the errors of `Expr::assemble` and `eigh`.
    pub fn piecewise_matrices(
        h0: &DenseMat,
        h_steps: &[DenseMat],
        space: &Space,
        tracked: TrackSpec<DenseMat>,
        opts: &OperatorEvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let step = |k: usize| Ok(h_steps[k].clone());
        Self::matrices(h0, h_steps.len(), step, space, tracked, opts)
    }

    /// Build the evolution of `OperatorEvolution::piecewise_matrices` from the
    /// `nsteps` step Hamiltonians `step(k)`.
    fn matrices(
        h0: &DenseMat,
        nsteps: usize,
        step: impl FnMut(usize) -> Result<DenseMat, Error>,
        space: &Space,
        tracked: TrackSpec<DenseMat>,
        opts: &OperatorEvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        check_inputs(opts, nsteps, space, tracked.modes)?;
        let all = Sector::new(space, &[])?;
        let layout = Layout::new(std::slice::from_ref(&BlockBasis::Fock(all.clone())), space)?;
        let mut operators = preparation::operators(space, &all, tracked.modes)?;
        operators.extend(tracked.observables.iter().cloned());
        // the steps enter one at a time: only the distinct ones stay
        let prepared = preparation::dense(h0, operators, nsteps, step, &layout)?;
        Self::evolve(&layout, prepared, tracked.modes, opts, true, 1)
    }

    /// `OperatorEvolution::piecewise_matrices` for a quench: `nt` repetitions of
    /// the step Hamiltonian `h1`.
    ///
    /// # Errors
    /// Returns the errors of `OperatorEvolution::piecewise_matrices`.
    pub fn quench_matrices(
        h0: &DenseMat,
        h1: &DenseMat,
        nt: usize,
        space: &Space,
        tracked: TrackSpec<DenseMat>,
        opts: &OperatorEvolutionOpts,
    ) -> Result<OperatorEvolution, Error> {
        let step = |_| Ok(h1.clone());
        Self::matrices(h0, nt, step, space, tracked, opts)
    }

    /// Evolve the `prepared` inputs on the `layout`: `direct`
    /// enables the direct propagation of the operators on a single
    /// distinct block-diagonal step, and the operators are stored every
    /// `stride` steps, a step of the evolution being `stride` steps of
    /// the kernel.
    fn evolve<F>(
        layout: &Layout,
        prepared: PreparedEvolution<F>,
        modes: &[FactorId],
        opts: &OperatorEvolutionOpts,
        direct: bool,
        stride: usize,
    ) -> Result<OperatorEvolution, Error>
    where
        F: FnMut(usize) -> Result<Step, Error>,
    {
        let PreparedEvolution {
            h0,
            operators,
            steps,
        } = prepared;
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
            let rotated: Vec<DenseMat> = basis
                .iter()
                .zip(u)
                .map(|(v, u)| v.adjoint().matmul(u).matmul(v))
                .collect();
            let mut current: Vec<Vec<DenseMat>> = operators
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
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    use super::super::operator_request::{OperatorEvolutionOpts, TrackSpec};
    use crate::blocks::Projection;
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Factor, Spin};
    use crate::operators::Term;
    use crate::symmetry::{SymmetryMethod, Translation};

    use super::super::history::history;
    use crate::symmetry::build_blocks;
    use crate::testing::{fock_blocks, hermitian, hubbard, hubbard_ring, ring_symmetries, whole};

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
    fn matrix(n: usize, rng: &mut Xorshift64) -> DenseMat {
        let mut a = DenseMat::zeros(n);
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
    fn commutator(a: &DenseMat, b: &DenseMat) -> f64 {
        let c = a.matmul(b).sub(&b.matmul(a));
        c.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
    }

    /// `exp(-i h dt)` and its spectrum of the Hermitian `h`.
    fn propagate(h: &DenseMat, dt: f64) -> (DenseMat, Vec<f64>, DenseMat) {
        let (evals, evecs) = eigh(h).expect("eigh");
        let mut phase = DenseMat::zeros(h.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        let u = evecs.matmul(&phase).matmul(&evecs.adjoint());
        (u, evals, evecs)
    }

    /// The thermal density matrix of the Hermitian `h0`.
    fn density(h0: &DenseMat, beta: f64) -> DenseMat {
        let (_, evals, evecs) = propagate(h0, 0.0);
        let emin = evals.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mut rho = DenseMat::zeros(h0.nrows());
        for (k, &w) in weights.iter().enumerate() {
            rho.set(k, k, Complex::from(w / z));
        }
        evecs.matmul(&rho).matmul(&evecs.adjoint())
    }

    /// The annihilation operator of the `mode` on the whole space.
    fn annihilate(space: &Space, mode: FactorId) -> DenseMat {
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
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");

        let mut w = DenseMat::identity(8);
        let mut cumulative = vec![w.clone()];
        for h in &steps {
            w = propagate(h, dt).0.matmul(&w);
            cumulative.push(w.clone());
        }
        let rho = density(&h0, beta);
        for mode in modes {
            let c = annihilate(&space, mode);
            let a: Vec<DenseMat> = cumulative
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
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let mut w = DenseMat::identity(8);
        let mut cumulative = vec![w.clone()];
        for h in &steps {
            w = propagate(h, dt).0.matmul(&w);
            cumulative.push(w.clone());
        }
        let rho = density(&h0, beta);
        // `X(t_n) = W_n^dag X W_n`
        let at = |x: &DenseMat, n: usize| cumulative[n].adjoint().matmul(x).matmul(&cumulative[n]);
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
        let operators = preparation::operators(&space, &all, &modes).expect("operators");
        let opts = OperatorEvolutionOpts::new(dt, beta);
        let layout =
            Layout::new(std::slice::from_ref(&BlockBasis::Fock(all)), &space).expect("layout");
        let material =
            preparation::dense(&m0, operators, nt, |_| Ok(m0.clone()), &layout).expect("material");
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
        let opts = OperatorEvolutionOpts::new(dt, beta);
        let dense = |steps: &[Expr]| -> OperatorEvolution {
            let m0 = h.assemble(&space, &all, &all, 0.0).expect("assemble");
            let steps: Vec<DenseMat> = steps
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
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");

        let w1 = propagate(&steps[0], dt).0;
        let w2 = propagate(&steps[1], dt).0.matmul(&w1);
        let rho = density(&h0, beta);
        for mode in modes {
            let c = annihilate(&space, mode);
            let a: Vec<DenseMat> = [DenseMat::identity(8), w1.clone(), w2.clone()]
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
            &OperatorEvolutionOpts::new(0.01, 5.0),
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
        let tight = OperatorEvolutionOpts {
            budget: total - 1,
            ..OperatorEvolutionOpts::new(0.25, 8.0)
        };
        let error = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &tight)
            .expect_err("over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == total && limit == total - 1
        ));
        // the estimate alone does not cover the step
        let former = OperatorEvolutionOpts {
            budget: estimate,
            ..OperatorEvolutionOpts::new(0.25, 8.0)
        };
        let error = OperatorEvolution::quench(&h, &h, 4, &space, &blocks, tracked, &former)
            .expect_err("the step is over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == total && limit == estimate
        ));
        let exact = OperatorEvolutionOpts {
            budget: total,
            ..OperatorEvolutionOpts::new(0.25, 8.0)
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
        let opts = OperatorEvolutionOpts {
            budget: estimate + 2 * each,
            ..OperatorEvolutionOpts::new(0.25, 8.0)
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
        let tight = OperatorEvolutionOpts {
            budget: 1024,
            ..OperatorEvolutionOpts::new(0.25, 8.0)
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
            &OperatorEvolutionOpts::new(0.25, 8.0),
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

    #[test]
    fn boson_observables_are_not_fermion_modes() {
        let space = Space::new(vec![
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 2,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("space");
        let blocks = [BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let (boson, fermion) = (FactorId::new(0), FactorId::new(1));
        let h = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
        let b = Expr::new(Complex::ONE, vec![Elem::Annihilate(boson)]);
        let opts = OperatorEvolutionOpts::new(0.1, 0.0);
        let matrix = whole(&space, &h);
        let observable = whole(&space, &b);
        let run = |modes: &[FactorId]| {
            let expressions = TrackSpec {
                modes,
                observables: std::slice::from_ref(&b),
            };
            let matrices = TrackSpec {
                modes,
                observables: std::slice::from_ref(&observable),
            };
            [
                OperatorEvolution::piecewise(&h, &[], &space, &blocks, expressions, &opts),
                OperatorEvolution::piecewise_matrices(&matrix, &[], &space, matrices, &opts),
            ]
        };
        for result in run(&[fermion]) {
            let evolution = result.expect("boson observable and fermion mode");
            let number = evolution
                .correlator(&[(0, 0, true), (0, 0, false)])
                .expect("b^dag b");
            assert!((number - Complex::ONE).abs() < 1e-13);
        }
        for id in [boson, FactorId::new(2), FactorId::new(3)] {
            for result in run(&[fermion, id]) {
                assert!(matches!(
                    result,
                    Err(Error::InvalidInput(message)) if message == format!("OperatorEvolution: the mode {} is not a fermion", id.index())
                ));
            }
        }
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
        let opts = OperatorEvolutionOpts::new(0.25, 8.0);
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
        let zero = OperatorEvolutionOpts::new(0.0, 8.0);
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &blocks, tracked, &zero).is_err());
        let cold = OperatorEvolutionOpts::new(0.25, -1.0);
        assert!(OperatorEvolution::quench(&h, &h, 2, &space, &blocks, tracked, &cold).is_err());

        let bad = DenseMat::zeros(3);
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
        let opts = OperatorEvolutionOpts::new(0.25, 8.0);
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
        let opts = OperatorEvolutionOpts::new(0.2, 5.0);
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
        let opts = OperatorEvolutionOpts::new(dt, beta);
        let h1 = h.clone() + Expr::new(Complex::from(0.3), vec![Elem::Number(FactorId::new(0))]);
        let evolution = OperatorEvolution::quench(h, &h1, nt, space, &blocks, tracked, &opts)
            .expect("the sector kept alone");
        assert_eq!(evolution.n_blocks(), 1);
        // the dense reference on the sector
        let m0 = h.assemble(space, &sector, &sector, 0.0).expect("h0");
        let m1 = h1.assemble(space, &sector, &sector, 0.0).expect("h1");
        let rho = density(&m0, beta);
        let (u, _, _) = propagate(&m1, dt);
        let mut w = DenseMat::identity(sector.len());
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
        let opts = OperatorEvolutionOpts::new(dt, beta);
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
        let mut w = DenseMat::identity(union.len());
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
        let opts = OperatorEvolutionOpts::new(0.2, 5.0);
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
            &OperatorEvolutionOpts::new(0.3, 8.0),
        )
        .expect("three steps");
        let strided = OperatorEvolution::strided(
            &h,
            &nine,
            &space,
            &blocks,
            tracked,
            &OperatorEvolutionOpts::new(0.1, 8.0),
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
                &OperatorEvolutionOpts::new(0.1, 8.0),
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
                &OperatorEvolutionOpts::new(0.1, 8.0),
                0
            )
            .expect_err("no stride")
            .to_string(),
            told
        );
    }

    /// `e^{-s (h - E_min)}` of the Hermitian `h`.
    fn decay(h: &DenseMat, s: f64) -> DenseMat {
        let (e, v) = eigh(h).expect("eigh");
        let emin = e.iter().copied().fold(f64::INFINITY, f64::min);
        let mut phase = DenseMat::zeros(e.len());
        for (k, &x) in e.iter().enumerate() {
            phase.set(k, k, Complex::from((-s * (x - emin)).exp()));
        }
        v.matmul(&phase).matmul(&v.adjoint())
    }

    /// The `U` quench of the Hubbard dimer, `U` from 0 to 1.4, the first
    /// mode tracked: the evolution and the dense `h0`, `h1` and `c`.
    fn mixed_dimer(
        nt: usize,
        dt: f64,
        beta: f64,
    ) -> (OperatorEvolution, DenseMat, DenseMat, DenseMat) {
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
            &OperatorEvolutionOpts::new(dt, beta),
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
            &OperatorEvolutionOpts::new(dt, beta),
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
