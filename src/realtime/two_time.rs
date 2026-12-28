//
// Project : RustED (风荷)
// File    : src/realtime/two_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two-time correlators of an evolution from state vectors,
//           one column of the time grid at a time, without a stored
//           operator
//

use fir::complex::Complex;

use fir::linalg::{slice_dotc, slice_norm};

use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::realtime::two_time_estimate::{RatioMoments, TwoTimeEstimate};
use crate::realtime::two_time_plan::TwoTimePlan;
use crate::realtime::two_time_request::{TwoTimeOpts, TwoTimePair, TwoTimeStart};
use crate::thermal::InitialEnsemble;

use crate::realtime::two_time_request::NAME;

use crate::realtime::state_step::advance;
use crate::realtime::two_time_start::taken;

/// The two-time correlators of an evolution at the recorded times.
#[derive(Clone, Debug)]
pub struct TwoTimeEvolution {
    /// The width of a step.
    pub dt: f64,

    /// The stride of the recorded times.
    pub stride: usize,

    /// Number of steps.
    pub nsteps: usize,

    /// The recorded times: `times[n]` is `n stride dt`.
    pub times: Vec<f64>,

    /// The largest time difference computed, in recorded steps, `None`
    /// for every pair.
    pub tau_max: Option<usize>,

    /// `values[pair][n]`: the correlators of the pair at `times[n]` and
    /// at the recorded times `m` with `n - tau_max <= m <= n`, in their
    /// order; the entry `j` is the pair `(n, n - len + 1 + j)`.
    pub values: Vec<Vec<Vec<TwoTimeEstimate>>>,

    /// The bound `sum_p b_p / Z_K` of `diagonalize_thermal` on the
    /// weight the initial state of `TwoTimeStart::Low` omits, zero for
    /// the other initial states.
    pub bound: f64,

    /// Whether `max_states` ended the enumeration of the initial state of
    /// `TwoTimeStart::Low` with states left.
    pub capped: bool,

    /// The largest difference of the norm of a propagated vector from
    /// that of its start over the steps, the diagnostic of `exp_iht`.
    pub norm_error: f64,
}

impl TwoTimeEvolution {
    /// Number of pairs.
    pub fn n_pairs(&self) -> usize {
        self.values.len()
    }

    /// Whether the pair of recorded times `(n, m)` is part of the result:
    /// `n >= m` within `tau_max`.
    pub fn computed(&self, n: usize, m: usize) -> bool {
        n < self.times.len() && self.column(n, m).is_some()
    }

    /// The correlator of the `pair` at `(times[n], times[m])`.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a pair or a recorded time that is
    /// not there and for a pair of times that is not part of the result.
    pub fn correlator(&self, pair: usize, n: usize, m: usize) -> Result<TwoTimeEstimate, Error> {
        if pair >= self.values.len() {
            return Err(Error::InvalidInput(format!(
                "TwoTimeEvolution: there is no pair {pair}"
            )));
        }
        for k in [n, m] {
            if k >= self.times.len() {
                return Err(Error::InvalidInput(format!(
                    "TwoTimeEvolution: the time index {k} is beyond the {} recorded times",
                    self.times.len()
                )));
            }
        }
        self.column(n, m)
            .map(|j| self.values[pair][n][j])
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "TwoTimeEvolution: the times ({n}, {m}) are not among the computed ones: n must not be below m and n - m not above tau_max"
                ))
            })
    }

    /// The position of the recorded time `m` in the row `n`, `None` for a
    /// pair of times that is not part of the result.
    fn column(&self, n: usize, m: usize) -> Option<usize> {
        let first = n.saturating_sub(self.tau_max.unwrap_or(n));
        (n >= m && m >= first).then(|| m - first)
    }
}

/// The two-time correlators `<X(t_n) Y(t_m)>` of the `pairs` over the
/// initial state `start` under the piecewise-constant evolution of the
/// `steps`, the step `k` acting on `[t_k, t_{k+1})` with `t_k = k dt` and
/// a coefficient depending on the time read at the start of its step, as
/// in `evolve_state`. With `U_k = e^{-i h_k dt}`, `W_n = U_{n-1} ... U_0`
/// and the states `|phi_s>` and the weights `w_s` of the initial state,
/// `|psi_k^s> = W_k |phi_s>`,
///
/// `<X(t_n) Y(t_m)> = sum_s w_s <psi_n^s| X U_{n-1} ... U_m Y |psi_m^s>`.
///
/// The correlators are taken at the recorded times `t_n = n stride dt`,
/// `n = 0 ..= nsteps / stride`, for `n >= m` within `opts.tau_max`. The
/// states at the recorded times are propagated once and kept; then for
/// every recorded `m` and every distinct `y` the image `y|psi_m^s>` is
/// propagated from `t_m` on and carried back by `x` at every recorded
/// `n`, to be read against `|psi_n^s>`. The operators are never formed
/// and every step of a propagation is `exp_iht` on its block, certified
/// to `opts.tolerance`; the cost is one propagation per pair of times and
/// per distinct `y`. `OperatorEvolution` stores the operators instead and answers any
/// pair of times at once, the path of a small space; this is the one of a
/// large.
///
/// The states live on `blocks[0]`. The blocks must be mutually orthogonal.
/// As in `dynamics_zero`, one block must contain the entire image of `y`,
/// including its projection when applicable. The correlator is zero if `y`
/// annihilates every state or `x` returns the image to a block orthogonal
/// to the initial one. An image outside the supplied blocks is refused.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no step, a width of step or a stride
/// that is not usable, steps that are not a whole number of strides, no
/// block, empty or overlapping blocks, no pair, a `tau_max` that is not
/// below the recorded times, an initial state that cannot be taken and an
/// image that lies in none of the blocks; `Error::CapacityExceeded` when
/// the initial ensemble, jumps, history, results, step operators and
/// workspaces do not fit `opts.budget`; the errors of thermal preparation,
/// `diagonalize_thermal`, `Action::on_block_within`, `BlockTransition::apply`
/// and `exp_iht`.
#[allow(clippy::too_many_arguments)]
pub fn evolve_two_time(
    space: &Space,
    steps: &[Expr],
    blocks: &[BlockBasis],
    start: &TwoTimeStart<'_>,
    pairs: &[TwoTimePair<'_>],
    dt: f64,
    stride: usize,
    opts: &TwoTimeOpts,
) -> Result<TwoTimeEvolution, Error> {
    check(space, steps, blocks, pairs, dt, stride)?;
    let state = &blocks[0];
    let nsteps = steps.len();
    let plan = TwoTimePlan::build(space, steps, blocks, start, pairs, stride, opts)?;
    let (recorded, tau) = (plan.recorded, plan.tau);
    let InitialEnsemble {
        states,
        weights,
        without_first,
        bound,
        capped,
    } = taken(space, state, start, plan.initial_budget)?;
    let mut values = triangle(
        recorded,
        tau,
        pairs.len(),
        TwoTimeEstimate {
            mean: Complex::ZERO,
            error: 0.0,
        },
    );
    let mut moments = if without_first.len() > 1 {
        triangle(recorded, tau, pairs.len(), RatioMoments::default())
    } else {
        Vec::new()
    };
    let (mut odds_sum, mut odds_squares) = (0.0, 0.0);
    let mut norm_error = 0.0;
    for (r, (&weight, phi)) in weights.iter().zip(&states).enumerate() {
        let odds = if r == 0 || moments.is_empty() {
            0.0
        } else {
            weight / (1.0 - weight)
        };
        odds_sum += odds;
        odds_squares += odds * odds;
        // the state at every recorded time, propagated once
        let mut kept = Vec::with_capacity(recorded);
        kept.push(phi.clone());
        let mut psi = phi.clone();
        for (k, step) in steps.iter().enumerate() {
            let (action, propagator) = plan.step(space, step, k as f64 * dt, state)?;
            psi = advance(&psi, &action, dt, &propagator, &mut norm_error)?;
            if (k + 1) % stride == 0 {
                kept.push(psi.clone());
            }
        }
        drop(psi);
        for (m, psi) in kept.iter().enumerate() {
            for group in &plan.groups {
                let image = &blocks[group.to];
                let mut y = group.ket.apply(NAME, psi, state, image)?;
                // A zero image still contributes to the centered moments.
                let zero = slice_norm(&y) == 0.0;
                let last = m.saturating_add(tau).min(recorded - 1);
                for (n, later) in kept.iter().enumerate().take(last + 1).skip(m) {
                    let j = m - n.saturating_sub(tau);
                    for &(p, ref bra) in &group.bras {
                        let value = if zero {
                            Complex::ZERO
                        } else {
                            let back = bra.apply(NAME, &y, image, state)?;
                            slice_dotc(later, &back)
                        };
                        values[p][n][j].mean += value.scale(weight);
                        if !moments.is_empty() {
                            moments[p][n][j].add(r, value, odds, without_first[r]);
                        }
                    }
                    if !zero && n < last {
                        for (s, step) in steps.iter().enumerate().skip(n * stride).take(stride) {
                            let (action, propagator) =
                                plan.step(space, step, s as f64 * dt, image)?;
                            y = advance(&y, &action, dt, &propagator, &mut norm_error)?;
                        }
                    }
                }
            }
        }
    }

    let draws = states.len() as f64;
    for (estimate, spread) in values
        .iter_mut()
        .flatten()
        .flatten()
        .zip(moments.iter().flatten().flatten())
    {
        estimate.error = spread.error(estimate.mean, draws, odds_sum, odds_squares);
    }
    let times = (0..recorded).map(|n| (n * stride) as f64 * dt).collect();
    Ok(TwoTimeEvolution {
        dt,
        stride,
        nsteps,
        times,
        tau_max: opts.tau_max,
        values,
        bound,
        capped,
        norm_error,
    })
}

/// What an evolution needs: steps, a block of the state, pairs, a width of
/// step and a stride.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for any of them that is not usable.
fn check(
    space: &Space,
    steps: &[Expr],
    blocks: &[BlockBasis],
    pairs: &[TwoTimePair<'_>],
    dt: f64,
    stride: usize,
) -> Result<(), Error> {
    if steps.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{NAME}: at least one step is needed"
        )));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{NAME}: the step must be finite and positive, got {dt}"
        )));
    }
    if stride == 0 {
        return Err(Error::InvalidInput(format!(
            "{NAME}: the stride must be at least 1"
        )));
    }
    if !steps.len().is_multiple_of(stride) {
        return Err(Error::InvalidInput(format!(
            "{NAME}: the steps must be a whole number of strides"
        )));
    }
    let Some(state) = blocks.first() else {
        return Err(Error::InvalidInput(format!(
            "{NAME}: at least one block is needed, the first the block of the state"
        )));
    };
    if state.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{NAME}: the block of the state holds no state"
        )));
    }
    BlockDecomposition::check(space, blocks, NAME)?;
    if pairs.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{NAME}: at least one pair is needed"
        )));
    }
    Ok(())
}

/// The rows of the results: for every one of `count` pairs the row `n`
/// holds the recorded times `m` with `n - tau <= m <= n`, `value` in each.
fn triangle<T: Clone>(recorded: usize, tau: usize, count: usize, value: T) -> Vec<Vec<Vec<T>>> {
    (0..count)
        .map(|_| {
            (0..recorded)
                .map(|n| vec![value.clone(); n - n.saturating_sub(tau) + 1])
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::mem::size_of;

    use fir::linalg::DenseMat;
    use fir::rng::{Rng, Xorshift64};

    use super::super::two_time_request::{TwoTimeOpts, TwoTimePair, TwoTimeStart};
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Factor, FactorId, Sector, Spin};
    use crate::krylov::EigensolverOpts;
    use crate::operators::{Elem, Term};
    use crate::symmetry::SymmetryMethod;

    use crate::budget::DENSE_BUDGET;

    use crate::assembly::jump_of;
    use crate::dense::eigh;
    use crate::greens::evolve_greens;
    use crate::sampling::gaussian_start;
    use crate::symmetry::build_blocks;
    use crate::testing::{fock_blocks, hubbard, hubbard_ring, ring_symmetries};

    /// The Hubbard chain of three sites: its space, the Hamiltonian of the
    /// initial state and the one of the steps.
    fn chain() -> (Space, Expr, Expr) {
        let (space, h0) = hubbard(3, 1.0, 4.0, 2.0);
        let (_, h1) = hubbard(3, 1.0, 2.0, 2.0);
        (space, h0, h1)
    }

    /// The Fock blocks of the `space` with the sector of `charges` first,
    /// the sector given apart.
    fn blocks_of(space: &Space, charges: &[Charge]) -> (Vec<BlockBasis>, BlockBasis) {
        let state = BlockBasis::Fock(Sector::new(space, charges).expect("sector"));
        let mut blocks = fock_blocks(space);
        let at = blocks
            .iter()
            .position(|block| block.sector().states() == state.sector().states())
            .expect("the sector is among the blocks");
        blocks.swap(0, at);
        (blocks, state)
    }

    /// The annihilation operator of the `mode`.
    fn annihilate(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
    }

    /// The creation operator of the `mode`.
    fn create(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
    }

    /// A vector of the `dim` independent numbers of the `rng`.
    fn noise(dim: usize, rng: &mut Xorshift64) -> Vec<Complex> {
        (0..dim)
            .map(|_| Complex::new(rng.next_f64(), rng.next_f64()))
            .collect()
    }

    /// The whole space as one sector.
    fn whole(space: &Space) -> Sector {
        Sector::new(space, &[]).expect("the whole space")
    }

    /// The positions of the states of the Fock block `basis` in the `space`.
    fn places(basis: &BlockBasis, whole: &Sector) -> Vec<usize> {
        basis
            .sector()
            .states()
            .iter()
            .map(|&s| whole.position(s).expect("a state of the space"))
            .collect()
    }

    /// The state `psi` of the block at the positions `places` of the whole
    /// space of the dimension `dim`.
    fn embedded(places: &[usize], psi: &[Complex], dim: usize) -> Vec<Complex> {
        let mut found = vec![Complex::ZERO; dim];
        for (&at, &z) in places.iter().zip(psi) {
            found[at] = z;
        }
        found
    }

    /// `exp(-i h dt)` of the Hermitian `h`.
    fn exponential(h: &DenseMat, dt: f64) -> DenseMat {
        let (evals, evecs) = eigh(h).expect("eigh");
        let mut phase = DenseMat::zeros(h.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        evecs.matmul(&phase).matmul(&evecs.adjoint())
    }

    /// `op v`.
    fn applied(op: &DenseMat, v: &[Complex]) -> Vec<Complex> {
        (0..op.nrows())
            .map(|i| (0..v.len()).map(|j| op.get(i, j) * v[j]).sum())
            .collect()
    }

    /// `sum_s w_s <phi_s|op|phi_s>` over the states of the whole space.
    fn traced(op: &DenseMat, states: &[(f64, Vec<Complex>)]) -> Complex {
        states
            .iter()
            .map(|&(w, ref phi)| Complex::from(w) * slice_dotc(phi, &applied(op, phi)))
            .sum()
    }

    /// `found` against `expected` within the `tolerance`.
    fn near(found: Complex, expected: Complex, tolerance: f64, what: &str) {
        let missed = (found - expected).abs();
        assert!(
            missed <= tolerance,
            "{what}: {found} against {expected}, missed {missed:e}"
        );
    }

    /// The evolution of the `steps` on the whole space by full matrices:
    /// the carriers of the recorded times.
    struct Carriers {
        /// `W_n = U_{n-1} ... U_0` at every recorded time.
        carriers: Vec<DenseMat>,
    }

    impl Carriers {
        /// The evolution of the `steps` of the width `dt`, recorded every
        /// `stride` steps.
        fn new(space: &Space, whole: &Sector, steps: &[Expr], dt: f64, stride: usize) -> Carriers {
            let mut carriers = vec![DenseMat::identity(whole.len())];
            let mut w = DenseMat::identity(whole.len());
            for (k, step) in steps.iter().enumerate() {
                let h = step
                    .clone()
                    .freeze(k as f64 * dt)
                    .assemble(space, whole, whole, 0.0)
                    .expect("assembled");
                w = exponential(&h, dt).matmul(&w);
                if (k + 1) % stride == 0 {
                    carriers.push(w.clone());
                }
            }
            Carriers { carriers }
        }

        /// `W_n^dag op W_n`, the operator at the recorded time `n`.
        fn at(&self, op: &DenseMat, n: usize) -> DenseMat {
            self.carriers[n]
                .adjoint()
                .matmul(op)
                .matmul(&self.carriers[n])
        }
    }

    /// The exact thermal state of `h0` at the inverse temperature `beta` on
    /// a Fock sector, as the initial state `evolve_two_time` takes.
    fn thermal<'a>(h0: &'a Expr, beta: f64) -> TwoTimeStart<'a> {
        TwoTimeStart::Low {
            h0,
            beta,
            cutoff: 0.0,
            max_states: usize::MAX,
            eigensolver: EigensolverOpts::default(),
        }
    }

    /// The two-time correlators of five pairs over a mixture of two states
    /// of the two-particle sector of the chain under a quench, at four
    /// recorded times: the pairs across the neighbouring sectors,
    /// `<c_0 c_1^dag>` and `<c_0^dag c_1>`, and those within the sector,
    /// of the densities, of two exchange terms and `<c_0 c_0^dag>`, are
    /// those of the full matrices of the whole space within `1e-10`.
    /// Nothing is sampled, and the other half of the grid is not computed.
    #[test]
    fn the_pairs_match_the_dense_reference() {
        let (space, _, h1) = chain();
        let (blocks, state) = blocks_of(&space, &[Charge::NFermion(2)]);
        assert_eq!(state.len(), 15);
        let mut rng = Xorshift64::new(0x0123_4567_89AB_CDEF);
        let (one, two) = (noise(state.len(), &mut rng), noise(state.len(), &mut rng));
        let start = TwoTimeStart::States(vec![(0.7, one.clone()), (0.3, two.clone())]);
        let (c0, c1, d0, d1) = (annihilate(0), annihilate(1), create(0), create(1));
        let number = |mode: usize| Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(mode))]);
        let exchange = |from: usize, to: usize| {
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(to)),
                    Elem::Annihilate(FactorId::new(from)),
                ],
            )
        };
        let (n0, n2, e10, e32) = (number(0), number(2), exchange(1, 0), exchange(3, 2));
        let pairs = [
            TwoTimePair { x: &c0, y: &d1 },
            TwoTimePair { x: &d0, y: &c1 },
            TwoTimePair { x: &n0, y: &n2 },
            TwoTimePair { x: &e10, y: &e32 },
            TwoTimePair { x: &c0, y: &d0 },
        ];
        let steps = vec![h1.clone(); 6];
        let (dt, stride) = (0.3, 2);
        let found = evolve_two_time(
            &space,
            &steps,
            &blocks,
            &start,
            &pairs,
            dt,
            stride,
            &TwoTimeOpts::default(),
        )
        .expect("evolved");
        assert_eq!(found.nsteps, 6);
        assert_eq!(
            found.times,
            (0..4).map(|n| (n * stride) as f64 * dt).collect::<Vec<_>>()
        );
        assert_eq!(found.n_pairs(), pairs.len());
        assert!(found.norm_error <= 1e-12, "{}", found.norm_error);
        // the reference on the whole space
        let space_whole = whole(&space);
        let at = places(&state, &space_whole);
        let states =
            [(0.7, &one), (0.3, &two)].map(|(w, psi)| (w, embedded(&at, psi, space_whole.len())));
        let carriers = Carriers::new(&space, &space_whole, &steps, dt, stride);
        assert_eq!(carriers.carriers.len(), 4);
        for (p, pair) in pairs.iter().enumerate() {
            let x = pair
                .x
                .assemble(&space, &space_whole, &space_whole, 0.0)
                .expect("x");
            let y = pair
                .y
                .assemble(&space, &space_whole, &space_whole, 0.0)
                .expect("y");
            for n in 0..4 {
                let xn = carriers.at(&x, n);
                for m in 0..=n {
                    let expected = traced(&xn.matmul(&carriers.at(&y, m)), &states);
                    let what = format!("the pair {p} at ({n}, {m})");
                    near(
                        found.correlator(p, n, m).expect("computed").mean,
                        expected,
                        1e-10,
                        &what,
                    );
                }
            }
        }
        assert!(
            found
                .values
                .iter()
                .flatten()
                .flatten()
                .all(|value| value.error == 0.0)
        );
        assert_eq!(found.bound, 0.0);
        assert!(!found.capped);
        // the other half of the grid, and what is not there
        assert!(found.correlator(0, 0, 1).is_err());
        assert!(!found.computed(0, 1));
        assert!(found.computed(1, 1));
        assert!(found.computed(3, 0));
        assert!(!found.computed(4, 4));
        assert!(found.correlator(pairs.len(), 0, 0).is_err());
        assert!(found.correlator(0, 4, 0).is_err());
    }

    /// The Green's functions of three modes from the exact thermal state
    /// under the quench: `G^>`, `G^<`, `G^R` at every pair of the recorded
    /// times, `n < m` included, and the occupations are those of the full
    /// matrices of the whole space over the thermal state of the sector
    /// within `1e-10`, and `G^R(t, t) = -i`.
    #[test]
    fn the_greens_match_the_dense_reference() {
        let (space, h0, h1) = chain();
        let (blocks, state) = blocks_of(&space, &[Charge::NFermion(2)]);
        let beta = 2.0;
        let start = thermal(&h0, beta);
        let modes = [FactorId::new(0), FactorId::new(1), FactorId::new(4)];
        let steps = vec![h1.clone(); 6];
        let (dt, stride) = (0.3, 2);
        let found = evolve_greens(
            &space,
            &steps,
            &blocks,
            &start,
            &modes,
            dt,
            stride,
            &TwoTimeOpts::default(),
        )
        .expect("the Green's functions");
        assert_eq!(found.modes(), &modes[..]);
        assert_eq!(found.times().len(), 4);
        assert_eq!(
            (found.dt(), found.stride(), found.nsteps()),
            (dt, stride, 6)
        );
        assert!(!found.capped());
        assert_eq!(found.bound(), 0.0);
        // the thermal state of h0 on the sector by its dense spectrum
        let block = h0
            .assemble(&space, state.sector(), state.sector(), 0.0)
            .expect("assembled");
        let (evals, evecs) = eigh(&block).expect("eigh");
        let weights: Vec<f64> = evals
            .iter()
            .map(|e| (-beta * (e - evals[0])).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let space_whole = whole(&space);
        let positions = places(&state, &space_whole);
        let states: Vec<(f64, Vec<Complex>)> = (0..state.len())
            .map(|i| {
                let phi: Vec<Complex> = (0..state.len()).map(|r| evecs.get(r, i)).collect();
                (
                    weights[i] / total,
                    embedded(&positions, &phi, space_whole.len()),
                )
            })
            .collect();
        let carriers = Carriers::new(&space, &space_whole, &steps, dt, stride);
        for a in modes {
            let ca = annihilate(a.index())
                .assemble(&space, &space_whole, &space_whole, 0.0)
                .expect("c");
            for b in modes {
                let cb = annihilate(b.index())
                    .assemble(&space, &space_whole, &space_whole, 0.0)
                    .expect("c");
                for n in 0..4 {
                    let can = carriers.at(&ca, n);
                    for m in 0..4 {
                        let cbm = carriers.at(&cb, m);
                        let gtr =
                            traced(&can.matmul(&cbm.adjoint()), &states) * Complex::new(0.0, -1.0);
                        let les =
                            traced(&cbm.adjoint().matmul(&can), &states) * Complex::new(0.0, 1.0);
                        let ret = if n >= m { gtr - les } else { Complex::ZERO };
                        let at = format!("({n}, {m})");
                        near(
                            found.greens_gtr(a, b, n, m).expect("G^>"),
                            gtr,
                            1e-10,
                            &format!("G^> at {at}"),
                        );
                        near(
                            found.greens_les(a, b, n, m).expect("G^<"),
                            les,
                            1e-10,
                            &format!("G^< at {at}"),
                        );
                        near(
                            found.greens_ret(a, b, n, m).expect("G^R"),
                            ret,
                            1e-10,
                            &format!("G^R at {at}"),
                        );
                    }
                }
            }
            for n in 0..4 {
                let can = carriers.at(&ca, n);
                near(
                    found.occupation(a, n).expect("the occupation"),
                    traced(&can.adjoint().matmul(&can), &states),
                    1e-10,
                    "<c^dag c>",
                );
                near(
                    found.greens_ret(a, a, n, n).expect("G^R"),
                    Complex::new(0.0, -1.0),
                    1e-10,
                    "G^R(t, t)",
                );
            }
        }
    }

    /// The equal-time occupation of a single mode with H = n + offset.
    fn sampled_occupation(
        beta: f64,
        samples: usize,
        krylov: usize,
        offset: f64,
    ) -> TwoTimeEstimate {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        let n = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let h0 = n.clone() + Expr::new(Complex::from(offset), vec![]);
        let start = TwoTimeStart::Thermal {
            h0: &h0,
            beta,
            samples,
            seed: 7,
            krylov,
        };
        evolve_two_time(
            &space,
            std::slice::from_ref(&n),
            &[BlockBasis::Fock(whole(&space))],
            &start,
            &[TwoTimePair { x: &n, y: &n }],
            0.1,
            1,
            &TwoTimeOpts {
                tau_max: Some(0),
                ..TwoTimeOpts::default()
            },
        )
        .expect("evolution")
        .correlator(0, 0, 0)
        .expect("occupation")
    }

    #[test]
    fn the_thermal_occupation_is_a_ratio_of_traces() {
        let found = sampled_occupation(2.0, 16_384, 2, 0.0);
        let exact = 1.0 / (1.0 + 2.0f64.exp());
        near(
            found.mean,
            Complex::from(exact),
            0.005,
            "canonical occupation",
        );
        assert!(found.error > 0.0 && found.error < 0.005);
    }

    /// At Krylov dimension one the Ritz value is the occupation of the
    /// start vector itself. Each sample has a different energy shift.
    #[test]
    fn the_thermal_error_resamples_the_ratio_with_its_denominator() {
        let p = [0, 1, 2, 3].map(|r| gaussian_start(7, 0, r, 2, &[])[1].abs().powi(2));
        let ratio = |omit: usize| {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for (r, &value) in p.iter().enumerate() {
                if r != omit {
                    let weight = (-3.0 * value).exp();
                    numerator += weight * value;
                    denominator += weight;
                }
            }
            numerator / denominator
        };
        let without = [0, 1, 2, 3].map(ratio);
        let center = without.iter().sum::<f64>() / 4.0;
        let error = (0.75 * without.iter().map(|x| (x - center).powi(2)).sum::<f64>()).sqrt();
        let found = sampled_occupation(3.0, 4, 1, -1000.0);
        near(found.mean, Complex::from(ratio(4)), 1e-12, "shifted ratio");
        assert!((found.error - error).abs() < 1e-12, "{found:?} vs {error}");
    }

    #[test]
    fn the_thermal_trace_survives_a_single_dominant_draw() {
        let [a, b] = [0, 1].map(|r| gaussian_start(7, 0, r, 2, &[])[1].abs().powi(2));
        let found = sampled_occupation(f64::MAX, 2, 1, -10.0);
        near(
            found.mean,
            Complex::from(a.min(b)),
            1e-12,
            "lowest Ritz value",
        );
        assert!(
            (found.error - 0.5 * (a - b).abs()).abs() < 1e-12,
            "{found:?}"
        );
    }

    /// The canonical thermal pure quantum states against the exact thermal
    /// state: twenty-four start vectors of forty Krylov vectors, every
    /// correlator of the pairs of the Green's functions within five
    /// standard errors of the exact one, every standard error positive.
    #[test]
    fn the_thermal_start_comes_within_its_error_bars() {
        let (space, h0, h1) = chain();
        let (blocks, _) = blocks_of(&space, &[Charge::NFermion(2)]);
        let (beta, modes) = (2.0, [FactorId::new(0), FactorId::new(1)]);
        let steps = vec![h1.clone(); 6];
        let (dt, stride, opts) = (0.3, 2, TwoTimeOpts::default());
        let exact = evolve_greens(
            &space,
            &steps,
            &blocks,
            &thermal(&h0, beta),
            &modes,
            dt,
            stride,
            &opts,
        )
        .expect("exact");
        let sampled = evolve_greens(
            &space,
            &steps,
            &blocks,
            &TwoTimeStart::Thermal {
                h0: &h0,
                beta,
                samples: 24,
                seed: 7,
                krylov: 40,
            },
            &modes,
            dt,
            stride,
            &opts,
        )
        .expect("sampled");
        let count = exact.evolution().n_pairs();
        let mut positive = 0;
        for p in 0..count {
            for n in 0..4 {
                for m in 0..=n {
                    let (e, s) = (
                        exact.evolution().correlator(p, n, m).expect("exact"),
                        sampled.evolution().correlator(p, n, m).expect("sampled"),
                    );
                    assert_eq!(e.error, 0.0);
                    positive += usize::from(s.error > 0.0);
                    let missed = (s.mean - e.mean).abs();
                    assert!(
                        missed <= 5.0 * s.error + 1e-12,
                        "the pair {p} at ({n}, {m}): {} against {}, missed {missed:e}, the bar {}",
                        s.mean,
                        e.mean,
                        s.error
                    );
                }
            }
        }
        assert_eq!(positive, count * 10, "every entry is sampled");
    }

    /// The image of |0> under 1 + c^dag is in the second block, but
    /// returning through the identity still has unit overlap with |0>.
    #[test]
    fn a_different_return_block_must_be_orthogonal_to_the_initial_block() {
        use crate::blocks::Projection;

        use crate::operators::constant;

        let (space, _) = crate::testing::modes(1);
        let column = |values: &[f64]| {
            let matrix = DenseMat::from_real(2, 1, values);
            BlockBasis::Projected(Projection::new(whole(&space), matrix).expect("column"))
        };
        let blocks = [
            column(&[1.0, 0.0]),
            column(&[std::f64::consts::FRAC_1_SQRT_2; 2]),
        ];
        let x = constant(Complex::ONE);
        let y = x.clone() + create(0);
        let result = evolve_two_time(
            &space,
            &[Expr::default()],
            &blocks,
            &TwoTimeStart::States(vec![(1.0, vec![Complex::ONE])]),
            &[TwoTimePair { x: &x, y: &y }],
            0.1,
            1,
            &TwoTimeOpts::default(),
        );
        assert!(
            matches!(&result, Err(Error::InvalidInput(message)) if message.contains("overlap")),
            "{result:?}"
        );
    }

    /// The block among the `candidates` the operator `expr` maps the
    /// projected block `state` into: the first whose restriction keeps the
    /// whole image of the `probe`.
    fn image_block(
        space: &Space,
        state: &BlockBasis,
        candidates: &[BlockBasis],
        expr: &Expr,
        probe: &[Complex],
    ) -> BlockBasis {
        for candidate in candidates {
            let blocks = [state.clone(), candidate.clone()];
            let Ok(jump) = jump_of(NAME, space, &blocks, 0, expr, DENSE_BUDGET, DENSE_BUDGET)
            else {
                continue;
            };
            if jump.apply(NAME, probe, state, candidate).is_ok() {
                return candidate.clone();
            }
        }
        panic!("no candidate holds the image of the operator");
    }

    /// The momentum blocks of the ring of four sites against the Fock
    /// sectors: from the lowest state of a momentum block of the sector
    /// `(1, 1)` under a quench, the correlators of the pairs of a momentum
    /// mode with its adjoint, the images in the momentum blocks of the
    /// sectors `(2, 1)` and `(0, 1)`, are those of the Fock sectors with
    /// the state lifted to its sector within `1e-10`. The low states need
    /// a Fock sector.
    #[test]
    fn momentum_blocks_are_the_fock_sectors() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let (space, h0) = (&model.space, &model.hamiltonian);
        let quench = hubbard_ring(4, 1.0, 2.0, 2.0).hamiltonian;
        let momenta = build_blocks(
            space,
            h0,
            &ring_symmetries(&model, 4),
            &[SymmetryMethod::Numbers, SymmetryMethod::Translation],
        )
        .expect("the momentum blocks");
        let sector = |up: usize, down: usize| {
            Sector::new(space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector")
        };
        let resolved = |up: usize, down: usize| -> Vec<BlockBasis> {
            let parent = sector(up, down);
            momenta
                .iter()
                .filter(|block| block.sector().states() == parent.states())
                .cloned()
                .collect()
        };
        let candidates = resolved(1, 1);
        assert_eq!(candidates.len(), 4);
        let state = candidates[0].clone();
        assert!(matches!(state, BlockBasis::Projected(_)));
        // the momentum `pi / 2` on the spin up
        let fourier = |create: bool| {
            Expr::from_terms(
                (0..4)
                    .map(|site| {
                        let mode = model.mode(site, Spin::Up);
                        let elem = if create {
                            Elem::Create(mode)
                        } else {
                            Elem::Annihilate(mode)
                        };
                        Term::new(
                            Complex::from_polar(0.5, std::f64::consts::FRAC_PI_2 * site as f64),
                            vec![elem],
                        )
                    })
                    .collect(),
            )
        };
        // the annihilation operator of the momentum is the adjoint of its
        // creation: it carries the image back into the block of the state
        let created = fourier(true);
        let annihilated = created.dagger();
        // the lowest state of the block, a state of a momentum
        let block = h0
            .assemble_projected(space, &state, &state, 0.0)
            .expect("assembled");
        let (_, evecs) = eigh(&block).expect("eigh");
        let psi: Vec<Complex> = (0..state.len()).map(|r| evecs.get(r, 0)).collect();
        let mut rng = Xorshift64::new(0x1234_5678_9ABC_DEF0);
        let probe = noise(state.len(), &mut rng);
        let added = image_block(space, &state, &resolved(2, 1), &created, &probe);
        let removed = image_block(space, &state, &resolved(0, 1), &annihilated, &probe);
        let pairs = [
            TwoTimePair {
                x: &annihilated,
                y: &created,
            },
            TwoTimePair {
                x: &created,
                y: &annihilated,
            },
        ];
        let steps = vec![quench.clone(); 6];
        let (dt, stride, opts) = (0.25, 3, TwoTimeOpts::default());
        let blocks = [state.clone(), added, removed];
        let start = TwoTimeStart::States(vec![(1.0, psi.clone())]);
        let resolved_evolution =
            evolve_two_time(space, &steps, &blocks, &start, &pairs, dt, stride, &opts)
                .expect("the momentum blocks");
        assert!(matches!(
            evolve_two_time(
                space,
                &steps,
                &blocks,
                &thermal(h0, 2.0),
                &pairs,
                dt,
                stride,
                &opts
            ),
            Err(Error::InvalidInput(_))
        ));
        // the same on the Fock sectors, the state lifted to its sector
        let lifting = state.lift(&psi).expect("lifted");
        let fock = [
            BlockBasis::Fock(sector(1, 1)),
            BlockBasis::Fock(sector(2, 1)),
            BlockBasis::Fock(sector(0, 1)),
        ];
        let start = TwoTimeStart::States(vec![(1.0, lifting)]);
        let fock_evolution =
            evolve_two_time(space, &steps, &fock, &start, &pairs, dt, stride, &opts)
                .expect("the Fock sectors");
        assert_eq!(resolved_evolution.times.len(), 3);
        for p in 0..pairs.len() {
            for n in 0..3 {
                for m in 0..=n {
                    let what = format!("the pair {p} at ({n}, {m})");
                    near(
                        resolved_evolution
                            .correlator(p, n, m)
                            .expect("resolved")
                            .mean,
                        fock_evolution.correlator(p, n, m).expect("Fock").mean,
                        1e-10,
                        &what,
                    );
                }
            }
        }
    }

    /// The limit of the time difference: with `tau_max = 1` the pairs
    /// within one recorded step are those of the evolution without the
    /// limit, on either side of the diagonal, and the others are refused.
    #[test]
    fn the_time_difference_limit_keeps_the_near_pairs() {
        let (space, h0, h1) = chain();
        let (blocks, _) = blocks_of(&space, &[Charge::NFermion(2)]);
        let modes = [FactorId::new(0)];
        let steps = vec![h1.clone(); 6];
        let start = thermal(&h0, 2.0);
        let (dt, stride) = (0.3, 2);
        let full = evolve_greens(
            &space,
            &steps,
            &blocks,
            &start,
            &modes,
            dt,
            stride,
            &TwoTimeOpts::default(),
        )
        .expect("every pair");
        let near = evolve_greens(
            &space,
            &steps,
            &blocks,
            &start,
            &modes,
            dt,
            stride,
            &TwoTimeOpts {
                tau_max: Some(1),
                ..TwoTimeOpts::default()
            },
        )
        .expect("the near pairs");
        assert_eq!(near.tau_max(), Some(1));
        let mode = modes[0];
        for n in 0..4 {
            for m in 0..4 {
                assert_eq!(
                    near.evolution().computed(n, m),
                    n >= m && n - m <= 1,
                    "the pair ({n}, {m})"
                );
                let (limited, every) = (
                    near.greens_gtr(mode, mode, n, m),
                    full.greens_gtr(mode, mode, n, m),
                );
                if n.abs_diff(m) <= 1 {
                    let (limited, every) = (limited.expect("inside"), every.expect("inside"));
                    assert!(
                        (limited - every).abs() <= 1e-14,
                        "({n}, {m}): {limited} against {every}"
                    );
                } else {
                    assert!(limited.is_err(), "the pair ({n}, {m})");
                }
            }
        }
        // the diagonal alone keeps the occupations
        let diagonal = evolve_greens(
            &space,
            &steps,
            &blocks,
            &start,
            &modes,
            dt,
            stride,
            &TwoTimeOpts {
                tau_max: Some(0),
                ..TwoTimeOpts::default()
            },
        )
        .expect("the diagonal");
        assert_eq!(
            diagonal.evolution().values[0]
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            vec![1; 4]
        );
        let (limited, every) = (
            diagonal.occupation(mode, 3).expect("occupation"),
            full.occupation(mode, 3).expect("occupation"),
        );
        assert!(
            (limited - every).abs() <= 1e-14,
            "{limited} against {every}"
        );
    }

    /// What cannot be evolved is refused: no step, a step or a stride that
    /// is not usable, steps that are not a whole number of strides, no
    /// block, an image that is in none of the blocks, no pair, a `tau_max`
    /// that is not below the recorded times, states that cannot be taken,
    /// a thermal start without sample or Krylov vector, no mode, a mode or
    /// a time that is not there.
    #[test]
    fn what_cannot_be_evolved_is_refused() {
        let (space, h0, h1) = chain();
        let (blocks, state) = blocks_of(&space, &[Charge::NFermion(2)]);
        let steps = vec![h1.clone(); 4];
        let (c0, d1) = (annihilate(0), create(1));
        let pairs = [TwoTimePair { x: &c0, y: &d1 }];
        let psi = vec![Complex::ONE; state.len()];
        let start = TwoTimeStart::States(vec![(1.0, psi.clone())]);
        let opts = TwoTimeOpts::default();
        let refused =
            |found: Result<TwoTimeEvolution, Error>| matches!(found, Err(Error::InvalidInput(_)));
        assert!(refused(evolve_two_time(
            &space,
            &[],
            &blocks,
            &start,
            &pairs,
            0.3,
            2,
            &opts
        )));
        assert!(refused(evolve_two_time(
            &space, &steps, &blocks, &start, &pairs, 0.0, 2, &opts
        )));
        assert!(refused(evolve_two_time(
            &space, &steps, &blocks, &start, &pairs, 0.3, 0, &opts
        )));
        assert!(refused(evolve_two_time(
            &space, &steps, &blocks, &start, &pairs, 0.3, 3, &opts
        )));
        assert!(refused(evolve_two_time(
            &space,
            &steps,
            &[],
            &start,
            &pairs,
            0.3,
            2,
            &opts
        )));
        // a block without a state among the blocks of the images
        let empty = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(empty.is_empty());
        assert!(refused(evolve_two_time(
            &space,
            &steps,
            &[state.clone(), empty],
            &start,
            &pairs,
            0.3,
            2,
            &opts
        )));
        // the image of the creation operator is in none of the blocks
        assert!(refused(evolve_two_time(
            &space,
            &steps,
            std::slice::from_ref(&state),
            &start,
            &pairs,
            0.3,
            2,
            &opts
        )));
        assert!(refused(evolve_two_time(
            &space,
            &steps,
            &blocks,
            &start,
            &[],
            0.3,
            2,
            &opts
        )));
        assert!(refused(evolve_two_time(
            &space,
            &steps,
            &blocks,
            &start,
            &pairs,
            0.3,
            2,
            &TwoTimeOpts {
                tau_max: Some(3),
                ..opts
            }
        )));
        let wrong = |list: Vec<(f64, Vec<Complex>)>| {
            refused(evolve_two_time(
                &space,
                &steps,
                &blocks,
                &TwoTimeStart::States(list),
                &pairs,
                0.3,
                2,
                &opts,
            ))
        };
        assert!(wrong(vec![]));
        assert!(wrong(vec![(1.0, vec![Complex::ONE; state.len() - 1])]));
        assert!(wrong(vec![(1.0, vec![Complex::ZERO; state.len()])]));
        assert!(wrong(vec![(
            1.0,
            vec![Complex::new(f64::NAN, 0.0); state.len()]
        )]));
        assert!(wrong(vec![(
            1.0,
            vec![Complex::from(f64::MAX); state.len()]
        )]));
        assert!(wrong(vec![(f64::NAN, psi.clone())]));
        assert!(wrong(vec![(-1.0, psi.clone())]));
        assert!(wrong(vec![(0.0, psi.clone())]));
        let thermal = |beta: f64, samples: usize, krylov: usize| {
            refused(evolve_two_time(
                &space,
                &steps,
                &blocks,
                &TwoTimeStart::Thermal {
                    h0: &h0,
                    beta,
                    samples,
                    seed: 1,
                    krylov,
                },
                &pairs,
                0.3,
                2,
                &opts,
            ))
        };
        assert!(thermal(-1.0, 4, 40));
        assert!(thermal(1.0, 0, 40));
        assert!(thermal(1.0, 4, 0));
        // the Green's functions
        assert!(matches!(
            evolve_greens(&space, &steps, &blocks, &start, &[], 0.3, 2, &opts),
            Err(Error::InvalidInput(_))
        ));
        let modes = [FactorId::new(0)];
        let found =
            evolve_greens(&space, &steps, &blocks, &start, &modes, 0.3, 2, &opts).expect("found");
        let (mode, other) = (modes[0], FactorId::new(5));
        assert!(matches!(
            found.greens_gtr(other, mode, 0, 0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            found.greens_les(mode, other, 0, 0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            found.greens_ret(mode, other, 0, 0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            found.greens_ret(mode, mode, 0, 3),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            found.greens_gtr(mode, mode, 3, 3),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Only the mixture weights are normalized. Two pairs with the same
    /// earlier operator share one propagation of its image per state.
    #[test]
    fn given_amplitudes_and_shared_earlier_operators_are_preserved() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::operators::Coef;

        let (space, _) = hubbard(2, 1.0, 4.0, 2.0);
        let basis = BlockBasis::Fock(whole(&space));
        let mut empty = vec![Complex::ZERO; basis.len()];
        empty[0] = Complex::ONE;
        let mut full = vec![Complex::ZERO; basis.len()];
        full[basis.len() - 1] = Complex::from(2.0);
        let start = TwoTimeStart::States(vec![(1.0, empty), (3.0, full)]);
        let identity = Expr::new(Complex::ONE, vec![]);
        let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let pairs = [
            TwoTimePair {
                x: &identity,
                y: &identity,
            },
            TwoTimePair {
                x: &number,
                y: &identity,
            },
        ];
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let term = Term {
            coef: Coef::Time(Arc::new(move |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Complex::ONE
            })),
            ops: vec![Elem::Number(FactorId::new(0))],
        };
        let step = Expr::from_terms(vec![term.clone()]);
        let found = evolve_two_time(
            &space,
            &[step],
            std::slice::from_ref(&basis),
            &start,
            &pairs,
            0.1,
            1,
            &TwoTimeOpts::default(),
        )
        .expect("shared image");
        for (p, expected) in [3.25, 3.0].into_iter().enumerate() {
            let value = found.correlator(p, 1, 0).expect("correlator");
            near(value.mean, Complex::from(expected), 1e-12, "mixture");
            assert_eq!(value.error, 0.0);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 4);

        // A budget for the frozen operator alone must fail before it is evaluated.
        let large = Expr::from_terms(vec![term; 1024]);
        let budget = large.terms().len() * (size_of::<Term>() + size_of::<Elem>());
        assert!(matches!(
            evolve_two_time(
                &space,
                &[large],
                &[basis],
                &start,
                &pairs,
                0.1,
                1,
                &TwoTimeOpts {
                    budget,
                    ..TwoTimeOpts::default()
                }
            ),
            Err(Error::CapacityExceeded { .. })
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    /// The full ensemble or even just the thermal workspace can exceed
    /// the budget. No jump or step operator may be started in either case.
    #[test]
    fn the_budget_precedes_the_thermal_ensemble_and_the_jumps() {
        use crate::assembly::Allocations;

        use crate::assembly::{allocations, forget_allocations};

        let (space, _) = hubbard(4, 1.0, 4.0, 2.0);
        let blocks = [BlockBasis::Fock(whole(&space))];
        assert_eq!(blocks[0].len(), 256);
        let n = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let run = |samples, beta, krylov, budget| {
            let start = TwoTimeStart::Thermal {
                h0: &n,
                beta,
                samples,
                seed: 7,
                krylov,
            };
            evolve_two_time(
                &space,
                std::slice::from_ref(&n),
                &blocks,
                &start,
                &[TwoTimePair { x: &n, y: &n }],
                0.1,
                1,
                &TwoTimeOpts {
                    budget,
                    ..TwoTimeOpts::default()
                },
            )
        };
        let one = run(1, 0.0, 2, 1 << 20).expect("one sample fits");
        assert_eq!(one.correlator(0, 0, 0).expect("occupation").error, 0.0);
        for (samples, beta, krylov, budget) in [
            (512, 0.0, 2, 1 << 20),
            (1, 2.0, 256, 1 << 20),
            (usize::MAX, 0.0, 2, usize::MAX),
        ] {
            forget_allocations();
            let found = run(samples, beta, krylov, budget);
            assert!(
                matches!(found, Err(Error::CapacityExceeded { .. })),
                "{found:?}"
            );
            assert_eq!(allocations(), Allocations::default());
        }
    }

    /// The states kept at the recorded times are billed: a budget that
    /// holds them alone, without the tables of the pairs, is refused before
    /// the first step.
    #[test]
    fn the_budget_bounds_the_kept_states() {
        let (space, _, h1) = chain();
        let (blocks, state) = blocks_of(&space, &[Charge::NFermion(2)]);
        let (c0, d1) = (annihilate(0), create(1));
        let pairs = [TwoTimePair { x: &c0, y: &d1 }];
        let steps = vec![h1.clone(); 4];
        let start = TwoTimeStart::States(vec![(1.0, vec![Complex::ONE; state.len()])]);
        let opts = TwoTimeOpts {
            budget: size_of::<Complex>() * state.len() * 3,
            ..TwoTimeOpts::default()
        };
        let Err(Error::CapacityExceeded { requested, limit }) =
            evolve_two_time(&space, &steps, &blocks, &start, &pairs, 0.3, 2, &opts)
        else {
            panic!("the states kept are not billed");
        };
        assert!(requested > limit);
    }
}
