//
// Project : RustED (风荷)
// File    : src/realtime/two_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two-time correlators of an evolution from state vectors,
//           one column of the time grid at a time, without a stored
//           operator
//

use std::mem::size_of;
use std::slice::from_ref;

use fir::complex::Complex;
use fir::rng::mix_seed;

use crate::basis::{FactorId, Space};
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::{EigensolverOpts, PropagatorOpts};
use crate::krylov::Jump;
use crate::ops::{Action, Elem, Expr};
use crate::stochastic::TpqOpts;

use crate::budget::VECTOR_BUDGET;

use crate::blocks::check_blocks;
use crate::budget::ensure;
use crate::diagonalization::diagonalize_thermal;
use crate::iterative::exp_iht;
use crate::krylov::{gaussian_start, jump_of};
use crate::stochastic::canonical_tpq;
use crate::vector::{inner, norm};

/// The name of the entry in the messages of its errors.
const NAME: &str = "evolve_two_time";

/// The initial state of the two-time correlators: states on the block of
/// the state, every one taken with its weight, the weights summing to
/// one.
#[derive(Clone)]
pub enum TwoTimeStart<'a> {
    /// The thermal state of `h0` at the inverse temperature `beta` by its
    /// canonical thermal pure quantum states: `samples` Gaussian start
    /// vectors, each propagated by `e^{-beta (h0 - shift) / 2}` within a
    /// Krylov space of at most `krylov` vectors as `canonical_tpq`
    /// propagates it, and taken with the weight `1 / samples`; at
    /// `beta = 0` the start vectors themselves. The standard errors are
    /// the spread over the start vectors, none for fewer than two.
    Thermal {
        /// The Hamiltonian of the initial state, Hermitian on the block
        /// of the state.
        h0: &'a Expr,

        /// The inverse temperature.
        beta: f64,

        /// The start vectors, at least one.
        samples: usize,

        /// Seed of the pseudo-random generator of the start vectors.
        seed: u64,

        /// Largest Krylov dimension of the propagation of a start vector,
        /// at least one: the states are exact for the dimension of the
        /// block.
        krylov: usize,
    },

    /// The thermal state of `h0` at the inverse temperature `beta` by the
    /// low states `diagonalize_thermal` keeps on the block of the state,
    /// a Fock sector: every kept eigenstate with its Boltzmann weight
    /// over the kept ones. The omitted weight is at most the `bound` the
    /// result reports, a conditional estimate; `cutoff` and `max_states`
    /// are the rules of the enumeration and `lanczos` the options of its
    /// searches. With `cutoff = 0` and `max_states = usize::MAX` every
    /// state is kept and the initial state is the thermal one.
    Low {
        /// The Hamiltonian whose low states are taken.
        h0: &'a Expr,

        /// The inverse temperature.
        beta: f64,

        /// The weight rule of `diagonalize_thermal`, in `[0, 1)`.
        cutoff: f64,

        /// The limit of `diagonalize_thermal` on the states kept beyond
        /// the first of the block.
        max_states: usize,

        /// The options of the Lanczos searches.
        lanczos: EigensolverOpts,
    },

    /// The states given with their weights: one pure state, or a mixture
    /// such as the eigenstates of a Hamiltonian with their Boltzmann
    /// weights.
    States(Vec<(f64, Vec<Complex>)>),
}

/// A two-time correlator `<X(t_n) Y(t_m)>` over the initial state, the
/// operators in the Heisenberg picture of the steps and taken at the time
/// zero: `Y` carries a state of the block of the state into the block of
/// its image and `X` carries the image back into the block of the state.
/// The annihilation operator `c_a` and the creation operator `c_b^dag`
/// give `<c_a(t_n) c_b^dag(t_m)>`, two operators that stay in the block
/// give `<A(t_n) B(t_m)>`. Pairs that share the operator at the earlier
/// time, the same reference, share its propagation.
#[derive(Clone, Copy)]
pub struct TwoTimePair<'a> {
    /// The operator at the later time, `X(t_n) = W_n^dag X W_n`.
    pub x: &'a Expr,

    /// The operator at the earlier time, `Y(t_m) = W_m^dag Y W_m`.
    pub y: &'a Expr,
}

/// The options of the two-time correlators.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoTimeOpts {
    /// The largest number of Krylov vectors of a step, given to
    /// `exp_iht`: `0` leaves it to its certificate.
    pub krylov: usize,

    /// The relative error every step is certified to by `exp_iht`,
    /// `1e-12` by default.
    pub tolerance: f64,

    /// The largest time difference computed, in recorded steps: `None`
    /// computes every pair `n >= m`; `Some(tau)` the pairs with
    /// `n - m <= tau`, the others are not part of the result and asking
    /// for one is refused.
    pub tau_max: Option<usize>,

    /// Largest memory, in bytes: the transition tables of the pairs, the
    /// states kept at the recorded times, the results and the working
    /// vectors of the propagators, all of it.
    pub budget: usize,
}

impl Default for TwoTimeOpts {
    /// The basis left to the certificate, the tolerance of `exp_iht`,
    /// every pair of times and the budget of the vectors.
    fn default() -> Self {
        TwoTimeOpts {
            krylov: 0,
            tolerance: 1e-12,
            tau_max: None,
            budget: VECTOR_BUDGET,
        }
    }
}

/// A two-time correlator and its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoTimeEstimate {
    /// The correlator.
    pub mean: Complex,

    /// The standard error: the spread over the start vectors of
    /// `TwoTimeStart::Thermal`, the quadrature sum of those of the real
    /// and the imaginary part, a bound on either; zero for one start
    /// vector and for the other initial states.
    pub error: f64,
}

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

/// The pairs sharing the operator at the earlier time and the block it
/// maps into.
struct Group<'a> {
    /// The block the images live in.
    to: usize,

    /// The jump of the operator at the earlier time, from the block of
    /// the state.
    ket: Jump<'a>,

    /// The pairs with the jump of their operator at the later time, from
    /// the block of the images back into the block of the state.
    bras: Vec<(usize, Jump<'a>)>,
}

/// The Green's functions of fermionic modes on a two-time evolution: the
/// pairs `(c_a, c_b^dag)` and `(c_a^dag, c_b)` of every two of the modes
/// of `evolve_greens`, in the conventions of `OperatorEvolution`.
#[derive(Clone, Debug)]
pub struct GreenEvolution {
    /// The evolution, its pairs the ones above.
    evolution: TwoTimeEvolution,

    /// The modes, in the order given.
    modes: Vec<FactorId>,
}

impl GreenEvolution {
    /// The evolution the Green's functions are read from.
    pub fn evolution(&self) -> &TwoTimeEvolution {
        &self.evolution
    }

    /// The modes, in the order given.
    pub fn modes(&self) -> &[FactorId] {
        &self.modes
    }

    /// The recorded times: `times[n]` is `n stride dt`.
    pub fn times(&self) -> &[f64] {
        &self.evolution.times
    }

    /// The width of a step.
    pub fn dt(&self) -> f64 {
        self.evolution.dt
    }

    /// The stride of the recorded times.
    pub fn stride(&self) -> usize {
        self.evolution.stride
    }

    /// Number of steps.
    pub fn nsteps(&self) -> usize {
        self.evolution.nsteps
    }

    /// The largest time difference computed, in recorded steps, `None`
    /// for every pair.
    pub fn tau_max(&self) -> Option<usize> {
        self.evolution.tau_max
    }

    /// The bound on the weight the initial state of `TwoTimeStart::Low`
    /// omits, zero for the other initial states.
    pub fn bound(&self) -> f64 {
        self.evolution.bound
    }

    /// Whether `max_states` ended the enumeration of the initial state of
    /// `TwoTimeStart::Low` with states left.
    pub fn capped(&self) -> bool {
        self.evolution.capped
    }

    /// The largest difference of the norm of a propagated vector from
    /// that of its start over the steps, the diagnostic of `exp_iht`.
    pub fn norm_error(&self) -> f64 {
        self.evolution.norm_error
    }

    /// `G^>(t_n, t_m) = -i Tr[rho0 c_a(t_n) c_b^dag(t_m)]` of the modes `a`
    /// and `b`, for every pair of recorded times within `tau_max`.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a mode that is not among the
    /// modes of the Green's functions, a recorded time that is not there
    /// and a pair of times that is not part of the result.
    pub fn greens_gtr(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        let (a, b) = (self.place(a)?, self.place(b)?);
        if n >= m {
            let value = self.evolution.correlator(self.pair(a, b, true), n, m)?;
            Ok(value.mean * Complex::new(0.0, -1.0))
        } else {
            // `G^>(t_n, t_m) = -conj(G^>(t_m, t_n))` with the modes exchanged
            Ok(self
                .greens_gtr(self.modes[b], self.modes[a], m, n)?
                .conj()
                .scale(-1.0))
        }
    }

    /// `G^<(t_n, t_m) = +i Tr[rho0 c_b^dag(t_m) c_a(t_n)]` of the modes `a`
    /// and `b`, for every pair of recorded times within `tau_max`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_gtr`.
    pub fn greens_les(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        let (a, b) = (self.place(a)?, self.place(b)?);
        if n >= m {
            let value = self.evolution.correlator(self.pair(a, b, false), n, m)?;
            Ok(value.mean.conj() * Complex::new(0.0, 1.0))
        } else {
            // `G^<(t_n, t_m) = -conj(G^<(t_m, t_n))` with the modes exchanged
            Ok(self
                .greens_les(self.modes[b], self.modes[a], m, n)?
                .conj()
                .scale(-1.0))
        }
    }

    /// `G^R(t_n, t_m) = -i Tr[rho0 {c_a(t_n), c_b^dag(t_m)}]` of the modes
    /// `a` and `b`, the `t^+` convention at equal times and `0` for
    /// `n < m`, as `OperatorEvolution::greens_ret`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_gtr`.
    pub fn greens_ret(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        self.place(a)?;
        self.place(b)?;
        if n >= m {
            Ok(self.greens_gtr(a, b, n, m)? - self.greens_les(a, b, n, m)?)
        } else {
            for k in [n, m] {
                if k >= self.evolution.times.len() {
                    return Err(Error::InvalidInput(format!(
                        "GreenEvolution: the time index {k} is beyond the {} recorded times",
                        self.evolution.times.len()
                    )));
                }
            }
            Ok(Complex::ZERO)
        }
    }

    /// `<c_a^dag(t_n) c_a(t_n)>`, the occupation of the mode `a` at the
    /// recorded time `n`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_les`.
    pub fn occupation(&self, a: FactorId, n: usize) -> Result<Complex, Error> {
        Ok(self.greens_les(a, a, n, n)? * Complex::new(0.0, -1.0))
    }

    /// The position of the `mode` among the modes of the Green's
    /// functions.
    fn place(&self, mode: FactorId) -> Result<usize, Error> {
        self.modes
            .iter()
            .position(|&known| known == mode)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "GreenEvolution: the mode {} is not among the modes of the Green's functions",
                    mode.index()
                ))
            })
    }

    /// The pair of the modes at the positions `a` and `b`: the one of
    /// `G^>`, `<c_a(t_n) c_b^dag(t_m)>`, or the one of `G^<`,
    /// `<c_a^dag(t_n) c_b(t_m)>`.
    fn pair(&self, a: usize, b: usize, greater: bool) -> usize {
        let count = self.modes.len();
        if greater {
            a * count + b
        } else {
            count * count + a * count + b
        }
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
/// The states live on `blocks[0]`. The block `y` maps it into must be
/// among the other `blocks`, as the blocks of the images are given to
/// `dynamics_zero`: among the blocks whose sector holds an image the
/// smallest is taken, so with projected blocks list the one block each
/// image lies in. A pair whose `y` annihilates every state is zero, as one
/// whose image `x` carries into another block of the list: orthogonal to
/// the block of the state. An image that leaves every block of the list
/// is refused.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no step, a width of step or a stride
/// that is not usable, steps that are not a whole number of strides, no
/// block or an empty block of the state, no pair, a `tau_max` that is not
/// below the recorded times, an initial state that cannot be taken and an
/// image that lies in none of the blocks; `Error::CapacityExceeded` when
/// the tables of the pairs, the states kept, the results and the working
/// vectors of the propagators do not fit `opts.budget`; the errors of
/// `canonical_tpq`, of `diagonalize_thermal`, of `Action::on_block`, of
/// `Jump::apply` and of `exp_iht`.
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
    check(steps, blocks, pairs, dt, stride)?;
    let state = &blocks[0];
    let nsteps = steps.len();
    let recorded = nsteps / stride + 1;
    let tau = match opts.tau_max {
        Some(tau) if tau >= recorded => {
            return Err(Error::InvalidInput(format!(
                "{NAME}: tau_max must be below the {recorded} recorded times, got {tau}"
            )));
        }
        other => other.unwrap_or(recorded - 1),
    };
    // the operator at the earlier time carries a state of the block of
    // the state into the block of the image and those at the later time
    // carry the image back: every distinct one is built once
    let earlier: Vec<&Expr> = pairs.iter().map(|pair| pair.y).collect();
    let (earlier_key, earlier_distinct) = keys(&earlier);
    let kets: Vec<Jump<'_>> = earlier_distinct
        .iter()
        .map(|y| jump_of(NAME, space, blocks, 0, y, opts.budget, opts.budget))
        .collect::<Result<_, _>>()?;
    let mut groups: Vec<Group> = Vec::new();
    for (k, ket) in kets.into_iter().enumerate() {
        // the operator annihilates every state: so does every pair of its own
        let Some(to) = ket.target(0) else {
            continue;
        };
        let mut bras = Vec::new();
        for (p, (&key, pair)) in earlier_key.iter().zip(pairs).enumerate() {
            if key != k {
                continue;
            }
            let bra = jump_of(NAME, space, blocks, to, pair.x, opts.budget, opts.budget)?;
            // an image carried anywhere but back into the block of the
            // state is orthogonal to it: the pair is zero
            if bra.target(to) == Some(0) {
                bras.push((p, bra));
            }
        }
        if !bras.is_empty() {
            groups.push(Group { to, ket, bras });
        }
    }
    let tables = groups
        .iter()
        .map(|group| {
            group
                .bras
                .iter()
                .map(|(_, bra)| bra.bytes())
                .fold(group.ket.bytes(), |sum, bytes| sum.saturating_add(bytes))
        })
        .fold(0usize, usize::saturating_add);
    // the initial state is taken once the blocks and the images are known
    let Taken {
        states,
        weights,
        spread,
        bound,
        capped,
    } = taken(space, state, start, opts.budget)?;

    // the states kept at the recorded times, the results and the tables
    // are held for the whole evolution: what is left goes to the
    // propagators
    let first = |n: usize| n.saturating_sub(tau);
    let count: usize = (0..recorded).map(|n| n - first(n) + 1).sum();
    let states_bytes = size_of::<Complex>()
        .saturating_mul(state.len())
        .saturating_mul(recorded);
    let results = pairs
        .len()
        .saturating_mul(count)
        .saturating_mul(size_of::<TwoTimeEstimate>() + usize::from(spread) * size_of::<f64>());
    let held = tables.saturating_add(states_bytes).saturating_add(results);
    ensure(held, opts.budget)?;
    let propagator = PropagatorOpts {
        krylov: opts.krylov,
        tolerance: opts.tolerance,
        budget: opts.budget - held,
    };

    let mut sum = triangle(recorded, tau, pairs.len(), Complex::ZERO);
    let mut squares = if spread {
        triangle(recorded, tau, pairs.len(), 0.0)
    } else {
        Vec::new()
    };
    let lifted = matches!(state, BlockBasis::Projected(_));
    let mut norm_error = 0.0;
    for (weight, phi) in weights.iter().zip(&states) {
        // the state at every recorded time, propagated once
        let mut kept = Vec::with_capacity(recorded);
        kept.push(phi.clone());
        let mut psi = phi.clone();
        for k in 0..nsteps {
            let action = step_action(space, steps, dt, k, state)?;
            psi = advance(&psi, &action, dt, &propagator, &mut norm_error)?;
            if (k + 1) % stride == 0 {
                kept.push(psi.clone());
            }
        }
        for (m, psi) in kept.iter().enumerate() {
            let k = (m * stride).min(nsteps - 1);
            // an operator on the block of the state: it lifts the vectors
            // of a projected block to its states and restricts to the block
            // the images carried back
            let action = step_action(space, steps, dt, k, state)?;
            let home = (state, &action);
            let from_state = lifted.then_some(home);
            for group in &groups {
                let image = &blocks[group.to];
                // the operator of the step `k` on the image block: that of
                // the first image, and of the first recorded time of the column
                let mut action = step_action(space, steps, dt, k, image)?;
                let mut y = group
                    .ket
                    .apply_with(NAME, psi, from_state, (image, &action))?;
                // the image vanishes: so does every correlator of the column
                if norm(&y) == 0.0 {
                    continue;
                }
                let last = (m + tau).min(recorded - 1);
                let mut k = k;
                for n in m..=last {
                    if n > m {
                        k = (n * stride).min(nsteps - 1);
                        action = step_action(space, steps, dt, k, image)?;
                    }
                    // the vector of a projected image block is lifted by
                    // the operator on it
                    let place = (image, &action);
                    let from_image = matches!(image, BlockBasis::Projected(_)).then_some(place);
                    for &(p, ref bra) in &group.bras {
                        let back = bra.apply_with(NAME, &y, from_image, home)?;
                        let value = inner(&kept[n], &back);
                        sum[p][n][m - first(n)] += value.scale(*weight);
                        if spread {
                            squares[p][n][m - first(n)] += value.abs().powi(2);
                        }
                    }
                    if n < last {
                        y = advance(&y, &action, dt, &propagator, &mut norm_error)?;
                        for s in k + 1..(n + 1) * stride {
                            let action = step_action(space, steps, dt, s, image)?;
                            y = advance(&y, &action, dt, &propagator, &mut norm_error)?;
                        }
                    }
                }
            }
        }
    }

    let draws = states.len() as f64;
    let values = sum
        .into_iter()
        .enumerate()
        .map(|(p, pair)| {
            pair.into_iter()
                .enumerate()
                .map(|(n, row)| {
                    row.into_iter()
                        .enumerate()
                        .map(|(j, mean)| {
                            // the spread of the start vectors around
                            // their mean, the quadrature sum of those of
                            // the two parts
                            let error = if spread {
                                let variance =
                                    (squares[p][n][j] - draws * mean.abs().powi(2)) / (draws - 1.0);
                                (variance.max(0.0) / draws).sqrt()
                            } else {
                                0.0
                            };
                            TwoTimeEstimate { mean, error }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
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

/// The Green's functions of the fermionic `modes` on the two-time
/// evolution of the initial state `start` under the `steps`:
/// `evolve_two_time` on the pairs `(c_a, c_b^dag)` and `(c_a^dag, c_b)` of
/// every two of the modes, read as `G^>`, `G^<` and `G^R` in the
/// conventions of `OperatorEvolution`. The images of `c_a^dag` and of
/// `c_a` must be among the `blocks`: with a Fock sector as the block of
/// the state its neighbouring sectors of one particle more and one less.
/// The cost is one propagation per pair of times and per mode, the
/// operators at the later time read against the same propagated image.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no mode, and the errors of
/// `evolve_two_time`.
#[allow(clippy::too_many_arguments)]
pub fn evolve_greens(
    space: &Space,
    steps: &[Expr],
    blocks: &[BlockBasis],
    start: &TwoTimeStart<'_>,
    modes: &[FactorId],
    dt: f64,
    stride: usize,
    opts: &TwoTimeOpts,
) -> Result<GreenEvolution, Error> {
    if modes.is_empty() {
        return Err(Error::InvalidInput(
            "evolve_greens: at least one mode is needed".to_owned(),
        ));
    }
    let annihilate: Vec<Expr> = modes
        .iter()
        .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]))
        .collect();
    let create: Vec<Expr> = modes
        .iter()
        .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Create(mode)]))
        .collect();
    // the pairs of `G^>` first, those of `G^<` after: `GreenEvolution::pair`
    let mut pairs = Vec::with_capacity(2 * modes.len() * modes.len());
    for x in &annihilate {
        for y in &create {
            pairs.push(TwoTimePair { x, y });
        }
    }
    for x in &create {
        for y in &annihilate {
            pairs.push(TwoTimePair { x, y });
        }
    }
    let evolution = evolve_two_time(space, steps, blocks, start, &pairs, dt, stride, opts)?;
    Ok(GreenEvolution {
        evolution,
        modes: modes.to_vec(),
    })
}

/// What an evolution needs: steps, a block of the state, pairs, a width of
/// step and a stride.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for any of them that is not usable.
fn check(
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
    check_blocks(blocks, NAME)?;
    if pairs.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{NAME}: at least one pair is needed"
        )));
    }
    Ok(())
}

/// The initial state as the evolution takes it.
struct Taken {
    /// The states on the block of the state.
    states: Vec<Vec<Complex>>,

    /// Their weights, summing to one.
    weights: Vec<f64>,

    /// Whether a standard error is taken over the states.
    spread: bool,

    /// The bound on the weight the low states omit, zero for the other
    /// initial states.
    bound: f64,

    /// Whether `max_states` ended the enumeration of the low states with
    /// states left.
    capped: bool,
}

/// The initial state on the block of the state.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an initial state that cannot be
/// taken, and the errors of `canonical_tpq` and of `diagonalize_thermal`.
fn taken(
    space: &Space,
    state: &BlockBasis,
    start: &TwoTimeStart<'_>,
    budget: usize,
) -> Result<Taken, Error> {
    match start {
        TwoTimeStart::Thermal {
            h0,
            beta,
            samples,
            seed,
            krylov,
        } => {
            if !beta.is_finite() || *beta < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: beta must be finite and non-negative, got {beta}"
                )));
            }
            if *samples == 0 {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: at least one start vector is needed"
                )));
            }
            let mut states = Vec::with_capacity(*samples);
            if *beta == 0.0 {
                // the start vector is the thermal pure quantum state
                for r in 0..*samples {
                    states.push(gaussian_start(*seed, 0, r, state.len(), &[]));
                }
            } else {
                for r in 0..*samples {
                    let opts = TpqOpts {
                        samples: 1,
                        krylov: *krylov,
                        seed: mix_seed(*seed, 0, r),
                        budget,
                        keep: Some((0, 0)),
                        ..TpqOpts::default()
                    };
                    let found = canonical_tpq(h0, space, from_ref(state), &[*beta], &[], &opts)?;
                    states.push(
                        found
                            .states
                            .into_iter()
                            .next()
                            .expect("the kept state")
                            .vector,
                    );
                }
            }
            let weights = vec![1.0 / *samples as f64; *samples];
            Ok(Taken {
                states,
                weights,
                spread: *samples > 1,
                bound: 0.0,
                capped: false,
            })
        }
        TwoTimeStart::Low {
            h0,
            beta,
            cutoff,
            max_states,
            lanczos,
        } => {
            if matches!(state, BlockBasis::Projected(_)) {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: the low states need a Fock sector as the block of the state"
                )));
            }
            let found = diagonalize_thermal(
                h0,
                space,
                from_ref(state),
                *beta,
                *cutoff,
                *max_states,
                lanczos,
            )?;
            let block = found.blocks.first().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "{NAME}: no state of the block of the state is kept"
                ))
            })?;
            let weights = block
                .evals
                .iter()
                .map(|e| (-*beta * (e - found.emin)).exp() / found.z_kept)
                .collect();
            Ok(Taken {
                states: block.evecs.clone(),
                weights,
                spread: false,
                bound: found.bound,
                capped: found.capped,
            })
        }
        TwoTimeStart::States(list) => {
            if list.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: at least one state is needed"
                )));
            }
            let mut total = 0.0;
            for (weight, psi) in list {
                if !weight.is_finite() || *weight < 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: the weights must be finite and non-negative, got {weight}"
                    )));
                }
                if psi.len() != state.len() {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: a state has {} amplitudes for the {} states of the block",
                        psi.len(),
                        state.len()
                    )));
                }
                if psi.iter().any(|z| !z.is_finite()) || norm(psi) == 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: every state must be finite and non-zero"
                    )));
                }
                total += weight;
            }
            if !(total.is_finite() && total > 0.0) {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: the weights must sum to a positive number, got {total}"
                )));
            }
            let (weights, states): (Vec<f64>, Vec<Vec<Complex>>) = list
                .iter()
                .map(|(weight, psi)| (weight / total, psi.clone()))
                .unzip();
            Ok(Taken {
                states,
                weights,
                spread: false,
                bound: 0.0,
                capped: false,
            })
        }
    }
}

/// The position of every operator among the distinct ones, told apart by
/// reference and in order of first appearance, and the first one of every
/// position.
fn keys<'a>(operators: &[&'a Expr]) -> (Vec<usize>, Vec<&'a Expr>) {
    let mut key = Vec::with_capacity(operators.len());
    let mut distinct: Vec<&Expr> = Vec::new();
    for &op in operators {
        let k = match distinct.iter().position(|other| std::ptr::eq(*other, op)) {
            Some(k) => k,
            None => {
                distinct.push(op);
                distinct.len() - 1
            }
        };
        key.push(k);
    }
    (key, distinct)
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

/// The frozen Hamiltonian of the step `k` on the block `basis`.
///
/// # Errors
///
/// Returns the errors of `Action::on_block`.
fn step_action<'a>(
    space: &Space,
    steps: &[Expr],
    dt: f64,
    k: usize,
    basis: &'a BlockBasis,
) -> Result<Action<'a>, Error> {
    let frozen = steps[k].clone().freeze(k as f64 * dt);
    Action::on_block(space, &frozen, basis, true)
}

/// `e^{-i h dt}` applied to `psi`, `action` the Hamiltonian of the step
/// on its block; the diagnostic of the propagator joins `norm_error`.
///
/// # Errors
///
/// Returns the errors of `exp_iht`.
fn advance(
    psi: &[Complex],
    action: &Action<'_>,
    dt: f64,
    opts: &PropagatorOpts,
    norm_error: &mut f64,
) -> Result<Vec<Complex>, Error> {
    let found = exp_iht(psi.len(), |x| action.apply(x), psi, &[dt], opts)?;
    *norm_error = norm_error.max(found.norm_error);
    Ok(found.vectors.into_iter().next().expect("one time"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    use crate::basis::{Charge, Sector, Spin};
    use crate::dense::Matrix;
    use crate::ops::Term;
    use crate::symmetry::{SymmetryMethod, build_blocks};

    use crate::budget::DENSE_BUDGET;

    use crate::dense::eigh;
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
    fn exponential(h: &Matrix, dt: f64) -> Matrix {
        let (evals, evecs) = eigh(h).expect("eigh");
        let mut phase = Matrix::zeros(h.nrows());
        for (k, &e) in evals.iter().enumerate() {
            phase.set(k, k, Complex::from_polar(1.0, -e * dt));
        }
        evecs.matmul(&phase).matmul(&evecs.adjoint())
    }

    /// `op v`.
    fn applied(op: &Matrix, v: &[Complex]) -> Vec<Complex> {
        (0..op.nrows())
            .map(|i| (0..v.len()).map(|j| op.get(i, j) * v[j]).sum())
            .collect()
    }

    /// `sum_s w_s <phi_s|op|phi_s>` over the states of the whole space.
    fn traced(op: &Matrix, states: &[(f64, Vec<Complex>)]) -> Complex {
        states
            .iter()
            .map(|&(w, ref phi)| Complex::from(w) * inner(phi, &applied(op, phi)))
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
        carriers: Vec<Matrix>,
    }

    impl Carriers {
        /// The evolution of the `steps` of the width `dt`, recorded every
        /// `stride` steps.
        fn new(space: &Space, whole: &Sector, steps: &[Expr], dt: f64, stride: usize) -> Carriers {
            let mut carriers = vec![Matrix::identity(whole.len())];
            let mut w = Matrix::identity(whole.len());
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
        fn at(&self, op: &Matrix, n: usize) -> Matrix {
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
            lanczos: EigensolverOpts::default(),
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

    /// The block among the `candidates` the operator `expr` maps the
    /// projected block `state` into: the first whose restriction keeps the
    /// whole image of the `probe`.
    fn image_block(
        space: &Space,
        h: &Expr,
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
            let Ok(action) = Action::on_block(space, h, candidate, true) else {
                continue;
            };
            // the vector of the projected block is lifted to its sector
            let Ok(lifting) = Action::on_block(space, h, state, true) else {
                continue;
            };
            if jump
                .apply_with(NAME, probe, Some((state, &lifting)), (candidate, &action))
                .is_ok()
            {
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
        let added = image_block(space, h0, &state, &resolved(2, 1), &created, &probe);
        let removed = image_block(space, h0, &state, &resolved(0, 1), &annihilated, &probe);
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
        let lifting = Action::on_block(space, h0, &state, true)
            .expect("the action")
            .lift(&psi)
            .expect("lifted");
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
