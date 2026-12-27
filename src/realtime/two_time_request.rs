//
// Project : RustED (风荷)
// File    : src/realtime/two_time_request.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the initial state, operator pairs and options for two-time
//           correlators from state vectors
//

use fir::complex::Complex;

use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::budget::VECTOR_BUDGET;

/// The name of the entry in the messages of its errors.
pub(super) const NAME: &str = "evolve_two_time";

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
    /// are the rules of the enumeration and `eigensolver` the options of its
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

        /// The options of the eigenpair searches.
        eigensolver: EigensolverOpts,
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
