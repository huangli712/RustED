//
// Project : RustED (风荷)
// File    : src/realtime/operator_request.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the request of an evolution: the options and the tracked operators
//

use crate::hilbert::FactorId;

use crate::budget::DENSE_BUDGET;

/// The settings of an evolution.
#[derive(Clone, Copy, Debug)]
pub struct OperatorEvolutionOpts {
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

impl OperatorEvolutionOpts {
    /// The settings of the time step `dt` and the inverse temperature
    /// `beta`, with the default budget of 2 GiB.
    pub fn new(dt: f64, beta: f64) -> OperatorEvolutionOpts {
        OperatorEvolutionOpts {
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
