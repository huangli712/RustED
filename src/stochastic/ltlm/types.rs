//
// Project : RustED (风荷)
// File    : src/stochastic/ltlm/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options, the result and the per-block records of the
//           low-temperature Lanczos method
//

use crate::basis::Space;
use crate::diagonalization::PartialThermalState;
use crate::error::Error;
use crate::iterative::EigensolverOpts;
use crate::ops::Expr;

use crate::budget::VECTOR_BUDGET;

use crate::krylov::{Limits, SampleEstimate};
use crate::stochastic::draw::Draw;
use crate::stochastic::ftlm::Ftlm;

/// The options of the low-temperature Lanczos correction.
#[derive(Clone, Debug, PartialEq)]
pub struct LtlmOpts {
    /// The bound on the omitted weight of the enumeration, its `cutoff`:
    /// the enumeration ends once the shifted weight of the states it left
    /// out is at most `cutoff` times that of the states it kept. In
    /// `[0, 1)`; not used when `max_states` is `0`.
    pub cutoff: f64,

    /// The largest number of low states the enumeration keeps over all
    /// the blocks, its `max_states`. `0` for no enumeration: every block
    /// is estimated over its start vectors alone.
    pub max_states: usize,

    /// The options of the Lanczos searches of the enumeration. Not used
    /// when `max_states` is `0`; a shard is refused, every block is taken.
    pub lanczos: EigensolverOpts,

    /// Start vectors per block, for the states that are no low states.
    /// A block of fewer than two gives no standard error.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the number of the
    /// states that are no low states of the block at most: the vectors
    /// `|psi>` are exact for a complete Krylov space on the path that
    /// keeps the Krylov bases.
    pub krylov: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time, as `FtlmOpts::budget`. The
    /// eigenvectors of the low states are kept for the whole call and
    /// count against the budget of the call.
    pub budget: usize,
}

impl Default for LtlmOpts {
    /// The cutoff `1e-9`, twenty low states and twenty start vectors per
    /// block, two hundred Krylov vectors, the seed `1`, the default
    /// options of the Lanczos searches and the budget of the vectors.
    fn default() -> Self {
        Self {
            cutoff: 1e-9,
            max_states: 20,
            lanczos: EigensolverOpts::default(),
            samples: 20,
            krylov: 200,
            seed: 1,
            budget: VECTOR_BUDGET,
        }
    }
}

/// The estimate by the low-temperature Lanczos correction, at every
/// inverse temperature given.
#[derive(Clone, Debug)]
pub struct Ltlm {
    /// The low states the exact part is built on, with what
    /// `diagonalize_thermal` reports of the enumeration; `None` when
    /// `max_states` is `0`.
    pub low: Option<PartialThermalState>,

    /// The estimate at every inverse temperature, in the order given: the
    /// rows of `ftlm`, `emin` the reference energy `E_ref`.
    pub results: Vec<Ftlm>,

    /// The share of the low states in the partition function at every
    /// inverse temperature, `sum_b sum_k w_b k / Z`, with its standard
    /// error; zero when `max_states` is `0`.
    pub kept: Vec<SampleEstimate>,
}

/// A low state of a block and what it adds to the numerators: its
/// energy, `<v|H|v>`, `<v|H^2|v>` and `<v|O|v>` for every observable.
pub(super) struct LowState {
    /// The energy `E_b k`.
    pub(super) energy: f64,

    /// `<v|H|v>`.
    pub(super) hamiltonian: f64,

    /// `<v|H^2|v>`.
    pub(super) square: f64,

    /// `<v|O|v>` for every observable, in the order they are given.
    pub(super) observables: Vec<f64>,
}

/// What a block adds to the sums: its low states, the number of its
/// other states and what the start vectors taken among them add.
pub(super) struct LtlmTaken {
    /// The low states, in the order the enumeration kept them.
    pub(super) kept: Vec<LowState>,

    /// The states that are no low states, `D_b - M_b`.
    pub(super) complement: usize,

    /// The start vectors, in their order.
    pub(super) draws: Vec<Draw>,
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct LtlmCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a LtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,
}

/// Reject unusable options and inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or an inverse temperature that
/// is not usable.
pub(super) fn check_ltlm(opts: &LtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(
            "ltlm: at least one inverse temperature is needed".to_owned(),
        ));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ltlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    if opts.samples == 0 {
        return Err(Error::InvalidInput(
            "ltlm: at least one sample is needed".to_owned(),
        ));
    }
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ltlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.max_states > 0
        && let Some(shard) = &opts.lanczos.shard
    {
        return Err(Error::InvalidInput(format!(
            "ltlm: the Lanczos options name the shard {} of {}; every block is taken",
            shard.index(),
            shard.count()
        )));
    }
    Ok(())
}
