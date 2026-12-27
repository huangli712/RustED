//
// Project : RustED (风荷)
// File    : src/thermal/ltlm_types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options and result of the low-temperature Lanczos method
//

use crate::diagonalization::ThermalSpectrum;
use crate::krylov::EigensolverOpts;
use crate::sampling::SampleEstimate;
use crate::thermal::estimate::ThermodynamicEstimate;

use crate::budget::VECTOR_BUDGET;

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

    /// The options of the eigenpair searches of the enumeration. Not used
    /// when `max_states` is `0`; a shard is refused, every block is taken.
    pub eigensolver: EigensolverOpts,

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
    /// options of the eigenpair searches and the budget of the vectors.
    fn default() -> Self {
        Self {
            cutoff: 1e-9,
            max_states: 20,
            eigensolver: EigensolverOpts::default(),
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
pub struct LtlmResult {
    /// The low states the exact part is built on, with what
    /// `diagonalize_thermal` reports of the enumeration; `None` when
    /// `max_states` is `0`.
    pub low: Option<ThermalSpectrum>,

    /// The estimate at every inverse temperature, in the order given: the
    /// rows of `ftlm`, `emin` the reference energy `E_ref`.
    pub results: Vec<ThermodynamicEstimate>,

    /// The share of the low states in the partition function at every
    /// inverse temperature, `sum_b sum_k w_b k / Z`, with its standard
    /// error; zero when `max_states` is `0`.
    pub kept: Vec<SampleEstimate>,
}
