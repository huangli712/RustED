//
// Project : RustED (风荷)
// File    : src/stochastic/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the estimates by sampling of the finite-temperature Lanczos
//           method, of the canonical thermal pure quantum state and of the
//           Krylov dynamics, cut into shards and merged again
//

mod draw;
mod dynamics_thermal;
mod ftlm;
mod ftlm_block;
mod ftlm_reduce;
mod ftlm_shard;
mod ftlm_tail;
mod ltlm;
mod thermal_sampling;
mod tpq;

pub use dynamics_thermal::{DynamicsPart, dynamics_merge, dynamics_thermal, dynamics_thermal_part};
pub use ftlm::{Ftlm, FtlmOpts};
pub use ftlm_shard::{FtlmPart, ftlm_merge, ftlm_part};
pub use ftlm_tail::ftlm_tail;
pub use ltlm::{Ltlm, LtlmOpts};
pub use thermal_sampling::DynamicsThermalOpts;
pub use tpq::{Tpq, TpqOpts, TpqState};

pub use ftlm::ftlm;
pub use ltlm::ltlm;
pub use tpq::canonical_tpq;

use crate::krylov_spectrum::{
    Call, Dynamics, DynamicsTerminator, Engine, Held, Kept, Limits, Operators, Part, Path,
    SampleEstimate, StartKind, Words,
};

pub(crate) use draw::{Draw, Plan, Temperatures};

use crate::krylov_spectrum::{
    check_betas, check_broadening, check_frequency, check_krylov, distinct, gaussian_start, over,
    path, sample_peak, small_problem, splice, uncountable,
};

pub(crate) use draw::{
    admit_draws, draw_all, quantities, refused, rescaled, samples_of, stratified, stratum_totals,
};

pub(crate) use thermal_sampling::{Sample, take_blocks};

#[cfg(test)]
use crate::krylov_spectrum::at_once;
