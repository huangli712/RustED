//
// Project : RustED (风荷)
// File    : src/stochastic/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the estimates by sampling of the finite-temperature Lanczos
//           method, of the canonical thermal pure quantum state and of the
//           Krylov dynamics, cut into shards and merged again
//

mod dynamics_thermal;
mod ftlm;
mod ftlm_block;
mod ftlm_reduce;
mod ftlm_shard;
mod ftlm_tail;
mod ltlm;
mod tpq;

pub use dynamics_thermal::{DynamicsPart, dynamics_merge, dynamics_thermal, dynamics_thermal_part};
pub use ftlm::{Ftlm, FtlmOpts};
pub use ftlm_shard::{FtlmPart, ftlm_merge, ftlm_part};
pub use ftlm_tail::ftlm_tail;
pub use ltlm::{Ltlm, LtlmOpts};
pub use tpq::{Tpq, TpqOpts, TpqState};

pub use ftlm::ftlm;
pub use ltlm::ltlm;
pub use tpq::canonical_tpq;

use crate::krylov_spectrum::{
    Call, Draw, Dynamics, DynamicsTerminator, DynamicsThermalOpts, Engine, Held, Kept, Limits,
    Operators, Part, Path, Plan, Sample, SampleEstimate, StartKind, Temperatures, Words,
};

use crate::krylov_spectrum::{
    admit_draws, check_betas, check_broadening, check_frequency, check_krylov, counted, distinct,
    draw_all, gaussian_start, over, path, quantities, refused, rescaled, sample_peak, samples_of,
    small_problem, splice, stratified, stratum_totals, take_blocks, uncountable,
};

#[cfg(test)]
use crate::krylov_spectrum::at_once;
