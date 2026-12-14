//
// Project : RustED (风荷)
// File    : src/stochastic/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : finite-temperature Lanczos, low-temperature correction,
//           canonical thermal pure quantum states, dynamical
//           correlation functions and optical transport, the blocks a
//           call takes under its budget and the start vectors drawn
//           in them
//

mod block;
mod draw;
mod dynamics;
mod dynamics_thermal;
mod ftlm;
mod ftlm_shard;
mod ftlm_tail;
mod ltlm;
mod parts;
mod tpq;
mod transport;

pub use dynamics::{Dynamics, DynamicsOpts, DynamicsTerminator};
pub use dynamics_thermal::{
    DynamicsPart, dynamics_low, dynamics_merge, dynamics_thermal, dynamics_thermal_part,
};
pub use ftlm::{Ftlm, FtlmOpts, SampleEstimate, StartKind};
pub use ftlm_shard::{FtlmPart, ftlm_merge, ftlm_part};
pub use ftlm_tail::ftlm_tail;
pub use ltlm::{Ltlm, LtlmOpts};
pub use tpq::{Tpq, TpqOpts, TpqState};
pub use transport::{Drude, Transport, TransportOpts};

pub use dynamics::dynamics_zero;
pub use ftlm::ftlm;
pub use ltlm::ltlm;
pub use tpq::canonical_tpq;
pub use transport::conductivity;

use block::{Held, Limits, Operators, Path};
use draw::{Draw, Plan, Temperatures};

use block::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};
use draw::{
    admit_draws, draw_all, gaussian_start, quantities, refused, rescaled, stratified,
    stratum_totals,
};
