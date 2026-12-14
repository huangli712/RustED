//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Krylov spectra taken without sampling: the dynamical
//           correlation function at zero and at low temperature and the
//           transport coefficients, on the machinery of the budgets, the
//           draws, the parts and the estimates that the samplers of the
//           stochastic module share with them
//

mod block;
mod draw;
mod dynamics;
mod estimate;
mod low;
mod parts;
mod transport;

pub use dynamics::{Dynamics, DynamicsOpts, DynamicsTerminator};
pub use estimate::{SampleEstimate, StartKind};
pub use transport::{Drude, Transport, TransportOpts};

pub use dynamics::dynamics_zero;
pub use low::dynamics_low;
pub use transport::conductivity;

pub(crate) use block::{Held, Limits, Operators, Path};
pub(crate) use draw::{Draw, Plan, Temperatures};
pub(crate) use dynamics::{Call, Sample};
pub(crate) use parts::{Kept, Part, Words};

#[cfg(test)]
pub(crate) use block::at_once;
pub(crate) use block::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};
pub(crate) use draw::{
    admit_draws, draw_all, gaussian_start, quantities, refused, rescaled, stratified,
    stratum_totals,
};
pub(crate) use dynamics::{check, check_betas, counted, take_blocks};
pub(crate) use parts::{distinct, splice};
