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

mod admission;
mod block;
mod continued;
mod draw;
mod dynamics;
mod estimate;
mod jump;
mod low;
mod parts;
mod sampling;
mod transport;
mod zero;

pub use dynamics::{
    Dynamics, DynamicsLowOpts, DynamicsTerminator, DynamicsThermalOpts, DynamicsZeroOpts,
};
pub use estimate::{SampleEstimate, StartKind};
pub use transport::{Drude, Transport, TransportOpts};

pub use low::dynamics_low;
pub use transport::conductivity;
pub use zero::dynamics_zero;

pub(crate) use block::{Held, Limits, Operators, Path};
pub(crate) use draw::{Draw, Plan, Temperatures};
pub(crate) use dynamics::{Call, Engine, Sample};
pub(crate) use parts::{Kept, Part, Words};

pub(crate) use admission::{check_betas, check_broadening, check_frequency, check_krylov, counted};

#[cfg(test)]
pub(crate) use block::at_once;
pub(crate) use block::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};
pub(crate) use draw::{
    admit_draws, draw_all, gaussian_start, quantities, refused, rescaled, samples_of, stratified,
    stratum_totals,
};
pub(crate) use parts::{distinct, splice};
pub(crate) use sampling::take_blocks;
