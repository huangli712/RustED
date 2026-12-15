//
// Project : RustED (风荷)
// File    : src/krylov/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of a Krylov call that the Krylov spectra and the
//           samplers share: its blocks, budgets, jumps, parts, estimates
//           and the types of the call
//

mod admission;
mod block;
mod continued;
mod dynamics;
mod estimate;
mod jump;
mod parts;
mod path;
mod sampling;

pub use dynamics::{Dynamics, DynamicsLowOpts, DynamicsTerminator, DynamicsZeroOpts};
pub use estimate::{SampleEstimate, StartKind};

pub(crate) use block::{Held, Limits, Operators};
pub(crate) use dynamics::{Call, Engine, Lines};
pub(crate) use jump::{Jump, Place, Places};
pub(crate) use parts::{Kept, Part, Words};
pub(crate) use path::Path;

pub(crate) use admission::{
    admitted, check_betas, check_broadening, check_frequency, check_krylov, check_whole, counted,
};

#[cfg(test)]
pub(crate) use block::at_once;
pub(crate) use block::{gaussian_start, over, small_problem, uncountable};
pub(crate) use continued::lines_bytes;
pub(crate) use jump::jump_of;
pub(crate) use parts::{distinct, splice};
pub(crate) use path::{path, sample_peak};
pub(crate) use sampling::start_spectra;
