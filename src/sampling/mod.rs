//
// Project : RustED (风荷)
// File    : src/sampling/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Krylov spectra taken from start vectors: the plan of a
//           call that the spectra and the samplers share, its blocks,
//           budgets, jumps, parts, estimates and the types of the call
//

mod block;
mod call;
mod checks;
mod continued;
mod engine;
mod estimate;
mod jump;
mod parts;
mod path;
mod stratified;
mod types;

pub use call::{DynamicsLowOpts, DynamicsTerminator, DynamicsZeroOpts};
pub use estimate::{SampleEstimate, StartKind};

pub(crate) use block::Operators;
pub(crate) use call::{Call, Engine};
pub(crate) use engine::{Lines, Spectrum};
pub(crate) use jump::{Jump, Place, Places};
pub(crate) use parts::{Kept, Part, Words};
pub(crate) use path::Path;
pub(crate) use types::{Held, Limits};

pub(crate) use checks::{
    admitted, check_betas, check_broadening, check_frequency, check_krylov, check_whole, counted,
};

#[cfg(test)]
pub(crate) use block::at_once;
pub(crate) use block::{gaussian_start, over, small_problem, uncountable};
pub(crate) use continued::lines_bytes;
pub(crate) use engine::start_spectra;
pub(crate) use jump::jump_of;
pub(crate) use parts::{distinct, splice};
pub(crate) use path::{path, sample_peak};
pub(crate) use stratified::{stratified, stratum_totals};
