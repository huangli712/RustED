//
// Project : RustED (风荷)
// File    : src/sampling/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : start vectors, sampling plans, shard validation and statistics
//

mod admission;
mod block;
mod estimate;
mod jackknife;
mod path;
mod shards;
mod starts;

pub use estimate::SampleEstimate;
pub use starts::StartKind;

pub(crate) use block::Operators;
pub(crate) use path::BasisStorage;
pub(crate) use shards::{Kept, Part, ShardLabels};

#[cfg(test)]
pub(crate) use admission::at_once;
pub(crate) use admission::{admit_samples, admitted, check_krylov, check_whole, small_problem};
pub(crate) use block::over;
pub(crate) use jackknife::{stratified, stratum_totals};
pub(crate) use path::{path, sample_peak};
pub(crate) use shards::{distinct, splice};
#[cfg(test)]
pub(crate) use starts::random_unit;
pub(crate) use starts::{gaussian_start, uniform_or_basis_start};
