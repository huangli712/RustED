//
// Project : RustED (风荷)
// File    : src/sampling/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : start vectors, sampling plans, shard validation and statistics
//

mod admission;
mod estimate;
mod jackknife;
mod schedule;
mod shards;
mod starts;

pub use estimate::SampleEstimate;
pub use starts::StartKind;

pub(crate) use schedule::SampleRange;
pub(crate) use shards::{Kept, ShardLabels, ShardView};

pub(crate) use admission::admit_samples;
pub(crate) use jackknife::{stratified, stratum_totals};
pub(crate) use schedule::over;
pub(crate) use shards::{distinct, splice};
pub(crate) use starts::{
    gaussian_or_basis_start, gaussian_start, start_count, uniform_or_basis_start,
};

#[cfg(test)]
pub(crate) use admission::concurrency;
#[cfg(test)]
pub(crate) use starts::random_unit;
