//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, the Kramers partners of the
//           eigenstates and partial eigenspectra
//

mod full;
mod kramers;
mod operators;
mod partial;
mod partial_search;
mod partial_spectrum;
mod partial_state;
mod partial_types;
mod thermal_search;
mod types;

pub use full::{BlockSpectrum, Diagonalized};
pub use kramers::KramersPartners;
pub use partial_spectrum::PartialSpectrum;
pub use partial_state::PartialThermalState;
pub use partial_types::{GroundSubspace, PartialBlock};
pub use thermal_search::diagonalize_thermal;
pub use types::DiagOpts;

pub use full::diagonalize;
pub use kramers::kramers_partners;
pub use partial::diagonalize_lowest;

pub(crate) use thermal_search::enumerate_by_weight;

#[cfg(test)]
pub(crate) use partial_search::shifted;
