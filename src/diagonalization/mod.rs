//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, the Kramers partners of the
//           eigenstates and partial eigenspectra
//

mod full;
mod ground;
mod kramers;
mod lowest;
mod operators;
mod partial_block;
mod partial_spectrum;
mod rotation;
mod search;
mod thermal_search;
mod thermal_spectrum;

pub use full::{BlockSpectrum, DiagonalizationOpts, Diagonalized};
pub use kramers::KramersPartners;
pub use partial_block::PartialBlock;
pub use partial_spectrum::{GroundSubspace, PartialSpectrum};
pub use thermal_spectrum::ThermalSpectrum;

pub use full::diagonalize;
pub use kramers::kramers_partners;
pub use lowest::diagonalize_lowest;
pub use thermal_search::diagonalize_thermal;

pub(crate) use ground::ground_level;
pub(crate) use search::check_whole;
pub(crate) use thermal_search::enumerate_by_weight;

#[cfg(test)]
pub(crate) use search::shifted;
