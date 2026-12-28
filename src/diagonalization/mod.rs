//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, the Kramers partners of the
//           eigenstates and partial eigenspectra
//

mod block_search;
mod full;
mod ground;
mod kramers;
mod lowest;
mod operators;
mod partial_block;
mod partial_spectrum;
mod retention;
mod rotation;
mod search;
mod thermal_search;
mod thermal_spectrum;

pub use block_search::BlockSearchOpts;
pub use full::{BlockSpectrum, DiagonalizationOpts, Diagonalized};
pub use kramers::KramersPartners;
pub use partial_block::PartialBlock;
pub use partial_spectrum::{GroundSubspace, PartialSpectrum};
pub use thermal_spectrum::{ThermalSpectrum, ThermalTruncation};

pub use block_search::{diagonalize_lowest, diagonalize_thermal};
pub use full::diagonalize;
pub use kramers::kramers_partners;

pub(crate) use ground::ground_level;
