//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, the Kramers partners of the
//           eigenstates and partial eigenspectra
//

mod diagonalize;
mod kramers;
mod operators;
mod partial;
mod partial_spectrum;
mod partial_state;
mod partial_thermal;
mod types;

pub use diagonalize::{BlockSpectrum, Diagonalized};
pub use kramers::KramersPartners;
pub use partial::{GroundSubspace, PartialBlock};
pub use partial_spectrum::PartialSpectrum;
pub use partial_state::PartialThermalState;
pub use partial_thermal::diagonalize_thermal;
pub use types::DiagOpts;

pub use diagonalize::diagonalize;
pub use kramers::kramers_partners;
pub use partial::diagonalize_lowest;

pub(crate) use partial_thermal::enumerate_by_weight;

#[cfg(test)]
pub(crate) use partial::shifted;
