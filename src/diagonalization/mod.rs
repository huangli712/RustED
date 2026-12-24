//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, the Kramers partners of the
//           eigenstates and partial eigenspectra
//

mod diagonalize;
mod kramers;
mod partial;
mod partial_thermal;

pub use diagonalize::{BlockSpectrum, DiagOpts, Diagonalized};
pub use kramers::KramersPartners;
pub use partial::{GroundSubspace, PartialBlock, PartialSpectrum};
pub use partial_thermal::{PartialThermalState, diagonalize_thermal};

pub use diagonalize::diagonalize;
pub use kramers::kramers_partners;
pub use partial::diagonalize_lowest;

pub(crate) use partial_thermal::enumerate_by_weight;

#[cfg(test)]
pub(crate) use partial::shifted;
