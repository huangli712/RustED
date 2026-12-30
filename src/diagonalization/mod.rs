//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization and partial eigenspectra
//

mod enumeration;
mod full;
mod kept;
mod level;
mod links;
mod lowest;
mod retention;
mod rotation;
mod search;

pub use enumeration::{ThermalSpectrum, ThermalTruncation};
pub use full::{BlockSpectrum, DiagonalizationOpts, Diagonalized};
pub use kept::PartialBlock;
pub use lowest::{GroundSubspace, PartialSpectrum};
pub use search::BlockSearchOpts;

pub use full::diagonalize;
pub use search::{diagonalize_lowest, diagonalize_thermal};
