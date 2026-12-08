//
// Project : RustED (风荷)
// File    : src/spectrum/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, thermal expectation values and the
//           spin observables
//

mod diagonalize;
mod ftlm;
mod partial;
mod spin_obs;
mod thermal;
mod thermo;

pub use diagonalize::{BlockSpectrum, DiagOpts, Diagonalized};
pub use ftlm::{Estimate, Ftlm, FtlmOpts, FtlmPart, Start};
pub use partial::{GroundLevel, PartialBlock, PartialSpectrum, PartialThermal};
pub use spin_obs::SpinCorrelation;
pub use thermal::{ThermalState, Truncated};

pub use diagonalize::diagonalize;
pub use ftlm::{ftlm, ftlm_merge, ftlm_part, ftlm_tail};
pub use partial::{diagonalize_lowest, diagonalize_thermal};
pub use spin_obs::{spin_correlation, spin_dot, spin_magnetization, spin_structure_factor};
pub use spin_obs::{spin_sminus, spin_splus, spin_sz, spin_total_squared};
