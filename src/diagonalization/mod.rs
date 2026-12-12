//
// Project : RustED (风荷)
// File    : src/diagonalization/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, partial eigenspectra, thermal states,
//           thermodynamic quantities, reduced density matrices, Kramers
//           partners and static spin observables
//

mod diagonalize;
mod kramers;
mod partial;
mod reduced;
mod spin_obs;
mod thermal;
mod thermo;

pub use diagonalize::{BlockSpectrum, DiagOpts, Diagonalized};
pub use kramers::Kramers;
pub use partial::{GroundLevel, PartialBlock, PartialSpectrum, PartialThermal};
pub use spin_obs::SpinCorrelation;
pub use thermal::{ThermalState, Truncated};

pub use diagonalize::diagonalize;
pub use kramers::kramers_partners;
pub use partial::{diagonalize_lowest, diagonalize_thermal};
pub use reduced::{
    entanglement_entropy, partial_trace, reduced_evolution_operator, reduced_pure, reduced_state,
    reduced_thermal, renyi_entropy,
};
pub use spin_obs::{spin_correlation, spin_magnetization, spin_structure_factor};

pub(crate) use partial::Noise;

pub(crate) use partial::enumerate_by_weight;
