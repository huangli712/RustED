//
// Project : RustED (风荷)
// File    : src/spectrum/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block diagonalization, thermal expectation values and the
//           spin observables
//

mod diagonalize;
mod ftlm;
mod ltlm;
mod partial;
mod spin_obs;
mod thermal;
mod thermo;
mod tpq;

pub use diagonalize::{BlockSpectrum, DiagOpts, Diagonalized};
pub use ftlm::{Estimate, Ftlm, FtlmOpts, FtlmPart, Start};
pub use ltlm::{Ltlm, LtlmOpts};
pub use partial::{GroundLevel, PartialBlock, PartialSpectrum, PartialThermal};
pub use spin_obs::SpinCorrelation;
pub use thermal::{ThermalState, Truncated};
pub use tpq::{Tpq, TpqOpts, TpqState};

pub use diagonalize::diagonalize;
pub use ftlm::{ftlm, ftlm_merge, ftlm_part, ftlm_tail};
pub use ltlm::ltlm;
pub use partial::{diagonalize_lowest, diagonalize_thermal};
pub use spin_obs::{spin_correlation, spin_dot, spin_magnetization, spin_structure_factor};
pub use spin_obs::{spin_sminus, spin_splus, spin_sz, spin_total_squared};
pub use tpq::canonical_tpq;

pub(crate) use ftlm::{Held, Limits, Path};
pub(crate) use ltlm::{Draw, Temperatures};
pub(crate) use partial::enumerate_by_weight;

pub(crate) use ftlm::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};
pub(crate) use ltlm::{gaussian_start, per_draw, quantities, refused, stratified};
