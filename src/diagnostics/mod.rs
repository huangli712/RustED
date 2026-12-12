//
// Project : RustED (风荷)
// File    : src/diagnostics/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : quantum state diagnostics and static observables: reduced
//           density matrices, entanglement entropies, level statistics,
//           diagonal ensembles, Kramers partners and static spin
//           correlations
//

mod eth;
mod kramers;
mod reduced;
mod spin_obs;

pub use eth::{DiagonalEnsemble, LevelStatistics};
pub use kramers::Kramers;
pub use spin_obs::SpinCorrelation;

pub use eth::{diagonal_ensemble, kullback_leibler, level_statistics};
pub use kramers::kramers_partners;
pub use reduced::{
    entanglement_entropy, partial_trace, reduced_evolution_operator, reduced_pure, reduced_state,
    reduced_thermal, renyi_entropy,
};
pub use spin_obs::{spin_correlation, spin_magnetization, spin_structure_factor};
