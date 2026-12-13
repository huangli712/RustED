//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution after a quench, under
//           piecewise-constant and under driven Hamiltonians, with the
//           level statistics and the diagonal ensemble of a quench
//

mod drive;
mod eth;
mod evolution;
mod floquet;
mod hhg;
mod lindblad;
mod otoc;
mod quench;
mod state;
mod wigner;

pub use eth::{DiagonalEnsemble, LevelStatistics};
pub use evolution::{Evolution, EvolutionOpts, Tracked};
pub use floquet::Floquet;
pub use hhg::{Hhg, Pulse};
pub use lindblad::{Lindblad, LindbladOpts};
pub use quench::RealTime;
pub use state::{StateEvolution, StateOpts};
pub use wigner::{Wigner, WignerWindow};

pub use lindblad::LIND_BLAD_DIM;

pub use drive::{drive, halving_error, midpoint_steps};
pub use eth::{diagonal_ensemble, kullback_leibler, level_statistics};
pub use floquet::{floquet, floquet_error};
pub use hhg::hhg;
pub use lindblad::lindblad;
pub use otoc::otoc;
pub use state::{evolve_quench, evolve_state};
