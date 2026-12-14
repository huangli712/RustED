//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution after a quench, under
//           piecewise-constant and under driven Hamiltonians
//

mod drive;
mod evolution;
mod floquet;
mod hhg;
mod lindblad;
mod otoc;
mod quench;
mod state;
mod wigner;

pub use evolution::{EvolutionOpts, OperatorEvolution, TrackSpec};
pub use floquet::Floquet;
pub use hhg::{Hhg, Pulse};
pub use lindblad::{Lindblad, LindbladOpts};
pub use quench::SpectralQuench;
pub use state::{StateOpts, StateTrajectory};
pub use wigner::{Wigner, WignerWindow};

pub use lindblad::LINDBLAD_MAX_DIM;

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::{floquet, floquet_error};
pub use hhg::hhg;
pub use lindblad::lindblad;
pub use otoc::otoc;
pub use state::{evolve_quench, evolve_state};
