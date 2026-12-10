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
mod reduced;
mod state;
mod wigner;

pub use evolution::{Evolution, EvolutionOpts, Tracked};
pub use floquet::Floquet;
pub use hhg::{Hhg, Pulse};
pub use lindblad::{Lindblad, LindbladOpts};
pub use quench::RealTime;
pub use state::{StateEvolution, StateOpts};
pub use wigner::{Wigner, Window};

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::{floquet, floquet_error};
pub use hhg::hhg;
pub use lindblad::lindblad;
pub use otoc::otoc;
pub use reduced::{entanglement_entropy, partial_trace};
pub use reduced::{
    reduced_evolution_operator, reduced_pure, reduced_state, reduced_thermal, renyi_entropy,
};
pub use state::{evolve_quench, evolve_state};
