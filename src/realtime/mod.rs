//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution after a quench, under
//           piecewise-constant and under driven Hamiltonians
//

mod drive;
mod evolution;
mod lindblad;
mod quench;
mod reduced;

pub use evolution::{Evolution, EvolutionOpts, Tracked};
pub use lindblad::{Lindblad, LindbladOpts};
pub use quench::RealTime;

pub use drive::{drive, halving_error, midpoint_steps};
pub use lindblad::lindblad;
pub use reduced::{entanglement_entropy, partial_trace};
pub use reduced::{reduced_evolution_operator, reduced_pure, reduced_thermal};
