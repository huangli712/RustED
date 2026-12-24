//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution under piecewise-constant and under driven
//           Hamiltonians: the propagators of a step, the evolution of the
//           operators and the Floquet spectrum
//

mod drive;
mod evolution;
mod floquet;
mod history;
pub(crate) mod kernel;
pub(crate) mod steps;

pub use evolution::{EvolutionOpts, OperatorEvolution, TrackSpec};
pub use floquet::Floquet;

pub use drive::{
    drive, drive_fourth_order, drive_refined, fourth_order_steps, halving_error, midpoint_steps,
};
pub use floquet::{floquet, floquet_error};
