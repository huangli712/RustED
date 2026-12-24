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
mod floquet_spectrum;
mod functions;
mod history;
pub(crate) mod kernel;
pub(crate) mod lift;
mod magnus;
mod material;
mod request;
pub(crate) mod steps;

pub use evolution::OperatorEvolution;
pub use floquet::Floquet;
pub use request::{EvolutionOpts, TrackSpec};

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::floquet;
pub use floquet_spectrum::floquet_error;
pub use magnus::{drive_fourth_order, drive_refined, fourth_order_steps};
