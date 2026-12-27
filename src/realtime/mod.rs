//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution under piecewise-constant and under driven
//           Hamiltonians: states, operators, quenches and Floquet spectra
//

mod drive;
mod evolution;
mod floquet;
mod floquet_spectrum;
mod functions;
mod history;
mod kernel;
mod lift;
mod magnus;
mod material;
mod pulse;
mod quench;
mod request;
mod state;
mod steps;

pub use evolution::OperatorEvolution;
pub use floquet_spectrum::Floquet;
pub use pulse::Pulse;
pub use quench::SpectralQuench;
pub use request::{EvolutionOpts, TrackSpec};
pub use state::{StateOpts, StateTrajectory};

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::floquet;
pub use floquet_spectrum::floquet_error;
pub use magnus::{drive_fourth_order, drive_refined, fourth_order_steps};
pub use state::{evolve_quench, evolve_state};

pub(crate) use floquet::Period;

pub(crate) use state::{check as check_state, expectation, observable};
