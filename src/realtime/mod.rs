//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution under piecewise-constant and under driven
//           Hamiltonians: states, operators, two-time correlators, quenches
//           and Floquet spectra
//

mod block_layout;
mod drive;
mod evolution;
mod floquet;
mod floquet_spectrum;
mod history;
mod magnus;
mod operator_contractions;
mod operator_request;
mod preparation;
mod projected_operators;
mod pulse;
mod quench;
mod state;
mod state_step;
mod steps;
mod two_time;
mod two_time_estimate;
mod two_time_plan;
mod two_time_request;
mod two_time_start;

pub use evolution::OperatorEvolution;
pub use floquet_spectrum::FloquetSpectrum;
pub use operator_request::{OperatorEvolutionOpts, TrackSpec};
pub use pulse::Pulse;
pub use quench::SpectralQuench;
pub use state::{StateEvolutionOpts, StateTrajectory};
pub use two_time::TwoTimeEvolution;
pub use two_time_estimate::TwoTimeEstimate;
pub use two_time_request::{TwoTimeOpts, TwoTimePair, TwoTimeStart};

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::floquet;
pub use floquet_spectrum::floquet_error;
pub use magnus::{drive_fourth_order, drive_refined, fourth_order_steps};
pub use state::{evolve_quench, evolve_state};
pub use two_time::evolve_two_time;

pub(crate) use floquet::Period;

pub(crate) use floquet_spectrum::folded;
pub(crate) use state::{check as check_state, expectation, observable};
