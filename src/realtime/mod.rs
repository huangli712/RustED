//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution under piecewise-constant and under driven
//           Hamiltonians: states, operators, two-time correlators, quenches
//           and Floquet spectra
//

mod advance;
mod contractions;
mod correlator;
mod drive;
mod ensemble;
mod estimate;
mod evolution;
mod floquet;
mod history;
mod layout;
mod magnus;
mod plan;
mod preparation;
mod projected;
mod pulse;
mod quench;
mod request;
mod spectrum;
mod state;
mod steps;
mod twotime;

pub use correlator::{TwoTimeOpts, TwoTimePair, TwoTimeStart};
pub use estimate::TwoTimeEstimate;
pub use evolution::OperatorEvolution;
pub use pulse::Pulse;
pub use quench::SpectralQuench;
pub use request::{OperatorEvolutionOpts, TrackSpec};
pub use spectrum::FloquetSpectrum;
pub use state::{StateEvolutionOpts, StateTrajectory};
pub use twotime::TwoTimeEvolution;

pub use drive::{drive, halving_error, midpoint_steps};
pub use floquet::floquet;
pub use magnus::{drive_fourth_order, drive_refined, fourth_order_steps};
pub use spectrum::floquet_error;
pub use state::{evolve_quench, evolve_state};
pub use twotime::evolve_two_time;

pub(crate) use floquet::FloquetPeriod;

pub(crate) use spectrum::folded;
pub(crate) use state::{block_observable, check_state, expectation_on};
