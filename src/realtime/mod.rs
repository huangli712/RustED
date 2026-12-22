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
mod floquet_green;
mod hhg;
mod history;
mod kernel;
mod otoc;
mod quench;
mod state;
mod two_time;
mod wigner;

pub use evolution::{EvolutionOpts, OperatorEvolution, TrackSpec};
pub use floquet::Floquet;
pub use floquet_green::{FloquetGreen, FloquetGreenOpts, FloquetState};
pub use hhg::{Hhg, HhgOpts, Pulse};
pub use quench::SpectralQuench;
pub use state::{StateOpts, StateTrajectory};
pub use two_time::{
    GreenEvolution, TwoTimeEstimate, TwoTimeEvolution, TwoTimeOpts, TwoTimePair, TwoTimeStart,
};
pub use wigner::{Wigner, WignerWindow};

pub use drive::{
    drive, drive_fourth_order, drive_refined, fourth_order_steps, halving_error, midpoint_steps,
};
pub use floquet::{floquet, floquet_error};
pub use floquet_green::floquet_green;
pub use hhg::hhg;
pub use state::{evolve_quench, evolve_state};
pub use two_time::{evolve_greens, evolve_two_time};
