//
// Project : RustED (风荷)
// File    : src/realtime/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : real-time evolution after a quench and under
//           piecewise-constant Hamiltonians
//

mod evolution;
mod quench;

pub use evolution::{Evolution, EvolutionOpts, Tracked};
pub use quench::RealTime;
