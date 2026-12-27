//
// Project : RustED (风荷)
// File    : src/correlation/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : multi-particle, multi-time, spin and out-of-time-order correlations
//

mod chains;
mod multipoint;
mod otoc;
mod pair;
mod spin;
mod tripoint;
mod vertex;

pub use multipoint::{MultiTime, MultiTimeOpts};
pub use pair::{TwoParticle, TwoParticleModes, TwoParticleOpts};
pub use spin::SpinCorrelation;
pub use tripoint::{ThreePoint, ThreePointChannel, ThreePointOpts};
pub use vertex::{ConnectedTwoParticle, VertexOpts};

pub use pair::two_particle;
pub use spin::{spin_correlation, spin_magnetization, spin_structure_factor};
pub use tripoint::three_point;
pub use vertex::vertex;
