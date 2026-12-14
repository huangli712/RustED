//
// Project : RustED (风荷)
// File    : src/dmft/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical mean-field theory: the self-consistency loop on
//           the Bethe lattice, normal and superconducting
//

mod bethe;
mod bethe_sc;
mod mixing;

pub use bethe::{DmftHistory, DmftOpts, DmftStep, Matrices};
pub use bethe_sc::{ScDmftOpts, ScDmftResult, ScDmftStep};

pub use bethe::{bethe_delta, bethe_dmft, bethe_g};
pub use bethe_sc::bethe_sc_dmft;
