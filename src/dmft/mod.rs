//
// Project : RustED (风荷)
// File    : src/dmft/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical mean-field theory: the self-consistency loop on
//           the Bethe lattice, normal and superconducting
//

mod bethe;
mod bethe_superconducting;
mod mixing;

pub use bethe::{DmftHistory, DmftOpts, DmftStep};
pub use bethe_superconducting::{ScDmftHistory, ScDmftOpts, ScDmftStep};

pub use bethe::{bethe_delta, bethe_dmft, bethe_g};
pub use bethe_superconducting::bethe_sc_dmft;
