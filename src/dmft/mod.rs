//
// Project : RustED (风荷)
// File    : src/dmft/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical mean-field theory: the self-consistency loop on
//           the Bethe lattice
//

mod bethe;
mod mixing;
mod types;

pub use types::{DmftHistory, DmftOpts, DmftStep};

pub use bethe::{bethe_delta, bethe_dmft, bethe_g};
