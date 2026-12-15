//
// Project : RustED (风荷)
// File    : src/lindblad/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lindblad master equation and its adaptive integration
//

mod master;

pub use master::{Lindblad, LindbladOpts};

pub use master::LINDBLAD_MAX_DIM;

pub use master::lindblad;
