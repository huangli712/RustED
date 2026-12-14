//
// Project : RustED (风荷)
// File    : src/open_system/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : open systems: the Lindblad master equation and its
//           adaptive integration
//

mod lindblad;

pub use lindblad::{Lindblad, LindbladOpts};

pub use lindblad::LINDBLAD_MAX_DIM;

pub use lindblad::lindblad;
