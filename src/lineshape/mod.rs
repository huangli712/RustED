//
// Project : RustED (风荷)
// File    : src/lineshape/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : line shapes of the spectra and the Faddeeva function behind
//           the Voigt profile
//

mod broaden;
mod faddeeva;

pub use broaden::{Broadening, Width};

pub(crate) use broaden::line;
pub(crate) use faddeeva::faddeeva;
