//
// Project : RustED (风荷)
// File    : src/basis/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Hilbert-space factors, the bit layout of a state and the
//           occupation-number sectors
//

mod factor;
mod space;

pub use factor::{Factor, FactorId, Spin};
pub use space::{Space, State};
