//
// Project : RustED (风荷)
// File    : src/hilbert/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Hilbert-space factors, the bit layout of a state and the
//           occupation-number sectors
//

mod charge;
mod factor;
mod occupation;
mod rank;
mod sector;
mod space;

pub use charge::Charge;
pub use factor::{Factor, FactorId, Spin};
use rank::Ranking;
pub use sector::Sector;
pub use space::{Space, State};

pub(crate) use space::{check_distinct, occupation};
