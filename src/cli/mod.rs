//
// Project : RustED (风荷)
// File    : src/cli/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the commands of the executable
//

mod args;
mod dmft;
mod errors;
mod impurity;
mod light;
mod presets;
mod quench;
mod spin;
mod xas;

pub use args::{Key, Kind, Settings};

pub use args::{key, parse, usage};
pub use dmft::run as dmft;
pub use impurity::run as impurity;
pub use quench::run as quench;
pub use spin::run as spin;
pub use xas::run as xas;
