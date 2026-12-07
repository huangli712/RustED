//
// Project : RustED (风荷)
// File    : src/bin/common/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the parts the executables share
//

mod args;

pub use args::{Key, Kind};

pub use args::{key, parse, usage};
