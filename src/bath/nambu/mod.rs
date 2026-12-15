//
// Project : RustED (风荷)
// File    : src/bath/nambu/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of a superconducting impurity in the Nambu
//           form: its levels, their residues and its fit
//

mod fit;
mod residues;
mod star;

pub(crate) use star::MERGE;

pub(crate) use fit::fit;
pub(crate) use star::{check, couplings, delta};
