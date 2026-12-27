//
// Project : RustED (风荷)
// File    : src/assembly/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : compilation, assembly and application of operator blocks
//

mod action;
mod action_type;
mod apply;
mod builder;
mod compile;
mod hermiticity;
mod import;
mod plan;
mod projection;
mod rows;
mod table;
mod transitions;

pub use crate::operators::cache::{Entry, TransitionTable};

pub use apply::{apply_elem, apply_term};
pub use transitions::to_dense;

pub(crate) use action_type::Action;

pub(crate) use transitions::HERMITICITY_TOLERANCE;

use compile::compile;
use transitions::carried;

#[cfg(test)]
pub(crate) use action::PARALLEL_ROWS;

#[cfg(test)]
pub(crate) use plan::{Allocations, allocations, forget_allocations};

#[cfg(test)]
pub(crate) use transitions::scans;
