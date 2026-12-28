//
// Project : RustED (风荷)
// File    : src/assembly/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : compilation, assembly and application of operator blocks
//

mod action;
mod apply;
mod block_transition;
mod builder;
mod column;
mod compile;
mod coverage;
mod hamiltonian;
mod hermiticity;
mod import;
mod projection;
mod rows;
mod storage_plan;
mod table;
mod transitions;

pub use crate::operators::cache::{Entry, TransitionTable};

pub use apply::{apply_elem, apply_term};
pub use transitions::to_dense;

pub(crate) use action::Action;
pub(crate) use block_transition::BlockTransition;
pub(crate) use coverage::Image;
pub(crate) use hamiltonian::{BlockHamiltonian, HamiltonianCache};
#[cfg(test)]
pub(crate) use storage_plan::Allocations;

pub(crate) use coverage::LEFT;
pub(crate) use transitions::HERMITICITY_TOLERANCE;

pub(crate) use block_transition::jump_of;
pub(crate) use column::visit_transitions;
pub(crate) use coverage::relative_residual;
#[cfg(test)]
pub(crate) use storage_plan::{allocations, forget_allocations};
#[cfg(test)]
pub(crate) use transitions::scans;

use compile::compile;
use transitions::carried;
