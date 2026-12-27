//
// Project : RustED (风荷)
// File    : src/assembly/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : compilation, assembly and application of operator blocks
//

mod action;
mod action_repr;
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

pub(crate) use action_repr::Action;
pub(crate) use block_transition::BlockTransition;
pub(crate) use coverage::{Image, LEFT, relative_residual};
pub(crate) use hamiltonian::{BlockHamiltonian, HamiltonianCache};

pub(crate) use transitions::HERMITICITY_TOLERANCE;

pub(crate) use block_transition::jump_of;

use compile::compile;
use transitions::carried;

#[cfg(test)]
pub(crate) use storage_plan::Allocations;

#[cfg(test)]
pub(crate) use storage_plan::{allocations, forget_allocations};

#[cfg(test)]
pub(crate) use transitions::scans;
