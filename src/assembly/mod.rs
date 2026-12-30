//
// Project : RustED (风荷)
// File    : src/assembly/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : compilation, assembly and application of operator blocks
//

mod action;
mod apply;
mod bounds;
mod builder;
mod column;
mod compensated;
mod compile;
mod dense;
mod diagonal;
mod hamiltonian;
mod hermiticity;
mod image;
mod jump;
mod merge;
mod rows;
mod transitions;

pub use apply::{apply_elem, apply_term};
pub use transitions::leaks;

pub(crate) use action::Action;
pub(crate) use hamiltonian::{BlockHamiltonian, HamiltonianCache};
pub(crate) use image::OperatorImage;
pub(crate) use jump::BlockTransition;

pub(crate) use image::MAX_IMAGE_RESIDUAL;

pub(crate) use column::visit_transitions;
pub(crate) use image::relative_residual;
pub(crate) use jump::jump_of;
