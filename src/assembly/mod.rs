//
// Project : RustED (风荷)
// File    : src/assembly/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : compilation, assembly and application of operator blocks
//

mod action;
mod apply;
mod builder;
mod carried;
mod column;
mod compile;
mod dense;
mod hamiltonian;
mod hermiticity;
mod image;
mod jump;
mod matrix;
mod memory;
mod merge;
mod rows;
mod transitions;

pub use apply::{apply_elem, apply_term};
pub use dense::to_dense;
pub use transitions::leaking;

pub(crate) use action::Action;
pub(crate) use hamiltonian::{BlockHamiltonian, HamiltonianCache};
pub(crate) use image::OperatorImage;
pub(crate) use jump::BlockTransition;

pub(crate) use image::MAX_IMAGE_RESIDUAL;

pub(crate) use builder::build;
pub(crate) use column::visit_transitions;
pub(crate) use image::relative_residual;
pub(crate) use jump::jump_of;
