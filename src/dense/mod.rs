//
// Project : RustED (风荷)
// File    : src/dense/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense complex matrices, Hermitian eigensolvers and the
//           non-negative least squares
//

mod common;
mod eig;
mod householder;
mod jacobi;
mod matrix;
mod nnls;

pub use matrix::MatrixExt;

pub use eig::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};
pub use matrix::with_spin;

pub(crate) use common::HERMITICITY_TOLERANCE;

pub(crate) use common::hermiticity;
pub(crate) use eig::{eigh_threaded, spectral_solve};
pub(crate) use nnls::non_negative_least_squares;
