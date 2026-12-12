//
// Project : RustED (风荷)
// File    : src/linalg/dense/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense complex matrices and Hermitian eigensolvers
//

mod eig;
mod householder;
mod jacobi;
mod matrix;

pub use matrix::{Matrix, MatrixRef};

pub use eig::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};

pub(crate) use eig::eigh_threaded;
pub(crate) use jacobi::hermiticity;
