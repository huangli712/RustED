//
// Project : RustED (风荷)
// File    : src/dense/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense complex matrices, Hermitian eigensolvers and the
//           non-negative least squares
//

mod eig;
mod hermiticity;
mod householder;
mod jacobi;
mod matrix;
mod nnls;

pub use matrix::MatrixExt;

pub(crate) use hermiticity::ScaledSquares;

pub use eig::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};
pub use matrix::with_spin;

pub(crate) use hermiticity::HERMITICITY_TOLERANCE;

pub(crate) use eig::{eigh_threaded, spectral_solve};
pub(crate) use hermiticity::hermiticity;
pub(crate) use nnls::non_negative_least_squares;
