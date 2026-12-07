//
// Project : RustED (风荷)
// File    : src/linalg/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense and sparse linear algebra: matrix containers and
//           eigensolvers
//

mod csr;
mod eig;
mod householder;
mod jacobi;
mod krylov;
mod lanczos;
mod matrix;

pub use csr::Csr;
pub use lanczos::{Lanczos, LanczosOpts};
pub use matrix::{Matrix, MatrixRef};

pub use eig::eigh;
pub use eig::eigh_householder;
pub use eig::eigh_jacobi;
pub use eig::eigh_with_budget;
pub use lanczos::lanczos;

pub(crate) use eig::eigh_threaded;
pub(crate) use jacobi::hermiticity;
pub(crate) use krylov::{Krylov, Product, tridiagonalize};
pub(crate) use lanczos::deflated;
pub(crate) use lanczos::orthogonalize;
pub(crate) use lanczos::project;
