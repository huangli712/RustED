//
// Project : RustED (风荷)
// File    : src/linalg/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense and sparse linear algebra: matrix containers and
//           eigensolvers
//

mod csr;
mod davidson;
mod eig;
mod householder;
mod jacobi;
mod krylov;
mod lanczos;
mod matrix;

pub use csr::Csr;
pub use lanczos::{Eigensolver, Lanczos, LanczosOpts};
pub use matrix::{Matrix, MatrixRef};

pub use davidson::davidson;
pub use eig::eigh;
pub use eig::eigh_householder;
pub use eig::eigh_jacobi;
pub use eig::eigh_with_budget;
pub use lanczos::lanczos;

pub(crate) use davidson::davidson_deflated;
pub(crate) use eig::eigh_threaded;
pub(crate) use jacobi::hermiticity;
pub(crate) use krylov::{Krylov, Product, tridiagonalize, tridiagonalize_free};
pub(crate) use lanczos::{MIN_KRYLOV, Rng, SEED};
pub(crate) use lanczos::{
    complement, inner, norm, normalize, note_pass, note_start, orthogonalize, project, random_unit,
    retained, solve, validate,
};

#[cfg(test)]
pub(crate) use lanczos::{forget_passes, passes_run, verification_starts};
