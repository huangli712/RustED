//
// Project : RustED (风荷)
// File    : src/linalg/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense and sparse linear algebra: matrix containers and
//           eigensolvers
//

mod arnoldi;
mod csr;
mod davidson;
mod eig;
mod faddeeva;
mod householder;
mod jacobi;
mod krylov;
mod lanczos;
mod matrix;
mod propagate;
mod resolvent;

pub use arnoldi::{ArnoldiOpts, Shifted};
pub use csr::Csr;
pub use lanczos::{Eigensolver, Lanczos, LanczosOpts};
pub use matrix::{Matrix, MatrixRef};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;

pub use arnoldi::arnoldi_resolvent;
pub use davidson::davidson;
pub use eig::eigh;
pub use eig::eigh_householder;
pub use eig::eigh_jacobi;
pub use eig::eigh_with_budget;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;

pub(crate) use krylov::{Krylov, Product, Tridiagonal};
pub(crate) use lanczos::Rng;

pub(crate) use lanczos::{MIN_KRYLOV, SEED};

pub(crate) use davidson::davidson_deflated;
pub(crate) use eig::eigh_threaded;
pub(crate) use faddeeva::faddeeva;
pub(crate) use jacobi::hermiticity;
pub(crate) use krylov::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use lanczos::{
    complement, inner, norm, normalize, note_pass, note_start, orthogonalize, project, random_unit,
    retained, solve, validate,
};
pub(crate) use resolvent::solve as solve_resolvent;

#[cfg(test)]
pub(crate) use lanczos::{forget_passes, passes_run, verification_starts};
