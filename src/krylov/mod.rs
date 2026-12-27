//
// Project : RustED (风荷)
// File    : src/krylov/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov eigensolvers, resolvents and time propagators
//

mod admission;
mod arnoldi;
mod arnoldi_resolvent;
mod davidson;
mod davidson_subspace;
mod dispatch;
mod eigensolver;
mod jacobi_matrix;
mod lanczos;
mod lanczos_basis;
mod product;
mod propagate;
mod resolvent;
mod ritz;
mod sturm;
mod tridiagonal;
mod verification;
mod workspace;

pub use arnoldi_resolvent::{ArnoldiOpts, ArnoldiResolvent};
pub use eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;

pub use arnoldi_resolvent::arnoldi_resolvent;
pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;

pub(crate) use lanczos_basis::LanczosBasis;
pub(crate) use product::Product;
pub(crate) use tridiagonal::Tridiagonal;

pub(crate) use dispatch::solve;
pub(crate) use resolvent::measure;
pub(crate) use tridiagonal::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use workspace::{admitted, check_krylov, small_problem};
