//
// Project : RustED (风荷)
// File    : src/krylov/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov eigensolvers, resolvents and time propagators
//

mod admission;
mod arnoldi;
mod basis;
mod certificate;
mod davidson;
mod dispatch;
mod eigensolver;
mod jacobi;
mod lanczos;
mod product;
mod propagate;
mod resolvent;
mod ritz;
mod shifted;
mod sturm;
mod subspace;
mod tridiagonal;
mod verification;
mod workspace;

pub use eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;
pub use shifted::{ArnoldiOpts, Solved};

pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::propagate;
pub use resolvent::resolvent;
pub use shifted::arnoldi_resolvent;

pub(crate) use basis::LanczosBasis;
pub(crate) use product::Product;
pub(crate) use tridiagonal::Tridiagonalization;

pub(crate) use dispatch::dispatch;
pub(crate) use resolvent::spectral_measure;
pub(crate) use tridiagonal::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use workspace::{check_krylov, peak_within, small_problem};
