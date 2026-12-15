//
// Project : RustED (风荷)
// File    : src/iterative/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov eigensolvers, resolvents and time propagators
//

mod admission;
mod arnoldi;
mod arnoldi_resolvent;
mod davidson;
mod eigensolver;
mod krylov;
mod lanczos;
mod propagate;
mod resolvent;

pub use arnoldi_resolvent::{ArnoldiOpts, ArnoldiResolvent};
pub use eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;

pub use arnoldi_resolvent::arnoldi_resolvent;
pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;

pub(crate) use krylov::{Krylov, Product, Tridiagonal};

pub(crate) use krylov::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use lanczos::solve;

#[cfg(test)]
use admission::{forget_passes, passes_run, verification_starts};

use davidson::davidson_deflated;
