//
// Project : RustED (风荷)
// File    : src/iterative/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov eigensolvers, resolvents and time propagators
//

mod arnoldi;
mod davidson;
mod eigensolver;
mod krylov;
mod lanczos;
mod propagate;
mod resolvent;

pub use arnoldi::{ArnoldiOpts, ArnoldiResolvent};
pub use eigensolver::{Eigenpairs, Eigensolver, EigensolverOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;

pub use arnoldi::arnoldi_resolvent;
pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;

pub(crate) use krylov::{Krylov, Product, Tridiagonal};

pub(crate) use krylov::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use lanczos::solve;

#[cfg(test)]
pub(crate) use resolvent::solve as solve_resolvent;

#[cfg(test)]
use eigensolver::{forget_passes, passes_run, verification_starts};

use davidson::davidson_deflated;
