//
// Project : RustED (风荷)
// File    : src/krylov/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov eigensolvers, resolvents and time propagators
//

mod admission;
mod arnoldi;
mod davidson;
mod eigensolver;
mod lanczos;
mod propagate;
mod resolvent;
mod shifted;
mod space;
mod sturm;
mod tridiagonal;
mod types;

pub use eigensolver::{EigenMethod, Eigenpairs, EigensolverOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use shifted::{ArnoldiOpts, ArnoldiResolvent};
pub use types::ResolventOpts;

pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;
pub use shifted::arnoldi_resolvent;

pub(crate) use space::Krylov;
pub(crate) use tridiagonal::{Product, Tridiagonal};

pub(crate) use lanczos::solve;
pub(crate) use resolvent::measure;
pub(crate) use tridiagonal::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};

#[cfg(test)]
use admission::{forget_passes, passes_run, verification_starts};

use davidson::davidson_deflated;
