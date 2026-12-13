//
// Project : RustED (风荷)
// File    : src/iterative/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : sparse CSR matrices and Krylov eigensolvers, resolvents
//           and time propagators
//

mod arnoldi;
mod csr;
mod davidson;
mod krylov;
mod lanczos;
mod propagate;
mod resolvent;
mod shard;
mod vector;

pub use arnoldi::{ArnoldiOpts, Shifted};
pub use csr::Csr;
pub use lanczos::{Eigensolver, Lanczos, LanczosOpts};
pub use propagate::{Propagated, PropagatorOpts};
pub use resolvent::ResolventOpts;
pub use shard::Shard;

pub use arnoldi::arnoldi_resolvent;
pub use davidson::davidson;
pub use lanczos::lanczos;
pub use propagate::exp_iht;
pub use resolvent::resolvent;

pub(crate) use krylov::{Krylov, Product, Tridiagonal};
pub(crate) use vector::{Rng, inner, norm, normalize, orthogonalize, project, random_unit};

pub(crate) use lanczos::{MIN_KRYLOV, SEED};

pub(crate) use davidson::davidson_deflated;
pub(crate) use krylov::{tridiagonalize, tridiagonalize_deflated, tridiagonalize_free};
pub(crate) use lanczos::{complement, note_pass, note_start, retained, solve, validate};
pub(crate) use resolvent::solve as solve_resolvent;

#[cfg(test)]
pub(crate) use lanczos::{forget_passes, passes_run, verification_starts};
