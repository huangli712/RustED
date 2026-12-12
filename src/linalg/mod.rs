//
// Project : RustED (风荷)
// File    : src/linalg/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense and iterative linear algebra: matrix containers,
//           eigensolvers, resolvents and time propagation
//

mod dense;
mod faddeeva;
mod iterative;

pub use dense::{Matrix, MatrixRef};
pub use iterative::{
    ArnoldiOpts, Csr, Eigensolver, Lanczos, LanczosOpts, Propagated, PropagatorOpts, ResolventOpts,
    Shifted,
};

pub use dense::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};
pub use iterative::{arnoldi_resolvent, davidson, exp_iht, lanczos, resolvent};

pub(crate) use iterative::{Krylov, Product, Rng, Tridiagonal};

pub(crate) use iterative::{MIN_KRYLOV, SEED};

pub(crate) use dense::{eigh_threaded, hermiticity};
pub(crate) use faddeeva::faddeeva;
pub(crate) use iterative::{
    complement, davidson_deflated, inner, norm, normalize, note_pass, note_start, orthogonalize,
    project, random_unit, retained, solve, solve_resolvent, tridiagonalize,
    tridiagonalize_deflated, tridiagonalize_free, validate,
};

#[cfg(test)]
pub(crate) use iterative::{forget_passes, passes_run, verification_starts};
