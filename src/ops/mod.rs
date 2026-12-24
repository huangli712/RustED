//
// Project : RustED (风荷)
// File    : src/ops/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator expressions: elementary operators, terms, their
//           action on Fock sectors, the operators of the structure
//           factors and the Coulomb interaction as an expression
//

mod action;
mod apply;
mod builders;
mod coulomb;
mod elem;
mod expr;
mod hermiticity;
mod import;
mod normalize;
mod plan;
mod projection;
mod rows;
mod scattering;
mod spin;
mod step;
mod table;
mod transitions;

pub use elem::Elem;
pub use expr::{Coef, Expr, Term};
pub use scattering::SpinComponent;
pub use table::{Entry, TransitionTable};

pub use apply::{apply_elem, apply_term};
pub use coulomb::coulomb_expr;
pub use expr::{constant, hermitian_pair};
pub use scattering::{density_scattering, spin_scattering};
pub use spin::{spin_dot, spin_sminus, spin_splus, spin_sz, spin_total_squared};
pub use transitions::to_dense;

pub(crate) use action::Action;
pub(crate) use expr::Cached;

pub(crate) use transitions::HERMITICITY_TOLERANCE;

pub(crate) use step::compile;
pub(crate) use transitions::carried;

pub(crate) use apply::occupation;
pub(crate) use spin::spin_of;

#[cfg(test)]
pub(crate) use action::PARALLEL_ROWS;

#[cfg(test)]
pub(crate) use plan::{Allocations, allocations, forget_allocations};

#[cfg(test)]
pub(crate) use transitions::scans;
