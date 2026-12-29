//
// Project : RustED (风荷)
// File    : src/operators/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator expressions, their algebra and scattering operators
//

mod cache;
mod coulomb;
mod elem;
mod expr;
mod normalize;
mod one_body;
mod parity;
mod product;
mod scattering;
mod spin;

pub use cache::{Entry, TransitionTable};
pub use elem::Elem;
pub use expr::{Coef, Expr, Term};
pub use scattering::SpinComponent;

pub use coulomb::coulomb_expr;
pub use expr::{constant, hermitian_pair};
pub use scattering::{density_scattering, spin_scattering};
pub use spin::{spin_dot, spin_sminus, spin_splus, spin_sz, spin_total_squared};

pub(crate) use cache::CachedTransitions;

pub(crate) use parity::oddness;
pub(crate) use product::product;
pub(crate) use spin::{coupled_spin_squared, coupled_spins, spin_of, take_spin_pair};
