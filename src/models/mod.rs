//
// Project : RustED (风荷)
// File    : src/models/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : preset models: lattices, Hubbard, Kanamori, impurity,
//           Heisenberg, Kondo, spin-boson and Wannier90 models
//

mod exchange;
mod hopping;
mod hubbard;
mod impurity;
mod kanamori;
mod kondo;
mod lattice;
mod local_hamiltonian;
mod model;
mod spin;
mod spin_boson;
mod wannier90;

pub use exchange::Exchange;
pub use hopping::{Hopping, bond_kinetic, lattice_current};

pub use impurity::{BathCoupling, PhononCoupling, PhononSpec};
pub use kanamori::KanamoriParams;
pub use kondo::Kondo;
pub use lattice::{Bond, Lattice};
pub use local_hamiltonian::LocalHamiltonian;
pub use model::Model;
pub use spin::Heisenberg;
pub use spin_boson::SpinBoson;
pub use wannier90::WannierHr;

pub use exchange::heisenberg_lattice;
pub use hubbard::{
    hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer, hubbard_lattice, tj_lattice,
};
pub use impurity::impurity_model;
pub use kanamori::{kanamori_cluster, kanamori_offdiag_terms};
pub use kondo::{kondo_lattice, kondo_model};
pub use spin::heisenberg_model;
pub use spin_boson::spin_boson_model;
pub use wannier90::wannier_hr_to_expr;

pub(crate) use hopping::current_at;

pub(crate) use hubbard::hubbard_peierls;
