//
// Project : RustED (风荷)
// File    : src/models/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : preset models: lattices, Hubbard, Kanamori, impurity,
//           Heisenberg, Holstein, Kondo and spin-boson models
//

mod fermions;
mod heisenberg;
mod holstein;
mod hopping;
mod hubbard;
mod impurity;
mod kanamori;
mod kondo;
mod lattice;
mod lattice_build;
mod local;
mod model;
mod spin_boson;
mod tj;

pub use heisenberg::{Heisenberg, ShellExchange};
pub use hopping::Hopping;
pub use impurity::{BathCoupling, PhononCoupling, PhononSpec};
pub use kanamori::KanamoriParams;
pub use kondo::Kondo;
pub use lattice::{Bond, Lattice};
pub use local::LocalHamiltonian;
pub use model::Model;
pub use spin_boson::SpinBoson;

pub use heisenberg::{heisenberg_lattice, heisenberg_model};
pub use holstein::holstein_cluster;
pub use hubbard::{hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer, hubbard_lattice};
pub use impurity::impurity_model;
pub use kanamori::{kanamori_cluster, kanamori_offdiag_terms};
pub use kondo::{kondo_lattice, kondo_model};
pub use spin_boson::spin_boson_model;
pub use tj::tj_lattice;

pub(crate) use hopping::bond_terms;
pub(crate) use hubbard::hubbard_peierls;
