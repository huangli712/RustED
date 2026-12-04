//
// Project : RustED (风荷)
// File    : src/models/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : preset models: the Hubbard chain, the Kanamori cluster, the
//           impurity models, the Heisenberg spin models, the Kondo model
//           and the spin-boson model
//

mod hubbard;
mod impurity;
mod kanamori;
mod kondo;
mod model;
mod spin;

pub use impurity::{BathCoupling, LocalHamiltonian, PhononCoupling, PhononSpec};
pub use kanamori::KanamoriParams;
pub use kondo::{Kondo, SpinBoson};
pub use model::Model;
pub use spin::Heisenberg;

pub use hubbard::{hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer};
pub use impurity::{impurity_model, kanamori_offdiag_terms};
pub use kanamori::kanamori_cluster;
pub use kondo::{kondo_model, spin_boson_model};
pub use spin::heisenberg_model;
