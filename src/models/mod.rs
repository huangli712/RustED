//
// Project : RustED (风荷)
// File    : src/models/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : preset models: the Hubbard chain, the Kanamori cluster and
//           the impurity models
//

mod hubbard;
mod impurity;
mod kanamori;
mod model;

pub use impurity::{BathCoupling, LocalHamiltonian, PhononCoupling, PhononSpec};
pub use kanamori::KanamoriParams;
pub use model::Model;

pub use hubbard::{hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer};
pub use impurity::{impurity_model, kanamori_offdiag_terms};
pub use kanamori::kanamori_cluster;
