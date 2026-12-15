//
// Project : RustED (风荷)
// File    : src/atomic/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : atomic shells: angular momentum algebra, spin-orbit coupling,
//           crystal fields, Slater Coulomb tensors and atomic data
//

mod angular;
mod configuration;
mod coulomb;
mod data;
mod field;
mod shell;
mod table;
mod wybourne;

pub use configuration::ElementShells;
pub use coulomb::{CoulombTensor, InterShell, SlaterShell, SlaterShells};
pub use field::CrystalField;
pub use wybourne::Wybourne;

pub use angular::{clebsch_gordan, gaunt, wigner_3j};
pub use coulomb::coulomb_expr;
pub use data::{atom_data, atom_keys, atomic_elements, edge_data, edge_data_all};
pub use field::crystal_field;
pub use shell::{angular_momentum, jj_basis, spin_orbit};
pub use wybourne::{crystal_field_wybourne, cubic_f_wybourne};

pub(crate) use shell::real_order;
