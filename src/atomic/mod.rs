//
// Project : RustED (风荷)
// File    : src/atomic/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : atomic shells: angular momentum algebra, spin-orbit coupling,
//           crystal fields, Slater Coulomb tensors and atomic data
//

mod angular;
mod atom_data;
mod atom_table;
mod coulomb;
mod crystal_field;
mod element_shells;
mod shell;

pub use coulomb::{CoulombTensor, InterShell, SlaterShell, SlaterShells};
pub use crystal_field::{CrystalField, Wybourne};
pub use element_shells::ElementShells;

pub use angular::{clebsch_gordan, gaunt, wigner_3j};
pub use atom_data::{atom_data, atom_keys, atomic_elements, edge_data, edge_data_all};
pub use coulomb::coulomb_expr;
pub use crystal_field::{crystal_field, crystal_field_wybourne, cubic_f_wybourne};
pub use shell::{angular_momentum, jj_basis, spin_orbit};

pub(crate) use shell::real_order;
