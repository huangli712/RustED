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
mod harmonics;
mod shell;
mod slater;
mod table;
mod wybourne;

pub use configuration::Configuration;
pub use coulomb::CoulombTensor;
pub use field::CrystalField;
pub use shell::AngularMomentum;
pub use slater::{ShellPair, SlaterShell, SlaterShells};
pub use wybourne::Wybourne;

pub use angular::{clebsch_gordan, gaunt, wigner_3j};
pub use data::{atomic_elements, configuration_of, configurations, edge, edge_lines};
pub use field::crystal_field;
pub use shell::{angular_momentum, jj_basis, spin_orbit};
pub use wybourne::crystal_field_wybourne;

pub(crate) use harmonics::real_order;
