//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections
//

mod autopartition;
mod combinations;
mod z2;

pub use autopartition::{Partition, PartitionOpts};
pub use combinations::{Method, Status, SupportedCombination};
pub use z2::{Parity, Z2};

pub use combinations::TABLE;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::combination;
pub use z2::{particle_hole, spin_inversion};
