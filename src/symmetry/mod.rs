//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections, the automatic partition, the SU(2)
//           coupled basis, the translation, the point group and the
//           supported combinations of the methods
//

mod autopartition;
mod combinations;
mod spatial;
mod su2;
mod z2;

pub use autopartition::{Partition, PartitionOpts};
pub use combinations::{Method, Status, SupportedCombination, Symmetries};
pub use spatial::{Irrep, PointGroup, Translation};
pub use su2::{Member, Su2};
pub use z2::{Parity, Z2};

pub use combinations::TABLE;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::{build_blocks, check_block_invariance, combination};
pub use z2::{particle_hole, spin_inversion};

pub(crate) use spatial::{Orbit, OrbitBasis, OrbitTables};
pub(crate) use z2::ImageBasis;
