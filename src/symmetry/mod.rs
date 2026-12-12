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
mod sun;
mod time_reversal;
mod z2;

pub use autopartition::{Partition, PartitionOpts};
pub use combinations::{Method, Status, SupportedCombination, Symmetries};
pub use spatial::{Irrep, PointGroup, Translation, Translation2d};
pub use su2::{AngularObject, Member, Su2};
pub use sun::{Orbital, SuN, SuNMember};
pub use time_reversal::{Kramers, TimeReversal};
pub use z2::{Parity, Z2};

pub use combinations::TABLE;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::{build_blocks, check_block_invariance, combination};
pub use time_reversal::kramers_partners;
pub use z2::{particle_hole, spin_inversion};

pub(crate) use spatial::{Orbit2Basis, OrbitBasis, OrbitTables};
pub(crate) use z2::ImageBasis;

#[cfg(test)]
pub(crate) use spatial::Orbit;
