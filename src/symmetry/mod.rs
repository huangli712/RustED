//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections, the automatic partition, the SU(2)
//           coupled basis, the translation, the point group, the
//           blocks of a sector or of its projection and the supported
//           combinations of the methods
//

mod autopartition;
mod block;
mod combinations;
mod point_group;
mod su2;
mod su2_reduced;
mod sun;
mod time_reversal;
mod translation;
mod translation2d;
mod z2;

pub use autopartition::{Partition, PartitionOpts};
pub use block::{BlockBasis, Projection};
pub use combinations::{Method, Status, SupportedCombination, Symmetries};
pub use point_group::{Irrep, PointGroup};
pub use su2::{AngularObject, Member, Su2};
pub use sun::{Orbital, SuN, SuNMember};
pub use time_reversal::TimeReversal;
pub use translation::Translation;
pub use translation2d::Translation2d;
pub use z2::{Parity, Z2};

pub use combinations::TABLE;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::{build_blocks, check_block_invariance, combination};
pub use z2::{particle_hole, spin_inversion};

pub(crate) use block::Kind;
pub(crate) use translation::{OrbitBasis, OrbitTables};
pub(crate) use translation2d::Orbit2Basis;
pub(crate) use z2::ImageBasis;

#[cfg(test)]
pub(crate) use translation::Orbit;
