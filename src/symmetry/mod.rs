//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections, the automatic partition, the SU(2)
//           coupled basis, the point group and the supported
//           combinations of the methods
//

mod autopartition;
mod combinations;
mod point_group;
mod su2;
mod su2_reduced;
mod sun;
mod time_reversal;
mod z2;

pub use autopartition::{Partition, PartitionOpts};
pub use combinations::{CombinationStatus, SupportedCombination, Symmetries, SymmetryMethod};
pub use point_group::{Irrep, PointGroup};
pub use su2::{AngularObject, Su2, Su2Member};
pub use sun::{Orbital, SuN, SuNMember};
pub use time_reversal::TimeReversal;
pub use z2::Z2;

pub use combinations::TABLE;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::{build_blocks, check_block_invariance, combination};
pub use z2::{particle_hole, spin_inversion};
