//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections, the translations, the automatic
//           partition, the SU(2) coupled basis, the point group and the
//           supported combinations of the methods
//

mod autopartition;
mod combinations;
mod coupling;
mod dihedral;
mod highest;
mod invariance;
mod models;
mod reduced;
mod registry;
mod request;
mod resolve;
mod reversal;
mod su2;
mod sun;
mod translation;
mod translation2d;
mod types;
mod z2;

pub use autopartition::FockPartition;
pub use dihedral::{DihedralGroup, DihedralIrrep};
pub use highest::{SuNMember, SuNOrbital};
pub use registry::SupportedCombination;
pub use request::{Symmetries, SymmetryMethod};
pub use reversal::TimeReversal;
pub use su2::Su2;
pub use sun::SuN;
pub use translation::Translation;
pub use translation2d::Translation2D;
pub use types::{PartitionOpts, Su2Member, Su2Unit};
pub use z2::Z2;

pub use registry::SYMMETRY_COMBINATIONS;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::build_blocks;
pub use invariance::check_block_invariance;
pub use models::{particle_hole, spin_inversion};
pub use registry::lookup_symmetry_combination;
