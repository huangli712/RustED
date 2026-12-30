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
mod blocks;
mod combinations;
mod conserved;
mod coupling;
mod dihedral;
mod highest;
mod invariance;
mod ladder;
mod lattice;
mod methods;
mod resolution;
mod reversal;
mod su2;
mod sun;
mod transformations;
mod translation;
mod z2;

pub use autopartition::{FockPartition, PartitionOpts};
pub use combinations::SupportedCombination;
pub use coupling::{Su2Member, Su2Unit};
pub use dihedral::{DihedralGroup, DihedralIrrep};
pub use highest::{SuNMember, SuNOrbital};
pub use lattice::Translation2D;
pub use methods::{SymmetryMethod, SymmetrySpec};
pub use reversal::TimeReversal;
pub use su2::Su2;
pub use sun::SuN;
pub use translation::Translation;
pub use z2::Z2;

pub use combinations::SYMMETRY_COMBINATIONS;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use blocks::build_blocks;
pub use combinations::lookup_symmetry_combination;
pub use invariance::check_block_invariance;
pub use transformations::{particle_hole, spin_inversion};

pub(crate) use conserved::conserved_blocks;
