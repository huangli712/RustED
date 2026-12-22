//
// Project : RustED (风荷)
// File    : src/symmetry/registry.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the table of the supported combinations of symmetry
//           methods with the fallback for the others
//

use std::collections::BTreeSet;

use crate::basis::FactorId;
use crate::error::Error;
use crate::ops::Expr;
use crate::symmetry::sun::SuNOrbital;

/// The table of the supported combinations: the independent choices
/// multiplied, the methods of an entry ascending.
///
/// * The Fock sectors: the whole space, `Numbers`, `Sz`, or both.
/// * What cuts every Fock sector: nothing; the momenta of `Translation`;
///   the point group `DihedralGroup`; the momenta `(kx, ky)` of the two
///   translations `Translation2D`; the irreducible representations of
///   the orbital SU(N) `SuN`; or the automatic partition of the
///   Hamiltonian instead of all of these, which takes the Fock sectors
///   whole and resolves no further than by the total spin, its blocks
///   being subspaces an involution may map onto one another.
/// * What resolves the blocks further: nothing, the involution, the
///   total spin `Su2`, or the involution inside the blocks of a definite
///   total spin. Without a cut the involution projects a whole Fock
///   sector onto its two eigenspaces and `Su2` takes the coupled basis
///   of the sector; with one both are diagonalized inside the blocks.
/// * Whether the time reversal is checked, on the sectors it closes:
///   a sector of equal numbers of spin up and spin down, or of `Sz`
///   zero. The whole space is never closed under it, `T^2` being
///   `(-1)^N` there, and it is not listed without a Fock sector.
///
/// A combination that is not listed is unsupported: two methods that
/// cut, one beside the automatic partition, or an involution beside it.
pub const SYMMETRY_COMBINATIONS: [SupportedCombination; 154] = [
    // the whole space
    entry(&[SymmetryMethod::AutoPartition]),
    entry(&[SymmetryMethod::AutoPartition, SymmetryMethod::Su2]),
    entry(&[]),
    entry(&[SymmetryMethod::Involution]),
    entry(&[SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Su2, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[SymmetryMethod::DihedralGroup]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::DihedralGroup]),
    entry(&[SymmetryMethod::Su2, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[SymmetryMethod::Translation2D]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::Translation2D]),
    entry(&[SymmetryMethod::Su2, SymmetryMethod::Translation2D]),
    entry(&[
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[SymmetryMethod::SuN]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::SuN]),
    entry(&[SymmetryMethod::Su2, SymmetryMethod::SuN]),
    entry(&[
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    // `Numbers`
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::AutoPartition]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::TimeReversal]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Involution]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Su2]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Translation2D]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::SuN]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    // `Sz`
    entry(&[SymmetryMethod::Sz, SymmetryMethod::AutoPartition]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::TimeReversal]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Involution]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Su2]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Translation2D]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::SuN]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Su2, SymmetryMethod::SuN]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    // `Numbers` and `Sz`
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Sz]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation2D,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Su2,
        SymmetryMethod::SuN,
        SymmetryMethod::TimeReversal,
    ]),
];

/// A symmetry method: a way of cutting the Hilbert space into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SymmetryMethod {
    /// The particle numbers `N_up` and `N_down` fixed by Fock sectors.
    Numbers,

    /// The spin projection `Sz` fixed by Fock sectors.
    Sz,

    /// The automatic partition of the sectors by the Hamiltonian.
    AutoPartition,

    /// An involutive symmetry and its two eigenspaces.
    Involution,

    /// The total spin `S^2` resolved inside the sectors of a fixed
    /// `Sz`: listed without `Numbers` or `Sz` it takes the sectors of
    /// `Sz` itself.
    Su2,

    /// The momenta of a translation of the fermionic modes.
    Translation,

    /// The irreducible representations of a dihedral group.
    DihedralGroup,

    /// The momenta `(kx, ky)` of the two translations of a periodic
    /// lattice of two dimensions.
    Translation2D,

    /// The irreducible representations of the orbital SU(N), resolved
    /// inside the Fock sectors.
    SuN,

    /// The time reversal, checked on the sectors it closes: it cuts no
    /// block, the Kramers degeneracy being one of the spectrum.
    TimeReversal,
}

/// A supported combination of symmetry methods, verified by the tests
/// of `build_blocks`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportedCombination {
    /// The methods, ascending and without repetition.
    pub methods: &'static [SymmetryMethod],
}

/// What the symmetry methods need on top of the Hamiltonian: the
/// symmetries of the space their blocks are built with.
#[derive(Clone, Default)]
pub struct Symmetries {
    /// The pair `(c_up, c_down)` of every site, for the total spin of
    /// `SymmetryMethod::Su2` and the pairs the time reversal of
    /// `SymmetryMethod::TimeReversal` exchanges.
    pub pairs: Vec<(FactorId, FactorId)>,

    /// The operators of the involutive symmetry for `SymmetryMethod::Involution`,
    /// as `Z2::new` takes them.
    pub involution: Vec<Expr>,

    /// The images of the modes under the translation by one lattice
    /// spacing, for `SymmetryMethod::Translation` and for the rotation of
    /// `SymmetryMethod::DihedralGroup`.
    pub rotation: Vec<FactorId>,

    /// The images of the modes under a reflection, for
    /// `SymmetryMethod::DihedralGroup`.
    pub reflection: Vec<FactorId>,

    /// The images of the modes under the translation by one cell along
    /// the first axis of the lattice, for `SymmetryMethod::Translation2D`.
    pub translation_x: Vec<FactorId>,

    /// The same along the second axis.
    pub translation_y: Vec<FactorId>,

    /// The orbitals covering every fermion mode of the space, for
    /// `SymmetryMethod::SuN`.
    pub orbitals: Vec<SuNOrbital>,

    /// The spin factors of the time reversal, every one of a
    /// half-integer spin; its fermion pairs are `pairs`.
    pub reversal_spins: Vec<FactorId>,
}

/// The entry of `SYMMETRY_COMBINATIONS` with the `methods`.
const fn entry(methods: &'static [SymmetryMethod]) -> SupportedCombination {
    SupportedCombination { methods }
}

/// The entry of the table for the `methods`, whatever their order and
/// repetitions.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in the
/// table, naming the first of its largest supported parts in the table
/// as the fallback.
pub fn lookup_symmetry_combination(
    methods: &[SymmetryMethod],
) -> Result<&'static SupportedCombination, Error> {
    let wanted: Vec<SymmetryMethod> = methods
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(found) = SYMMETRY_COMBINATIONS
        .iter()
        .find(|entry| entry.methods == wanted.as_slice())
    {
        return Ok(found);
    }
    let fallback = SYMMETRY_COMBINATIONS
        .iter()
        .rev()
        .filter(|entry| entry.methods.iter().all(|method| wanted.contains(method)))
        .max_by_key(|entry| entry.methods.len());
    Err(Error::InvalidInput(format!(
        "the combination {wanted:?} is not supported; fall back to {:?}",
        fallback.map_or(&[][..], |entry| entry.methods)
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The entry of a combination is found whatever the order and the
    /// repetitions of its methods, the empty one included.
    #[test]
    fn lookup_ignores_order_and_repetition() {
        let found = lookup_symmetry_combination(&[
            SymmetryMethod::Sz,
            SymmetryMethod::Numbers,
            SymmetryMethod::Sz,
        ])
        .expect("entry");
        assert_eq!(
            found.methods,
            &[SymmetryMethod::Numbers, SymmetryMethod::Sz]
        );
        assert!(
            lookup_symmetry_combination(&[])
                .expect("entry")
                .methods
                .is_empty()
        );
        assert_eq!(SYMMETRY_COMBINATIONS.len(), 154);
    }

    /// Every entry holds its methods ascending and without repetition,
    /// and no entry is listed twice.
    #[test]
    fn the_entries_are_ascending_and_distinct() {
        for entry in &SYMMETRY_COMBINATIONS {
            assert!(
                entry.methods.windows(2).all(|pair| pair[0] < pair[1]),
                "{:?}",
                entry.methods
            );
        }
        for (a, first) in SYMMETRY_COMBINATIONS.iter().enumerate() {
            for second in &SYMMETRY_COMBINATIONS[a + 1..] {
                assert_ne!(
                    first.methods, second.methods,
                    "listed twice: {:?}",
                    first.methods
                );
            }
        }
    }

    /// The table is the product of the independent choices: every Fock
    /// sector, every cut, every resolution and, on a sector of fixed
    /// numbers or of a fixed `Sz`, the time reversal is an entry; the
    /// automatic partition comes alone or resolved by the total spin; and
    /// nothing else is.
    #[test]
    fn the_table_is_the_product_of_the_choices() {
        const SECTORS: [&[SymmetryMethod]; 4] = [
            &[],
            &[SymmetryMethod::Numbers],
            &[SymmetryMethod::Sz],
            &[SymmetryMethod::Numbers, SymmetryMethod::Sz],
        ];
        const CUTS: [&[SymmetryMethod]; 5] = [
            &[],
            &[SymmetryMethod::Translation],
            &[SymmetryMethod::DihedralGroup],
            &[SymmetryMethod::Translation2D],
            &[SymmetryMethod::SuN],
        ];
        const RESOLUTIONS: [&[SymmetryMethod]; 4] = [
            &[],
            &[SymmetryMethod::Involution],
            &[SymmetryMethod::Su2],
            &[SymmetryMethod::Involution, SymmetryMethod::Su2],
        ];
        const REVERSALS: [&[SymmetryMethod]; 2] = [&[], &[SymmetryMethod::TimeReversal]];
        let mut count = 0;
        for sector in SECTORS {
            for cut in CUTS {
                for resolution in RESOLUTIONS {
                    for reversal in REVERSALS {
                        // the whole space is never closed under the reversal
                        if sector.is_empty() && !reversal.is_empty() {
                            continue;
                        }
                        let mut wanted: Vec<SymmetryMethod> =
                            [sector, cut, resolution, reversal].concat();
                        wanted.sort();
                        let found = lookup_symmetry_combination(&wanted).expect("an entry");
                        assert_eq!(found.methods, wanted.as_slice());
                        count += 1;
                    }
                }
            }
            const BY_SPIN: [&[SymmetryMethod]; 2] = [&[], &[SymmetryMethod::Su2]];
            for resolution in BY_SPIN {
                for reversal in REVERSALS {
                    if sector.is_empty() && !reversal.is_empty() {
                        continue;
                    }
                    let mut wanted: Vec<SymmetryMethod> = [
                        sector,
                        &[SymmetryMethod::AutoPartition],
                        resolution,
                        reversal,
                    ]
                    .concat();
                    wanted.sort();
                    let found = lookup_symmetry_combination(&wanted).expect("an entry");
                    assert_eq!(found.methods, wanted.as_slice());
                    count += 1;
                }
            }
        }
        assert_eq!(count, SYMMETRY_COMBINATIONS.len());
    }

    /// A combination that is not in the table is rejected, naming the
    /// first of its largest supported parts in the table as the
    /// fallback.
    #[test]
    fn unsupported_combinations_name_the_fallback() {
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Numbers,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Translation,
        ])
        .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [Numbers, AutoPartition, Translation] is not supported; fall back to [Numbers, AutoPartition]"
        );
        let err =
            lookup_symmetry_combination(&[SymmetryMethod::AutoPartition, SymmetryMethod::SuN])
                .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [AutoPartition, SuN] is not supported; fall back to [AutoPartition]"
        );
        // the blocks of the automatic partition are subspaces an involution
        // may map onto one another
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Involution,
        ])
        .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [AutoPartition, Involution] is not supported; fall back to [AutoPartition]"
        );
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Sz,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::DihedralGroup,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string()
                .ends_with("fall back to [Sz, AutoPartition]"),
            "{err}"
        );
    }

    /// Two methods that cut do not combine; the whole space is never
    /// closed under the time reversal, which is not listed without a
    /// Fock sector.
    #[test]
    fn two_methods_that_cut_do_not_combine() {
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Su2,
            SymmetryMethod::Translation,
            SymmetryMethod::DihedralGroup,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Su2, Translation]"),
            "{err}"
        );
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Translation,
            SymmetryMethod::Translation2D,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Translation]"),
            "{err}"
        );
        let err =
            lookup_symmetry_combination(&[SymmetryMethod::SuN, SymmetryMethod::Translation2D])
                .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Translation2D]"),
            "{err}"
        );
        let err = lookup_symmetry_combination(&[SymmetryMethod::TimeReversal])
            .expect_err("not in the table");
        assert!(err.to_string().ends_with("fall back to []"), "{err}");
        let found = lookup_symmetry_combination(&[
            SymmetryMethod::Su2,
            SymmetryMethod::Involution,
            SymmetryMethod::Numbers,
        ])
        .expect("entry");
        assert_eq!(
            found.methods,
            &[
                SymmetryMethod::Numbers,
                SymmetryMethod::Involution,
                SymmetryMethod::Su2
            ]
        );
    }
}
