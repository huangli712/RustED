//
// Project : RustED (风荷)
// File    : src/symmetry/methods.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the request of build_blocks: the symmetry methods and the symmetries given
//

use crate::hilbert::FactorId;
use crate::operators::Expr;
use crate::symmetry::sun_highest::SuNOrbital;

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

/// What the symmetry methods need on top of the Hamiltonian: the
/// symmetries of the space their blocks are built with.
#[derive(Clone, Default)]
pub struct SymmetrySpec {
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
