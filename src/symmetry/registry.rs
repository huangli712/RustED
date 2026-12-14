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

/// The table of the supported combinations. The Fock sectors come
/// first: `Numbers`, or `Sz`, or both. `AutoPartition` then refines
/// sectors of either kind. An `Involution` projects a whole Fock sector
/// onto its two eigenspaces; it does not combine with `AutoPartition`,
/// which cuts the sectors the involution needs whole, nor with `Su2`,
/// which needs the sectors of a fixed `Sz`. `Su2` resolves the total
/// spin inside the sectors of a fixed `Sz`, which it takes itself when
/// neither `Numbers` nor `Sz` is listed. `Translation` and `DihedralGroup`
/// cut every Fock sector into momenta and irreducible representations;
/// they come before `Su2`, which then diagonalizes `S^2` inside their
/// blocks, and before `Involution`, which then splits their blocks by
/// its eigenvectors. A combination that is not listed is unsupported.
pub const SYMMETRY_COMBINATIONS: [SupportedCombination; 41] = [
    entry(&[]),
    entry(&[SymmetryMethod::Numbers]),
    entry(&[SymmetryMethod::Sz]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Sz]),
    entry(&[SymmetryMethod::AutoPartition]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::AutoPartition]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::AutoPartition]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
    ]),
    entry(&[SymmetryMethod::Involution]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Involution]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Involution]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
    ]),
    // `S^2`
    entry(&[SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Su2]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
    ]),
    // the momenta
    entry(&[SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation,
    ]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    // the point group
    entry(&[SymmetryMethod::DihedralGroup]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::DihedralGroup]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::DihedralGroup,
    ]),
    // `S^2` and the momenta
    entry(&[SymmetryMethod::Su2, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    // `S^2` and the point group
    entry(&[SymmetryMethod::Su2, SymmetryMethod::DihedralGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
    ]),
    experimental(&[
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
        SymmetryMethod::DihedralGroup,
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
}

/// The verification status of a combination of methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombinationStatus {
    /// The union of the spectra of its blocks is the full spectrum, as
    /// a unit test checks on the 4-site Hubbard ring.
    Verified,

    /// Registered without a test: the automatic partition cuts the
    /// sectors that the point group and the SU(2) basis need whole, so
    /// `build_blocks` takes the automatic partition alone when it is
    /// listed and leaves the other methods of the entry out.
    Experimental,
}

/// A supported combination of symmetry methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportedCombination {
    /// The methods, ascending and without repetition.
    pub methods: &'static [SymmetryMethod],

    /// The verification status.
    pub status: CombinationStatus,
}

/// What the symmetry methods need on top of the Hamiltonian: the
/// symmetries of the space their blocks are built with.
#[derive(Clone, Default)]
pub struct Symmetries {
    /// The pair `(c_up, c_down)` of every site, for the total spin of
    /// `SymmetryMethod::Su2`.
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
}

/// The entry of `SYMMETRY_COMBINATIONS` with the methods `methods`.
const fn entry(methods: &'static [SymmetryMethod]) -> SupportedCombination {
    listed(methods, CombinationStatus::Verified)
}

/// The experimental entry of `SYMMETRY_COMBINATIONS` with the methods `methods`.
const fn experimental(methods: &'static [SymmetryMethod]) -> SupportedCombination {
    listed(methods, CombinationStatus::Experimental)
}

/// The entry of `SYMMETRY_COMBINATIONS` with the methods `methods` and the `status`.
const fn listed(
    methods: &'static [SymmetryMethod],
    status: CombinationStatus,
) -> SupportedCombination {
    SupportedCombination { methods, status }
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
        assert_eq!(SYMMETRY_COMBINATIONS.len(), 41);
    }

    /// A combination that is not in the table is rejected, naming the
    /// first of its largest supported parts in the table as the
    /// fallback.
    #[test]
    fn unsupported_combinations_name_the_fallback() {
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Numbers,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Involution,
        ])
        .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [Numbers, AutoPartition, Involution] is not supported; fall back to [Numbers, AutoPartition]"
        );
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
            SymmetryMethod::Involution,
            SymmetryMethod::AutoPartition,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string()
                .ends_with("fall back to [Sz, AutoPartition]"),
            "{err}"
        );
    }

    /// The generic combination of the SU(2) basis, the point group and
    /// the automatic partition is registered as experimental. An
    /// involution does not combine with the SU(2) basis, nor do the
    /// momenta add anything to the point group that contains them.
    #[test]
    fn experimental_and_unsupported_combinations() {
        let found = lookup_symmetry_combination(&[
            SymmetryMethod::DihedralGroup,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Su2,
        ])
        .expect("entry");
        assert_eq!(
            found.methods,
            &[
                SymmetryMethod::AutoPartition,
                SymmetryMethod::Su2,
                SymmetryMethod::DihedralGroup
            ]
        );
        assert_eq!(found.status, CombinationStatus::Experimental);
        let err = lookup_symmetry_combination(&[SymmetryMethod::Su2, SymmetryMethod::Involution])
            .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Involution]"),
            "{err}"
        );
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
    }
}
