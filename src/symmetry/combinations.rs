//
// Project : RustED (风荷)
// File    : src/symmetry/combinations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the table of the supported combinations of symmetry
//           methods, with the fallback for the others
//

use std::collections::BTreeSet;

use crate::error::Error;

/// A symmetry method: a way of cutting the Hilbert space into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Method {
    /// The particle numbers `N_up` and `N_down` fixed by Fock sectors.
    Numbers,

    /// The spin projection `Sz` fixed by Fock sectors.
    Sz,

    /// The automatic partition of the sectors by the Hamiltonian.
    AutoPartition,

    /// An involutive symmetry and its two eigenspaces.
    Involution,
}

/// The verification status of a combination of methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The union of the spectra of its blocks is the full spectrum, as
    /// a unit test checks on the 4-site Hubbard chain.
    Verified,
}

/// A supported combination of symmetry methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportedCombination {
    /// The methods, ascending and without repetition.
    pub methods: &'static [Method],

    /// The verification status.
    pub status: Status,
}

/// The table of the supported combinations. The Fock sectors come
/// first: `Numbers`, or `Sz`, or both. `AutoPartition` then refines
/// sectors of either kind. An `Involution` projects a whole Fock sector
/// onto its two eigenspaces; it does not combine with `AutoPartition`,
/// which cuts the sectors the involution needs whole. A combination
/// that is not listed is unsupported.
pub const TABLE: [SupportedCombination; 12] = [
    entry(&[]),
    entry(&[Method::Numbers]),
    entry(&[Method::Sz]),
    entry(&[Method::Numbers, Method::Sz]),
    entry(&[Method::AutoPartition]),
    entry(&[Method::Numbers, Method::AutoPartition]),
    entry(&[Method::Sz, Method::AutoPartition]),
    entry(&[Method::Numbers, Method::Sz, Method::AutoPartition]),
    entry(&[Method::Involution]),
    entry(&[Method::Numbers, Method::Involution]),
    entry(&[Method::Sz, Method::Involution]),
    entry(&[Method::Numbers, Method::Sz, Method::Involution]),
];

/// The entry of `TABLE` with the methods `methods`.
const fn entry(methods: &'static [Method]) -> SupportedCombination {
    SupportedCombination {
        methods,
        status: Status::Verified,
    }
}

/// The entry of the table for the `methods`, whatever their order and
/// repetitions.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in the
/// table, naming the first of its largest supported parts in the table
/// as the fallback.
pub fn combination(methods: &[Method]) -> Result<&'static SupportedCombination, Error> {
    let wanted: Vec<Method> = methods
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(found) = TABLE
        .iter()
        .find(|entry| entry.methods == wanted.as_slice())
    {
        return Ok(found);
    }
    let fallback = TABLE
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

    use crate::basis::{BlockBasis, Charge, FactorId, Sector, Space, Spin};
    use crate::ops::Expr;
    use crate::spectrum::{DiagOpts, Diagonalized};
    use crate::symmetry::{Parity, PartitionOpts, Z2, autopartition};

    use crate::models::hubbard_chain;
    use crate::spectrum::diagonalize;
    use crate::symmetry::spin_inversion;

    /// The blocks of the `methods` on the 4-site Hubbard chain, as a
    /// caller builds them: Fock sectors, cut by the automatic partition
    /// or, when the spin inversion is an involution on the sector,
    /// projected onto its eigenspaces.
    fn blocks(space: &Space, h: &Expr, factors: &[Expr], methods: &[Method]) -> Vec<BlockBasis> {
        let sectors: Vec<Sector> = if methods.contains(&Method::Numbers) {
            (0..=4)
                .flat_map(|up| (0..=4).map(move |down| (up, down)))
                .filter_map(|(up, down)| {
                    let sector = Sector::new(space, &[Charge::NUp(up), Charge::NDown(down)])
                        .expect("sector");
                    (!sector.is_empty()).then_some(sector)
                })
                .collect()
        } else if methods.contains(&Method::Sz) {
            (-4..=4)
                .filter_map(|sz| {
                    let sector = Sector::new(space, &[Charge::Sz(sz)]).expect("sector");
                    (!sector.is_empty()).then_some(sector)
                })
                .collect()
        } else {
            vec![Sector::new(space, &[]).expect("sector")]
        };
        if methods.contains(&Method::AutoPartition) {
            return autopartition(space, &sectors, h, &PartitionOpts::default())
                .expect("partition")
                .blocks();
        }
        if methods.contains(&Method::Involution) {
            let mut out = Vec::new();
            for sector in &sectors {
                match Z2::new(space, sector, factors) {
                    Ok(symmetry) => {
                        out.push(BlockBasis::Projected(
                            symmetry.project(Parity::Even).expect("even"),
                        ));
                        out.push(BlockBasis::Projected(
                            symmetry.project(Parity::Odd).expect("odd"),
                        ));
                    }
                    // a sector the involution leaves, or on which it is not
                    // an involution, stays whole
                    Err(_) => out.push(BlockBasis::Fock(sector.clone())),
                }
            }
            return out;
        }
        sectors.into_iter().map(BlockBasis::Fock).collect()
    }

    /// The sorted eigenvalues of `h` on the `blocks`.
    fn spectrum(space: &Space, h: &Expr, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized =
            diagonalize(h, space, blocks, &DiagOpts::default()).expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// Every line of the table is verified: the union of the spectra of
    /// its blocks is the full spectrum of the 4-site Hubbard chain, the
    /// spin inversion being the involution.
    #[test]
    fn every_supported_combination_is_verified() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        let pairs: Vec<(FactorId, FactorId)> = (0..4)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let factors = spin_inversion(&pairs);
        let whole = vec![BlockBasis::Fock(
            Sector::new(&model.space, &[]).expect("sector"),
        )];
        let full = spectrum(&model.space, &model.hamiltonian, &whole);
        assert_eq!(full.len(), 256);
        for entry in TABLE {
            assert_eq!(entry.status, Status::Verified);
            let blocks = blocks(&model.space, &model.hamiltonian, &factors, entry.methods);
            let joined = spectrum(&model.space, &model.hamiltonian, &blocks);
            assert_eq!(joined.len(), 256, "{:?}", entry.methods);
            for (a, b) in joined.iter().zip(&full) {
                assert!((a - b).abs() < 1e-12, "{:?}: {a} vs {b}", entry.methods);
            }
        }
    }

    /// The entry of a combination is found whatever the order and the
    /// repetitions of its methods, the empty one included.
    #[test]
    fn lookup_ignores_order_and_repetition() {
        let found = combination(&[Method::Sz, Method::Numbers, Method::Sz]).expect("entry");
        assert_eq!(found.methods, &[Method::Numbers, Method::Sz]);
        assert!(combination(&[]).expect("entry").methods.is_empty());
        assert_eq!(TABLE.len(), 12);
    }

    /// A combination that is not in the table is rejected, naming the
    /// first of its largest supported parts in the table as the
    /// fallback.
    #[test]
    fn unsupported_combinations_name_the_fallback() {
        let err = combination(&[Method::Numbers, Method::AutoPartition, Method::Involution])
            .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [Numbers, AutoPartition, Involution] is not supported; fall back to [Numbers, AutoPartition]"
        );
        let err = combination(&[Method::AutoPartition, Method::Involution])
            .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [AutoPartition, Involution] is not supported; fall back to [AutoPartition]"
        );
        let err = combination(&[Method::Sz, Method::Involution, Method::AutoPartition])
            .expect_err("not in the table");
        assert!(
            err.to_string()
                .ends_with("fall back to [Sz, AutoPartition]"),
            "{err}"
        );
    }
}
