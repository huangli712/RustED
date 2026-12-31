//
// Project : RustED (风荷)
// File    : src/blocks/basis.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the basis of a block: a Fock sector or its projection
//

use crate::blocks::Projection;
use crate::error::Error;
use crate::hilbert::{Sector, Space};

/// The basis of a block.
#[derive(Clone, Debug, PartialEq)]
pub enum BlockBasis {
    /// The occupation-number states of a sector.
    Fock(Sector),

    /// The states of a sector projected onto a subspace.
    Projected(Projection),
}

impl BlockBasis {
    /// The Fock sector the block is built from.
    pub fn sector(&self) -> &Sector {
        match self {
            BlockBasis::Fock(sector) => sector,
            BlockBasis::Projected(projection) => projection.sector(),
        }
    }

    /// Number of states of the block.
    pub fn len(&self) -> usize {
        match self {
            BlockBasis::Fock(sector) => sector.len(),
            BlockBasis::Projected(projection) => projection.len(),
        }
    }

    /// Whether the block has no state.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Check that the `block` holds a state, for the `caller` that names
/// the entry point in its errors: a block without a state is refused by
/// every entry point that computes with it.
///
/// # Errors
/// Returns `Error::InvalidInput` when the block holds no state.
pub(crate) fn check_block(block: &BlockBasis, caller: &str) -> Result<(), Error> {
    if block.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the block holds no state"
        )));
    }
    Ok(())
}

/// Validate the full list before selecting any blocks for a shard.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty block or a foreign sector.
pub(crate) fn check_blocks(
    space: &Space,
    blocks: &[BlockBasis],
    caller: &str,
) -> Result<(), Error> {
    for (b, block) in blocks.iter().enumerate() {
        if block.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the block {b} holds no state"
            )));
        }
        block.sector().check_space(space, caller)?;
    }
    Ok(())
}

/// Check that the `sector` holds a state, for the `caller`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty or foreign sector.
pub(crate) fn check_sector(space: &Space, sector: &Sector, caller: &str) -> Result<(), Error> {
    if sector.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the sector holds no state"
        )));
    }
    sector.check_space(space, caller)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use fir::linalg::DenseMat;

    use crate::error::Error;
    use crate::hilbert::{Charge, Factor, Spin};

    /// A space of two fermions.
    fn space() -> Space {
        Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new")
    }

    /// Projections check the transform shape and report the projected
    /// dimension.
    #[test]
    fn projections_check_the_transform_shape() {
        let sector = Sector::new(&space(), &[Charge::NFermion(2)]).expect("sector");
        let ok = Projection::new(sector.clone(), DenseMat::from_real(1, 2, &[1.0, 0.0]));
        assert_eq!(ok.expect("projection").len(), 2);
        let bad = Projection::new(sector, DenseMat::zeros(2));
        assert!(matches!(bad, Err(Error::InvalidInput(_))));
        let identity = Projection::identity(Sector::new(&space(), &[]).expect("sector"));
        assert_eq!((identity.len(), identity.sector().len()), (4, 4));
        assert!(!BlockBasis::Projected(identity).is_empty());
        assert_eq!(
            BlockBasis::Fock(Sector::new(&space(), &[]).expect("sector")).len(),
            4
        );
    }

    /// A block or a sector without a state is refused with the name of
    /// the caller, a list by the position of its empty block; what holds
    /// a state passes, and an empty list too.
    #[test]
    fn the_checks_refuse_what_holds_no_state() {
        let space = space();
        let empty = Sector::new(&space, &[Charge::NFermion(3)]).expect("sector");
        let full = Sector::new(&space, &[]).expect("sector");
        assert!(empty.is_empty() && !full.is_empty());
        fn assert_refused(found: Result<(), Error>, what: &str) {
            match found {
                Err(Error::InvalidInput(message)) => assert_eq!(message, what, "{message}"),
                Ok(()) => panic!("{what} was expected"),
                Err(other) => panic!("{what} was expected, got {other:?}"),
            }
        }
        let held = BlockBasis::Fock(full.clone());
        assert_refused(
            check_block(&BlockBasis::Fock(empty.clone()), "entry"),
            "entry: the block holds no state",
        );
        check_block(&held, "entry").expect("a state");
        assert_refused(
            check_blocks(
                &space,
                &[held.clone(), BlockBasis::Fock(empty.clone())],
                "entry",
            ),
            "entry: the block 1 holds no state",
        );
        check_blocks(&space, from_ref(&held), "entry").expect("a state");
        check_blocks(&space, &[], "entry").expect("no block");
        assert_refused(
            check_sector(&space, &empty, "entry"),
            "entry: the sector holds no state",
        );
        check_sector(&space, &full, "entry").expect("a state");
        let other = Space::new(vec![Factor::Spin { site: 0, s2: 3 }]).expect("spin");
        assert!(matches!(
            check_blocks(&other, &[held], "entry"),
            Err(Error::InvalidInput(_))
        ));
    }
}
