//
// Project : RustED (风荷)
// File    : src/blocks/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the basis of a block: a Fock sector or its projection
//

use crate::basis::Sector;
use crate::blocks::Projection;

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
            BlockBasis::Projected(projection) => projection.from(),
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

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Charge;
    use crate::basis::Factor;
    use crate::basis::Space;
    use crate::basis::Spin;
    use crate::dense::Matrix;
    use crate::error::Error;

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
    fn projection_shape() {
        let sector = Sector::new(&space(), &[Charge::NFermion(2)]).expect("sector");
        let ok = Projection::new(sector.clone(), Matrix::from_real(1, 2, &[1.0, 0.0]));
        assert_eq!(ok.expect("projection").len(), 2);
        let bad = Projection::new(sector, Matrix::zeros(2));
        assert!(matches!(bad, Err(Error::InvalidInput(_))));
        let identity = Projection::identity(Sector::new(&space(), &[]).expect("sector"));
        assert_eq!((identity.len(), identity.from().len()), (4, 4));
        assert!(!BlockBasis::Projected(identity).is_empty());
        assert_eq!(
            BlockBasis::Fock(Sector::new(&space(), &[]).expect("sector")).len(),
            4
        );
    }
}
