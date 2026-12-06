//
// Project : RustED (风荷)
// File    : src/basis/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the basis of a block: a Fock sector or its projection
//

use serde::{Deserialize, Serialize};

use crate::basis::Sector;
use crate::error::Error;
use crate::linalg::Matrix;

/// The basis of a block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// The projection of a sector onto a subspace: the columns of the
/// row-major `transform` are the projected basis vectors in the Fock
/// basis of the sector. One deserialized has a transform with one row
/// per state of its sector; its columns are not checked for
/// orthonormality.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ProjectionData")]
pub struct Projection {
    /// The projected sector.
    pub(crate) from: Sector,

    /// The `sector.len() x dim` transform.
    pub(crate) transform: Matrix,
}

impl Projection {
    /// The projection of `from` spanned by the columns of `transform`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `transform` does not have one
    /// row per state of `from`.
    pub fn new(from: Sector, transform: Matrix) -> Result<Projection, Error> {
        if transform.nrows() != from.len() {
            return Err(Error::InvalidInput(format!(
                "Projection::new: the transform has {} rows, the sector has {} states",
                transform.nrows(),
                from.len()
            )));
        }
        Ok(Projection { from, transform })
    }

    /// The untransformed sector.
    pub fn identity(from: Sector) -> Projection {
        let size = from.len();
        Projection {
            from,
            transform: Matrix::identity(size),
        }
    }

    /// The projected sector.
    pub fn from(&self) -> &Sector {
        &self.from
    }

    /// The transform.
    pub fn transform(&self) -> &Matrix {
        &self.transform
    }

    /// Dimension of the projected subspace.
    pub fn len(&self) -> usize {
        self.transform.ncols()
    }

    /// Whether the projected subspace is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `Projection` as deserialized, before its transform is checked against
/// its sector.
#[derive(Deserialize)]
struct ProjectionData {
    /// The projected sector.
    from: Sector,

    /// The transform.
    transform: Matrix,
}

impl TryFrom<ProjectionData> for Projection {
    type Error = String;

    fn try_from(raw: ProjectionData) -> Result<Projection, String> {
        Projection::new(raw.from, raw.transform).map_err(|err| err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Charge;
    use crate::basis::Factor;
    use crate::basis::Space;
    use crate::basis::Spin;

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
