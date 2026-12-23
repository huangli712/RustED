//
// Project : RustED (风荷)
// File    : src/blocks/projection.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the projection of a sector onto a subspace: its transform, held
//           dense or as the data of the symmetry it comes from
//

use std::fmt;
use std::sync::OnceLock;

use fir::complex::Complex;

use crate::basis::{Sector, State};
use crate::blocks::{ImageBasis, Orbit2Basis, OrbitBasis};
use crate::dense::Matrix;
use crate::error::Error;

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense, ensure};

/// How the transform of a projection is held.
#[derive(Clone)]
pub(crate) enum Kind {
    /// The dense matrix.
    Dense(Matrix),

    /// The orbits of a translation that its momentum holds.
    Orbits(Box<OrbitBasis>),

    /// The orbits of two commuting translations that their momentum
    /// holds.
    Orbits2(Box<Orbit2Basis>),

    /// The images of an involution with their phases.
    Images(Box<ImageBasis>),

    /// Nothing: the irreducible representation the projection is of
    /// holds no state of the sector. The projection has no column and no
    /// transform; `transform` panics and `materialize` gives the error.
    Empty,
}

impl Kind {
    /// The number of columns held, zero for `Empty`.
    fn columns(&self) -> usize {
        match self {
            Kind::Dense(matrix) => matrix.ncols(),
            Kind::Orbits(basis) => basis.orbits.len(),
            Kind::Orbits2(basis) => basis.orbits.len(),
            Kind::Images(basis) => basis.dimension(),
            Kind::Empty => 0,
        }
    }
}

/// The projection of a sector onto a subspace: the columns of the
/// transform are the projected basis vectors in the Fock basis of the
/// sector. The transform is held as a dense matrix, or as the data of
/// the symmetry it comes from, the orbits of a translation, of two
/// translations or the images of an involution, from which the matrix is
/// generated the first time it is asked for and kept from then on. A
/// transform has one row per state of its sector; its columns are not
/// checked for orthonormality. The projection onto an irreducible
/// representation the sector does not hold is empty: it has no column and
/// no transform, `is_empty` tells, and no matrix is ever built for it.
pub struct Projection {
    /// The projected sector.
    pub(crate) from: Sector,

    /// The transform, or the data it is generated from.
    pub(crate) kind: Kind,

    /// The dense form of a structured projection, once generated.
    pub(crate) dense: OnceLock<Matrix>,
}

impl Projection {
    /// The projection of `from` spanned by the columns of `transform`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `transform` does not have one
    /// row per state of `from`, when it holds no column and when `from`
    /// holds no state: the projection of a symmetry onto an irreducible
    /// representation a sector does not hold is the empty projection,
    /// not one of this constructor.
    pub fn new(from: Sector, transform: Matrix) -> Result<Projection, Error> {
        if transform.nrows() != from.len() {
            return Err(Error::InvalidInput(format!(
                "Projection::new: the transform has {} rows, the sector has {} states",
                transform.nrows(),
                from.len()
            )));
        }
        if transform.ncols() == 0 {
            return Err(Error::InvalidInput(
                "Projection::new: the transform holds no column".to_owned(),
            ));
        }
        if from.is_empty() {
            return Err(Error::InvalidInput(
                "Projection::new: the sector holds no state".to_owned(),
            ));
        }
        Ok(Projection {
            from,
            kind: Kind::Dense(transform),
            dense: OnceLock::new(),
        })
    }

    /// The untransformed sector; the empty projection of a sector without
    /// a state.
    pub fn identity(from: Sector) -> Projection {
        let size = from.len();
        if size == 0 {
            return Projection::empty(from);
        }
        Projection {
            from,
            kind: Kind::Dense(Matrix::identity(size)),
            dense: OnceLock::new(),
        }
    }

    /// The empty projection of `from`: no column and no transform, the
    /// projection of a symmetry onto an irreducible representation the
    /// sector does not hold.
    pub(crate) fn empty(from: Sector) -> Projection {
        Projection {
            from,
            kind: Kind::Empty,
            dense: OnceLock::new(),
        }
    }

    /// The projection of `from` whose transform the `kind` holds: a
    /// structured one, its dense form generated when asked for; a `kind`
    /// without a column gives the empty projection.
    pub(crate) fn structured(from: Sector, kind: Kind) -> Projection {
        let kind = if kind.columns() == 0 {
            Kind::Empty
        } else {
            kind
        };
        Projection {
            from,
            kind,
            dense: OnceLock::new(),
        }
    }

    /// The projected sector.
    pub fn from(&self) -> &Sector {
        &self.from
    }

    /// How the transform is held.
    pub(crate) fn kind(&self) -> &Kind {
        &self.kind
    }

    /// The transform.
    ///
    /// # Panics
    /// Panics for an empty projection, which holds no transform: `is_empty`
    /// tells. Panics when the projection is a structured one whose dense
    /// form does not fit the budget of 2 GiB: such a projection is for the
    /// sparse paths, which act on its data; `materialize` gives the error
    /// instead of the panic.
    pub fn transform(&self) -> &Matrix {
        match &self.kind {
            Kind::Dense(matrix) => matrix,
            Kind::Empty => {
                panic!("Projection::transform: the projection holds no column, `is_empty` tells")
            }
            _ => self.materialize().unwrap_or_else(|err| {
                panic!(
                    "Projection::transform: {err}; a structured projection whose dense form does not fit the budget of 2 GiB is for the sparse paths"
                )
            }),
        }
    }

    /// The dense form of the projection: the matrix it holds, or the
    /// one generated from the data of its symmetry the first time it is
    /// asked for and kept from then on.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty projection, which holds
    /// no transform, and `Error::CapacityExceeded` when the matrix to
    /// generate exceeds the budget of 2 GiB; nothing is allocated then.
    pub(crate) fn materialize(&self) -> Result<&Matrix, Error> {
        if let Kind::Dense(matrix) = &self.kind {
            return Ok(matrix);
        }
        if matches!(self.kind, Kind::Empty) {
            return Err(without_column("materialize"));
        }
        if let Some(matrix) = self.dense.get() {
            return Ok(matrix);
        }
        let matrix = self.generated()?;
        Ok(self.dense.get_or_init(|| matrix))
    }

    /// The same projection holding its transform as a dense matrix.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty projection, which holds
    /// no transform, and `Error::CapacityExceeded` when the matrix to
    /// generate exceeds the budget of 2 GiB; nothing is allocated then.
    pub(crate) fn into_dense(mut self) -> Result<Projection, Error> {
        if matches!(self.kind, Kind::Dense(_)) {
            return Ok(self);
        }
        let matrix = match self.dense.take() {
            Some(matrix) => matrix,
            None => self.generated()?,
        };
        Projection::new(self.from, matrix)
    }

    /// Dimension of the projected subspace, zero for an empty projection.
    pub fn len(&self) -> usize {
        self.kind.columns()
    }

    /// Whether the projected subspace is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The states of the sector a column of the transform holds, by
    /// ascending position in it: the states whose row of a dense
    /// transform is not zero, the members of the orbits held or of the
    /// images kept, none for an empty projection. The dense form of a
    /// structured projection is not generated.
    pub(crate) fn held_states(&self) -> Vec<State> {
        let mut positions: Vec<usize> = match &self.kind {
            Kind::Dense(matrix) => (0..self.from.len())
                .filter(|&p| (0..matrix.ncols()).any(|k| matrix.get(p, k) != Complex::ZERO))
                .collect(),
            Kind::Orbits(basis) => basis.positions(),
            Kind::Orbits2(basis) => basis.positions(),
            Kind::Images(basis) => basis.positions(),
            Kind::Empty => return Vec::new(),
        };
        positions.sort_unstable();
        positions.dedup();
        positions.into_iter().map(|p| self.from.state(p)).collect()
    }

    /// The dense form of a structured projection on its sector,
    /// generated from the data of its symmetry once it fits the budget.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty projection and
    /// `Error::CapacityExceeded` when the matrix exceeds the budget of
    /// 2 GiB.
    fn generated(&self) -> Result<Matrix, Error> {
        let rows = self.from.len();
        ensure(dense(rows, self.len(), 1), DENSE_BUDGET)?;
        Ok(match &self.kind {
            Kind::Dense(matrix) => matrix.clone(),
            Kind::Orbits(basis) => basis.transform(rows),
            Kind::Orbits2(basis) => basis.transform(rows),
            Kind::Images(basis) => basis.transform(rows),
            Kind::Empty => return Err(without_column("into_dense")),
        })
    }
}

/// The error of the dense form of an empty projection, for the `method`
/// of `Projection` that was asked for it.
fn without_column(method: &str) -> Error {
    Error::InvalidInput(format!(
        "Projection::{method}: the projection holds no column"
    ))
}

impl Clone for Projection {
    /// The sector and the data are copied, the dense form kept is not:
    /// a clone generates it again when asked for.
    fn clone(&self) -> Projection {
        Projection {
            from: self.from.clone(),
            kind: self.kind.clone(),
            dense: OnceLock::new(),
        }
    }
}

impl fmt::Debug for Projection {
    /// The dense transform, or the kind of a structured projection
    /// with its dimension.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            Kind::Dense(matrix) => f
                .debug_struct("Projection")
                .field("from", &self.from)
                .field("transform", matrix)
                .finish(),
            Kind::Orbits(basis) => write!(
                f,
                "Projection {{ from: {:?}, orbits: {} held at the momentum {} of the order {} }}",
                self.from,
                basis.orbits.len(),
                basis.momentum,
                basis.order
            ),
            Kind::Orbits2(basis) => write!(
                f,
                "Projection {{ from: {:?}, orbits: {} held at the momentum ({}, {}) of the orders ({}, {}) }}",
                self.from,
                basis.orbits.len(),
                basis.kx,
                basis.ky,
                basis.lx,
                basis.ly
            ),
            Kind::Images(basis) => write!(
                f,
                "Projection {{ from: {:?}, images: a projection of the dimension {} onto the eigenspace of the parity {:?} }}",
                self.from,
                basis.dimension(),
                basis.parity
            ),
            Kind::Empty => write!(f, "Projection {{ from: {:?}, empty }}", self.from),
        }
    }
}

impl PartialEq for Projection {
    /// Two projections are equal when their sectors are and their
    /// transforms are held the same way with the same data; a dense
    /// and a structured one are never equal, whatever their columns.
    fn eq(&self, other: &Self) -> bool {
        self.from == other.from
            && match (&self.kind, &other.kind) {
                (Kind::Dense(a), Kind::Dense(b)) => a == b,
                (Kind::Orbits(a), Kind::Orbits(b)) => a == b,
                (Kind::Orbits2(a), Kind::Orbits2(b)) => a == b,
                (Kind::Images(a), Kind::Images(b)) => a == b,
                (Kind::Empty, Kind::Empty) => true,
                _ => false,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Charge;
    use crate::basis::Factor;
    use crate::basis::Space;
    use crate::blocks::Orbit;
    use crate::blocks::Parity;
    use crate::testing::{images, three};

    /// The orbit of the single particle of three spinless fermions, of
    /// the period three and the stabilizer sign `+1`, under a
    /// translation of the `order` at the `momentum`.
    fn particle(sector: &Sector, order: usize, momentum: usize) -> OrbitBasis {
        OrbitBasis::new(
            order,
            momentum,
            vec![Orbit {
                path: (0..3).map(|p| (p, Complex::ONE)).collect(),
                stabilizer: 1.0,
            }],
            sector,
        )
        .expect("orbits")
    }

    /// Two projections of the same kind are equal with the same data, a
    /// dense and a structured one never whatever their columns: their
    /// transforms are compared as matrices here, and both structured
    /// kinds hold the states the dense one holds, in the same ascending
    /// order; `into_dense` gives the dense projection of the same
    /// transform.
    #[test]
    fn the_kinds_are_compared_apart() {
        let all = Sector::new(&three(), &[]).expect("sector");
        for parity in [Parity::Even, Parity::Odd] {
            let basis = images(&all, parity);
            let dense = Projection::new(all.clone(), basis.transform(all.len())).expect("dense");
            let structured = Projection::structured(all.clone(), Kind::Images(Box::new(basis)));
            let same =
                Projection::structured(all.clone(), Kind::Images(Box::new(images(&all, parity))));
            let other = if parity == Parity::Even {
                Parity::Odd
            } else {
                Parity::Even
            };
            let other =
                Projection::structured(all.clone(), Kind::Images(Box::new(images(&all, other))));
            assert_eq!(structured, same);
            assert_ne!(structured, other);
            assert_ne!(structured, dense);
            assert_ne!(dense, structured);
            assert_eq!(*structured.transform(), *dense.transform());
            assert_eq!(structured.len(), dense.len());
            let held = dense.held_states();
            assert!(held.windows(2).all(|pair| pair[0] < pair[1]));
            let fixed = if parity == Parity::Even {
                vec![4, 6]
            } else {
                vec![5, 7]
            };
            let mut expected: Vec<State> = vec![0, 1, 2, 3];
            expected.extend(fixed);
            assert_eq!(held, expected);
            assert_eq!(structured.held_states(), held);
            assert_eq!(structured.clone().into_dense().expect("dense"), dense);
        }
        let one = Sector::new(&three(), &[Charge::NFermion(1)]).expect("sector");
        let basis = particle(&one, 3, 1);
        let dense = Projection::new(one.clone(), basis.transform(one.len())).expect("dense");
        let structured =
            Projection::structured(one.clone(), Kind::Orbits(Box::new(particle(&one, 3, 1))));
        assert_ne!(structured, dense);
        assert_eq!(*structured.transform(), *dense.transform());
        assert_eq!(structured.len(), 1);
        assert_eq!(dense.held_states(), one.states().to_vec());
        assert_eq!(structured.held_states(), one.states().to_vec());
        assert_eq!(structured.clone().into_dense().expect("dense"), dense);
        assert_eq!(
            Projection::identity(one.clone()),
            Projection::new(one, Matrix::identity(3)).expect("dense")
        );
    }

    /// The dimension, the emptiness, the states held, a clone, a
    /// comparison and the debug text leave the dense form ungenerated;
    /// `transform` and `materialize` generate it once.
    #[test]
    fn nothing_generates_the_dense_form_but_asking_for_it() {
        let all = Sector::new(&three(), &[]).expect("sector");
        let projection = Projection::structured(
            all.clone(),
            Kind::Images(Box::new(images(&all, Parity::Even))),
        );
        assert!(!projection.is_empty());
        assert_eq!(projection.len(), 4);
        assert_eq!(projection.held_states().len(), 6);
        assert!(projection.clone() == projection);
        assert!(projection != Projection::identity(all));
        assert!(format!("{projection:?}").contains("images"));
        assert!(projection.dense.get().is_none());
        let first = projection.transform();
        assert!(std::ptr::eq(
            first,
            projection.materialize().expect("materialize")
        ));
        assert!(projection.dense.get().is_some());
    }

    /// A structured projection whose dense form does not fit the budget
    /// of 2 GiB, the even projection of the 48,620 states of the `Sz = 0`
    /// sector of 18 spins `1/2` under the exchange of the neighbouring
    /// positions: `materialize` and `into_dense` give `CapacityExceeded`
    /// without the allocation, `transform` panics naming it, and the
    /// dimension and the states held are read all the same.
    #[test]
    fn a_structured_projection_beyond_the_budget_does_not_materialize() {
        let space = Space::new((0..18).map(|site| Factor::Spin { site, s2: 1 }).collect())
            .expect("Space::new");
        let sector = Sector::new(&space, &[Charge::Sz2(0)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 48_620);
        let image: Vec<usize> = (0..dim).map(|s| s ^ 1).collect();
        let basis =
            ImageBasis::new(Parity::Even, image, vec![Complex::ONE; dim], &sector).expect("images");
        let projection = Projection::structured(sector, Kind::Images(Box::new(basis)));
        let need = dense(dim, projection.len(), 1);
        assert!(need > DENSE_BUDGET);
        assert_eq!(
            projection.materialize(),
            Err(Error::CapacityExceeded {
                requested: need,
                limit: DENSE_BUDGET
            })
        );
        assert!(projection.dense.get().is_none());
        assert!(matches!(
            projection.clone().into_dense(),
            Err(Error::CapacityExceeded { .. })
        ));
        assert_eq!(projection.len(), 24_310);
        assert_eq!(projection.held_states().len(), dim);
        assert!(projection.dense.get().is_none());
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = projection.transform();
        }));
        let payload = caught.expect_err("the panic");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .expect("the message");
        assert!(
            message.starts_with("Projection::transform: capacity exceeded:")
                && message.contains("2 GiB"),
            "{message}"
        );
    }

    /// An empty projection, of a kind without a column through
    /// `structured` and of a sector without a state through `identity`:
    /// it is held empty whatever kind was given, holds no state, panics
    /// by `transform`, gives the error by `materialize` and `into_dense`,
    /// equals the empty projection of `empty` and no other, and says it
    /// is empty.
    #[test]
    fn an_empty_projection_holds_nothing() {
        let one = Sector::new(&three(), &[Charge::NFermion(3)]).expect("sector");
        assert_eq!(one.len(), 1);
        // the single fixed state is of the even eigenspace: the odd one
        // is empty
        let odd = ImageBasis::new(Parity::Odd, vec![0], vec![Complex::ONE], &one).expect("images");
        assert_eq!(odd.dimension(), 0);
        let empty = Projection::structured(one.clone(), Kind::Images(Box::new(odd)));
        assert!(matches!(empty.kind, Kind::Empty));
        let orbits = OrbitBasis::new(3, 1, Vec::new(), &one).expect("orbits");
        assert!(matches!(
            Projection::structured(one.clone(), Kind::Orbits(Box::new(orbits))).kind,
            Kind::Empty
        ));
        let void = Sector::new(&three(), &[Charge::NFermion(4)]).expect("sector");
        assert!(void.is_empty());
        assert!(matches!(Projection::identity(void).kind, Kind::Empty));
        // what it holds and what it gives
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.from(), &one);
        assert!(empty.held_states().is_empty());
        assert!(empty.dense.get().is_none());
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = empty.transform();
        }));
        let payload = caught.expect_err("the panic");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .expect("the message");
        assert!(
            message.starts_with("Projection::transform: the projection holds no column"),
            "{message}"
        );
        let held = |method: &str| {
            Error::InvalidInput(format!(
                "Projection::{method}: the projection holds no column"
            ))
        };
        assert_eq!(empty.materialize(), Err(held("materialize")));
        assert!(matches!(
            empty.clone().into_dense(),
            Err(found) if found == held("into_dense")
        ));
        // the comparisons and the text
        assert_eq!(empty, Projection::empty(one.clone()));
        assert_ne!(empty, Projection::identity(one.clone()));
        let all = Sector::new(&three(), &[]).expect("sector");
        assert_ne!(Projection::empty(all), empty);
        assert!(format!("{empty:?}").contains("empty"));
    }

    /// `Projection::new` refuses a transform without a column and one on
    /// a sector without a state, the row count being checked first: the
    /// empty projection is the one a symmetry gives, not a constructor's.
    #[test]
    fn new_refuses_what_holds_nothing() {
        let all = Sector::new(&three(), &[]).expect("sector");
        let none =
            Projection::new(all.clone(), Matrix::zeros_shape(all.len(), 0)).expect_err("no column");
        assert_eq!(
            none,
            Error::InvalidInput("Projection::new: the transform holds no column".to_owned())
        );
        let void = Sector::new(&three(), &[Charge::NFermion(4)]).expect("sector");
        let none = Projection::new(void.clone(), Matrix::zeros_shape(0, 2)).expect_err("no state");
        assert_eq!(
            none,
            Error::InvalidInput("Projection::new: the sector holds no state".to_owned())
        );
        let none = Projection::new(void, Matrix::zeros(2)).expect_err("rows");
        assert!(
            none.to_string()
                .contains("the transform has 2 rows, the sector has 0 states")
        );
    }
}
