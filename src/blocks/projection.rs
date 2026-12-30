//
// Project : RustED (风荷)
// File    : src/blocks/projection.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the projection of a sector onto a subspace: its transform, held
//           dense or as the data of the symmetry it comes from
//

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::OnceLock;

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{OrbitBasis, OrbitBasis2D, ParityBasis};
use crate::error::Error;
use crate::hilbert::{Sector, State};

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense_bytes, ensure};

/// How the transform of a projection is held.
#[derive(Clone)]
pub(crate) enum ProjectionRepr {
    /// The dense matrix.
    Dense(DenseMat),

    /// The orbits of a translation that its momentum holds.
    Orbits(Box<OrbitBasis>),

    /// The orbits of two commuting translations that their momentum
    /// holds.
    Orbits2(Box<OrbitBasis2D>),

    /// The images of an involution with their phases.
    Images(Box<ParityBasis>),

    /// Nothing: the irreducible representation the projection is of
    /// holds no state of the sector. The projection has no column and no
    /// transform; `transform` panics and `materialize` gives the error.
    Empty,
}

impl ProjectionRepr {
    /// The number of columns held, zero for `Empty`.
    fn ncolumns(&self) -> usize {
        match self {
            ProjectionRepr::Dense(matrix) => matrix.ncols(),
            ProjectionRepr::Orbits(basis) => basis.orbits.len(),
            ProjectionRepr::Orbits2(basis) => basis.orbits.len(),
            ProjectionRepr::Images(basis) => basis.dimension(),
            ProjectionRepr::Empty => 0,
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
    pub(crate) kind: ProjectionRepr,

    /// The dense form of a structured projection, once generated.
    pub(crate) dense: OnceLock<DenseMat>,
}

impl Projection {
    /// The projection of `from` spanned by the columns of `transform`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `transform` does not have one
    /// row per state of `from`, a sector without a state included: a
    /// matrix holds at least one row and one column, so the projection
    /// of a symmetry onto an irreducible representation a sector does not
    /// hold is the empty projection, not one of this constructor.
    pub fn new(from: Sector, transform: DenseMat) -> Result<Projection, Error> {
        if transform.nrows() != from.len() {
            return Err(Error::InvalidInput(format!(
                "Projection::new: the transform has {} rows, the sector has {} states",
                transform.nrows(),
                from.len()
            )));
        }
        Ok(Projection {
            from,
            kind: ProjectionRepr::Dense(transform),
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
            kind: ProjectionRepr::Dense(DenseMat::identity(size)),
            dense: OnceLock::new(),
        }
    }

    /// The empty projection of `from`: no column and no transform, the
    /// projection of a symmetry onto an irreducible representation the
    /// sector does not hold.
    pub(crate) fn empty(from: Sector) -> Projection {
        Projection {
            from,
            kind: ProjectionRepr::Empty,
            dense: OnceLock::new(),
        }
    }

    /// The projection of `from` whose transform the `kind` holds: a
    /// structured one, its dense form generated when asked for; a `kind`
    /// without a column gives the empty projection.
    pub(crate) fn structured(from: Sector, kind: ProjectionRepr) -> Projection {
        let kind = if kind.ncolumns() == 0 {
            ProjectionRepr::Empty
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
    pub(crate) fn kind(&self) -> &ProjectionRepr {
        &self.kind
    }

    /// An estimate of the bytes the lookup tables take, charged before
    /// they are built: nothing is built here. The dense transform is
    /// borrowed, and the marks used to check an operator on a
    /// structured block are charged by its caller.
    pub(crate) fn lookup_estimate(&self) -> Option<usize> {
        let rows = self.from().len();
        let (per_row, orbits) = match self.kind() {
            ProjectionRepr::Orbits(basis) => {
                (3 * size_of::<u32>() + size_of::<i8>(), basis.orbits.len())
            }
            ProjectionRepr::Orbits2(basis) => {
                (size_of::<u32>() + size_of::<Complex>(), basis.orbits.len())
            }
            ProjectionRepr::Images(_) => return rows.checked_mul(size_of::<u32>()),
            ProjectionRepr::Dense(_) | ProjectionRepr::Empty => return Some(0),
        };
        rows.checked_mul(per_row)?
            .checked_add(orbits.checked_mul(size_of::<Vec<u32>>())?)
    }

    /// The transform.
    ///
    /// # Panics
    /// Panics for an empty projection, which holds no transform: `is_empty`
    /// tells. Panics when the projection is a structured one whose dense
    /// form does not fit the budget of 2 GiB: such a projection is for the
    /// sparse paths, which act on its data; `materialize` gives the error
    /// instead of the panic.
    pub fn transform(&self) -> &DenseMat {
        match &self.kind {
            ProjectionRepr::Dense(matrix) => matrix,
            ProjectionRepr::Empty => {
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
    pub(crate) fn materialize(&self) -> Result<&DenseMat, Error> {
        if let ProjectionRepr::Dense(matrix) = &self.kind {
            return Ok(matrix);
        }
        if matches!(self.kind, ProjectionRepr::Empty) {
            return Err(no_column("materialize"));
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
        if matches!(self.kind, ProjectionRepr::Dense(_)) {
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
        self.kind.ncolumns()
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
            ProjectionRepr::Dense(matrix) => (0..self.from.len())
                .filter(|&p| (0..matrix.ncols()).any(|k| matrix.get(p, k) != Complex::ZERO))
                .collect(),
            ProjectionRepr::Orbits(basis) => basis.positions(),
            ProjectionRepr::Orbits2(basis) => basis.positions(),
            ProjectionRepr::Images(basis) => basis.positions(),
            ProjectionRepr::Empty => return Vec::new(),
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
    fn generated(&self) -> Result<DenseMat, Error> {
        let rows = self.from.len();
        ensure(dense_bytes(rows, self.len(), 1), DENSE_BUDGET)?;
        Ok(match &self.kind {
            ProjectionRepr::Dense(matrix) => matrix.clone(),
            ProjectionRepr::Orbits(basis) => basis.to_dense(rows),
            ProjectionRepr::Orbits2(basis) => basis.to_dense(rows),
            ProjectionRepr::Images(basis) => basis.to_dense(rows),
            ProjectionRepr::Empty => return Err(no_column("into_dense")),
        })
    }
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

impl Debug for Projection {
    /// The dense transform, or the kind of a structured projection
    /// with its dimension.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match &self.kind {
            ProjectionRepr::Dense(matrix) => f
                .debug_struct("Projection")
                .field("from", &self.from)
                .field("transform", matrix)
                .finish(),
            ProjectionRepr::Orbits(basis) => write!(
                f,
                "Projection {{ from: {:?}, orbits: {} held at the momentum {} of the order {} }}",
                self.from,
                basis.orbits.len(),
                basis.momentum,
                basis.order
            ),
            ProjectionRepr::Orbits2(basis) => write!(
                f,
                "Projection {{ from: {:?}, orbits: {} held at the momentum ({}, {}) of the orders ({}, {}) }}",
                self.from,
                basis.orbits.len(),
                basis.kx,
                basis.ky,
                basis.lx,
                basis.ly
            ),
            ProjectionRepr::Images(basis) => write!(
                f,
                "Projection {{ from: {:?}, images: a projection of the dimension {} onto the eigenspace of the parity {:?} }}",
                self.from,
                basis.dimension(),
                basis.parity
            ),
            ProjectionRepr::Empty => write!(f, "Projection {{ from: {:?}, empty }}", self.from),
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
                (ProjectionRepr::Dense(a), ProjectionRepr::Dense(b)) => a == b,
                (ProjectionRepr::Orbits(a), ProjectionRepr::Orbits(b)) => a == b,
                (ProjectionRepr::Orbits2(a), ProjectionRepr::Orbits2(b)) => a == b,
                (ProjectionRepr::Images(a), ProjectionRepr::Images(b)) => a == b,
                (ProjectionRepr::Empty, ProjectionRepr::Empty) => true,
                _ => false,
            }
    }
}

/// The error of the dense form of an empty projection, for the `method`
/// of `Projection` that was asked for it.
fn no_column(method: &str) -> Error {
    Error::InvalidInput(format!(
        "Projection::{method}: the projection holds no column"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::panic::AssertUnwindSafe;

    use std::panic::catch_unwind;
    use std::ptr::eq;

    use crate::blocks::{Orbit, Parity};
    use crate::hilbert::{Charge, Factor, Space};

    use crate::testing::{images, modes};

    /// The orbit of the single particle of three spinless fermions, of
    /// the period three and the stabilizer sign `+1`, under a
    /// translation of the `order` at the `momentum`.
    fn particle(sector: &Sector, order: usize, momentum: usize) -> OrbitBasis {
        OrbitBasis::new(
            order,
            momentum,
            vec![Orbit {
                path: (0..3).map(|p| (p, Complex::ONE)).collect(),
                sign: 1.0,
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
        let all = Sector::new(&modes(3).0, &[]).expect("sector");
        for parity in [Parity::Even, Parity::Odd] {
            let basis = images(&all, parity);
            let dense = Projection::new(all.clone(), basis.to_dense(all.len())).expect("dense");
            let structured =
                Projection::structured(all.clone(), ProjectionRepr::Images(Box::new(basis)));
            let same = Projection::structured(
                all.clone(),
                ProjectionRepr::Images(Box::new(images(&all, parity))),
            );
            let other = if parity == Parity::Even {
                Parity::Odd
            } else {
                Parity::Even
            };
            let other = Projection::structured(
                all.clone(),
                ProjectionRepr::Images(Box::new(images(&all, other))),
            );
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
        let one = Sector::new(&modes(3).0, &[Charge::NFermion(1)]).expect("sector");
        let basis = particle(&one, 3, 1);
        let dense = Projection::new(one.clone(), basis.to_dense(one.len())).expect("dense");
        let structured = Projection::structured(
            one.clone(),
            ProjectionRepr::Orbits(Box::new(particle(&one, 3, 1))),
        );
        assert_ne!(structured, dense);
        assert_eq!(*structured.transform(), *dense.transform());
        assert_eq!(structured.len(), 1);
        assert_eq!(dense.held_states(), one.states().to_vec());
        assert_eq!(structured.held_states(), one.states().to_vec());
        assert_eq!(structured.clone().into_dense().expect("dense"), dense);
        assert_eq!(
            Projection::identity(one.clone()),
            Projection::new(one, DenseMat::identity(3)).expect("dense")
        );
    }

    /// The dimension, the emptiness, the states held, a clone, a
    /// comparison and the debug text leave the dense form ungenerated;
    /// `transform` and `materialize` generate it once.
    #[test]
    fn nothing_generates_the_dense_form_but_asking_for_it() {
        let all = Sector::new(&modes(3).0, &[]).expect("sector");
        let projection = Projection::structured(
            all.clone(),
            ProjectionRepr::Images(Box::new(images(&all, Parity::Even))),
        );
        assert!(!projection.is_empty());
        assert_eq!(projection.len(), 4);
        assert_eq!(projection.held_states().len(), 6);
        assert!(projection.clone() == projection);
        assert!(projection != Projection::identity(all));
        assert!(format!("{projection:?}").contains("images"));
        assert!(projection.dense.get().is_none());
        let first = projection.transform();
        assert!(eq(first, projection.materialize().expect("materialize")));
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
        let basis = ParityBasis::new(Parity::Even, image, vec![Complex::ONE; dim], &sector)
            .expect("images");
        let projection = Projection::structured(sector, ProjectionRepr::Images(Box::new(basis)));
        let need = dense_bytes(dim, projection.len(), 1);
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
        let caught = catch_unwind(AssertUnwindSafe(|| {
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
        let one = Sector::new(&modes(3).0, &[Charge::NFermion(3)]).expect("sector");
        assert_eq!(one.len(), 1);
        // the single fixed state is of the even eigenspace: the odd one
        // is empty
        let odd = ParityBasis::new(Parity::Odd, vec![0], vec![Complex::ONE], &one).expect("images");
        assert_eq!(odd.dimension(), 0);
        let empty = Projection::structured(one.clone(), ProjectionRepr::Images(Box::new(odd)));
        assert!(matches!(empty.kind, ProjectionRepr::Empty));
        let orbits = OrbitBasis::new(3, 1, Vec::new(), &one).expect("orbits");
        assert!(matches!(
            Projection::structured(one.clone(), ProjectionRepr::Orbits(Box::new(orbits))).kind,
            ProjectionRepr::Empty
        ));
        let void = Sector::new(&modes(3).0, &[Charge::NFermion(4)]).expect("sector");
        assert!(void.is_empty());
        assert!(matches!(
            Projection::identity(void).kind,
            ProjectionRepr::Empty
        ));
        // what it holds and what it gives
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.from(), &one);
        assert!(empty.held_states().is_empty());
        assert!(empty.dense.get().is_none());
        let caught = catch_unwind(AssertUnwindSafe(|| {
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
        let all = Sector::new(&modes(3).0, &[]).expect("sector");
        assert_ne!(Projection::empty(all), empty);
        assert!(format!("{empty:?}").contains("empty"));
    }

    /// `Projection::new` refuses a transform that does not have one row
    /// per state of its sector, a sector without a state included: the
    /// empty projection is the one a symmetry gives, not a constructor's.
    #[test]
    fn new_refuses_a_transform_of_another_sector() {
        let all = Sector::new(&modes(3).0, &[]).expect("sector");
        let none = Projection::new(all.clone(), DenseMat::identity(2)).expect_err("rows");
        assert!(
            none.to_string()
                .contains("the transform has 2 rows, the sector has 8 states")
        );
        let void = Sector::new(&modes(3).0, &[Charge::NFermion(4)]).expect("sector");
        let none = Projection::new(void, DenseMat::identity(2)).expect_err("no state");
        assert!(
            none.to_string()
                .contains("the transform has 2 rows, the sector has 0 states")
        );
    }
}
