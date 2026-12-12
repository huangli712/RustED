//
// Project : RustED (风荷)
// File    : src/symmetry/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the basis of a block: a Fock sector or its projection
//

use std::fmt;
use std::sync::OnceLock;

use fir::complex::Complex;

use crate::basis::{Sector, State};
use crate::dense::Matrix;
use crate::error::Error;
use crate::symmetry::{ImageBasis, Orbit2Basis, OrbitBasis};

use crate::capacity::DENSE_BUDGET;

use crate::capacity::{dense, ensure};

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
}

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

/// The projection of a sector onto a subspace: the columns of the
/// transform are the projected basis vectors in the Fock basis of the
/// sector. The transform is held as a dense matrix, or as the data of
/// the symmetry it comes from, the orbits of a translation, of two
/// translations or the images of an involution, from which the matrix is
/// generated the first time it is asked for and kept from then on. A
/// transform has one row per state of its sector; its columns are not
/// checked for orthonormality.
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
    /// row per state of `from`.
    pub fn new(from: Sector, transform: Matrix) -> Result<Projection, Error> {
        if transform.nrows() != from.len() {
            return Err(Error::InvalidInput(format!(
                "Projection::new: the transform has {} rows, the sector has {} states",
                transform.nrows(),
                from.len()
            )));
        }
        Ok(Projection {
            from,
            kind: Kind::Dense(transform),
            dense: OnceLock::new(),
        })
    }

    /// The untransformed sector.
    pub fn identity(from: Sector) -> Projection {
        let size = from.len();
        Projection {
            from,
            kind: Kind::Dense(Matrix::identity(size)),
            dense: OnceLock::new(),
        }
    }

    /// The projection of `from` whose transform the `kind` holds: a
    /// structured one, its dense form generated when asked for.
    pub(crate) fn structured(from: Sector, kind: Kind) -> Projection {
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
    /// Panics when the projection is a structured one whose dense form
    /// does not fit the budget of 2 GiB: such a projection is for the
    /// sparse paths, which act on its data; `materialize` gives the
    /// error instead of the panic.
    pub fn transform(&self) -> &Matrix {
        match &self.kind {
            Kind::Dense(matrix) => matrix,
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
    /// Returns `Error::CapacityExceeded` when the matrix to generate
    /// exceeds the budget of 2 GiB; nothing is allocated then.
    pub(crate) fn materialize(&self) -> Result<&Matrix, Error> {
        if let Kind::Dense(matrix) = &self.kind {
            return Ok(matrix);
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
    /// Returns `Error::CapacityExceeded` when the matrix to generate
    /// exceeds the budget of 2 GiB; nothing is allocated then.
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

    /// Dimension of the projected subspace.
    pub fn len(&self) -> usize {
        match &self.kind {
            Kind::Dense(matrix) => matrix.ncols(),
            Kind::Orbits(basis) => basis.orbits.len(),
            Kind::Orbits2(basis) => basis.orbits.len(),
            Kind::Images(basis) => basis.dimension(),
        }
    }

    /// Whether the projected subspace is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The states of the sector a column of the transform holds, by
    /// ascending position in it: the states whose row of a dense
    /// transform is not zero, the members of the orbits held or of the
    /// images kept. The dense form of a structured projection is not
    /// generated.
    pub(crate) fn held_states(&self) -> Vec<State> {
        let mut positions: Vec<usize> = match &self.kind {
            Kind::Dense(matrix) => (0..self.from.len())
                .filter(|&p| (0..matrix.ncols()).any(|k| matrix.get(p, k) != Complex::ZERO))
                .collect(),
            Kind::Orbits(basis) => basis.positions(),
            Kind::Orbits2(basis) => basis.positions(),
            Kind::Images(basis) => basis.positions(),
        };
        positions.sort_unstable();
        positions.dedup();
        positions.into_iter().map(|p| self.from.state(p)).collect()
    }

    /// The dense form of a structured projection on its sector,
    /// generated from the data of its symmetry once it fits the budget.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the matrix exceeds the
    /// budget of 2 GiB.
    fn generated(&self) -> Result<Matrix, Error> {
        let rows = self.from.len();
        ensure(dense(rows, self.len(), 1), DENSE_BUDGET)?;
        Ok(match &self.kind {
            Kind::Dense(matrix) => matrix.clone(),
            Kind::Orbits(basis) => basis.transform(rows),
            Kind::Orbits2(basis) => basis.transform(rows),
            Kind::Images(basis) => basis.transform(rows),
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
    use crate::basis::Spin;
    use crate::symmetry::Orbit;
    use crate::symmetry::Parity;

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

    /// A space of three spinless fermions.
    fn three() -> Space {
        Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }

    /// The images of an involution on the eight states of three fermions
    /// for the eigenspace of the `parity`: the states `0` and `1`, `2`
    /// and `3` exchanged, the others fixed; the phase `-1` on the second
    /// pair and on the fixed states `5` and `7`.
    fn images(sector: &Sector, parity: Parity) -> ImageBasis {
        ImageBasis::new(
            parity,
            vec![1, 0, 3, 2, 4, 5, 6, 7],
            vec![
                Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
                Complex::ONE,
                -Complex::ONE,
            ],
            sector,
        )
        .expect("images")
    }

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

    /// An image basis is refused when its data is not canonical: an
    /// `image` that is not an involution, phases that are not exactly
    /// `+1` or `-1`, phases of a pair that are not compatible, a length
    /// that is not the number of states, an index outside the sector.
    #[test]
    fn bad_images_are_refused() {
        let all = Sector::new(&three(), &[]).expect("sector");
        let good = images(&all, Parity::Even);
        let refused = |image: Vec<usize>, phase: Vec<Complex>, fragment: &str| match ImageBasis::new(
            Parity::Even,
            image,
            phase,
            &all,
        ) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains(fragment), "{message}")
            }
            Err(other) => panic!("{fragment}: {other:?}"),
            Ok(_) => panic!("{fragment}: the images are accepted"),
        };
        refused(
            vec![2, 0, 1, 3, 4, 5, 6, 7],
            good.phase.clone(),
            "not form an involution",
        );
        let mut phase = good.phase.clone();
        phase[0] = Complex::new(0.0, 1.0);
        phase[1] = Complex::new(0.0, -1.0);
        refused(good.image.clone(), phase, "is not +1 or -1");
        let mut phase = good.phase.clone();
        phase[0] = Complex::new(2.0, 0.0);
        phase[1] = Complex::new(0.5, 0.0);
        refused(good.image.clone(), phase, "is not +1 or -1");
        let mut phase = good.phase.clone();
        phase[1] = -Complex::ONE;
        refused(good.image.clone(), phase, "are not compatible");
        let mut image = good.image.clone();
        image.pop();
        refused(
            image,
            good.phase.clone(),
            "7 images and 8 phases for 8 states",
        );
        let mut image = good.image.clone();
        image[0] = 8;
        refused(image, good.phase, "outside the sector");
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
        let sector = Sector::new(&space, &[Charge::Sz(0)]).expect("sector");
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
}
