//
// Project : RustED (风荷)
// File    : src/basis/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the basis of a block: a Fock sector or its projection
//

use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::basis::{Sector, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::symmetry::{ImageBasis, Orbit, Orbit2, Orbit2Basis, OrbitBasis, Parity};

use crate::capacity::DENSE_BUDGET;

use crate::capacity::{dense, ensure};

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
/// transform are the projected basis vectors in the Fock basis of the
/// sector. The transform is held as a dense matrix, or as the data of
/// the symmetry it comes from, the orbits of a translation, of two
/// translations or the images of an involution, from which the matrix is
/// generated the first time it is asked for and kept from then on. One
/// deserialized
/// with a transform has one row per state of its sector; its columns
/// are not checked for orthonormality.
pub struct Projection {
    /// The projected sector.
    pub(crate) from: Sector,

    /// The transform, or the data it is generated from.
    pub(crate) kind: Kind,

    /// The dense form of a structured projection, once generated.
    pub(crate) dense: OnceLock<Matrix>,
}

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

/// `Projection` as serialized: the sector and the one of its dense
/// transform, its orbits or its images it holds.
#[derive(Serialize)]
struct ProjectionRef<'a> {
    /// The projected sector.
    from: &'a Sector,

    /// The transform.
    #[serde(skip_serializing_if = "Option::is_none")]
    transform: Option<&'a Matrix>,

    /// The orbits of a translation.
    #[serde(skip_serializing_if = "Option::is_none")]
    orbits: Option<OrbitRef<'a>>,

    /// The orbits of two translations.
    #[serde(skip_serializing_if = "Option::is_none")]
    orbits2: Option<Orbit2Ref<'a>>,

    /// The images of an involution.
    #[serde(skip_serializing_if = "Option::is_none")]
    images: Option<ImageRef<'a>>,
}

/// The orbits of a translation a momentum holds.
#[derive(Serialize)]
struct OrbitRef<'a> {
    /// The order of the translation.
    order: usize,

    /// The index of the momentum.
    momentum: usize,

    /// The orbits held, in their order.
    orbits: &'a [Orbit],
}

/// The orbits of two translations a momentum holds.
#[derive(Serialize)]
struct Orbit2Ref<'a> {
    /// The orders of the two translations.
    lx: usize,
    ly: usize,

    /// The indices of the momentum.
    kx: usize,
    ky: usize,

    /// The orbits held, in their order.
    orbits: &'a [Orbit2],
}

/// The images of an involution with their phases.
#[derive(Serialize)]
struct ImageRef<'a> {
    /// The parity of the eigenspace.
    parity: Parity,

    /// For each state of the sector, the position of its image.
    image: &'a [usize],

    /// The phase of each image.
    phase: &'a [Complex],
}

/// `Projection` as deserialized, before its data is checked against
/// its sector.
#[derive(Deserialize)]
struct ProjectionData {
    /// The projected sector.
    from: Sector,

    /// The transform.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    transform: Option<Matrix>,

    /// The orbits of a translation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    orbits: Option<OrbitData>,

    /// The orbits of two translations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    orbits2: Option<Orbit2Data>,

    /// The images of an involution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    images: Option<ImageData>,
}

/// The orbits of a translation a momentum holds.
#[derive(Deserialize)]
struct OrbitData {
    /// The order of the translation.
    order: usize,

    /// The index of the momentum.
    momentum: usize,

    /// The orbits held, in their order.
    orbits: Vec<Orbit>,
}

/// The orbits of two translations a momentum holds.
#[derive(Deserialize)]
struct Orbit2Data {
    /// The orders of the two translations.
    lx: usize,
    ly: usize,

    /// The indices of the momentum.
    kx: usize,
    ky: usize,

    /// The orbits held, in their order.
    orbits: Vec<Orbit2>,
}

/// The images of an involution with their phases.
#[derive(Deserialize)]
struct ImageData {
    /// The parity of the eigenspace.
    parity: Parity,

    /// For each state of the sector, the position of its image.
    image: Vec<usize>,

    /// The phase of each image.
    phase: Vec<Complex>,
}

impl Serialize for Projection {
    /// Only the canonical data: the dense transform, or the orbits or
    /// the images a structured projection is held as.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (transform, orbits, orbits2, images) = match &self.kind {
            Kind::Dense(matrix) => (Some(matrix), None, None, None),
            Kind::Orbits(basis) => (
                None,
                Some(OrbitRef {
                    order: basis.order,
                    momentum: basis.momentum,
                    orbits: &basis.orbits,
                }),
                None,
                None,
            ),
            Kind::Orbits2(basis) => (
                None,
                None,
                Some(Orbit2Ref {
                    lx: basis.lx,
                    ly: basis.ly,
                    kx: basis.kx,
                    ky: basis.ky,
                    orbits: &basis.orbits,
                }),
                None,
            ),
            Kind::Images(basis) => (
                None,
                None,
                None,
                Some(ImageRef {
                    parity: basis.parity,
                    image: &basis.image,
                    phase: &basis.phase,
                }),
            ),
        };
        ProjectionRef {
            from: &self.from,
            transform,
            orbits,
            orbits2,
            images,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Projection {
    /// Exactly one of the transform, the orbits of a translation, those
    /// of two translations and the images, the structured data checked as
    /// its constructor checks it.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Projection, D::Error> {
        ProjectionData::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

impl TryFrom<ProjectionData> for Projection {
    type Error = String;

    fn try_from(raw: ProjectionData) -> Result<Projection, String> {
        match raw {
            ProjectionData {
                from,
                transform: Some(transform),
                orbits: None,
                orbits2: None,
                images: None,
            } => Projection::new(from, transform).map_err(|err| err.to_string()),
            ProjectionData {
                from,
                transform: None,
                orbits: Some(data),
                orbits2: None,
                images: None,
            } => {
                let basis =
                    OrbitBasis::new(data.order, data.momentum, data.orbits, &from)
                        .map_err(|err| err.to_string())?;
                Ok(Projection::structured(
                    from,
                    Kind::Orbits(Box::new(basis)),
                ))
            }
            ProjectionData {
                from,
                transform: None,
                orbits: None,
                orbits2: Some(data),
                images: None,
            } => {
                let basis =
                    Orbit2Basis::new(data.lx, data.ly, data.kx, data.ky, data.orbits, &from)
                        .map_err(|err| err.to_string())?;
                Ok(Projection::structured(
                    from,
                    Kind::Orbits2(Box::new(basis)),
                ))
            }
            ProjectionData {
                from,
                transform: None,
                orbits: None,
                orbits2: None,
                images: Some(data),
            } => {
                let basis =
                    ImageBasis::new(data.parity, data.image, data.phase, &from)
                        .map_err(|err| err.to_string())?;
                Ok(Projection::structured(
                    from,
                    Kind::Images(Box::new(basis)),
                ))
            }
            _ => Err(
                "Projection: exactly one of a transform, the orbits of a translation, the orbits of two translations and the images of an involution"
                    .to_owned(),
            ),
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

    /// A copy of the JSON `value` changed by the `change`.
    fn changed(
        value: &serde_json::Value,
        change: impl FnOnce(&mut serde_json::Value),
    ) -> serde_json::Value {
        let mut copy = value.clone();
        change(&mut copy);
        copy
    }

    /// A dense projection is written exactly as before, `from` then
    /// `transform`, inside a block too (the three strings were written
    /// by the derived serialization the structure had before its
    /// structured kinds came); the JSON of before reads back dense.
    #[test]
    fn the_dense_projection_is_written_as_before() {
        let sector = Sector::new(&space(), &[Charge::NFermion(2)]).expect("sector");
        let projection =
            Projection::new(sector, Matrix::from_real(1, 2, &[1.0, 0.0])).expect("projection");
        let json = r#"{"from":[3],"transform":{"rows":1,"cols":2,"data":[{"re":1.0,"im":0.0},{"re":0.0,"im":0.0}]}}"#;
        assert_eq!(serde_json::to_string(&projection).expect("json"), json);
        let identity = Projection::identity(Sector::new(&space(), &[]).expect("sector"));
        assert_eq!(
            serde_json::to_string(&identity).expect("json"),
            r#"{"from":[0,1,2,3],"transform":{"rows":4,"cols":4,"data":[{"re":1.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":1.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":1.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":1.0,"im":0.0}]}}"#
        );
        let odd = Sector::new(&space(), &[Charge::NFermion(1)]).expect("sector");
        let block = BlockBasis::Projected(Projection::identity(odd));
        assert_eq!(
            serde_json::to_string(&block).expect("json"),
            r#"{"Projected":{"from":[1,2],"transform":{"rows":2,"cols":2,"data":[{"re":1.0,"im":0.0},{"re":0.0,"im":0.0},{"re":0.0,"im":0.0},{"re":1.0,"im":0.0}]}}}"#
        );
        let back: Projection = serde_json::from_str(json).expect("the JSON of before");
        assert!(matches!(back.kind, Kind::Dense(_)));
        assert_eq!(back, projection);
    }

    /// A projection held as images and one held as orbits round trip
    /// through JSON with their canonical data alone, no transform in
    /// it; they read back equal, without the dense form generated.
    #[test]
    fn the_structured_projections_round_trip() {
        let all = Sector::new(&three(), &[]).expect("sector");
        let one = Sector::new(&three(), &[Charge::NFermion(1)]).expect("sector");
        let of_images = Projection::structured(
            all.clone(),
            Kind::Images(Box::new(images(&all, Parity::Odd))),
        );
        let of_orbits =
            Projection::structured(one.clone(), Kind::Orbits(Box::new(particle(&one, 3, 1))));
        for (projection, key) in [(&of_images, "images"), (&of_orbits, "orbits")] {
            let value = serde_json::to_value(projection).expect("json");
            let object = value.as_object().expect("object");
            assert!(object.get("transform").is_none(), "{key}");
            let keys: Vec<&str> = object.keys().map(String::as_str).collect();
            assert_eq!(keys, ["from", key]);
            let back: Projection = serde_json::from_value(value).expect("read");
            assert_eq!(back, *projection);
            assert!(back.dense.get().is_none());
            assert_eq!(back.len(), projection.len());
            let json = serde_json::to_string(projection).expect("json");
            assert!(!json.contains("transform"), "{key}");
        }
        let value = serde_json::to_value(&of_images).expect("json");
        assert_eq!(value["from"], serde_json::json!([0, 1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(value["images"]["parity"], serde_json::json!("Odd"));
        assert_eq!(
            value["images"]["image"],
            serde_json::json!([1, 0, 3, 2, 4, 5, 6, 7])
        );
        assert_eq!(
            value["images"]["phase"][0],
            serde_json::json!({"re": 1.0, "im": 0.0})
        );
        assert_eq!(
            value["images"]["phase"][2],
            serde_json::json!({"re": -1.0, "im": 0.0})
        );
        let value = serde_json::to_value(&of_orbits).expect("json");
        assert_eq!(value["from"], serde_json::json!([1, 2, 4]));
        assert_eq!(value["orbits"]["order"], serde_json::json!(3));
        assert_eq!(value["orbits"]["momentum"], serde_json::json!(1));
        assert_eq!(
            value["orbits"]["orbits"][0]["stabilizer"],
            serde_json::json!(1.0)
        );
        assert_eq!(
            value["orbits"]["orbits"][0]["path"],
            serde_json::json!([[0, {"re": 1.0, "im": 0.0}], [1, {"re": 1.0, "im": 0.0}], [2, {"re": 1.0, "im": 0.0}]])
        );
    }

    /// A structured projection is refused on reading when its data is
    /// not canonical: an `image` that is not an involution, phases that
    /// are not exactly `+1` or `-1`, phases of a pair that are not
    /// compatible, a length that is not the number of states, an index
    /// outside the sector, an order of zero, a momentum beyond the
    /// order, an empty orbit, a period that does not divide the order,
    /// a position outside the sector, an amplitude or a stabilizer sign
    /// that is not exactly `+1` or `-1`, a position in two orbits, an
    /// orbit the momentum does not hold; and a JSON naming two forms or
    /// none. The short orbit of the order four at the momentum one, of
    /// the period two and the stabilizer sign `-1`, is read.
    #[test]
    fn bad_structured_json_is_refused() {
        use serde_json::json;

        let all = Sector::new(&three(), &[]).expect("sector");
        let one = Sector::new(&three(), &[Charge::NFermion(1)]).expect("sector");
        let basis = images(&all, Parity::Even);
        let of_images =
            serde_json::to_value(Projection::structured(all, Kind::Images(Box::new(basis))))
                .expect("json");
        let basis = particle(&one, 3, 1);
        let of_orbits =
            serde_json::to_value(Projection::structured(one, Kind::Orbits(Box::new(basis))))
                .expect("json");
        let plus = json!({"re": 1.0, "im": 0.0});
        let cases: Vec<(serde_json::Value, &str)> = vec![
            (
                changed(&of_images, |v| {
                    v["images"]["image"] = json!([2, 0, 1, 3, 4, 5, 6, 7]);
                }),
                "not form an involution",
            ),
            (
                changed(&of_images, |v| {
                    v["images"]["phase"][0] = json!({"re": 0.0, "im": 1.0});
                    v["images"]["phase"][1] = json!({"re": 0.0, "im": -1.0});
                }),
                "is not +1 or -1",
            ),
            (
                changed(&of_images, |v| {
                    v["images"]["phase"][0] = json!({"re": 2.0, "im": 0.0});
                    v["images"]["phase"][1] = json!({"re": 0.5, "im": 0.0});
                }),
                "is not +1 or -1",
            ),
            (
                changed(&of_images, |v| {
                    v["images"]["phase"][1] = json!({"re": -1.0, "im": 0.0});
                }),
                "are not compatible",
            ),
            (
                changed(&of_images, |v| {
                    v["images"]["image"]
                        .as_array_mut()
                        .expect("the images")
                        .pop();
                }),
                "7 images and 8 phases for 8 states",
            ),
            (
                changed(&of_images, |v| v["images"]["image"][0] = json!(8)),
                "outside the sector",
            ),
            (
                changed(&of_orbits, |v| v["orbits"]["order"] = json!(0)),
                "not below the order 0",
            ),
            (
                changed(&of_orbits, |v| v["orbits"]["momentum"] = json!(3)),
                "not below the order 3",
            ),
            (
                changed(&of_orbits, |v| v["orbits"]["orbits"][0]["path"] = json!([])),
                "has the period 0",
            ),
            (
                changed(&of_orbits, |v| {
                    v["orbits"]["order"] = json!(4);
                    v["orbits"]["momentum"] = json!(0);
                }),
                "does not divide the order 4",
            ),
            (
                changed(&of_orbits, |v| {
                    v["orbits"]["orbits"][0]["path"][0][0] = json!(3)
                }),
                "outside the sector or from u32::MAX on",
            ),
            (
                changed(&of_orbits, |v| {
                    v["orbits"]["orbits"][0]["path"][0][1] = json!({"re": 0.0, "im": 1.0});
                }),
                "is not +1 or -1",
            ),
            (
                changed(&of_orbits, |v| {
                    v["orbits"]["orbits"][0]["path"][0][1] = json!({"re": 2.0, "im": 0.0});
                }),
                "is not +1 or -1",
            ),
            (
                changed(&of_orbits, |v| {
                    v["orbits"]["orbits"][0]["stabilizer"] = json!(0.0)
                }),
                "stabilizer sign 0 of the orbit 0 is not +1 or -1",
            ),
            (
                // the orbit of the period two at the momentum one of the order four, held with the sign `-1` only
                changed(&of_orbits, |v| {
                    v["orbits"]["order"] = json!(4);
                    v["orbits"]["momentum"] = json!(1);
                    v["orbits"]["orbits"][0]["path"] = json!([[0, plus], [1, plus]]);
                }),
                "does not hold the orbit",
            ),
            (
                // two orbits of the lowest position, at the momentum zero
                changed(&of_orbits, |v| {
                    v["orbits"]["momentum"] = json!(0);
                    v["orbits"]["orbits"] = json!([{"path": [[0, plus], [1, plus], [2, plus]], "stabilizer": 1.0}, {"path": [[0, plus]], "stabilizer": 1.0}]);
                }),
                "lies in two orbits",
            ),
            (
                changed(&of_orbits, |v| {
                    v["transform"] = json!({"rows": 3, "cols": 1, "data": [plus, plus, plus]});
                }),
                "exactly one of a transform",
            ),
            (
                changed(&of_orbits, |v| {
                    v.as_object_mut().expect("object").remove("orbits");
                }),
                "exactly one of a transform",
            ),
        ];
        for (value, fragment) in cases {
            let err =
                serde_json::from_value::<Projection>(value.clone()).expect_err("the JSON is read");
            assert!(err.to_string().contains(fragment), "{value}: {err}");
        }
        // the short orbit the integer quotient would refuse is read
        let short = changed(&of_orbits, |v| {
            v["orbits"]["order"] = json!(4);
            v["orbits"]["momentum"] = json!(1);
            v["orbits"]["orbits"][0]["path"] = json!([[0, plus], [1, plus]]);
            v["orbits"]["orbits"][0]["stabilizer"] = json!(-1.0);
        });
        let read: Projection = serde_json::from_value(short).expect("the short orbit");
        assert!(matches!(read.kind, Kind::Orbits(_)));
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
    /// comparison, the debug text and the serialization leave the dense
    /// form ungenerated; `transform` and `materialize` generate it once.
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
        let json = serde_json::to_string(&projection).expect("json");
        assert!(!json.contains("transform"));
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
