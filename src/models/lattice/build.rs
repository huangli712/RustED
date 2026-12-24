//
// Project : RustED (风荷)
// File    : src/models/lattice/build.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the construction of the named Bravais lattices and the geometry of
//           their cells
//

use std::cmp::Ordering;

use crate::error::Error;
use crate::models::lattice::{Bond, Lattice};

/// The width within which two distances are one shell and within which
/// a bond lies on the shell of a given distance.
pub(super) const TOLERANCE: f64 = 1e-9;

impl Lattice {
    /// The chain of `length` sites at `x = 0 .. length`, the bond of the
    /// length `1`, periodic when `periodic` is set.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a length of zero.
    pub fn chain(length: usize, periodic: bool) -> Result<Lattice, Error> {
        if length == 0 {
            return Err(Error::InvalidInput(
                "Lattice::chain: the length is zero".to_owned(),
            ));
        }
        Ok(assemble(
            "chain",
            [length, 1, 1],
            [periodic, false, false],
            &[[0.0; 3]],
        ))
    }

    /// The square lattice of `lx` by `ly` cells, the bond of the length
    /// `1`, periodic along the axes `0` and `1` as `periodic` says.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn square(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane("square", lx, ly, periodic, &[[0.0; 3]])
    }

    /// The triangular lattice of `lx` by `ly` cells, the vectors
    /// `(1, 0)` and `(1 / 2, sqrt(3) / 2)`, one site per cell and six
    /// neighbours at the distance `1`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn triangular(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane("triangular", lx, ly, periodic, &[[0.0; 3]])
    }

    /// The honeycomb lattice on the cells of the triangular one, two
    /// sites per cell and three neighbours at the distance `1 / sqrt(3)`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn honeycomb(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane(
            "honeycomb",
            lx,
            ly,
            periodic,
            &[[0.0; 3], [0.5, height() / 3.0, 0.0]],
        )
    }

    /// The kagome lattice on the cells of the triangular one, three sites
    /// per cell and four neighbours at the distance `1 / 2`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn kagome(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane(
            "kagome",
            lx,
            ly,
            periodic,
            &[[0.0; 3], [0.5, 0.0, 0.0], [0.25, height() / 2.0, 0.0]],
        )
    }

    /// The cubic lattice of `l` by `l` by `l` cells, periodic along the
    /// three axes, six neighbours at the distance `1`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn cubic(l: usize) -> Result<Lattice, Error> {
        cube("cubic", l, &[[0.0; 3]])
    }

    /// The body-centred cubic lattice, the cubic cells with the corner
    /// and the body centre, eight neighbours at the distance `sqrt(3) / 2`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn bcc(l: usize) -> Result<Lattice, Error> {
        cube("bcc", l, &[[0.0; 3], [0.5; 3]])
    }

    /// The face-centred cubic lattice, the cubic cells with the corner
    /// and the three centres of the faces, twelve neighbours at the
    /// distance `sqrt(2) / 2`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn fcc(l: usize) -> Result<Lattice, Error> {
        cube(
            "fcc",
            l,
            &[[0.0; 3], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
    }
}

/// The height of the hexagonal cell, `sqrt(3) / 2`.
pub(super) fn height() -> f64 {
    3.0f64.sqrt() / 2.0
}

/// The two-dimensional lattice `name` of `lx` by `ly` cells with the
/// sites `basis` in each.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an edge of zero cells.
fn plane(
    name: &'static str,
    lx: usize,
    ly: usize,
    periodic: [bool; 2],
    basis: &[[f64; 3]],
) -> Result<Lattice, Error> {
    if lx == 0 || ly == 0 {
        return Err(Error::InvalidInput(format!(
            "Lattice::{name}: {lx} by {ly} cells, an edge is zero"
        )));
    }
    Ok(assemble(
        name,
        [lx, ly, 1],
        [periodic[0], periodic[1], false],
        basis,
    ))
}

/// The cubic lattice `name` of `l` by `l` by `l` cells with the sites
/// `basis` in each.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an edge of zero cells.
fn cube(name: &'static str, l: usize, basis: &[[f64; 3]]) -> Result<Lattice, Error> {
    if l == 0 {
        return Err(Error::InvalidInput(format!(
            "Lattice::{name}: the edge is zero"
        )));
    }
    Ok(assemble(name, [l, l, l], [true; 3], basis))
}

/// The lattice of `cells` cells with the sites `basis` in each, with
/// its shells of distance counted from the site `0`.
fn assemble(
    name: &'static str,
    cells: [usize; 3],
    periodic: [bool; 3],
    basis: &[[f64; 3]],
) -> Lattice {
    let vectors = cell_vectors(name);
    let mut positions = Vec::with_capacity(basis.len() * cells[0] * cells[1] * cells[2]);
    for a in 0..cells[0] {
        for b in 0..cells[1] {
            for c in 0..cells[2] {
                let origin = translation(vectors, [a as isize, b as isize, c as isize]);
                for site in basis {
                    positions.push(std::array::from_fn(|k| origin[k] + site[k]));
                }
            }
        }
    }
    let mut distances = Vec::new();
    for position in &positions {
        for offset in offsets(periodic) {
            let image = translation(vectors, products(offset, cells));
            let displacement = std::array::from_fn(|k| image[k] + position[k] - positions[0][k]);
            let distance = norm(displacement);
            if distance > TOLERANCE {
                distances.push(distance);
            }
        }
    }
    distances.sort_by(f64::total_cmp);
    let mut shells = Vec::new();
    for distance in distances {
        if shells.last().is_none_or(|kept| distance - kept > TOLERANCE) {
            shells.push(distance);
        }
    }
    Lattice {
        name,
        cells,
        periodic,
        positions,
        shells,
    }
}

/// The vectors of the cell of the named lattice.
pub(super) fn cell_vectors(name: &str) -> [[f64; 3]; 3] {
    match name {
        "triangular" | "honeycomb" | "kagome" => {
            [[1.0, 0.0, 0.0], [0.5, height(), 0.0], [0.0, 0.0, 1.0]]
        }
        _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

/// The volume of the cell of the named lattice.
pub(super) fn cell_volume(name: &str) -> f64 {
    match name {
        "triangular" | "honeycomb" | "kagome" => height(),
        _ => 1.0,
    }
}

/// The offsets of the periodic images: `-1` to `1` period along a
/// periodic direction and none along an open one.
pub(super) fn offsets(periodic: [bool; 3]) -> Vec<[isize; 3]> {
    let span = |along: bool| {
        if along { -1..=1 } else { 0..=0 }
    };
    let mut offsets = Vec::new();
    for a in span(periodic[0]) {
        for b in span(periodic[1]) {
            for c in span(periodic[2]) {
                offsets.push([a, b, c]);
            }
        }
    }
    offsets
}

/// The numbers of cells the offsets `offset` amount to.
pub(super) fn products(offset: [isize; 3], cells: [usize; 3]) -> [isize; 3] {
    [
        offset[0] * cells[0] as isize,
        offset[1] * cells[1] as isize,
        offset[2] * cells[2] as isize,
    ]
}

/// The vector `counts[0] * vectors[0] + counts[1] * vectors[1] +
/// counts[2] * vectors[2]`.
pub(super) fn translation(vectors: [[f64; 3]; 3], counts: [isize; 3]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for k in 0..3 {
        for axis in 0..3 {
            sum[axis] += counts[k] as f64 * vectors[k][axis];
        }
    }
    sum
}

/// The length of a vector.
pub(super) fn norm(vector: [f64; 3]) -> f64 {
    vector[0].hypot(vector[1]).hypot(vector[2])
}

/// The lexicographic order of two vectors, the equal zero and the
/// negative zero being one.
pub(super) fn compare(a: [f64; 3], b: [f64; 3]) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// The bond from `to` to `from`.
pub(super) fn reversed(bond: Bond) -> Bond {
    Bond {
        from: bond.to,
        to: bond.from,
        vector: [-bond.vector[0], -bond.vector[1], -bond.vector[2]],
    }
}

/// The bond kept for the class of a bond under the equivalence of a
/// bond with the reversed one: the bond of the smaller `from`, and
/// for a bond of a site onto its own image the one of the smaller
/// vector.
pub(super) fn representative(bond: Bond) -> Bond {
    if bond.from < bond.to {
        bond
    } else if bond.from > bond.to {
        reversed(bond)
    } else if compare(bond.vector, reversed(bond).vector).is_le() {
        bond
    } else {
        reversed(bond)
    }
}
