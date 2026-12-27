//
// Project : RustED (风荷)
// File    : src/models/lattice_build.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : named Bravais lattice constructors
//

use crate::error::Error;
use crate::models::lattice::Lattice;

use crate::models::lattice::{assemble, height};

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
