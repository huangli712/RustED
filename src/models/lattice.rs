//
// Project : RustED (风荷)
// File    : src/models/lattice.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : named Bravais lattices with their distance shells, bonds,
//           hopping flux and current operators
//

use std::cmp::Ordering;
use std::f64::consts::PI;

use crate::basis::{Factor, FactorId, Spin};
use crate::complex::Complex;
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};

/// The width within which two distances are one shell and within which
/// a bond lies on the shell of a given distance.
const TOLERANCE: f64 = 1e-9;

/// A bond of a lattice, from the site `from` to the site `to` or to
/// one of its periodic images.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    /// The site the bond starts from.
    pub from: usize,

    /// The site the bond ends on.
    pub to: usize,

    /// The displacement between the two points: the position of `to`
    /// minus the position of `from`, plus a period of the lattice in
    /// the periodic directions.
    pub vector: [f64; 3],
}

/// A named lattice of whole cells.
///
/// The lattice holds one block of `cells()` cells and the positions of
/// its sites. The sites are numbered cell by cell, the first axis
/// counted slowest, and within a cell in the order of the basis: the
/// site `(a, b)` of a square lattice is `a * ly + b`, and a lattice of
/// `k` sites per cell numbers the sites of the cell `c` from `k * c`.
/// A periodic direction joins the block to its own images, one period
/// being the extent of the block along the direction.
#[derive(Clone, Debug)]
pub struct Lattice {
    name: &'static str,
    cells: [usize; 3],
    periodic: [bool; 3],
    positions: Vec<[f64; 3]>,
    shells: Vec<f64>,
}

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

impl Lattice {
    /// The name of the lattice: `chain`, `square`, `triangular`,
    /// `honeycomb`, `kagome`, `cubic`, `bcc` or `fcc`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The number of sites.
    pub fn sites(&self) -> usize {
        self.positions.len()
    }

    /// The number of cells, the product of the cells along the three
    /// axes: the length for a chain.
    pub fn cells(&self) -> usize {
        self.cells[0] * self.cells[1] * self.cells[2]
    }

    /// The position of a site.
    ///
    /// # Panics
    /// Panics if `site` is not below the number of sites.
    pub fn position(&self, site: usize) -> [f64; 3] {
        self.positions[site]
    }

    /// The volume of the whole lattice: the number of cells times the
    /// volume of a cell, `sqrt(3) / 2` for the hexagonal cell and `1`
    /// otherwise.
    pub fn volume(&self) -> f64 {
        self.cells() as f64 * cell_volume(self.name)
    }

    /// The number of the shells of distance, met from the site `0` to
    /// every site and to its nearest periodic images; two distances
    /// within `1e-9` are one shell.
    pub fn shells(&self) -> usize {
        self.shells.len()
    }

    /// The geometric bonds on the shell of distance `shell`: every
    /// bond once, from the site of the smaller index. A bond and the
    /// reversed one are the same bond; two displacements between the
    /// same sites are two bonds, as on a ring of two sites.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` if `shell` is not a shell.
    pub fn neighbours(&self, shell: usize) -> Result<Vec<Bond>, Error> {
        let distance = self.distance(shell)?;
        let vectors = cell_vectors(self.name);
        let offsets = offsets(self.periodic);
        let mut bonds = Vec::new();
        for from in 0..self.positions.len() {
            for to in 0..self.positions.len() {
                for offset in &offsets {
                    let image = translation(vectors, products(*offset, self.cells));
                    let vector = std::array::from_fn(|k| {
                        image[k] + self.positions[to][k] - self.positions[from][k]
                    });
                    if (norm(vector) - distance).abs() <= TOLERANCE {
                        let bond = Bond { from, to, vector };
                        if representative(bond) == bond {
                            bonds.push(bond);
                        }
                    }
                }
            }
        }
        bonds.sort_by(|a, b| {
            a.from
                .cmp(&b.from)
                .then(a.to.cmp(&b.to))
                .then(compare(a.vector, b.vector))
        });
        Ok(bonds)
    }

    /// The bonds of the shell of distance `shell`, each in both
    /// directions: `(from, to, d)` and `(to, from, -d)`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` if `shell` is not a shell.
    pub fn directed(&self, shell: usize) -> Result<Vec<Bond>, Error> {
        let mut bonds = Vec::new();
        for bond in self.neighbours(shell)? {
            bonds.push(bond);
            bonds.push(reversed(bond));
        }
        Ok(bonds)
    }

    /// The image of every site after a translation by one cell along
    /// the axis `axis`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` if the lattice has no such axis
    /// or is open along it.
    pub fn shift(&self, axis: usize) -> Result<Vec<usize>, Error> {
        if axis >= self.axes() {
            return Err(Error::InvalidInput(format!(
                "Lattice::shift: no axis {axis} on the {} lattice",
                self.name
            )));
        }
        if !self.periodic[axis] {
            return Err(Error::InvalidInput(format!(
                "Lattice::shift: the {} lattice is open along the axis {axis}",
                self.name
            )));
        }
        let per_cell = self.per_cell();
        Ok((0..self.sites())
            .map(|site| {
                let (cell, basis) = (site / per_cell, site % per_cell);
                let mut coordinates = self.coordinates(cell);
                coordinates[axis] = (coordinates[axis] + 1) % self.cells[axis];
                self.cell_of(coordinates) * per_cell + basis
            })
            .collect())
    }

    /// The distance of a shell.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a shell the lattice does not have.
    fn distance(&self, shell: usize) -> Result<f64, Error> {
        self.shells.get(shell).copied().ok_or_else(|| {
            Error::InvalidInput(format!(
                "Lattice::neighbours: the shell {shell} is not one of the {} shells",
                self.shells.len()
            ))
        })
    }

    /// The number of axes along which the lattice extends.
    fn axes(&self) -> usize {
        match self.name {
            "chain" => 1,
            "square" | "triangular" | "honeycomb" | "kagome" => 2,
            _ => 3,
        }
    }

    /// The number of sites in a cell.
    fn per_cell(&self) -> usize {
        match self.name {
            "honeycomb" | "bcc" => 2,
            "kagome" => 3,
            "fcc" => 4,
            _ => 1,
        }
    }

    /// The coordinates of the cell of the index `cell`.
    fn coordinates(&self, cell: usize) -> [usize; 3] {
        let rest = cell / self.cells[2];
        [
            rest / self.cells[1],
            rest % self.cells[1],
            cell % self.cells[2],
        ]
    }

    /// The index of the cell of the coordinates `coordinates`.
    fn cell_of(&self, coordinates: [usize; 3]) -> usize {
        (coordinates[0] * self.cells[1] + coordinates[1]) * self.cells[2] + coordinates[2]
    }
}

/// The height of the hexagonal cell, `sqrt(3) / 2`.
fn height() -> f64 {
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
fn cell_vectors(name: &str) -> [[f64; 3]; 3] {
    match name {
        "triangular" | "honeycomb" | "kagome" => {
            [[1.0, 0.0, 0.0], [0.5, height(), 0.0], [0.0, 0.0, 1.0]]
        }
        _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

/// The volume of the cell of the named lattice.
fn cell_volume(name: &str) -> f64 {
    match name {
        "triangular" | "honeycomb" | "kagome" => height(),
        _ => 1.0,
    }
}

/// The offsets of the periodic images: `-1` to `1` period along a
/// periodic direction and none along an open one.
fn offsets(periodic: [bool; 3]) -> Vec<[isize; 3]> {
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
fn products(offset: [isize; 3], cells: [usize; 3]) -> [isize; 3] {
    [
        offset[0] * cells[0] as isize,
        offset[1] * cells[1] as isize,
        offset[2] * cells[2] as isize,
    ]
}

/// The vector `counts[0] * vectors[0] + counts[1] * vectors[1] +
/// counts[2] * vectors[2]`.
fn translation(vectors: [[f64; 3]; 3], counts: [isize; 3]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for k in 0..3 {
        for axis in 0..3 {
            sum[axis] += counts[k] as f64 * vectors[k][axis];
        }
    }
    sum
}

/// The length of a vector.
fn norm(vector: [f64; 3]) -> f64 {
    vector[0].hypot(vector[1]).hypot(vector[2])
}

/// The lexicographic order of two vectors, the equal zero and the
/// negative zero being one.
fn compare(a: [f64; 3], b: [f64; 3]) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// The bond from `to` to `from`.
fn reversed(bond: Bond) -> Bond {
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
fn representative(bond: Bond) -> Bond {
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

/// The hopping of a lattice model by shells of distance, and the flux
/// through the lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Hopping {
    /// The hopping amplitude `t[s]` of the shell `s` of distance, taken
    /// as it is: a bond `(i, j)` of the shell contributes
    /// `t[s] (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`. The shells
    /// beyond those of the lattice are not used.
    pub t: Vec<f64>,

    /// The flux in units of `2 pi`: on a periodic chain the flux through
    /// the whole ring, carried by the bond across the boundary; on the
    /// square and the cubic lattice the flux through one plaquette in
    /// the Landau gauge, `flux lx ly` flux quanta in all and so a whole
    /// number; zero on the other lattices and on an open chain.
    pub flux: f64,
}

/// A hopping over one bond: from the site `from` to the site `to`, with
/// its amplitude, its phase and the displacement of the bond.
pub(super) struct Step {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) amplitude: f64,
    pub(super) phase: f64,
    pub(super) vector: [f64; 3],
}

/// The current operator `J_axis = dH / dA` at the vector potential
/// zero: under the Peierls substitution `phi -> phi + A d_axis` on
/// every bond, the first derivative of the hopping of the lattice with
/// respect to `A`, a bond `(i, j, d)` of the shell `s` contributing
/// `i t[s] d_axis (e^{i phi} c^dag_i c_j - e^{-i phi} c^dag_j c_i)` per
/// spin. A bond across the axis writes no term, its terms being of the
/// coefficient zero; a hopping that is not a number keeps its terms.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub fn current(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
    current_at(lattice, hopping, axis, 0.0)
}

/// The kinetic energy of the bonds `tau_axis = d^2H / dA^2` at the
/// vector potential zero: under the Peierls substitution
/// `phi -> phi + A d_axis` on every bond, the second derivative of the
/// hopping of the lattice with respect to `A`, a bond `(i, j, d)` of
/// the shell `s` contributing
/// `- t[s] d_axis^2 (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`
/// per spin. A bond across the axis writes no term, its terms being of
/// the coefficient zero; a hopping that is not a number keeps its terms.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub fn bond_kinetic(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "bond_kinetic", axis, 0.0, 2)
}

/// The current operator at the vector potential `a` along the axis
/// `axis`: the first derivative of the Peierls phases of the bonds with
/// respect to `a`. The vector potential zero gives `current`. The terms
/// of a bond across the axis are left out as in `current`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub(crate) fn current_at(
    lattice: &Lattice,
    hopping: &Hopping,
    axis: usize,
    a: f64,
) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "current_at", axis, a, 1)
}

/// The factors of `sites` sites with one mode of each spin, the mode
/// `2 * site + spin`.
pub(super) fn fermions(sites: usize) -> Vec<Factor> {
    (0..2 * sites)
        .map(|index| Factor::Fermion {
            site: index / 2,
            orbital: 0,
            spin: if index % 2 == 0 { Spin::Up } else { Spin::Down },
        })
        .collect()
}

/// The mode of the spin `spin` on the site `site`, the spin `0` up and
/// `1` down.
pub(super) fn at(site: usize, spin: usize) -> FactorId {
    FactorId::new(2 * site + spin)
}

/// The terms of `- mu N` over the `sites` sites.
pub(super) fn chemical_potential(sites: usize, mu: f64) -> Vec<Term> {
    let mut terms = Vec::new();
    if mu != 0.0 {
        for site in 0..sites {
            for spin in 0..2 {
                terms.push(Term::new(
                    Complex::from(-mu),
                    vec![Elem::Number(at(site, spin))],
                ));
            }
        }
    }
    terms
}

/// The extent of the lattice along the axis `axis`: one more than the
/// largest coordinate of a site.
fn extent(lattice: &Lattice, axis: usize) -> f64 {
    (0..lattice.sites())
        .map(|site| lattice.position(site)[axis])
        .fold(0.0, f64::max)
        + 1.0
}

/// Whether the first shell of the lattice holds a bond across the
/// boundary along the axis `axis`.
///
/// # Errors
///
/// Returns the errors of `Lattice::neighbours`.
fn wraps(lattice: &Lattice, axis: usize) -> Result<bool, Error> {
    Ok(lattice.shells() > 0
        && lattice
            .neighbours(0)?
            .iter()
            .any(|bond| bond.vector[axis] < -0.5))
}

/// Check the flux `flux` for the lattice: free on a periodic chain, a
/// whole number of flux quanta over the plaquettes of the square and
/// the cubic lattice, and refused elsewhere.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a flux on a chain that is not periodic,
/// for a number of flux quanta on the plaquettes that is not whole and for a
/// lattice of neither kind, and the errors of `wraps`.
fn check_flux(name: &str, lattice: &Lattice, flux: f64) -> Result<(), Error> {
    if flux == 0.0 {
        return Ok(());
    }
    let plaquettes = match lattice.name() {
        "chain" => {
            if !wraps(lattice, 0)? {
                return Err(Error::InvalidInput(format!(
                    "{name}: the flux needs a periodic chain"
                )));
            }
            return Ok(());
        }
        "square" => lattice.cells() as f64,
        "cubic" => extent(lattice, 0).powi(2),
        _ => {
            return Err(Error::InvalidInput(format!(
                "{name}: the flux needs a periodic chain, a square or a cubic lattice"
            )));
        }
    };
    let total = flux * plaquettes;
    if (total - total.round()).abs() > 1e-9 {
        return Err(Error::InvalidInput(format!(
            "{name}: {flux} flux quanta on {plaquettes} plaquettes is not a whole number"
        )));
    }
    Ok(())
}

/// The phase of the hopping over the bond `bond` of the first shell
/// under the flux `flux`: the whole flux of the ring on the bond across
/// the boundary of a chain; on the square and the cubic lattice the
/// Landau gauge, `f x` on a bond along `+y` in the column `x`, `- f lx y`
/// on the bond along `+x` across the boundary in the row `y`, with
/// `f = 2 pi flux`, the bonds being taken from the site of the smaller
/// index; zero on the other bonds.
fn flux_phase(lattice: &Lattice, bond: &Bond, flux: f64) -> f64 {
    let f = 2.0 * PI * flux;
    let step = |axis: usize| bond.vector[axis].round() as i32;
    let (along_x, along_y) = (step(0), step(1));
    match lattice.name() {
        "chain" if along_x < 0 => f,
        "square" | "cubic" => {
            let from = lattice.position(bond.from);
            if along_y > 0 {
                f * from[0]
            } else if along_y < 0 {
                -f * from[0]
            } else if along_x < 0 {
                f * extent(lattice, 0) * from[1]
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

/// The hoppings over the bonds of the shells `0 .. hopping.t.len()` of
/// the lattice, each with the phase of the flux and the Peierls phase
/// `a d_axis` of the vector potential `a`.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an axis that is not one of the three, and
/// the errors of `check_flux` and of `Lattice::neighbours`.
pub(super) fn steps(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
) -> Result<Vec<Step>, Error> {
    if axis >= 3 {
        return Err(Error::InvalidInput(format!(
            "{name}: the axis {axis} is not one of the three axes"
        )));
    }
    check_flux(name, lattice, hopping.flux)?;
    let mut out = Vec::new();
    for shell in 0..hopping.t.len().min(lattice.shells()) {
        // a shell of the amplitude zero gives terms of the coefficient
        // zero in every order: left out
        if hopping.t[shell] == 0.0 {
            continue;
        }
        for bond in lattice.neighbours(shell)? {
            let flux = if shell == 0 {
                flux_phase(lattice, &bond, hopping.flux)
            } else {
                0.0
            };
            out.push(Step {
                from: bond.from,
                to: bond.to,
                amplitude: hopping.t[shell],
                phase: flux + a * bond.vector[axis],
                vector: bond.vector,
            });
        }
    }
    Ok(out)
}

/// The hopping terms of the lattice: `order` `0` gives the hopping,
/// `1` its first and `2` its second derivative with respect to the
/// vector potential `a` along the axis `axis`.
///
/// # Errors
///
/// Returns the errors of `steps`.
pub(super) fn bond_terms(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
    order: usize,
) -> Result<Expr, Error> {
    let mut terms = Vec::new();
    for step in steps(lattice, hopping, name, axis, a)? {
        let forward = Complex::from_polar(step.amplitude, step.phase);
        let backward = forward.conj();
        let (forward, backward) = match order {
            0 => (forward, backward),
            1 => {
                let d = step.vector[axis];
                (forward * Complex::I * d, backward * Complex::I * (-d))
            }
            _ => {
                let d = step.vector[axis] * step.vector[axis];
                (forward * (-d), backward * (-d))
            }
        };
        // a bond across the axis gives terms of the coefficient zero in the
        // two orders of the derivative: left out, a coefficient that is not
        // a number staying
        if forward == Complex::ZERO && backward == Complex::ZERO {
            continue;
        }
        for spin in 0..2 {
            let (i, j) = (at(step.from, spin), at(step.to, spin));
            terms.push(Term::new(
                forward,
                vec![Elem::Create(i), Elem::Annihilate(j)],
            ));
            terms.push(Term::new(
                backward,
                vec![Elem::Create(j), Elem::Annihilate(i)],
            ));
        }
    }
    Ok(Expr::from_terms(terms))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Sector, Space};
    use crate::linalg::Matrix;
    use crate::models::Model;

    use crate::models::hubbard_peierls;

    /// The dense Hamiltonian of the model on the sector of the charges.
    fn block(model: &Model, charges: &[Charge]) -> Matrix {
        let sector = Sector::new(&model.space, charges).expect("sector");
        model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble")
    }

    /// The dense matrix of an operator on the sector of the charges of
    /// `sites` sites with one mode of each spin.
    fn operator_block(operator: &Expr, sites: usize, charges: &[Charge]) -> Matrix {
        let space = Space::new(fermions(sites)).expect("space");
        let sector = Sector::new(&space, charges).expect("sector");
        operator
            .assemble(&space, &sector, &sector, 0.0)
            .expect("assemble")
    }

    /// The largest distance between two matrices.
    fn distance(a: &Matrix, b: &Matrix) -> f64 {
        (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| (a.get(i, j) - b.get(i, j)).abs()))
            .fold(0.0, f64::max)
    }

    /// The largest departure of a matrix from Hermiticity.
    fn hermiticity(m: &Matrix) -> f64 {
        (0..m.nrows())
            .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
            .fold(0.0, f64::max)
    }

    /// The matrix `x a + y b + z c`.
    fn blend(a: &Matrix, x: f64, b: &Matrix, y: f64, c: &Matrix, z: f64) -> Matrix {
        let mut out = Matrix::zeros_shape(a.nrows(), a.ncols());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                out.set(i, j, a.get(i, j) * x + b.get(i, j) * y + c.get(i, j) * z);
            }
        }
        out
    }

    /// The number of the bonds of the first shell leaving each site.
    fn coordinations(lattice: &Lattice) -> Vec<usize> {
        let mut count = vec![0; lattice.sites()];
        for bond in lattice.directed(0).expect("the first shell") {
            count[bond.from] += 1;
        }
        count
    }

    /// Every site of a periodic lattice has the coordination of its
    /// lattice.
    #[test]
    fn coordination_numbers_of_the_periodic_lattices() {
        let cases = [
            (Lattice::chain(4, true), 2),
            (Lattice::square(3, 4, [true; 2]), 4),
            (Lattice::triangular(3, 4, [true; 2]), 6),
            (Lattice::honeycomb(3, 4, [true; 2]), 3),
            (Lattice::kagome(3, 4, [true; 2]), 4),
            (Lattice::cubic(3), 6),
            (Lattice::bcc(3), 8),
            (Lattice::fcc(3), 12),
        ];
        for (lattice, expected) in cases {
            let lattice = lattice.expect("the lattice");
            assert!(
                coordinations(&lattice)
                    .iter()
                    .all(|&count| count == expected),
                "{}",
                lattice.name()
            );
        }
    }

    /// An open chain has one bond on each end and two in between.
    #[test]
    fn an_open_chain_has_two_ends() {
        let lattice = Lattice::chain(5, false).expect("the lattice");
        assert_eq!(coordinations(&lattice), [1, 2, 2, 2, 1]);
    }

    /// The number of the bonds of the first shell, and twice as many
    /// directed bonds.
    #[test]
    fn bond_counts_of_the_periodic_lattices() {
        let cases = [
            (Lattice::chain(5, true), 5),
            (Lattice::square(3, 4, [true; 2]), 24),
            (Lattice::triangular(3, 4, [true; 2]), 36),
            (Lattice::honeycomb(3, 4, [true; 2]), 36),
            (Lattice::kagome(3, 4, [true; 2]), 72),
            (Lattice::cubic(3), 81),
            (Lattice::bcc(3), 216),
            (Lattice::fcc(3), 648),
        ];
        for (lattice, expected) in cases {
            let lattice = lattice.expect("the lattice");
            assert_eq!(
                lattice.neighbours(0).expect("the shell").len(),
                expected,
                "{}",
                lattice.name()
            );
            assert_eq!(lattice.directed(0).expect("the shell").len(), 2 * expected);
        }
    }

    /// A ring of two sites has a double bond: the two sites are
    /// joined by both ways around the ring.
    #[test]
    fn a_ring_of_two_sites_has_a_double_bond() {
        let lattice = Lattice::chain(2, true).expect("the lattice");
        let bonds = lattice.neighbours(0).expect("the shell");
        assert_eq!(bonds.len(), 2);
        for bond in &bonds {
            assert_eq!((bond.from, bond.to), (0, 1));
        }
        assert_eq!(bonds[0].vector[0], -1.0);
        assert_eq!(bonds[1].vector[0], 1.0);
    }

    /// The shells of the square lattice and the vectors of its bonds.
    #[test]
    fn shells_and_vectors_of_the_square_lattice() {
        let lattice = Lattice::square(4, 4, [true; 2]).expect("the lattice");
        let distances = [1.0, 2.0f64.sqrt(), 2.0, 5.0f64.sqrt()];
        for (shell, distance) in distances.into_iter().enumerate() {
            assert!((lattice.shells[shell] - distance).abs() < TOLERANCE);
        }
        for shell in 0..lattice.shells() {
            let bonds = lattice.neighbours(shell).expect("the shell");
            let directed = lattice.directed(shell).expect("the shell");
            assert_eq!(directed.len(), 2 * bonds.len());
            for bond in &directed {
                let period = std::array::from_fn::<f64, 3, _>(|k| {
                    bond.vector[k] - (lattice.position(bond.to)[k] - lattice.position(bond.from)[k])
                });
                for value in period.iter().take(2) {
                    let count = value / 4.0;
                    assert!(count.abs() <= 1.0);
                    assert!((count.round() * 4.0 - value).abs() < TOLERANCE);
                }
                assert!(period[2].abs() < TOLERANCE);
            }
        }
    }

    /// The shift maps every site onto the site one cell further.
    #[test]
    fn the_shift_moves_every_site_by_one_cell() {
        let ring = Lattice::chain(5, true).expect("the lattice");
        assert_eq!(ring.shift(0).expect("periodic"), [1, 2, 3, 4, 0]);

        let lattice = Lattice::square(3, 4, [true; 2]).expect("the lattice");
        for axis in 0..2 {
            let shift = lattice.shift(axis).expect("periodic");
            for (site, &image) in shift.iter().enumerate() {
                let step = std::array::from_fn::<f64, 3, _>(|k| {
                    lattice.position(image)[k] - lattice.position(site)[k]
                });
                let forward = (step[axis] - 1.0).abs() < TOLERANCE;
                let around = (step[axis] + lattice.cells[axis] as f64 - 1.0).abs() < TOLERANCE;
                assert!(forward || around, "{step:?}");
                assert!(step[1 - axis].abs() < TOLERANCE);
            }
        }

        let honeycomb = Lattice::honeycomb(3, 4, [true; 2]).expect("the lattice");
        for axis in 0..2 {
            let shift = honeycomb.shift(axis).expect("periodic");
            assert!(
                shift
                    .iter()
                    .enumerate()
                    .all(|(site, &image)| image % 2 == site % 2)
            );
            let twice: Vec<usize> = shift.iter().map(|&site| shift[site]).collect();
            assert_ne!(twice, (0..honeycomb.sites()).collect::<Vec<_>>());
        }
    }

    /// The cells, the sites, the volumes and the positions of the
    /// lattices.
    #[test]
    fn cells_sites_and_volumes() {
        let hexagonal = 12.0 * height();
        let cases = [
            (Lattice::chain(5, false).expect("the lattice"), 5, 5, 5.0),
            (
                Lattice::square(3, 4, [true; 2]).expect("the lattice"),
                12,
                12,
                12.0,
            ),
            (
                Lattice::triangular(3, 4, [true; 2]).expect("the lattice"),
                12,
                12,
                hexagonal,
            ),
            (
                Lattice::honeycomb(3, 4, [true; 2]).expect("the lattice"),
                12,
                24,
                hexagonal,
            ),
            (
                Lattice::kagome(3, 4, [true; 2]).expect("the lattice"),
                12,
                36,
                hexagonal,
            ),
            (Lattice::cubic(2).expect("the lattice"), 8, 8, 8.0),
            (Lattice::bcc(2).expect("the lattice"), 8, 16, 8.0),
            (Lattice::fcc(2).expect("the lattice"), 8, 32, 8.0),
        ];
        for (lattice, cells, sites, volume) in cases {
            assert_eq!(lattice.cells(), cells);
            assert_eq!(lattice.sites(), sites);
            assert!((lattice.volume() - volume).abs() < 1e-12);
            assert_eq!(lattice.position(0), [0.0; 3]);
        }
        let fcc = Lattice::fcc(1).expect("the lattice");
        assert_eq!(fcc.position(3), [0.0, 0.5, 0.5]);
        let kagome = Lattice::kagome(1, 1, [false; 2]).expect("the lattice");
        assert_eq!(kagome.position(2), [0.25, height() / 2.0, 0.0]);
    }

    /// A zero edge, an unknown shell, a missing axis and an open axis
    /// are reported as invalid inputs.
    #[test]
    fn wrong_requests_are_reported() {
        let invalid = |result: Result<Lattice, Error>, name: &str| match result {
            Err(Error::InvalidInput(message)) => {
                assert!(message.starts_with(name), "{message}");
            }
            other => panic!("{other:?}"),
        };
        invalid(Lattice::chain(0, true), "Lattice::chain:");
        invalid(Lattice::square(0, 1, [true; 2]), "Lattice::square:");
        invalid(Lattice::square(1, 0, [true; 2]), "Lattice::square:");
        invalid(Lattice::triangular(0, 1, [true; 2]), "Lattice::triangular:");
        invalid(Lattice::honeycomb(0, 1, [true; 2]), "Lattice::honeycomb:");
        invalid(Lattice::kagome(0, 1, [true; 2]), "Lattice::kagome:");
        invalid(Lattice::cubic(0), "Lattice::cubic:");
        invalid(Lattice::bcc(0), "Lattice::bcc:");
        invalid(Lattice::fcc(0), "Lattice::fcc:");

        let lattice = Lattice::square(3, 3, [true; 2]).expect("the lattice");
        assert!(matches!(
            lattice.neighbours(99),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(lattice.shift(2), Err(Error::InvalidInput(_))));
        let open = Lattice::square(3, 3, [false; 2]).expect("the lattice");
        assert!(matches!(open.shift(0), Err(Error::InvalidInput(_))));
        let open_chain = Lattice::chain(3, false).expect("the lattice");
        assert!(matches!(open_chain.shift(0), Err(Error::InvalidInput(_))));

        let plain = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        assert!(matches!(
            current(&lattice, &plain, 3),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            bond_kinetic(&lattice, &plain, 3),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The current and the kinetic energy of the bonds are the first
    /// and the second derivative of the Peierls Hamiltonian with
    /// respect to the vector potential.
    #[test]
    fn current_and_bond_kinetic_are_the_peierls_derivatives() {
        let charges = [Charge::NUp(1), Charge::NDown(1)];
        let h = 1e-4;
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 1.0 / 3.0,
        };
        let (u, mu) = ([4.0; 9], 0.5);
        let hamiltonian = |axis: usize, a: f64| {
            block(
                &hubbard_peierls(&lattice, &hopping, &u, mu, axis, a).expect("model"),
                &charges,
            )
        };
        for axis in 0..2 {
            let j = operator_block(
                &current(&lattice, &hopping, axis).expect("current"),
                9,
                &charges,
            );
            let tau = operator_block(
                &bond_kinetic(&lattice, &hopping, axis).expect("kinetic"),
                9,
                &charges,
            );
            assert!(hermiticity(&j) < 1e-14);
            assert!(hermiticity(&tau) < 1e-14);
            let (plus, zero, minus) = (
                hamiltonian(axis, h),
                hamiltonian(axis, 0.0),
                hamiltonian(axis, -h),
            );
            let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
            assert!(distance(&first, &j) < 1e-7);
            let second = blend(
                &plus,
                1.0 / (h * h),
                &zero,
                -2.0 / (h * h),
                &minus,
                1.0 / (h * h),
            );
            assert!(distance(&second, &tau) < 1e-7);
        }

        // an open chain without flux, from a Hamiltonian written by hand
        let chain = Lattice::chain(4, false).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let hand = |a: f64| {
            let mut terms = Vec::new();
            for bond in chain.neighbours(0).expect("bonds") {
                for spin in 0..2 {
                    let (x, y) = (at(bond.from, spin), at(bond.to, spin));
                    let z = Complex::from_polar(1.0, a * bond.vector[0]);
                    terms.push(Term::new(z, vec![Elem::Create(x), Elem::Annihilate(y)]));
                    terms.push(Term::new(
                        z.conj(),
                        vec![Elem::Create(y), Elem::Annihilate(x)],
                    ));
                }
            }
            operator_block(&Expr::from_terms(terms), 4, &charges)
        };
        let j = operator_block(&current(&chain, &hopping, 0).expect("current"), 4, &charges);
        let (plus, zero, minus) = (hand(h), hand(0.0), hand(-h));
        let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
        assert!(distance(&first, &j) < 1e-7);
    }

    /// A bond across the axis gives terms of the coefficient zero to
    /// the current and to the kinetic energy of the bonds, left out;
    /// a hopping that is not a number keeps its terms.
    #[test]
    fn current_and_kinetic_leave_out_zero_coefficients() {
        let hopping = |t: f64| Hopping {
            t: vec![t],
            flux: 0.0,
        };
        let square = Lattice::square(3, 3, [true; 2]).expect("square");
        let bonds = square.neighbours(0).expect("bonds");
        let along = |axis: usize| bonds.iter().filter(|bond| bond.vector[axis] != 0.0).count();
        let number = |operator: &Expr| operator.terms.len();
        for axis in 0..2 {
            let operator = current(&square, &hopping(1.0), axis).expect("current");
            assert_eq!(number(&operator), 4 * along(axis));
            let kinetic = bond_kinetic(&square, &hopping(1.0), axis).expect("kinetic");
            assert_eq!(number(&kinetic), 4 * along(axis));
            // a coefficient that is not a number is not zero: left in
            let undefined = current(&square, &hopping(f64::NAN), axis).expect("not a number");
            assert_eq!(number(&undefined), 4 * bonds.len());
            // a coefficient that is tiny is not zero either: left in
            let tiny = current(&square, &hopping(1e-13), axis).expect("tiny");
            assert_eq!(number(&tiny), 4 * along(axis));
        }
        // the axis normal to the plane: no bond along it, no term
        let normal = current(&square, &hopping(1.0), 2).expect("current");
        assert_eq!(number(&normal), 0);
    }

    /// The current and the kinetic energy of the bonds along an axis are,
    /// to the bit, those of the terms over every bond of the lattice, the
    /// bonds across the axis included with the coefficient zero.
    #[test]
    fn the_terms_left_out_change_no_operator() {
        let square = Lattice::square(3, 3, [true; 2]).expect("square");
        let (t, flux) = (1.3, 1.0 / 3.0);
        let hopping = Hopping { t: vec![t], flux };
        let charges = [Charge::NUp(2), Charge::NDown(2)];
        for axis in 0..3 {
            let built = [
                current(&square, &hopping, axis).expect("current"),
                bond_kinetic(&square, &hopping, axis).expect("kinetic"),
            ];
            for (order, operator) in built.iter().enumerate() {
                let mut terms = Vec::new();
                for bond in square.neighbours(0).expect("bonds") {
                    let forward = Complex::from_polar(t, flux_phase(&square, &bond, flux));
                    let backward = forward.conj();
                    let (forward, backward) = match order {
                        0 => {
                            let d = bond.vector[axis];
                            (forward * Complex::I * d, backward * Complex::I * (-d))
                        }
                        _ => {
                            let d = bond.vector[axis] * bond.vector[axis];
                            (forward * (-d), backward * (-d))
                        }
                    };
                    for spin in 0..2 {
                        let (i, j) = (at(bond.from, spin), at(bond.to, spin));
                        terms.push(Term::new(
                            forward,
                            vec![Elem::Create(i), Elem::Annihilate(j)],
                        ));
                        terms.push(Term::new(
                            backward,
                            vec![Elem::Create(j), Elem::Annihilate(i)],
                        ));
                    }
                }
                let every = operator_block(&Expr::from_terms(terms), 9, &charges);
                let left_out = operator_block(operator, 9, &charges);
                assert_eq!(left_out, every, "the axis {axis}, the order {}", order + 1);
            }
        }
    }
}
