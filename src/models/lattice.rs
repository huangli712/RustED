//
// Project : RustED (风荷)
// File    : src/models/lattice.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : named Bravais lattices: their constructors, their distance
//           shells and their bonds
//

use std::cmp::Ordering;

use std::array::from_fn;

use fir::geometry::norm;

use crate::error::Error;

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

/// The kinds of named Bravais lattices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The chain.
    Chain,

    /// The square lattice.
    Square,

    /// The triangular lattice.
    Triangular,

    /// The honeycomb lattice.
    Honeycomb,

    /// The kagome lattice.
    Kagome,

    /// The cubic lattice.
    Cubic,

    /// The body-centred cubic lattice.
    Bcc,

    /// The face-centred cubic lattice.
    Fcc,
}

impl Kind {
    /// The name of the lattice: `chain`, `square`, `triangular`,
    /// `honeycomb`, `kagome`, `cubic`, `bcc` or `fcc`.
    fn name(self) -> &'static str {
        match self {
            Kind::Chain => "chain",
            Kind::Square => "square",
            Kind::Triangular => "triangular",
            Kind::Honeycomb => "honeycomb",
            Kind::Kagome => "kagome",
            Kind::Cubic => "cubic",
            Kind::Bcc => "bcc",
            Kind::Fcc => "fcc",
        }
    }

    /// The number of axes along which the lattice extends.
    fn axes(self) -> usize {
        match self {
            Kind::Chain => 1,
            Kind::Square | Kind::Triangular | Kind::Honeycomb | Kind::Kagome => 2,
            Kind::Cubic | Kind::Bcc | Kind::Fcc => 3,
        }
    }

    /// The number of sites in a cell.
    fn sites_per_cell(self) -> usize {
        match self {
            Kind::Chain | Kind::Square | Kind::Triangular | Kind::Cubic => 1,
            Kind::Honeycomb | Kind::Bcc => 2,
            Kind::Kagome => 3,
            Kind::Fcc => 4,
        }
    }

    /// The vectors of the cell: the hexagonal cell `(1, 0)` and
    /// `(1 / 2, sqrt(3) / 2)` for the lattices of the triangular cells,
    /// the cubic one otherwise.
    fn vectors(self) -> [[f64; 3]; 3] {
        match self {
            Kind::Triangular | Kind::Honeycomb | Kind::Kagome => {
                [[1.0, 0.0, 0.0], [0.5, height(), 0.0], [0.0, 0.0, 1.0]]
            }
            _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The volume of the cell: `sqrt(3) / 2` for the hexagonal cell and
    /// `1` otherwise.
    fn cell_volume(self) -> f64 {
        match self {
            Kind::Triangular | Kind::Honeycomb | Kind::Kagome => height(),
            _ => 1.0,
        }
    }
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
    kind: Kind,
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
            Kind::Chain,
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
        plane(Kind::Square, lx, ly, periodic, &[[0.0; 3]])
    }

    /// The triangular lattice of `lx` by `ly` cells, the vectors
    /// `(1, 0)` and `(1 / 2, sqrt(3) / 2)`, one site per cell and six
    /// neighbours at the distance `1`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn triangular(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane(Kind::Triangular, lx, ly, periodic, &[[0.0; 3]])
    }

    /// The honeycomb lattice on the cells of the triangular one, two
    /// sites per cell and three neighbours at the distance `1 / sqrt(3)`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn honeycomb(lx: usize, ly: usize, periodic: [bool; 2]) -> Result<Lattice, Error> {
        plane(
            Kind::Honeycomb,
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
            Kind::Kagome,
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
        cube(Kind::Cubic, l, &[[0.0; 3]])
    }

    /// The body-centred cubic lattice, the cubic cells with the corner
    /// and the body centre, eight neighbours at the distance `sqrt(3) / 2`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn bcc(l: usize) -> Result<Lattice, Error> {
        cube(Kind::Bcc, l, &[[0.0; 3], [0.5; 3]])
    }

    /// The face-centred cubic lattice, the cubic cells with the corner
    /// and the three centres of the faces, twelve neighbours at the
    /// distance `sqrt(2) / 2`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an edge of zero.
    pub fn fcc(l: usize) -> Result<Lattice, Error> {
        cube(
            Kind::Fcc,
            l,
            &[[0.0; 3], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        )
    }

    /// The name of the lattice: `chain`, `square`, `triangular`,
    /// `honeycomb`, `kagome`, `cubic`, `bcc` or `fcc`.
    pub fn name(&self) -> &'static str {
        self.kind.name()
    }

    /// The kind of the lattice.
    pub(super) fn kind(&self) -> Kind {
        self.kind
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
        self.cells() as f64 * self.kind.cell_volume()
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
    pub fn bonds(&self, shell: usize) -> Result<Vec<Bond>, Error> {
        let distance = self.distance(shell, "bonds")?;
        let vectors = self.kind.vectors();
        let offsets = offsets(self.periodic);
        let mut bonds = Vec::new();
        for from in 0..self.positions.len() {
            for to in 0..self.positions.len() {
                for offset in &offsets {
                    let image = translation(vectors, products(*offset, self.cells));
                    let vector =
                        from_fn(|k| image[k] + self.positions[to][k] - self.positions[from][k]);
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
    pub fn directed_bonds(&self, shell: usize) -> Result<Vec<Bond>, Error> {
        self.distance(shell, "directed_bonds")?;
        let mut bonds = Vec::new();
        for bond in self.bonds(shell)? {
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
        if axis >= self.kind.axes() {
            return Err(Error::InvalidInput(format!(
                "Lattice::shift: no axis {axis} on the {} lattice",
                self.name()
            )));
        }
        if !self.periodic[axis] {
            return Err(Error::InvalidInput(format!(
                "Lattice::shift: the {} lattice is open along the axis {axis}",
                self.name()
            )));
        }
        let per_cell = self.kind.sites_per_cell();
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
    /// Returns `Error::InvalidInput` for a shell the lattice does not
    /// have, the message naming `caller`.
    fn distance(&self, shell: usize, caller: &str) -> Result<f64, Error> {
        self.shells.get(shell).copied().ok_or_else(|| {
            Error::InvalidInput(format!(
                "Lattice::{caller}: the shell {shell} is not one of the {} shells",
                self.shells.len()
            ))
        })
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
pub(super) fn height() -> f64 {
    3.0f64.sqrt() / 2.0
}

/// The two-dimensional lattice `kind` of `lx` by `ly` cells with the
/// sites `basis` in each.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an edge of zero cells.
fn plane(
    kind: Kind,
    lx: usize,
    ly: usize,
    periodic: [bool; 2],
    basis: &[[f64; 3]],
) -> Result<Lattice, Error> {
    if lx == 0 || ly == 0 {
        return Err(Error::InvalidInput(format!(
            "Lattice::{}: {lx} by {ly} cells, an edge is zero",
            kind.name()
        )));
    }
    Ok(assemble(
        kind,
        [lx, ly, 1],
        [periodic[0], periodic[1], false],
        basis,
    ))
}

/// The cubic lattice `kind` of `l` by `l` by `l` cells with the sites
/// `basis` in each.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an edge of zero cells.
fn cube(kind: Kind, l: usize, basis: &[[f64; 3]]) -> Result<Lattice, Error> {
    if l == 0 {
        return Err(Error::InvalidInput(format!(
            "Lattice::{}: the edge is zero",
            kind.name()
        )));
    }
    Ok(assemble(kind, [l, l, l], [true; 3], basis))
}

/// The lattice of `cells` cells with the sites `basis` in each, with
/// its shells of distance counted from the site `0`.
fn assemble(kind: Kind, cells: [usize; 3], periodic: [bool; 3], basis: &[[f64; 3]]) -> Lattice {
    let vectors = kind.vectors();
    let mut positions = Vec::with_capacity(basis.len() * cells[0] * cells[1] * cells[2]);
    for a in 0..cells[0] {
        for b in 0..cells[1] {
            for c in 0..cells[2] {
                let origin = translation(vectors, [a as isize, b as isize, c as isize]);
                for site in basis {
                    positions.push(from_fn(|k| origin[k] + site[k]));
                }
            }
        }
    }
    let mut distances = Vec::new();
    for position in &positions {
        for offset in offsets(periodic) {
            let image = translation(vectors, products(offset, cells));
            let displacement = from_fn(|k| image[k] + position[k] - positions[0][k]);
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
        kind,
        cells,
        periodic,
        positions,
        shells,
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::fmt::Debug;

    use std::array::from_fn;

    /// The number of the bonds of the first shell leaving each site.
    fn coordinations(lattice: &Lattice) -> Vec<usize> {
        let mut count = vec![0; lattice.sites()];
        for bond in lattice.directed_bonds(0).expect("the first shell") {
            count[bond.from] += 1;
        }
        count
    }

    /// Every site of a periodic lattice has the coordination of its
    /// lattice.
    #[test]
    fn every_site_of_a_periodic_lattice_has_the_coordination_of_its_lattice() {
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
    fn the_first_shell_gives_its_bonds_and_twice_as_many_directed_bonds() {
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
                lattice.bonds(0).expect("the shell").len(),
                expected,
                "{}",
                lattice.name()
            );
            assert_eq!(
                lattice.directed_bonds(0).expect("the shell").len(),
                2 * expected
            );
        }
    }

    /// A ring of two sites has a double bond: the two sites are
    /// joined by both ways around the ring.
    #[test]
    fn a_ring_of_two_sites_has_a_double_bond() {
        let lattice = Lattice::chain(2, true).expect("the lattice");
        let bonds = lattice.bonds(0).expect("the shell");
        assert_eq!(bonds.len(), 2);
        for bond in &bonds {
            assert_eq!((bond.from, bond.to), (0, 1));
        }
        assert_eq!(bonds[0].vector[0], -1.0);
        assert_eq!(bonds[1].vector[0], 1.0);
    }

    /// The shells of the square lattice and the vectors of its bonds.
    #[test]
    fn the_square_lattice_gives_its_shells_and_the_vectors_of_its_bonds() {
        let lattice = Lattice::square(4, 4, [true; 2]).expect("the lattice");
        let distances = [1.0, 2.0f64.sqrt(), 2.0, 5.0f64.sqrt()];
        for (shell, distance) in distances.into_iter().enumerate() {
            assert!((lattice.shells[shell] - distance).abs() < TOLERANCE);
        }
        for shell in 0..lattice.shells() {
            let bonds = lattice.bonds(shell).expect("the shell");
            let directed = lattice.directed_bonds(shell).expect("the shell");
            assert_eq!(directed.len(), 2 * bonds.len());
            for bond in &directed {
                let period = from_fn::<f64, 3, _>(|k| {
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
                let step = from_fn::<f64, 3, _>(|k| {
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
    fn the_lattices_give_their_cells_sites_volumes_and_positions() {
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
    /// are reported as invalid inputs naming the function asked.
    #[test]
    fn wrong_requests_are_reported() {
        fn assert_invalid<T: Debug>(result: Result<T, Error>, name: &str) {
            match result {
                Err(Error::InvalidInput(message)) => {
                    assert!(message.starts_with(name), "{message}");
                }
                other => panic!("{other:?}"),
            }
        }
        assert_invalid(Lattice::chain(0, true), "Lattice::chain:");
        assert_invalid(Lattice::square(0, 1, [true; 2]), "Lattice::square:");
        assert_invalid(Lattice::square(1, 0, [true; 2]), "Lattice::square:");
        assert_invalid(Lattice::triangular(0, 1, [true; 2]), "Lattice::triangular:");
        assert_invalid(Lattice::honeycomb(0, 1, [true; 2]), "Lattice::honeycomb:");
        assert_invalid(Lattice::kagome(0, 1, [true; 2]), "Lattice::kagome:");
        assert_invalid(Lattice::cubic(0), "Lattice::cubic:");
        assert_invalid(Lattice::bcc(0), "Lattice::bcc:");
        assert_invalid(Lattice::fcc(0), "Lattice::fcc:");

        let lattice = Lattice::square(3, 3, [true; 2]).expect("the lattice");
        assert_invalid(lattice.bonds(99), "Lattice::bonds:");
        assert_invalid(lattice.directed_bonds(99), "Lattice::directed_bonds:");
        assert_invalid(lattice.shift(2), "Lattice::shift:");
        let open = Lattice::square(3, 3, [false; 2]).expect("the lattice");
        assert_invalid(open.shift(0), "Lattice::shift:");
        let open_chain = Lattice::chain(3, false).expect("the lattice");
        assert_invalid(open_chain.shift(0), "Lattice::shift:");
    }
}
