//
// Project : RustED (风荷)
// File    : src/models/wannier90.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the hoppings Wannier90 writes to its hr.dat files, read and
//           folded onto a supercell
//

use std::fs::read_to_string;
use std::path::Path;

use fir::complex::Complex;

use crate::basis::{FactorId, Space};
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::Expr;

/// The largest number of degeneracies Wannier90 writes on one line.
const DEGENERACIES_A_LINE: usize = 15;

/// The hoppings of a Wannier90 `seedname_hr.dat` file: `H_ij(R)` for
/// `num_wann` Wannier functions on the `nrpts` lattice vectors `R`, with
/// their degeneracies. The hoppings are those of the file,
/// `H_ij(R) = <0 i| H |R j>`; the degeneracies are kept apart.
#[derive(Clone, Debug, PartialEq)]
pub struct WannierHr {
    /// Number of Wannier functions.
    pub num_wann: usize,

    /// The degeneracy of every lattice vector, the number of vectors of
    /// the same length.
    pub degeneracies: Vec<f64>,

    /// The lattice vectors, in units of the lattice constants, in the
    /// order of the file.
    pub points: Vec<[i32; 3]>,

    /// `hoppings[k]` is the `num_wann x num_wann` matrix `H_ij(R_k)`.
    pub hoppings: Vec<Matrix>,
}

impl WannierHr {
    /// The hoppings of the file at the `path`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the file cannot be read and
    /// the errors of `WannierHr::parse`.
    pub fn read(path: &Path) -> Result<WannierHr, Error> {
        let text = read_to_string(path).map_err(|error| {
            Error::InvalidInput(format!("WannierHr::read: {}: {error}", path.display()))
        })?;
        Self::parse(&text)
    }

    /// The hoppings in the `text` of an `hr.dat` file: a comment line,
    /// `num_wann`, `nrpts`, the `nrpts` degeneracies by lines of at most
    /// 15, then `nrpts * num_wann^2` entries `Rx Ry Rz i j Re Im` with
    /// `i` and `j` from 1 to `num_wann`. Nothing is guessed: every entry
    /// `(R, i, j)` exactly once, the rest is refused.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a layout other than the one
    /// above: a missing line, a number that is not one, a degeneracy
    /// that is not positive, an entry twice, an entry missing, more
    /// entries than announced, a line that is not an entry.
    pub fn parse(text: &str) -> Result<WannierHr, Error> {
        let refuse = |what: &str| Error::InvalidInput(format!("WannierHr::parse: {what}"));
        let mut lines = text.lines();
        // the comment line
        if lines.next().is_none() {
            return Err(refuse("the file is empty"));
        }
        let num_wann = header(lines.next(), "num_wann")?;
        let nrpts = header(lines.next(), "nrpts")?;
        if num_wann == 0 || nrpts == 0 {
            return Err(refuse("num_wann and nrpts must be positive"));
        }

        // the degeneracies
        let mut degeneracies = Vec::with_capacity(nrpts);
        while degeneracies.len() < nrpts {
            let line = lines
                .next()
                .ok_or_else(|| refuse("the degeneracies end early"))?;
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.is_empty()
                || fields.len() > DEGENERACIES_A_LINE
                || degeneracies.len() + fields.len() > nrpts
            {
                return Err(refuse(
                    "the degeneracies must be nrpts positive numbers by lines of at most 15",
                ));
            }
            for field in fields {
                let value: f64 = field
                    .parse()
                    .map_err(|_| refuse("a degeneracy is not a number"))?;
                if !value.is_finite() || value <= 0.0 {
                    return Err(refuse("a degeneracy is not positive"));
                }
                degeneracies.push(value);
            }
        }

        // the entries, gathered by lattice vector in the order they come
        let whole = |field: &str, what: &str| -> Result<i32, Error> {
            field
                .parse()
                .map_err(|_| refuse(&format!("an entry holds {what} that is not a whole number")))
        };
        let number = |field: &str| -> Result<f64, Error> {
            let value: f64 = field
                .parse()
                .map_err(|_| refuse("a hopping is not a number"))?;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(refuse("a hopping is not finite"))
            }
        };
        let mut points: Vec<[i32; 3]> = Vec::with_capacity(nrpts);
        let mut hoppings: Vec<Matrix> = Vec::with_capacity(nrpts);
        let mut filled: Vec<Matrix> = Vec::with_capacity(nrpts);
        let total = nrpts * num_wann * num_wann;
        let mut seen = 0;
        while seen < total {
            let line = lines
                .next()
                .ok_or_else(|| refuse("the entries end early"))?;
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() != 7 {
                return Err(refuse("an entry is not `Rx Ry Rz i j Re Im`"));
            }
            let mut point = [0; 3];
            for (slot, field) in point.iter_mut().zip(&fields[..3]) {
                *slot = whole(field, "a lattice vector component")?;
            }
            let orbital = |field: &str| -> Result<usize, Error> {
                let k = field
                    .parse::<usize>()
                    .map_err(|_| refuse("an orbital index is not a whole number"))?;
                if k == 0 || k > num_wann {
                    return Err(refuse("an orbital index is not between 1 and num_wann"));
                }
                Ok(k - 1)
            };
            let (i, j) = (orbital(fields[3])?, orbital(fields[4])?);
            let value = Complex::new(number(fields[5])?, number(fields[6])?);
            let block = match points.iter().position(|found| *found == point) {
                Some(block) => block,
                None => {
                    points.push(point);
                    hoppings.push(Matrix::zeros_shape(num_wann, num_wann));
                    filled.push(Matrix::zeros_shape(num_wann, num_wann));
                    points.len() - 1
                }
            };
            // the matrix of the flags of the entries seen so far: a flag
            // is the real part one and nothing else
            if filled[block].get(i, j) != Complex::ZERO {
                return Err(refuse("an entry appears twice"));
            }
            filled[block].set(i, j, Complex::ONE);
            hoppings[block].set(i, j, value);
            seen += 1;
        }
        for (point, flags) in points.iter().zip(&filled) {
            if flags.raw().iter().any(|flag| *flag != Complex::ONE) {
                return Err(refuse(&format!(
                    "the lattice vector {point:?} misses entries"
                )));
            }
        }
        if points.len() != nrpts {
            return Err(refuse("a lattice vector has no entry"));
        }
        if lines.any(|line| !line.trim().is_empty()) {
            return Err(refuse("the file holds more entries than announced"));
        }
        Ok(WannierHr {
            num_wann,
            degeneracies,
            points,
            hoppings,
        })
    }
}

/// The number on a header line, `num_wann` or `nrpts`: a whole number,
/// followed by nothing or by the annotation Wannier90 writes in
/// parentheses.
fn header(line: Option<&str>, what: &str) -> Result<usize, Error> {
    let line = line.ok_or_else(|| {
        Error::InvalidInput(format!("WannierHr::parse: the line of {what} is missing"))
    })?;
    let (first, rest) = line
        .trim()
        .split_once(char::is_whitespace)
        .unwrap_or((line.trim(), ""));
    let value: usize = first.parse().map_err(|_| {
        Error::InvalidInput(format!("WannierHr::parse: {what} is not a whole number"))
    })?;
    let rest = rest.trim();
    if !rest.is_empty() && !(rest.starts_with('(') && rest.ends_with(')')) {
        return Err(Error::InvalidInput(format!(
            "WannierHr::parse: the line of {what} is not recognized"
        )));
    }
    Ok(value)
}

/// The one-body Hamiltonian of the `hr` hoppings folded onto a supercell
/// of `cells[0] x cells[1] x cells[2]` cells:
/// `sum_{c, i, c', j} H_{(c,i),(c',j)} c^dag_{(c,i)} c_{(c',j)}` with
/// `H_{(c,i),(c',j)} = sum_R weights(R) H_ij(R) / deg(R)`, the sum over
/// the lattice vectors with `c + R = c'` modulo the number of cells, a
/// cell folded onto the single one in a direction of one cell (the sum
/// of the Gamma point). The `orbitals` are the modes of the Wannier
/// functions cell by cell, the first direction counting slowest:
/// `orbitals[(c_0 cells_1 + c_1) cells_2 + c_2][i]`. The degeneracies are
/// divided out here, as Wannier90 keeps them apart from the hoppings;
/// the `weights` are those of the lattice vectors, real ones: a Bloch
/// phase, which is complex, is not of them. The result is Hermitian with
/// the hoppings and the weights, which `Expr::check_hermitian`
/// verifies.
///
/// # Errors
/// Returns `Error::InvalidInput` for a direction without a cell, for a
/// list of `orbitals` of another length than the cells times
/// `num_wann`, for a weight that is not finite, and the errors of
/// `Expr::from_one_body`.
pub fn wannier_hr_to_expr(
    space: &Space,
    hr: &WannierHr,
    cells: [usize; 3],
    orbitals: &[FactorId],
    weights: &dyn Fn([i32; 3]) -> f64,
) -> Result<Expr, Error> {
    let volume: usize = cells.iter().product();
    if hr.num_wann == 0
        || hr.points.len() != hr.degeneracies.len()
        || hr.hoppings.len() != hr.points.len()
        || hr
            .hoppings
            .iter()
            .any(|h| h.nrows() != hr.num_wann || h.ncols() != hr.num_wann)
    {
        return Err(Error::InvalidInput(
            "wannier_hr_to_expr: every lattice vector needs its degeneracy and its num_wann x num_wann matrix of hoppings"
                .to_owned(),
        ));
    }
    if cells.contains(&0) {
        return Err(Error::InvalidInput(format!(
            "wannier_hr_to_expr: the numbers of cells {cells:?} must be positive"
        )));
    }
    let count = volume * hr.num_wann;
    if orbitals.len() != count {
        return Err(Error::InvalidInput(format!(
            "wannier_hr_to_expr: {} orbitals for {} cells and {} Wannier functions",
            orbitals.len(),
            volume,
            hr.num_wann
        )));
    }
    let mut h = Matrix::zeros_shape(count, count);
    for ((point, hopping), &degeneracy) in hr.points.iter().zip(&hr.hoppings).zip(&hr.degeneracies)
    {
        let weight = weights(*point);
        if !weight.is_finite() {
            return Err(Error::InvalidInput(format!(
                "wannier_hr_to_expr: the weight of the lattice vector {point:?} is not finite"
            )));
        }
        if weight == 0.0 {
            continue;
        }
        let factor = Complex::from(weight / degeneracy);
        for c0 in 0..cells[0] {
            for c1 in 0..cells[1] {
                for c2 in 0..cells[2] {
                    let cell = [c0, c1, c2];
                    let mut next = [0; 3];
                    for axis in 0..3 {
                        next[axis] = ((cell[axis] as i64 + point[axis] as i64)
                            .rem_euclid(cells[axis] as i64))
                            as usize;
                    }
                    let index = |c: [usize; 3]| (c[0] * cells[1] + c[1]) * cells[2] + c[2];
                    let (row, column) = (index(cell) * hr.num_wann, index(next) * hr.num_wann);
                    for i in 0..hr.num_wann {
                        for j in 0..hr.num_wann {
                            let value = hopping.get(i, j);
                            if value != Complex::ZERO {
                                h.add_to(row + i, column + j, value * factor);
                            }
                        }
                    }
                }
            }
        }
    }
    Expr::from_one_body(space, orbitals, &h)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::testing::TempFile;

    use crate::basis::{Charge, Factor, Sector, Spin};
    use crate::dense::eigh;

    /// The file written by hand after the specification of Wannier90: two
    /// Wannier functions, 17 lattice vectors, the degeneracies over two
    /// lines, the blank space of the lines uneven.
    const HAND_WRITTEN: &str = "\
         written by hand after the Wannier90 file specification
    2 (num_wann)
   17 (nrpts)
  1    8   8   4   4   2   2   1   1   1   1   1   1   1   1
      1   1
    0   0   0     1     1   0.25   0.0
    0   0   0     1     2   0.10  -0.05
    0   0   0     2     1   0.10   0.05
    0   0   0     2     2   -0.75   0.0
   -1   0   0     1     1    0.0    0.0
   -1   0   0     1     2   -0.20   0.0
   -1   0   0     2     1   -0.20   0.0
   -1   0   0     2     2    0.0    0.0
    1   0   0     1     1   0.0    0.0
    1   0   0     1     2  -0.20    0.0
    1   0   0     2     1  -0.20    0.0
    1   0   0     2     2   0.0     0.0
    0  -1   0     1     1   0.30   0.10
    0  -1   0     1     2   0.0    0.0
    0  -1   0     2     1   0.0    0.0
    0  -1   0     2     2   0.30  -0.10
    0   1   0     1     1   0.30  -0.10
    0   1   0     1     2   0.0    0.0
    0   1   0     2     1   0.0    0.0
    0   1   0     2     2   0.30   0.10
    0   0  -1     1     1   0.0    0.0
    0   0  -1     1     2   0.15   0.0
    0   0  -1     2     1   0.15   0.0
    0   0  -1     2     2   0.0    0.0
    0   0   1     1     1   0.0    0.0
    0   0   1     1     2   0.15   0.0
    0   0   1     2     1   0.15   0.0
    0   0   1     2     2   0.0    0.0
    2   0   0     1     1   0.01   0.0
    2   0   0     1     2   0.0    0.0
    2   0   0     2     1   0.0    0.0
    2   0   0     2     2   0.0    0.0
   -2   0   0     1     1   0.01   0.0
   -2   0   0     1     2   0.0    0.0
   -2   0   0     2     1   0.0    0.0
   -2   0   0     2     2   0.0    0.0
    0   2   0     1     1   0.0    0.0
    0   2   0     1     2   0.0    0.0
    0   2   0     2     1   0.0    0.0
    0   2   0     2     2   0.04   0.0
    0  -2   0     1     1   0.0    0.0
    0  -2   0     1     2   0.0    0.0
    0  -2   0     2     1   0.0    0.0
    0  -2   0     2     2   0.04   0.0
    0   0   2     1     1   0.0    0.0
    0   0   2     1     2   0.0    0.0
    0   0   2     2     1   0.0    0.0
    0   0   2     2     2   0.0    0.0
    0   0  -2     1     1   0.0    0.0
    0   0  -2     1     2   0.0    0.0
    0   0  -2     2     1   0.0    0.0
    0   0  -2     2     2   0.0    0.0
    1   1   0     1     1   0.0    0.0
    1   1   0     1     2   0.0    0.0
    1   1   0     2     1   0.0    0.0
    1   1   0     2     2   0.0    0.0
   -1  -1   0     1     1   0.0    0.0
   -1  -1   0     1     2   0.0    0.0
   -1  -1   0     2     1   0.0    0.0
   -1  -1   0     2     2   0.0    0.0
    1  -1   0     1     1   0.0    0.0
    1  -1   0     1     2   0.0    0.0
    1  -1   0     2     1   0.0    0.0
    1  -1   0     2     2   0.0    0.0
   -1   1   0     1     1   0.0    0.0
   -1   1   0     1     2   0.0    0.0
   -1   1   0     2     1   0.0    0.0
   -1   1   0     2     2   0.0    0.0
";

    /// The hand-written file as the values it holds: the lattice vectors
    /// with their degeneracies, then the few non-zero hoppings as
    /// `(R, i, j, value)`.
    fn hand_written() -> WannierHr {
        let points: [[i32; 3]; 17] = [
            [0, 0, 0],
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
            [2, 0, 0],
            [-2, 0, 0],
            [0, 2, 0],
            [0, -2, 0],
            [0, 0, 2],
            [0, 0, -2],
            [1, 1, 0],
            [-1, -1, 0],
            [1, -1, 0],
            [-1, 1, 0],
        ];
        let mut hoppings = Vec::new();
        for _ in 0..17 {
            hoppings.push(Matrix::zeros_shape(2, 2));
        }
        let non_zero: [([i32; 3], usize, usize, Complex); 20] = [
            ([0, 0, 0], 0, 0, Complex::from(0.25)),
            ([0, 0, 0], 0, 1, Complex::new(0.10, -0.05)),
            ([0, 0, 0], 1, 0, Complex::new(0.10, 0.05)),
            ([0, 0, 0], 1, 1, Complex::from(-0.75)),
            ([-1, 0, 0], 0, 1, Complex::from(-0.20)),
            ([-1, 0, 0], 1, 0, Complex::from(-0.20)),
            ([1, 0, 0], 0, 1, Complex::from(-0.20)),
            ([1, 0, 0], 1, 0, Complex::from(-0.20)),
            ([0, -1, 0], 0, 0, Complex::new(0.30, 0.10)),
            ([0, -1, 0], 1, 1, Complex::new(0.30, -0.10)),
            ([0, 1, 0], 0, 0, Complex::new(0.30, -0.10)),
            ([0, 1, 0], 1, 1, Complex::new(0.30, 0.10)),
            ([0, 0, -1], 0, 1, Complex::from(0.15)),
            ([0, 0, -1], 1, 0, Complex::from(0.15)),
            ([0, 0, 1], 0, 1, Complex::from(0.15)),
            ([0, 0, 1], 1, 0, Complex::from(0.15)),
            ([2, 0, 0], 0, 0, Complex::from(0.01)),
            ([-2, 0, 0], 0, 0, Complex::from(0.01)),
            ([0, 2, 0], 1, 1, Complex::from(0.04)),
            ([0, -2, 0], 1, 1, Complex::from(0.04)),
        ];
        for (point, i, j, value) in non_zero {
            let block = points
                .iter()
                .position(|found| *found == point)
                .expect("listed");
            hoppings[block].set(i, j, value);
        }
        WannierHr {
            num_wann: 2,
            degeneracies: vec![
                1.0, 8.0, 8.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ],
            points: points.to_vec(),
            hoppings,
        }
    }

    /// A one-dimensional tight-binding chain: `H(0) = 0`, `H(+-1) = -1`,
    /// every degeneracy 1.
    fn chain() -> WannierHr {
        WannierHr::parse(
            "chain\n 1 (num_wann)\n  3 (nrpts)\n    1   1   1\n    0   0   0     1     1   0.0   0.0\n    1   0   0     1     1  -1.0   0.0\n   -1   0   0     1     1  -1.0   0.0\n",
        )
        .expect("chain")
    }

    /// `n` fermions in a row.
    fn fermions(n: usize) -> (Space, Vec<FactorId>) {
        let space = Space::new(
            (0..n)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let ids = space.storage_order().to_vec();
        (space, ids)
    }

    /// The hand-written file is read as it was written, from the text
    /// and from a file; the annotations are optional.
    #[test]
    fn the_hand_written_file_is_read() {
        let expected = hand_written();
        let found = WannierHr::parse(HAND_WRITTEN).expect("parse");
        assert_eq!(found, expected);
        assert_eq!(found.degeneracies.len(), 17);

        let path =
            std::env::temp_dir().join(format!("rusted-wannier90-{}.hr.dat", std::process::id()));
        let file = TempFile::write(&path, HAND_WRITTEN).expect("write");
        let found = WannierHr::read(&path).expect("read");
        drop(file);
        assert_eq!(found, expected);
        assert!(matches!(
            WannierHr::read(&path),
            Err(Error::InvalidInput(_))
        ));

        // without the annotations and with trailing blank lines
        let plain = HAND_WRITTEN
            .replace(" (num_wann)", "")
            .replace(" (nrpts)", "")
            + "\n\n";
        assert_eq!(WannierHr::parse(&plain).expect("parse"), expected);
    }

    /// The chain folded onto four cells is diagonalized by the plane
    /// waves `exp(i k c) / 2`, `k = 2 pi j / 4`, with the eigenvalues
    /// `-2 cos k`; a Bloch sum at `k` as weights gives `-2 cos k` on the
    /// single cell, the Gamma point on its own gives `-2`.
    #[test]
    fn a_chain_folds_onto_its_supercell() {
        let hr = chain();
        let (space, ids) = fermions(4);
        let one = |_: [i32; 3]| 1.0;
        let h = wannier_hr_to_expr(&space, &hr, [4, 1, 1], &ids, &one).expect("expr");
        // the single-particle matrix is the Hamiltonian on the sector of
        // one particle
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let dense = h.assemble(&space, &sector, &sector, 0.0).expect("matrix");
        for (r, c) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            assert_eq!(dense.get(r, c), Complex::from(-1.0));
            assert_eq!(dense.get(c, r), Complex::from(-1.0));
        }
        let mut worst = 0.0f64;
        for j in 0..4 {
            let k = 2.0 * PI * j as f64 / 4.0;
            let mut vector = Matrix::zeros_shape(4, 1);
            for c in 0..4 {
                vector.set(c, 0, Complex::new(0.0, k * c as f64).exp().scale(0.5));
            }
            let residual = dense.matmul(&vector);
            for c in 0..4 {
                let value = residual.get(c, 0) + vector.get(c, 0).scale(2.0 * k.cos());
                worst = worst.max(value.abs());
            }
        }
        assert!(worst < 1e-12, "{worst}");
        // the eigenvalues of the folded matrix
        let (values, _) = eigh(&dense).expect("eigh");
        let mut expected: Vec<f64> = (0..4)
            .map(|j| -2.0 * (2.0 * PI * j as f64 / 4.0).cos())
            .collect();
        expected.sort_by(f64::total_cmp);
        for (x, y) in values.iter().zip(&expected) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }

        // the Gamma point: both neighbours fall onto the single cell
        let (space, ids) = fermions(1);
        let h = wannier_hr_to_expr(&space, &hr, [1, 1, 1], &ids, &one).expect("expr");
        // the single-particle matrix is the Hamiltonian on the sector of
        // one particle
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let dense = h.assemble(&space, &sector, &sector, 0.0).expect("matrix");
        assert_eq!(dense.get(0, 0), Complex::from(-2.0));

        // the Bloch sum at `k`: the phases are the weights
        let k = 0.7;
        let phases = |point: [i32; 3]| (k * point[0] as f64).cos();
        let h = wannier_hr_to_expr(&space, &hr, [1, 1, 1], &ids, &phases).expect("expr");
        let dense = h.assemble(&space, &sector, &sector, 0.0).expect("matrix");
        assert!((dense.get(0, 0) + Complex::from(2.0 * k.cos())).abs() < 1e-14);
        h.check_hermitian(&space, &sector, 0.0).expect("Hermitian");
    }

    /// The hand-written hoppings folded onto two cells along the first
    /// direction: `H(+-2)` reaches the next cell, `H(+-1)` stays inside
    /// it or crosses the boundary, the degeneracy is divided out and the
    /// weights are applied by the lattice vector.
    #[test]
    fn the_hoppings_are_folded_with_their_degeneracies() {
        let hr = hand_written();
        let (space, ids) = fermions(4);
        let weights = |point: [i32; 3]| 10.0 * point[0] as f64 + point[1] as f64 + 1.0;
        let h = wannier_hr_to_expr(&space, &hr, [2, 1, 1], &ids, &weights).expect("expr");
        // the single-particle matrix is the Hamiltonian on the sector of
        // one particle
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let dense = h.assemble(&space, &sector, &sector, 0.0).expect("matrix");
        let expected = |r: usize, c: usize| -> Complex {
            // the cells of the row and of the column, `c + R = c'`
            let (cell, next, orbital_r, orbital_c) = (r / 2, c / 2, r % 2, c % 2);
            let mut sum = Complex::ZERO;
            for (point, hopping) in hr.points.iter().zip(&hr.hoppings) {
                if ((cell as i32 + point[0]).rem_euclid(2)) as usize != next {
                    continue;
                }
                let block = hr
                    .points
                    .iter()
                    .position(|found| found == point)
                    .expect("listed");
                let degeneracy = hr.degeneracies[block];
                sum += hopping
                    .get(orbital_r, orbital_c)
                    .scale(weights(*point) / degeneracy);
            }
            sum
        };
        for r in 0..4 {
            for c in 0..4 {
                let value = dense.get(r, c);
                assert!(
                    (value - expected(r, c)).abs() < 1e-14,
                    "({r}, {c}): {value}"
                );
            }
        }
        // four contributions by hand: the on-site `0.25` of weight 1;
        // `H_00(+-2) = 0.01`, of weights 21 and -19, joins the cell 0 to
        // the cell 0 modulo 2; `H_00(0, 1, 0) = 0.30 - 0.10 i` of weight 2
        // and degeneracy 4 falls onto the same cell, the second direction
        // holding one cell. `H_01(+-1) = -0.2`, of weights -9 and 11 and
        // degeneracy 8, joins `(0, 0)` to `(1, 1)` over the boundary
        assert!((dense.get(0, 0) - Complex::new(0.42, -0.05)).abs() < 1e-14);
        assert!((dense.get(0, 3) - Complex::from(-0.05)).abs() < 1e-14);
    }

    /// A duplicate entry, a missing line, degeneracies that are too many
    /// or too few, a number that is not one, an index outside, a lattice
    /// vector without entries and an unknown layout are refused; so are
    /// a direction without a cell, a list of orbitals of another length
    /// and a weight that is not finite.
    #[test]
    fn bad_files_and_bad_requests_are_refused() {
        let refused = |text: &str, what: &str| {
            let error = WannierHr::parse(text).expect_err(what);
            assert!(matches!(error, Error::InvalidInput(_)), "{what}: {error:?}");
        };
        let good = "chain\n 1 (num_wann)\n  3 (nrpts)\n    1   1   1\n    0   0   0     1     1   0.0   0.0\n    1   0   0     1     1  -1.0   0.0\n   -1   0   0     1     1  -1.0   0.0\n";
        let lines: Vec<&str> = good.lines().collect();
        let joined = |pick: &[usize]| {
            pick.iter()
                .map(|&k| lines[k])
                .collect::<Vec<_>>()
                .join("\n")
        };
        refused("", "empty");
        refused("only a comment\n", "no header");
        refused("c\n 1 (num_wann)\n", "no nrpts");
        refused(
            "c\n 0 (num_wann)\n 3 (nrpts)\n 1 1 1\n",
            "no Wannier function",
        );
        refused("c\n x (num_wann)\n 3 (nrpts)\n", "not a number");
        refused("c\n 1 num_wann\n 3 (nrpts)\n", "not an annotation");
        // the degeneracies
        refused(&joined(&[0, 1, 2, 4, 5, 6]), "degeneracies too few");
        refused(&format!("{}\n", joined(&[0, 1, 2])), "degeneracies only");
        let sixteen = format!("c\n 1 (num_wann)\n 16 (nrpts)\n{}\n", " 1".repeat(16));
        refused(&sixteen, "sixteen on one line");
        refused(
            "c\n 1 (num_wann)\n 2 (nrpts)\n 1 0\n 0 0 0 1 1 0 0\n 0 0 0 1 1 0 0\n",
            "degeneracy zero",
        );
        // the entries
        refused(&joined(&[0, 1, 2, 3, 4, 5, 6, 6]), "an entry twice");
        refused(&joined(&[0, 1, 2, 3, 4, 5]), "a line missing");
        refused(
            &format!("{good}    0   0   0     1     1   0.0   0.0\n"),
            "more entries than announced",
        );
        refused(
            "c\n 1 (num_wann)\n 2 (nrpts)\n 1 1\n 0 0 0 1 1 0 0\n 0 0 0 1 1 0 0\n",
            "a vector without entries",
        );
        let replace = |from: &str, to: &str| good.replace(from, to);
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -1   0   0     1     1  -1.0",
            ),
            "a field missing",
        );
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -1   0   0     1     1  -x.0   0.0",
            ),
            "not a number",
        );
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -1   0   0     1     1  nan   0.0",
            ),
            "not finite",
        );
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -1   0   0     2     1  -1.0   0.0",
            ),
            "index outside",
        );
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -1   0   0     0     1  -1.0   0.0",
            ),
            "index zero",
        );
        refused(
            &replace(
                "   -1   0   0     1     1  -1.0   0.0",
                "   -x   0   0     1     1  -1.0   0.0",
            ),
            "vector component",
        );

        // the folding
        let hr = chain();
        let (space, ids) = fermions(4);
        let one = |_: [i32; 3]| 1.0;
        for cells in [[0, 1, 1], [4, 0, 1], [1, 1, 0]] {
            assert!(matches!(
                wannier_hr_to_expr(&space, &hr, cells, &ids, &one),
                Err(Error::InvalidInput(_))
            ));
        }
        assert!(matches!(
            wannier_hr_to_expr(&space, &hr, [4, 1, 1], &ids[..3], &one),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            wannier_hr_to_expr(&space, &hr, [4, 1, 1], &ids, &|_| f64::NAN),
            Err(Error::InvalidInput(_))
        ));
    }
}
