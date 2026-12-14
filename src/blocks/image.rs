//
// Project : RustED (风荷)
// File    : src/blocks/image.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the images of the states of a sector under an involutive symmetry,
//           with their phases, and the columns of the parity projection
//

use std::f64::consts::FRAC_1_SQRT_2;
use std::mem::size_of;
use std::sync::OnceLock;

use fir::complex::Complex;

use crate::basis::Sector;
use crate::dense::Matrix;
use crate::error::Error;

/// An eigenspace of an involutive symmetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// The eigenvalue `+1`.
    Even,

    /// The eigenvalue `-1`.
    Odd,
}

impl Parity {
    /// The eigenvalue.
    pub(crate) fn sign(self) -> f64 {
        match self {
            Parity::Even => 1.0,
            Parity::Odd => -1.0,
        }
    }
}

/// The images of the states of a sector under an involutive symmetry,
/// with their phases, and the parity of the eigenspace the projection
/// is built for: its columns are the fixed states of the eigenvalue and
/// the orthonormal states `(|s> + p R|s>) / sqrt 2` of the other
/// orbits, by ascending `s`. The phases are exactly `+1` or `-1`. The
/// column of every state is found in a table built the first time an
/// action on the block asks for it and kept from then on; a clone does
/// not copy it.
pub(crate) struct ImageBasis {
    /// The parity of the eigenspace.
    pub(crate) parity: Parity,

    /// For each state of the sector, the position of its image.
    pub(crate) image: Vec<usize>,

    /// The phase of each image.
    pub(crate) phase: Vec<Complex>,

    /// The column of every state of the sector, built on the first
    /// call of `columns`.
    column: OnceLock<Vec<u32>>,
}

impl ImageBasis {
    /// The images and the phases of an involution on the `sector`, for
    /// the eigenspace of the `parity`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a table does not have one
    /// entry per state of the sector, an image lies outside the sector,
    /// the images do not form an involution, a phase is not exactly
    /// `+1` or `-1`, or the phases of a state and of its image do not
    /// multiply to one.
    pub(crate) fn new(
        parity: Parity,
        image: Vec<usize>,
        phase: Vec<Complex>,
        sector: &Sector,
    ) -> Result<ImageBasis, Error> {
        let dim = sector.len();
        if image.len() != dim || phase.len() != dim {
            return Err(Error::InvalidInput(format!(
                "ImageBasis::new: {} images and {} phases for {dim} states",
                image.len(),
                phase.len()
            )));
        }
        for (s, (&t, &sign)) in image.iter().zip(&phase).enumerate() {
            if t >= dim {
                return Err(Error::InvalidInput(format!(
                    "ImageBasis::new: the state {s} has the image {t}, outside the sector"
                )));
            }
            if image[t] != s {
                return Err(Error::InvalidInput(format!(
                    "ImageBasis::new: the images do not form an involution, the state {s} maps onto {t}, which maps onto {}",
                    image[t]
                )));
            }
            if sign.im != 0.0 || (sign.re != 1.0 && sign.re != -1.0) {
                return Err(Error::InvalidInput(format!(
                    "ImageBasis::new: the phase {sign} of the state {s} is not +1 or -1"
                )));
            }
        }
        // the phases of a state and of its image multiply to one
        if (0..dim).any(|s| phase[s] * phase[image[s]] != Complex::ONE) {
            return Err(Error::InvalidInput(
                "ImageBasis::new: the phases of a state and of its image are not compatible"
                    .to_owned(),
            ));
        }
        Ok(ImageBasis {
            parity,
            image,
            phase,
            column: OnceLock::new(),
        })
    }

    /// The column of every state of the sector, built on the first call
    /// and kept from then on: `u32::MAX` outside the block. A fixed
    /// state held is its own column, the states of a pair share the
    /// column of the one met first, the columns numbered by ascending
    /// representative as the transform of the projection numbers them.
    pub(crate) fn columns(&self) -> &[u32] {
        self.column.get_or_init(|| {
            let mut column = vec![u32::MAX; self.image.len()];
            let mut next = 0u32;
            let sign = self.parity.sign();
            for (s, &t) in self.image.iter().enumerate() {
                if t == s {
                    if self.phase[s].re == sign {
                        column[s] = next;
                        next += 1;
                    }
                } else if t > s {
                    column[s] = next;
                    column[t] = next;
                    next += 1;
                }
            }
            column
        })
    }

    /// Memory of the table of the columns, in bytes, by the capacity of
    /// its allocation.
    pub(crate) fn columns_bytes(&self) -> usize {
        self.column
            .get()
            .map_or(0, Vec::capacity)
            .saturating_mul(size_of::<u32>())
    }

    /// Whether the state `s` carries a column of the block: a fixed
    /// state of the eigenvalue, or the first of a pair.
    pub(crate) fn represents(&self, s: usize) -> bool {
        let t = self.image[s];
        if t == s {
            self.phase[s].re == self.parity.sign()
        } else {
            t > s
        }
    }

    /// The coefficient of the state `s` in the column it belongs to,
    /// the entry of the transform of the projection: `1` for a fixed
    /// state, `w` for the first of a pair and `p eps w` for its image,
    /// `w = 1 / sqrt 2`, `p` the eigenvalue of the parity, `eps` the
    /// phase of the image; zero outside the block.
    pub(crate) fn coefficient(&self, s: usize) -> Complex {
        let t = self.image[s];
        if t == s {
            if self.phase[s].re == self.parity.sign() {
                Complex::ONE
            } else {
                Complex::ZERO
            }
        } else if t > s {
            Complex::from(FRAC_1_SQRT_2)
        } else {
            self.phase[t].scale(self.parity.sign() * FRAC_1_SQRT_2)
        }
    }

    /// Dimension of the projection: half the states the symmetry moves
    /// and its fixed states of the eigenvalue.
    pub(crate) fn dimension(&self) -> usize {
        let sign = self.parity.sign();
        let mut fixed = 0;
        let mut moved = 0;
        for (s, &t) in self.image.iter().enumerate() {
            if t == s {
                if self.phase[s].re == sign {
                    fixed += 1;
                }
            } else {
                moved += 1;
            }
        }
        fixed + moved / 2
    }

    /// The positions of the sector the columns cover: the states the
    /// symmetry moves and its fixed states of the eigenvalue.
    pub(crate) fn positions(&self) -> Vec<usize> {
        let sign = self.parity.sign();
        (0..self.image.len())
            .filter(|&s| self.image[s] != s || self.phase[s].re == sign)
            .collect()
    }

    /// The dense transform of the projection on a sector of `rows`
    /// states.
    pub(crate) fn transform(&self, rows: usize) -> Matrix {
        filled(rows, &columns(&self.image, &self.phase, self.parity.sign()))
    }
}

impl Clone for ImageBasis {
    /// The images and the phases are copied, the table of the columns
    /// is not: a clone builds it again when asked for.
    fn clone(&self) -> ImageBasis {
        ImageBasis {
            parity: self.parity,
            image: self.image.clone(),
            phase: self.phase.clone(),
            column: OnceLock::new(),
        }
    }
}

impl PartialEq for ImageBasis {
    /// Two bases are equal when their parities, their images and their
    /// phases are.
    fn eq(&self, other: &Self) -> bool {
        self.parity == other.parity && self.image == other.image && self.phase == other.phase
    }
}

/// The columns of the projection onto the eigenspace of the sign
/// `sign`: the fixed states whose phase has that sign, and the states
/// `(|s> + sign phase |t>) / sqrt 2` of the pairs `(s, t)` by
/// ascending `s`. A fixed state is taken by the real part of its
/// phase, as `Z2::dense_projection` always did.
pub(crate) fn columns(image: &[usize], phase: &[Complex], sign: f64) -> Vec<Vec<(usize, Complex)>> {
    let mut columns: Vec<Vec<(usize, Complex)>> = Vec::new();
    let mut seen = vec![false; image.len()];
    for s in 0..image.len() {
        if seen[s] {
            continue;
        }
        let t = image[s];
        seen[s] = true;
        if t == s {
            if phase[s].re == sign {
                columns.push(vec![(s, Complex::ONE)]);
            }
            continue;
        }
        seen[t] = true;
        // `R |s> = phase |t>`: the eigenvector `|s> + p phase |t>`
        columns.push(vec![
            (s, Complex::from(FRAC_1_SQRT_2)),
            (t, phase[s].scale(sign * FRAC_1_SQRT_2)),
        ]);
    }
    columns
}

/// The matrix of `rows` rows whose columns are the `columns`, an
/// entry `(row, value)` each.
pub(crate) fn filled(rows: usize, columns: &[Vec<(usize, Complex)>]) -> Matrix {
    let mut transform = Matrix::zeros_shape(rows, columns.len());
    for (column, entries) in columns.iter().enumerate() {
        for &(row, value) in entries {
            transform.set(row, column, value);
        }
    }
    transform
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Factor;
    use crate::basis::Space;
    use crate::basis::Spin;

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
}
