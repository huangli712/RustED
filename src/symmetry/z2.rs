//
// Project : RustED (风荷)
// File    : src/symmetry/z2.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : involutive symmetries on Fock sectors and their parity
//           projections
//

use std::f64::consts::FRAC_1_SQRT_2;
use std::mem::size_of;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::basis::{FactorId, Kind, Projection, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr, Term};

use crate::capacity::DENSE_BUDGET;

use crate::capacity::{dense, ensure};
use crate::ops::apply_term;

/// Tolerance on the phases of a symmetry.
const PHASE_TOLERANCE: f64 = 1e-12;

/// An eigenspace of an involutive symmetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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

/// An involutive symmetry on a Fock sector: a unitary that maps every
/// state of the sector onto a state of the sector up to a phase,
/// `R |s> = phase |image>`, and squares to the identity.
#[derive(Clone, Debug, PartialEq)]
pub struct Z2 {
    /// The sector.
    sector: Sector,

    /// For each state of the sector, the position of its image.
    image: Vec<usize>,

    /// The phase of each image.
    phase: Vec<Complex>,
}

impl Z2 {
    /// The product of the `factors`, applied in their order, on the
    /// `sector` of `space`: the symmetry maps every state of the sector
    /// onto a state of the sector up to a phase. A single factor, as
    /// `spin_inversion` and `particle_hole` build them, maps every
    /// state it meets onto exactly one state up to a phase, but may
    /// leave the sector on the way.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a factor that maps a state it
    /// meets onto no single state up to a phase, when the product
    /// leaves the sector or does not square to the identity on it.
    pub fn new(space: &Space, sector: &Sector, factors: &[Expr]) -> Result<Z2, Error> {
        if factors.is_empty() {
            return Err(Error::InvalidInput(
                "Z2::new: the symmetry has no factor".to_owned(),
            ));
        }
        let dim = sector.len();
        // the image of every state of the sector, tracked through the
        // factors: a single factor may leave the sector
        let mut reached: Vec<State> = sector.states().to_vec();
        let mut phase = vec![Complex::ONE; dim];
        for (k, factor) in factors.iter().enumerate() {
            for s in 0..dim {
                // the terms of a factor map the state onto a few states,
                // and must leave exactly one phase on one of them
                let mut images: Vec<(State, Complex)> = Vec::new();
                for term in &factor.terms {
                    let Some((state, amplitude)) = apply_term(space, reached[s], &term.ops) else {
                        continue;
                    };
                    let amplitude = amplitude * term.coef.at(0.0);
                    if amplitude == Complex::ZERO {
                        continue;
                    }
                    match images.iter_mut().find(|(seen, _)| *seen == state) {
                        Some((_, sum)) => *sum += amplitude,
                        None => images.push((state, amplitude)),
                    }
                }
                images.retain(|(_, sum)| *sum != Complex::ZERO);
                let [(state, amplitude)] = images[..] else {
                    return Err(Error::InvalidInput(format!(
                        "Z2::new: factor {k} maps state {s} onto {} states up to a phase, not one",
                        images.len()
                    )));
                };
                if (amplitude.abs_sqr() - 1.0).abs() > PHASE_TOLERANCE {
                    return Err(Error::InvalidInput(format!(
                        "Z2::new: factor {k} maps state {s} with the amplitude {amplitude}, not a phase"
                    )));
                }
                reached[s] = state;
                phase[s] *= amplitude;
            }
        }
        let mut image = Vec::with_capacity(dim);
        for (s, &state) in reached.iter().enumerate() {
            image.push(sector.position(state).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Z2::new: the product of the factors maps state {s} outside the sector"
                ))
            })?);
        }
        let squared = (0..dim).any(|s| {
            image[image[s]] != s
                || (phase[s] * phase[image[s]] - Complex::ONE).abs() > PHASE_TOLERANCE
        });
        if squared {
            return Err(Error::InvalidInput(
                "Z2::new: the product of the factors does not square to the identity on the sector"
                    .to_owned(),
            ));
        }
        Ok(Z2 {
            sector: sector.clone(),
            image,
            phase,
        })
    }

    /// The sector.
    pub fn sector(&self) -> &Sector {
        &self.sector
    }

    /// The position of the image of the state `s` and its phase.
    pub fn image(&self, s: usize) -> (usize, Complex) {
        (self.image[s], self.phase[s])
    }

    /// Number of states the symmetry maps onto themselves.
    pub fn fixed_points(&self) -> usize {
        self.image
            .iter()
            .enumerate()
            .filter(|&(s, &t)| s == t)
            .count()
    }

    /// The trace of the symmetry: the sum of the phases of the states
    /// it fixes.
    pub fn trace(&self) -> Complex {
        (0..self.sector.len())
            .filter(|&s| self.image[s] == s)
            .map(|s| self.phase[s])
            .fold(Complex::ZERO, |sum, phase| sum + phase)
    }

    /// The dimension of the eigenspace of `parity`:
    /// `(D + tr R) / 2` or `(D - tr R) / 2`.
    pub fn dimension(&self, parity: Parity) -> usize {
        let trace = self.trace().re * parity.sign();
        ((self.sector.len() as f64 + trace) / 2.0).round() as usize
    }

    /// The projection of the sector onto the eigenspace of `parity`:
    /// the orthonormal basis made of the orbits `(|s> + p R|s>) / sqrt 2)`
    /// and of the fixed states of eigenvalue `p`. The projection holds
    /// the images of the states and their phases, its dense matrix being
    /// generated the first time it is asked for; when a phase is not
    /// exactly `+1` or `-1` it holds the dense matrix from the start.
    ///
    /// At ten million states build the one block needed,
    /// `projection(parity)`, not every block through `build_blocks`: a
    /// block holds a copy of its sector, and the 14 momentum blocks of
    /// `L = 14` take about 8 GiB together. `project` generates the dense
    /// matrix, for a block whose transform fits `DENSE_BUDGET`.
    ///
    /// # Errors
    /// Returns the errors of `ImageBasis::new`, and
    /// `Error::CapacityExceeded` when the dense matrix of a symmetry
    /// whose phases are not real exceeds the budget of 2 GiB.
    pub fn projection(&self, parity: Parity) -> Result<Projection, Error> {
        let real = self
            .phase
            .iter()
            .all(|&phase| phase.im == 0.0 && (phase.re == 1.0 || phase.re == -1.0));
        if real {
            let basis =
                ImageBasis::new(parity, self.image.clone(), self.phase.clone(), &self.sector)?;
            return Ok(Projection::structured(
                self.sector.clone(),
                Kind::Images(Box::new(basis)),
            ));
        }
        // a phase that is not real: the dense matrix, once it fits
        let columns = columns(&self.image, &self.phase, parity.sign());
        let dim = self.sector.len();
        ensure(dense(dim, columns.len(), 1), DENSE_BUDGET)?;
        Projection::new(self.sector.clone(), filled(dim, &columns))
    }

    /// The projection of the sector onto the eigenspace of `parity` as
    /// a dense projection: `projection` holding its matrix.
    ///
    /// # Errors
    /// Returns the errors of `Z2::projection`, and
    /// `Error::CapacityExceeded` when the dense transform exceeds the
    /// budget of 2 GiB.
    pub fn project(&self, parity: Parity) -> Result<Projection, Error> {
        self.projection(parity)?.into_dense()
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

/// The columns of the projection onto the eigenspace of the sign
/// `sign`: the fixed states whose phase has that sign, and the states
/// `(|s> + sign phase |t>) / sqrt 2` of the pairs `(s, t)` by
/// ascending `s`. A fixed state is taken by the real part of its
/// phase, as `Z2::project` always did.
fn columns(image: &[usize], phase: &[Complex], sign: f64) -> Vec<Vec<(usize, Complex)>> {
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
fn filled(rows: usize, columns: &[Vec<(usize, Complex)>]) -> Matrix {
    let mut transform = Matrix::zeros_shape(rows, columns.len());
    for (column, entries) in columns.iter().enumerate() {
        for &(row, value) in entries {
            transform.set(row, column, value);
        }
    }
    transform
}

/// The factors of the spin inversion `exp(-i pi S_x)` exchanging the
/// modes of each pair `(up, down)`: per pair the projectors onto the
/// empty and the doubly occupied states and `-i` times the two
/// exchanges, `1 - n_up - n_down + 2 n_up n_down - i (c^dag_down c_up +
/// c^dag_up c_down)`. The exchanges carry the phase of the rotation:
/// a mere swap of the modes is not a symmetry when a site can be
/// doubly occupied. The product squares to `(-1)^N`: an involution on
/// the sectors of even particle number, as the spin-zero ones.
pub fn spin_inversion(pairs: &[(FactorId, FactorId)]) -> Vec<Expr> {
    pairs
        .iter()
        .map(|&(up, down)| {
            let number = |id: FactorId| vec![Elem::Number(id)];
            let exchange = |create: FactorId, annihilate: FactorId| {
                vec![Elem::Create(create), Elem::Annihilate(annihilate)]
            };
            let flip = Complex::new(0.0, -1.0);
            let mut both = number(up);
            both.push(Elem::Number(down));
            Expr::from_terms(vec![
                Term::new(Complex::ONE, Vec::new()),
                Term::new(-Complex::ONE, number(up)),
                Term::new(-Complex::ONE, number(down)),
                Term::new(Complex::from(2.0), both),
                Term::new(flip, exchange(down, up)),
                Term::new(flip, exchange(up, down)),
            ])
        })
        .collect()
}

/// The factors of the particle-hole transformation `c_m -> s_m c^dag_m`
/// of the `modes` with the signs `s_m`: the product of the `M`
/// factors `c^dag_m + s_m c_m` turns `c_m` into
/// `(-1)^(M - 1) s_m c^dag_m` and squares to
/// `(-1)^(M (M - 1) / 2) prod_m s_m`, so the signs are flipped when
/// `M` is even and the first factor carries the phase `i` when the
/// count without it is odd.
pub fn particle_hole(modes: &[(FactorId, f64)]) -> Vec<Expr> {
    let count = modes.len();
    // the factors anticommute, the first one squares to `s_1`: a phase
    // `i` on it turns a `-1` into `+1`. Flipping the signs of an even
    // number of modes leaves their product alone.
    let odd =
        count * count.saturating_sub(1) / 2 + modes.iter().filter(|&&(_, sign)| sign < 0.0).count();
    let phase = if odd.is_multiple_of(2) {
        Complex::ONE
    } else {
        Complex::new(0.0, 1.0)
    };
    modes
        .iter()
        .enumerate()
        .map(|(k, &(mode, sign))| {
            let sign = if count.is_multiple_of(2) { -sign } else { sign };
            let phase = if k == 0 { phase } else { Complex::ONE };
            Expr::from_terms(vec![
                Term::new(phase, vec![Elem::Create(mode)]),
                Term::new(phase * Complex::from(sign), vec![Elem::Annihilate(mode)]),
            ])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{BlockBasis, Charge, Factor, Kind, Space, Spin};
    use crate::ops::Expr;
    use crate::spectrum::{DiagOpts, Diagonalized};

    use crate::models::hubbard_chain;
    use crate::spectrum::diagonalize;

    /// The eigenspaces of the symmetry of `h` on `sector` have the
    /// dimensions `(D +/- tr R) / 2` and their spectra join into the
    /// spectrum of the sector within `tol`.
    fn check_spectrum(space: &Space, h: &Expr, sector: &Sector, symmetry: &Z2, tol: f64) {
        let even = symmetry.project(Parity::Even).expect("even");
        let odd = symmetry.project(Parity::Odd).expect("odd");
        assert_eq!(even.len(), symmetry.dimension(Parity::Even));
        assert_eq!(odd.len(), symmetry.dimension(Parity::Odd));
        let dim = sector.len();
        let trace = symmetry.trace().re;
        assert_eq!(even.len() as f64, (dim as f64 + trace) / 2.0);
        assert_eq!(odd.len() as f64, (dim as f64 - trace) / 2.0);
        let blocks = [BlockBasis::Projected(even), BlockBasis::Projected(odd)];
        let reference = spectrum(space, h, &[BlockBasis::Fock(sector.clone())]);
        let joined = spectrum(space, h, &blocks);
        assert_eq!(joined.len(), dim);
        for (a, b) in joined.iter().zip(&reference) {
            assert!((a - b).abs() < tol, "{a} vs {b}");
        }
    }

    /// The sorted eigenvalues of `h` on the `blocks`.
    fn spectrum(space: &Space, h: &Expr, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized =
            diagonalize(h, space, blocks, &DiagOpts::default()).expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// The spin inversion on the spin-zero sectors of the 4-site
    /// Hubbard chain: the dimensions `(D +/- tr R) / 2` and the joined
    /// spectra equal to the sector spectra.
    #[test]
    fn spin_inversion_splits_the_spin_zero_sectors() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        let pairs: Vec<(FactorId, FactorId)> = (0..4)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let factors = spin_inversion(&pairs);
        for n in 0..=4 {
            let sector =
                Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let symmetry = Z2::new(&model.space, &sector, &factors).expect("symmetry");
            check_spectrum(&model.space, &model.hamiltonian, &sector, &symmetry, 1e-12);
        }
    }

    /// The particle-hole transformation at half filling on the
    /// 4-site chain: the joined spectra equal the spectrum of the
    /// half-filled sector, and the other particle-number sectors are
    /// not closed under it.
    #[test]
    fn particle_hole_at_half_filling() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        // c -> (-1)^site c^dag keeps the hopping of the bipartite chain
        let mut modes = Vec::new();
        for site in 0..4 {
            for spin in [Spin::Up, Spin::Down] {
                modes.push((
                    model.mode(site, spin),
                    if site.is_multiple_of(2) { 1.0 } else { -1.0 },
                ));
            }
        }
        let factors = particle_hole(&modes);
        for n in 0..=4 {
            let sector = Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector");
            let symmetry = Z2::new(&model.space, &sector, &factors);
            if n != 4 {
                assert!(matches!(symmetry, Err(Error::InvalidInput(_))));
                continue;
            }
            let symmetry = symmetry.expect("symmetry");
            // no state is its own complement
            assert_eq!(symmetry.fixed_points(), 0);
            assert_eq!(symmetry.trace(), Complex::ZERO);
            check_spectrum(&model.space, &model.hamiltonian, &sector, &symmetry, 1e-12);
        }
    }

    /// The particle-hole transformation squares to the identity and
    /// turns every mode into `s` times its creation operator, whatever
    /// the number of modes and the signs: the Hubbard atom with the sign
    /// patterns of its two modes, and three spinless modes.
    #[test]
    fn particle_hole_squares_to_the_identity() {
        let model = hubbard_chain(1, 1.0, 4.0, 2.0).expect("model");
        let modes = [model.mode(0, Spin::Up), model.mode(0, Spin::Down)];
        let sector = Sector::new(&model.space, &[]).expect("sector");
        let dim = sector.len();
        for signs in [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] {
            let signed: Vec<(FactorId, f64)> = modes
                .iter()
                .zip(signs)
                .map(|(&mode, sign)| (mode, sign))
                .collect();
            let factors = particle_hole(&signed);
            let symmetry = Z2::new(&model.space, &sector, &factors).expect("symmetry");
            // the unitary of the symmetry on the sector
            let mut r = Matrix::zeros_shape(dim, dim);
            for s in 0..dim {
                let (t, phase) = symmetry.image(s);
                r.set(t, s, phase);
            }
            for (k, &mode) in modes.iter().enumerate() {
                let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)])
                    .assemble(&model.space, &sector, &sector, 0.0)
                    .expect("c");
                let expected = c.adjoint().scale(Complex::from(signs[k]));
                let transformed = r.matmul(&c).matmul(&r.adjoint());
                for i in 0..dim {
                    for j in 0..dim {
                        assert!(
                            (transformed.get(i, j) - expected.get(i, j)).abs() < 1e-12,
                            "signs {signs:?}: R c R^dag is not s c^dag"
                        );
                    }
                }
            }
        }
        let space = Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let modes: Vec<(FactorId, f64)> = (0..3).map(|k| (FactorId::new(k), 1.0)).collect();
        Z2::new(&space, &sector, &particle_hole(&modes)).expect("three modes");
    }

    /// A factor that is not a signed permutation, a factor leaving the
    /// sector, an empty list and a product that does not square to the
    /// identity are rejected.
    #[test]
    fn rejects_invalid_symmetries() {
        let model = hubbard_chain(2, 1.0, 4.0, 2.0).expect("model");
        let sector = Sector::new(&model.space, &[Charge::NFermion(2)]).expect("sector");
        assert!(matches!(
            Z2::new(&model.space, &sector, &[]),
            Err(Error::InvalidInput(_))
        ));
        let number = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        // the number operator maps the singly occupied states onto no state
        assert!(matches!(
            Z2::new(&model.space, &sector, &[number]),
            Err(Error::InvalidInput(_))
        ));
        // a creation operator leaves the sector
        let creation = Expr::new(Complex::ONE, vec![Elem::Create(model.mode(0, Spin::Up))]);
        assert!(matches!(
            Z2::new(&model.space, &sector, &[creation]),
            Err(Error::InvalidInput(_))
        ));
        // two particle-hole factors on an even number of modes do not square to the identity without the phase
        let modes = [
            (model.mode(0, Spin::Up), 1.0),
            (model.mode(0, Spin::Down), 1.0),
        ];
        let mut factors = particle_hole(&modes);
        factors[0] = Expr::new(Complex::ONE, vec![Elem::Create(modes[0].0)]);
        let odd = Sector::new(&model.space, &[Charge::NFermion(1)]).expect("sector");
        assert!(matches!(
            Z2::new(&model.space, &odd, &factors),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The unitary of the symmetry on its sector, `R |s> = phase |image>`:
    /// a matrix from the image of every state.
    fn unitary(symmetry: &Z2) -> Matrix {
        let dim = symmetry.sector().len();
        let mut r = Matrix::zeros_shape(dim, dim);
        for s in 0..dim {
            let (t, phase) = symmetry.image(s);
            r.set(t, s, phase);
        }
        r
    }

    /// `R v`, the unitary applied to the column `v` state by state.
    fn applied(r: &Matrix, v: &[Complex]) -> Vec<Complex> {
        (0..r.nrows())
            .map(|row| (0..r.ncols()).map(|col| r.get(row, col) * v[col]).sum())
            .collect()
    }

    /// The columns of the `transform` lie in the eigenspace of the
    /// `parity` of the unitary `r`: `R v = p v` and `(I + p R) v = v`
    /// bit for bit, and they are orthonormal.
    fn check_eigenspace(r: &Matrix, transform: &Matrix, parity: Parity) {
        let dim = r.nrows();
        for a in 0..transform.ncols() {
            let column: Vec<Complex> = (0..dim).map(|row| transform.get(row, a)).collect();
            let image = applied(r, &column);
            for row in 0..dim {
                assert_eq!(image[row], column[row].scale(parity.sign()), "R v = p v");
                assert_eq!(
                    (column[row] + image[row].scale(parity.sign())).scale(0.5),
                    column[row],
                    "(I + p R) v = v"
                );
            }
            for b in 0..transform.ncols() {
                let product: Complex = (0..dim)
                    .map(|row| column[row].conj() * transform.get(row, b))
                    .sum();
                let expected = if a == b { Complex::ONE } else { Complex::ZERO };
                assert!(
                    (product - expected).abs() < 1e-14,
                    "the columns {a} and {b}: {product}"
                );
            }
        }
    }

    /// The spin inversion on the spin-zero sectors and the particle-hole
    /// transformation at half filling of the 4-site chain: the
    /// structured projection of each parity has the dimension of the
    /// eigenspace and no dense form yet; the transform it generates once
    /// and keeps, the same for a clone, is made of columns of the
    /// eigenspace of the parity orthonormal to `1e-14`; `project` gives
    /// the dense projection of the same transform, serialized with the
    /// keys `from` and `transform` only, the structured one with `from`
    /// and `images`.
    #[test]
    fn the_structured_projections_are_the_dense_ones() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        let pairs: Vec<(FactorId, FactorId)> = (0..4)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let mut cases: Vec<(Sector, Vec<Expr>)> = Vec::new();
        for n in 0..=4 {
            let sector =
                Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            cases.push((sector, spin_inversion(&pairs)));
        }
        // c -> (-1)^site c^dag keeps the hopping of the bipartite chain
        let mut modes = Vec::new();
        for site in 0..4 {
            for spin in [Spin::Up, Spin::Down] {
                modes.push((
                    model.mode(site, spin),
                    if site.is_multiple_of(2) { 1.0 } else { -1.0 },
                ));
            }
        }
        cases.push((
            Sector::new(&model.space, &[Charge::NFermion(4)]).expect("sector"),
            particle_hole(&modes),
        ));
        for (sector, factors) in cases {
            let symmetry = Z2::new(&model.space, &sector, &factors).expect("symmetry");
            let r = unitary(&symmetry);
            for parity in [Parity::Even, Parity::Odd] {
                let projection = symmetry.projection(parity).expect("projection");
                assert!(matches!(projection.kind, Kind::Images(_)));
                assert!(projection.dense.get().is_none());
                assert_eq!(projection.len(), symmetry.dimension(parity));
                let transform = projection.transform();
                assert!(std::ptr::eq(transform, projection.transform()));
                let cloned = projection.clone();
                assert!(!std::ptr::eq(transform, cloned.transform()));
                assert_eq!(*transform, *cloned.transform());
                check_eigenspace(&r, transform, parity);
                let value = serde_json::to_value(&projection).expect("json");
                let keys: Vec<&str> = value
                    .as_object()
                    .expect("object")
                    .keys()
                    .map(String::as_str)
                    .collect();
                assert_eq!(keys, ["from", "images"]);
                let dense = symmetry.project(parity).expect("project");
                assert!(matches!(dense.kind, Kind::Dense(_)));
                assert_eq!(
                    dense,
                    Projection::new(sector.clone(), transform.clone()).expect("dense")
                );
                let value = serde_json::to_value(&dense).expect("json");
                let keys: Vec<&str> = value
                    .as_object()
                    .expect("object")
                    .keys()
                    .map(String::as_str)
                    .collect();
                assert_eq!(keys, ["from", "transform"]);
            }
        }
    }

    /// A symmetry whose phases are not real, the particle-hole
    /// transformation of three spinless modes: the projection holds its
    /// dense matrix, the one `project` gives, and its columns lie in
    /// the eigenspace.
    #[test]
    fn a_symmetry_with_imaginary_phases_projects_dense() {
        let space = Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let sector = Sector::new(&space, &[]).expect("sector");
        let modes: Vec<(FactorId, f64)> = (0..3).map(|k| (FactorId::new(k), 1.0)).collect();
        let symmetry = Z2::new(&space, &sector, &particle_hole(&modes)).expect("symmetry");
        assert!((0..sector.len()).any(|s| symmetry.image(s).1.im != 0.0));
        let r = unitary(&symmetry);
        for parity in [Parity::Even, Parity::Odd] {
            let projection = symmetry.projection(parity).expect("projection");
            assert!(matches!(projection.kind, Kind::Dense(_)));
            assert_eq!(projection, symmetry.project(parity).expect("project"));
            assert_eq!(projection.len(), symmetry.dimension(parity));
            check_eigenspace(&r, projection.transform(), parity);
        }
    }
}
