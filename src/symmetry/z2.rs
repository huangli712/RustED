//
// Project : RustED (风荷)
// File    : src/symmetry/z2.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : involutive symmetries on Fock sectors and their parity
//           projections
//

use fir::complex::Complex;

use crate::blocks::{Parity, ParityBasis, Projection, ProjectionRepr};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::budget::DENSE_BUDGET;

use crate::assembly::apply_term;
use crate::blocks::{dense_of_columns, pairing_columns};
use crate::budget::{dense_bytes, ensure};

/// Tolerance on the phases of a symmetry.
const PHASE_TOLERANCE: f64 = 1e-12;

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
        sector.check_space(space, "Z2::new")?;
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
                for term in factor.terms().iter() {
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
    /// exactly `+1` or `-1` it holds the dense matrix from the start. An
    /// eigenspace without a state gives the empty projection, `is_empty`
    /// telling.
    ///
    /// At ten million states build the one block needed,
    /// `projection(parity)`, not every block through `build_blocks`: a
    /// block holds a copy of its sector, and the 14 momentum blocks of
    /// `L = 14` take about 8 GiB together. `dense_projection` generates the dense
    /// matrix, for a block whose transform fits `DENSE_BUDGET`.
    ///
    /// # Errors
    /// Returns the errors of `ParityBasis::new`, and
    /// `Error::CapacityExceeded` when the dense matrix of a symmetry
    /// whose phases are not real exceeds the budget of 2 GiB.
    pub fn projection(&self, parity: Parity) -> Result<Projection, Error> {
        let real = self
            .phase
            .iter()
            .all(|&phase| phase.im == 0.0 && (phase.re == 1.0 || phase.re == -1.0));
        if real {
            let basis =
                ParityBasis::new(parity, self.image.clone(), self.phase.clone(), &self.sector)?;
            return Ok(Projection::structured(
                self.sector.clone(),
                ProjectionRepr::Images(Box::new(basis)),
            ));
        }
        // a phase that is not real: the dense matrix, once it fits. The
        // eigenspaces are not empty, a moved pair giving a column to each
        let columns = pairing_columns(&self.image, &self.phase, parity.sign());
        let dim = self.sector.len();
        ensure(dense_bytes(dim, columns.len(), 1), DENSE_BUDGET)?;
        Projection::new(self.sector.clone(), dense_of_columns(dim, &columns))
    }

    /// The projection of the sector onto the eigenspace of `parity` as
    /// a dense projection: `projection` holding its matrix; none for an
    /// eigenspace without a state, whose projection has no transform.
    ///
    /// # Errors
    /// Returns the errors of `Z2::projection`,
    /// `Error::InvalidInput` when the eigenspace of `parity` holds no
    /// state (`dimension` tells), and `Error::CapacityExceeded` when the
    /// dense transform exceeds the budget of 2 GiB.
    pub fn dense_projection(&self, parity: Parity) -> Result<Projection, Error> {
        let projection = self.projection(parity)?;
        if projection.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Z2::dense_projection: the {parity:?} eigenspace holds no state"
            )));
        }
        projection.into_dense()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::eq;

    use fir::linalg::DenseMat;

    use crate::blocks::{BlockBasis, ProjectionRepr};
    use crate::dense::MatrixExt;
    use crate::diagonalization::{DiagonalizationOpts, Diagonalized};
    use crate::hilbert::{Charge, Factor, FactorId, Space, Spin};
    use crate::operators::{Elem, Expr};

    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_chain;
    use crate::symmetry::transformations::{particle_hole, spin_inversion};

    /// The eigenspaces of the symmetry of `h` on `sector` have the
    /// dimensions `(D +/- tr R) / 2`, an empty one giving the empty
    /// projection and no dense one, and their spectra join into the
    /// spectrum of the sector within `tol`.
    fn check_spectrum(space: &Space, h: &Expr, sector: &Sector, symmetry: &Z2, tol: f64) {
        let dim = sector.len();
        let trace = symmetry.trace().re;
        assert_eq!(
            symmetry.dimension(Parity::Even) as f64,
            (dim as f64 + trace) / 2.0
        );
        assert_eq!(
            symmetry.dimension(Parity::Odd) as f64,
            (dim as f64 - trace) / 2.0
        );
        let mut blocks = Vec::new();
        for parity in [Parity::Even, Parity::Odd] {
            let projection = symmetry.projection(parity).expect("projection");
            assert_eq!(projection.len(), symmetry.dimension(parity));
            if projection.is_empty() {
                // an eigenspace without a state: no dense projection
                assert!(matches!(projection.kind, ProjectionRepr::Empty));
                let err = symmetry
                    .dense_projection(parity)
                    .expect_err("no dense form");
                assert_eq!(
                    err,
                    Error::InvalidInput(format!(
                        "Z2::dense_projection: the {parity:?} eigenspace holds no state"
                    ))
                );
                continue;
            }
            blocks.push(BlockBasis::Projected(
                symmetry.dense_projection(parity).expect("dense"),
            ));
        }
        let reference = spectrum(space, h, &[BlockBasis::Fock(sector.clone())]);
        let joined = spectrum(space, h, &blocks);
        assert_eq!(joined.len(), dim);
        for (a, b) in joined.iter().zip(&reference) {
            assert!((a - b).abs() < tol, "{a} vs {b}");
        }
    }

    /// The sorted eigenvalues of `h` on the `blocks`, the ones without a
    /// state left out.
    fn spectrum(space: &Space, h: &Expr, blocks: &[BlockBasis]) -> Vec<f64> {
        let held: Vec<BlockBasis> = blocks
            .iter()
            .filter(|block| !block.is_empty())
            .cloned()
            .collect();
        let diagonalized: Diagonalized =
            diagonalize(h, space, &held, &DiagonalizationOpts::default()).expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks()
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
    fn particle_hole_joins_the_half_filled_sectors() {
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
            let mut r = DenseMat::zeros_shape(dim, dim);
            for s in 0..dim {
                let (t, phase) = symmetry.image(s);
                r.set(t, s, phase);
            }
            for (k, &mode) in modes.iter().enumerate() {
                let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)])
                    .assemble(&model.space, &sector, &sector, 0.0)
                    .expect("c");
                let expected = c.adjoint().scaled(Complex::from(signs[k]));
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
    /// identity are refused.
    #[test]
    fn a_symmetry_that_is_no_involution_is_refused() {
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
    fn unitary_matrix(symmetry: &Z2) -> DenseMat {
        let dim = symmetry.sector().len();
        let mut r = DenseMat::zeros_shape(dim, dim);
        for s in 0..dim {
            let (t, phase) = symmetry.image(s);
            r.set(t, s, phase);
        }
        r
    }

    /// `R v`, the unitary applied to the column `v` state by state.
    fn applied(r: &DenseMat, v: &[Complex]) -> Vec<Complex> {
        (0..r.nrows())
            .map(|row| (0..r.ncols()).map(|col| r.get(row, col) * v[col]).sum())
            .collect()
    }

    /// The columns of the `transform` lie in the eigenspace of the
    /// `parity` of the unitary `r`: `R v = p v` and `(I + p R) v = v`
    /// bit for bit, and they are orthonormal.
    fn check_eigenspace(r: &DenseMat, transform: &DenseMat, parity: Parity) {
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
    /// eigenspace of the parity orthonormal to `1e-14`; `dense_projection` gives
    /// the dense projection of the same transform, and is refused for an
    /// eigenspace without a state, whose projection is the empty one.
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
            let r = unitary_matrix(&symmetry);
            for parity in [Parity::Even, Parity::Odd] {
                let projection = symmetry.projection(parity).expect("projection");
                if projection.is_empty() {
                    // an eigenspace without a state: the empty projection
                    assert!(matches!(projection.kind, ProjectionRepr::Empty));
                    assert!(projection.held_states().is_empty());
                    assert!(symmetry.dense_projection(parity).is_err());
                    continue;
                }
                assert!(matches!(projection.kind, ProjectionRepr::Images(_)));
                assert!(projection.dense.get().is_none());
                assert_eq!(projection.len(), symmetry.dimension(parity));
                let transform = projection.transform();
                assert!(eq(transform, projection.transform()));
                let cloned = projection.clone();
                assert!(!eq(transform, cloned.transform()));
                assert_eq!(*transform, *cloned.transform());
                check_eigenspace(&r, transform, parity);
                let dense = symmetry.dense_projection(parity).expect("project");
                assert!(matches!(dense.kind, ProjectionRepr::Dense(_)));
                assert_eq!(
                    dense,
                    Projection::new(sector.clone(), transform.clone()).expect("dense")
                );
            }
        }
    }

    /// A symmetry whose phases are not real, the particle-hole
    /// transformation of three spinless modes: the projection holds its
    /// dense matrix, the one `dense_projection` gives, and its columns lie in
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
        let r = unitary_matrix(&symmetry);
        for parity in [Parity::Even, Parity::Odd] {
            let projection = symmetry.projection(parity).expect("projection");
            assert!(matches!(projection.kind, ProjectionRepr::Dense(_)));
            assert_eq!(
                projection,
                symmetry.dense_projection(parity).expect("project")
            );
            assert_eq!(projection.len(), symmetry.dimension(parity));
            check_eigenspace(&r, projection.transform(), parity);
        }
    }
}
