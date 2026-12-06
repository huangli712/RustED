//
// Project : RustED (风荷)
// File    : src/spectrum/partial.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lowest eigenpairs of Fock blocks by the Lanczos method
//           on their sparse matrices, and the ground level
//

use std::mem::size_of;

use crate::basis::{BlockBasis, Sector, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::{Csr, LanczosOpts};

use crate::capacity::DENSE_BUDGET;

use crate::capacity::ensure;
use crate::linalg::lanczos;
use crate::ops::Expr;

/// Seed of the generic vectors of the searches for the partners of a
/// level.
const SEED: u64 = 0x2545_F491_4F6C_DD1D;

/// Searches of a block that fell back onto a known state before the
/// searches for the partners of a level end.
const FALLBACKS: usize = 3;

/// The lowest eigenpairs of a Hamiltonian on Fock blocks, found by
/// `diagonalize_lowest`.
#[derive(Clone, Debug)]
pub struct PartialSpectrum {
    /// The space.
    pub space: Space,

    /// The lowest eigenpairs of every block.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: LanczosOpts,
}

/// The lowest eigenpairs of one Fock block.
#[derive(Clone, Debug)]
pub struct PartialBlock {
    /// The Fock block.
    pub basis: BlockBasis,

    /// The eigenvalues found, ascending: fewer than asked for in a
    /// block of smaller dimension, none in an empty one.
    pub evals: Vec<f64>,

    /// The eigenvectors in the basis of the block, of unit norm and
    /// orthogonal to each other, one per eigenvalue.
    pub evecs: Vec<Vec<Complex>>,

    /// The residual `|H v - theta v|` of every pair.
    pub residuals: Vec<f64>,

    /// Krylov iterations of the block, restarts included.
    pub iterations: usize,
}

/// The ground level of a partial spectrum.
#[derive(Clone, Debug)]
pub struct GroundLevel {
    /// The lowest eigenvalue over the blocks.
    pub energy: f64,

    /// The orthonormal states of the level: the block and the vector in
    /// the basis of the block.
    pub states: Vec<(usize, Vec<Complex>)>,
}

/// The `opts.n_eigen` lowest eigenpairs of the Hermitian `h` on the
/// Fock `blocks` of `space`, block by block: the sparse matrix of the
/// block from its transition table, the Lanczos method on it. Every
/// pair comes with its residual, the certificate the Lanczos method
/// gives: it is a pair of `diagonalize` within that residual. A search
/// reports one Ritz vector per distinct eigenvalue: the partners of a
/// degenerate level come from `PartialSpectrum::ground_level`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a projected block or no eigenpair
/// wanted, `Error::HermiticityViolation` when `h` is not Hermitian on a
/// block, `Error::CapacityExceeded` when the Krylov basis of a block
/// exceeds the default budget of 2 GiB, and the errors of `lanczos`.
pub fn diagonalize_lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &LanczosOpts,
) -> Result<PartialSpectrum, Error> {
    if opts.n_eigen == 0 {
        return Err(Error::InvalidInput(
            "diagonalize_lowest: at least one eigenpair is wanted".to_owned(),
        ));
    }
    let mut found = Vec::with_capacity(blocks.len());
    for basis in blocks {
        let sector = match basis {
            BlockBasis::Fock(sector) => sector,
            BlockBasis::Projected(_) => {
                return Err(Error::InvalidInput(
                    "diagonalize_lowest: the blocks must be Fock blocks, a projected one needs its transform on the operator"
                        .to_owned(),
                ));
            }
        };
        let pairs = if sector.is_empty() {
            None
        } else {
            let matrix = sparse(h, space, sector)?;
            ensure(
                opts.max_iter
                    .min(sector.len())
                    .saturating_mul(sector.len())
                    .saturating_mul(size_of::<Complex>()),
                DENSE_BUDGET,
            )?;
            let search = LanczosOpts {
                n_eigen: opts.n_eigen.min(sector.len()),
                ..opts.clone()
            };
            Some(lanczos(sector.len(), |x| matrix.matvec(x), &search)?)
        };
        let (evals, evecs, residuals, iterations) = match pairs {
            Some(pairs) => {
                let evecs = (0..pairs.eigenvalues().len())
                    .map(|k| pairs.eigenvector(k).to_vec())
                    .collect();
                (
                    pairs.eigenvalues().to_vec(),
                    evecs,
                    pairs.residuals().to_vec(),
                    pairs.iterations(),
                )
            }
            None => (Vec::new(), Vec::new(), Vec::new(), 0),
        };
        found.push(PartialBlock {
            basis: basis.clone(),
            evals,
            evecs,
            residuals,
            iterations,
        });
    }
    Ok(PartialSpectrum {
        space: space.clone(),
        blocks: found,
        opts: opts.clone(),
    })
}

impl PartialSpectrum {
    /// The ground level: the lowest eigenvalue over the blocks and the
    /// orthonormal states of that level, two eigenvalues of one level
    /// when they differ by at most `degeneracy (1 + |E|)`. Inside a
    /// block the partners of the level come from searches of `h` from
    /// generic vectors orthogonal to the states found.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `degeneracy` that is not
    /// finite and non-negative or a spectrum without a state, and the
    /// errors of `diagonalize_lowest` for the blocks of the level.
    pub fn ground_level(&self, h: &Expr, degeneracy: f64) -> Result<GroundLevel, Error> {
        if !degeneracy.is_finite() || degeneracy < 0.0 {
            return Err(Error::InvalidInput(
                "PartialSpectrum::ground_level: degeneracy must be finite and non-negative"
                    .to_owned(),
            ));
        }
        let energy = self
            .blocks
            .iter()
            .filter_map(|block| block.evals.first())
            .copied()
            .fold(f64::INFINITY, f64::min);
        if !energy.is_finite() {
            return Err(Error::InvalidInput(
                "PartialSpectrum::ground_level: the spectrum holds no state".to_owned(),
            ));
        }
        let width = degeneracy * (1.0 + energy.abs());
        let mut states = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if block
                .evals
                .first()
                .is_none_or(|e| (e - energy).abs() > width)
            {
                continue;
            }
            let matrix = sparse(h, &self.space, block.basis.sector())?;
            let known: Vec<Vec<Complex>> = block
                .evals
                .iter()
                .zip(&block.evecs)
                .filter(|(e, _)| (**e - energy).abs() <= width)
                .map(|(_, v)| v.clone())
                .collect();
            let complete =
                complete_level(&matrix, energy, width, known, &self.opts, SEED ^ b as u64);
            states.extend(complete?.into_iter().map(|state| (b, state)));
        }
        Ok(GroundLevel { energy, states })
    }

    /// `<psi|O|psi>` averaged over the orthonormal states of the
    /// `level`: the expectation value of `O` at zero temperature.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a level without a state, and
    /// the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, level: &GroundLevel, op: &Expr) -> Result<Complex, Error> {
        if level.states.is_empty() {
            return Err(Error::InvalidInput(
                "PartialSpectrum::expectation: the level holds no state".to_owned(),
            ));
        }
        let mut sum = Complex::ZERO;
        for (b, state) in &level.states {
            let block = self.blocks.get(*b).ok_or_else(|| {
                Error::InvalidInput(format!("PartialSpectrum::expectation: no block {b}"))
            })?;
            let sector = block.basis.sector();
            let matrix = op
                .transitions(&self.space, sector, sector, 0.0)?
                .to_csr(sector.len(), sector.len())?;
            let image = matrix.matvec(state)?;
            sum += state
                .iter()
                .zip(&image)
                .map(|(v, o)| v.conj() * *o)
                .sum::<Complex>();
        }
        Ok(sum.scale(1.0 / level.states.len() as f64))
    }
}

/// The Hermitian sparse matrix of `h` on the Fock `sector` of `space`.
///
/// # Errors
/// Returns the errors of `Expr::transitions`, of `TransitionTable::to_csr`
/// and of `Csr::check_hermitian`.
fn sparse(h: &Expr, space: &Space, sector: &Sector) -> Result<Csr, Error> {
    let matrix = h
        .transitions(space, sector, sector, 0.0)?
        .to_csr(sector.len(), sector.len())?;
    matrix.check_hermitian()?;
    Ok(matrix)
}

/// The orthonormal states of the level `energy`, of the half width
/// `width`, of the block: the `known` ones completed by Lanczos searches
/// from generic vectors orthogonal to them, until a search ends on
/// another level or falls back onto a known state `FALLBACKS` times.
///
/// # Errors
/// Returns the errors of `lanczos`.
fn complete_level(
    matrix: &Csr,
    energy: f64,
    width: f64,
    mut known: Vec<Vec<Complex>>,
    opts: &LanczosOpts,
    seed: u64,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = matrix.nrows();
    let mut noise = Noise(seed);
    let mut fallbacks = 0;
    while known.len() < dim && fallbacks < FALLBACKS {
        let mut start: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
        if orthogonalize(&mut start, &known) < 1e-8 {
            // a generic vector on the known states: the next one
            fallbacks += 1;
            continue;
        }
        let found = lanczos(
            dim,
            |x| matrix.matvec(x),
            &LanczosOpts {
                n_eigen: 1,
                start: Some(start),
                ..opts.clone()
            },
        )?;
        if (found.eigenvalues()[0] - energy).abs() > width {
            break;
        }
        let mut state = found.eigenvector(0).to_vec();
        let norm = orthogonalize(&mut state, &known);
        if norm * norm < 0.5 {
            // the search ended on a known state
            fallbacks += 1;
            continue;
        }
        for z in &mut state {
            *z = z.scale(1.0 / norm);
        }
        known.push(state);
        fallbacks = 0;
    }
    Ok(known)
}

/// Remove from `v` its components on the orthonormal `known` vectors,
/// twice for the rounding; the norm left.
fn orthogonalize(v: &mut [Complex], known: &[Vec<Complex>]) -> f64 {
    for _ in 0..2 {
        for k in known {
            let overlap: Complex = k.iter().zip(v.iter()).map(|(k, v)| k.conj() * *v).sum();
            for (x, k) in v.iter_mut().zip(k) {
                *x -= *k * overlap;
            }
        }
    }
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

/// A small linear congruential generator, for the generic vectors.
struct Noise(u64);

impl Noise {
    /// The next complex number, both parts uniform in `[-1, 1)`.
    fn next(&mut self) -> Complex {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Complex::new(
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
            ((self.0 >> 24) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Projection};
    use crate::ops::Elem;

    use crate::spectrum::{DiagOpts, Diagonalized, ThermalState};

    use crate::spectrum::diagonalize;

    use crate::testing::{fock_blocks, hubbard};

    /// Largest distance between the `low` eigenpairs of the blocks and
    /// the dense ones.
    fn against_dense(partial: &PartialSpectrum, dense: &Diagonalized) -> f64 {
        let mut worst = 0.0f64;
        for (low, full) in partial.blocks.iter().zip(&dense.blocks) {
            assert_eq!(low.basis, full.basis);
            for k in 0..low.evals.len() {
                worst = worst.max((low.evals[k] - full.evals[k]).abs());
                assert!(low.residuals[k] <= partial.opts.tol, "{}", low.residuals[k]);
            }
            for (i, u) in low.evecs.iter().enumerate() {
                for (j, v) in low.evecs.iter().enumerate() {
                    let dot: Complex = u.iter().zip(v).map(|(a, b)| a.conj() * *b).sum();
                    let want = if i == j { Complex::ONE } else { Complex::ZERO };
                    assert!((dot - want).abs() < 1e-12, "({i}, {j}): {dot}");
                }
            }
        }
        worst
    }

    /// The lowest pairs of every particle-number sector of the 3-site
    /// chain are those of the dense diagonalization, with their
    /// residual at most the tolerance and orthonormal vectors.
    #[test]
    fn the_lowest_pairs_are_those_of_the_dense_spectrum() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let opts = LanczosOpts {
            n_eigen: 3,
            ..LanczosOpts::default()
        };
        let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        assert!(against_dense(&partial, &dense) < 1e-10);
    }

    /// The Hubbard atom at half filling has a twofold ground level, the
    /// spin up and the spin down state: the level holds both whatever
    /// the blocks are, one for the whole space, the particle-number
    /// sectors or the spin-resolved ones, and its average has one
    /// fermion and half of it spin up.
    #[test]
    fn the_ground_level_holds_every_state() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let modes: Vec<FactorId> = (0..2).map(FactorId::new).collect();
        let n_up = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])]);
        let n = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])])
            + Expr::new(Complex::ONE, vec![Elem::Number(modes[1])]);
        let opts = LanczosOpts::default();
        let whole = vec![BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let numbers = fock_blocks(&space);
        let mut spins = Vec::new();
        for up in 0..2 {
            for down in 0..2 {
                let sector =
                    Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector");
                spins.push(BlockBasis::Fock(sector));
            }
        }
        // the blocks holding the two states of the level, in the order of
        // the blocks: the same one for the whole space and for the
        // particle-number sectors, two different ones once the spin is
        // resolved
        for (blocks, places) in [
            (whole, vec![0, 0]),
            (numbers, vec![1, 1]),
            (spins, vec![1, 2]),
        ] {
            let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
            let level = partial.ground_level(&h, 1e-8).expect("level");
            assert!((level.energy + 2.0).abs() < 1e-12, "{}", level.energy);
            let found: Vec<usize> = level.states.iter().map(|(b, _)| *b).collect();
            assert_eq!(found, places, "{places:?}");
            let up = partial.expectation(&level, &n_up).expect("expectation");
            let all = partial.expectation(&level, &n).expect("expectation");
            assert!((up - Complex::from(0.5)).abs() < 1e-12, "{up}");
            assert!((all - Complex::ONE).abs() < 1e-12, "{all}");
        }
    }

    /// The dimer has a unique ground state: its level holds one state,
    /// its energy is the lowest dense eigenvalue and its expectation
    /// value is the thermal one at a low temperature.
    #[test]
    fn a_unique_ground_state_matches_the_thermal_state() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let partial =
            diagonalize_lowest(&h, &space, &blocks, &LanczosOpts::default()).expect("lowest");
        let level = partial
            .ground_level(&h, 1e-8)
            .expect("a unique ground state");
        assert_eq!(level.states.len(), 1);
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let lowest = dense
            .blocks
            .iter()
            .map(|block| block.evals[0])
            .fold(f64::INFINITY, f64::min);
        assert!((level.energy - lowest).abs() < 1e-10);
        let thermal = ThermalState::new(dense, 400.0).expect("thermal state");
        let d = thermal.d(FactorId::new(0), FactorId::new(1)).expect("d");
        let pair = Expr::new(
            Complex::ONE,
            vec![
                Elem::Number(FactorId::new(0)),
                Elem::Number(FactorId::new(1)),
            ],
        );
        let value = partial.expectation(&level, &pair).expect("expectation");
        assert!((value - Complex::from(d)).abs() < 1e-12, "{value} vs {d}");
    }

    /// A projected block, no eigenpair, a negative degeneracy and a
    /// Hamiltonian that is not Hermitian are rejected.
    #[test]
    fn rejects_what_it_cannot_take() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        assert!(empty.is_empty());
        let blocks = fock_blocks(&space);
        let opts = LanczosOpts::default();
        // an empty block holds no pair and stops nothing
        let mut with_empty = blocks.clone();
        with_empty.push(BlockBasis::Fock(empty));
        let partial = diagonalize_lowest(&h, &space, &with_empty, &opts).expect("lowest");
        assert_eq!(partial.blocks.last().expect("block").evals.len(), 0);
        let all = Sector::new(&space, &[]).expect("sector");
        let projected = BlockBasis::Projected(Projection::identity(all.clone()));
        let err = diagonalize_lowest(&h, &space, &[projected], &opts).expect_err("projected");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let err = diagonalize_lowest(
            &h,
            &space,
            &blocks,
            &LanczosOpts {
                n_eigen: 0,
                ..opts.clone()
            },
        )
        .expect_err("no eigenpair");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
        let err = partial
            .ground_level(&h, -1.0)
            .expect_err("negative degeneracy");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let odd = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        // on the whole space the creation stays inside the block
        let err = diagonalize_lowest(&odd, &space, &[BlockBasis::Fock(all)], &opts)
            .expect_err("not Hermitian");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
    }
}
