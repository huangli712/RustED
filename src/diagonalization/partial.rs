//
// Project : RustED (风荷)
// File    : src/diagonalization/partial.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lowest eigenpairs of Fock blocks by the Lanczos method
//           on their sparse matrices, the ground level and the thermal
//           enumeration from them
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::{Eigensolver, EigensolverOpts};
use crate::rng::Noise;
use crate::shard::Shard;

use crate::iterative::solve;
use crate::ops::{Action, Expr};
use crate::rng::mixed;

/// Seed of the generic vectors of the searches for the partners of a
/// level.
pub(super) const SEED: u64 = 0x2545_F491_4F6C_DD1D;

/// Searches of a block that fell back onto a known state before the
/// searches for the partners of a level end.
pub(super) const FALLBACKS: usize = 3;

/// Two eigenvalues are of one level in the enumeration by weight when
/// they differ by at most `LEVEL (1 + |E|)`.
pub(super) const LEVEL: f64 = 1e-8;

/// The lowest eigenpairs of a Hamiltonian on Fock blocks, found by
/// `diagonalize_lowest`.
#[derive(Clone, Debug)]
pub struct PartialSpectrum {
    /// The space.
    pub space: Space,

    /// The lowest eigenpairs of every block.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: EigensolverOpts,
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
    pub fn ground_level(&self, h: &Expr, degeneracy: f64) -> Result<GroundSubspace, Error> {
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
        let shard = shard_of(&self.opts, "PartialSpectrum::ground_level")?;
        let mut states = Vec::new();
        for (local, block) in self.blocks.iter().enumerate() {
            // the position of the block in the complete list the shard
            // was taken of, the seed of the search for its partners: the
            // shard keeps the blocks in their order
            let b = shard
                .index
                .saturating_add(shard.count.saturating_mul(local));
            if block
                .evals
                .first()
                .is_none_or(|e| (e - energy).abs() > width)
            {
                continue;
            }
            let action = Action::on_block(&self.space, h, &block.basis, true)?;
            let known: Vec<Vec<Complex>> = block
                .evals
                .iter()
                .zip(&block.evecs)
                .filter(|(e, _)| (**e - energy).abs() <= width)
                .map(|(_, v)| v.clone())
                .collect();
            let complete =
                complete_level(&action, energy, width, known, &self.opts, SEED ^ b as u64);
            states.extend(complete?.into_iter().map(|state| (local, state)));
        }
        Ok(GroundSubspace { energy, states })
    }

    /// `<psi|O|psi>` averaged over the orthonormal states of the
    /// `level`: the expectation value of `O` at zero temperature, the
    /// operator applied to the block through its transition table when it
    /// fits the budget, on the fly otherwise.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a level without a state, and
    /// the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, level: &GroundSubspace, op: &Expr) -> Result<Complex, Error> {
        self.expectation_as(level, op, true)
    }

    /// `expectation` with the transition-table representation refused
    /// when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `expectation`.
    fn expectation_as(
        &self,
        level: &GroundSubspace,
        op: &Expr,
        table: bool,
    ) -> Result<Complex, Error> {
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
            let action = Action::on_block_as(&self.space, op, &block.basis, false, table)?;
            sum += action.quadratic(state)?;
        }
        Ok(sum.scale(1.0 / level.states.len() as f64))
    }
}

/// The lowest state of a block in the complement of the states kept
/// before.
#[derive(Clone)]
pub(super) struct Lowest {
    /// The eigenvalue.
    pub(super) energy: f64,

    /// The eigenvector, of unit norm.
    pub(super) state: Vec<Complex>,

    /// The residual `|H v - E v|` against the sparse matrix.
    pub(super) residual: f64,

    /// Krylov iterations of the search.
    pub(super) iterations: usize,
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
pub struct GroundSubspace {
    /// The lowest eigenvalue over the blocks.
    pub energy: f64,

    /// The orthonormal states of the level: the block and the vector in
    /// the basis of the block.
    pub states: Vec<(usize, Vec<Complex>)>,
}

/// The `opts.n_eigen` lowest eigenpairs of the Hermitian `h` on the
/// Fock `blocks` of `space`, block by block: the block is applied
/// through its transition table when it fits the budget, on the fly
/// otherwise, the Lanczos method on it. Every
/// pair comes with its residual, the certificate the Lanczos method
/// gives: it is a pair of `diagonalize` within that residual. A search
/// reports one Ritz vector per distinct eigenvalue: the partners of a
/// degenerate level come from `PartialSpectrum::ground_level`.
///
/// The shard `opts.shard` names, when there is one, takes the blocks at
/// the positions it holds in the list given, alone: the spectrum holds
/// those blocks, in their order, each one the pairs the call without
/// shards gives it, bit for bit, since a block is searched on its own. A
/// shard that holds no block gives a spectrum without blocks.
///
/// # Errors
/// Returns `Error::InvalidInput` when no eigenpair is wanted,
/// `Error::HermiticityViolation` when `h` is not Hermitian on a
/// block, `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis the search needs, and the errors of `lanczos`.
pub fn diagonalize_lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &EigensolverOpts,
) -> Result<PartialSpectrum, Error> {
    lowest(h, space, blocks, opts, true)
}

/// The shard of the blocks the options name, the whole list when they
/// name none: judged here, since a shard built through its fields does
/// not come through `lanczos`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number.
pub(super) fn shard_of(opts: &EigensolverOpts, what: &str) -> Result<Shard, Error> {
    match opts.shard {
        None => Ok(Shard::whole()),
        Some(shard) if shard.count > 0 && shard.index < shard.count => Ok(shard),
        Some(shard) => Err(Error::InvalidInput(format!(
            "{what}: the shard {} of {} shards",
            shard.index, shard.count
        ))),
    }
}

/// `diagonalize_lowest` with the transition-table representation
/// refused when `table` is false.
///
/// # Errors
/// Returns the errors of `diagonalize_lowest`.
fn lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &EigensolverOpts,
    table: bool,
) -> Result<PartialSpectrum, Error> {
    if opts.n_eigen == 0 {
        return Err(Error::InvalidInput(
            "diagonalize_lowest: at least one eigenpair is wanted".to_owned(),
        ));
    }
    let shard = shard_of(opts, "diagonalize_lowest")?;
    let mut found = Vec::with_capacity(blocks.len());
    for (b, basis) in blocks.iter().enumerate() {
        // the blocks of the shard alone
        if !shard.holds(b) {
            continue;
        }
        let pairs = if basis.is_empty() {
            None
        } else {
            let action = Action::on_block_as(space, h, basis, true, table)?;
            let dim = action.dim();
            let search = EigensolverOpts {
                n_eigen: opts.n_eigen.min(dim),
                ..opts.clone()
            };
            Some(solve(
                dim,
                |x| action.apply(x),
                block_diagonal(&action, opts),
                &search,
                &[],
            )?)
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

/// The diagonal of the block for the Davidson method, `None` for the
/// Lanczos one.
fn block_diagonal<'a>(action: &'a Action, opts: &EigensolverOpts) -> Option<&'a [f64]> {
    (opts.method == Eigensolver::Davidson).then(|| action.diagonal())
}

/// The lowest state of the block applied through `action` in the
/// orthogonal complement of the orthonormal `known`, from the generic
/// `start`: the residual of the pair is taken against the block itself.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis the search needs, `Error::NotConverged` when the residual
/// exceeds `opts.tolerance`, and the errors of `lanczos` and of the product.
pub(super) fn search(
    action: &Action,
    known: &[Vec<Complex>],
    start: Vec<Complex>,
    opts: &EigensolverOpts,
) -> Result<Lowest, Error> {
    let dim = action.dim();
    let found = solve(
        dim,
        |x| action.apply(x),
        block_diagonal(action, opts),
        &EigensolverOpts {
            n_eigen: 1,
            start: Some(start),
            ..opts.clone()
        },
        known,
    )?;
    let energy = found.eigenvalues()[0];
    let state = found.eigenvector(0).to_vec();
    let image = action.apply(&state)?;
    let residual = state
        .iter()
        .zip(&image)
        .map(|(x, hx)| (*hx - *x * Complex::from(energy)).abs_sqr())
        .sum::<f64>()
        .sqrt();
    if residual > opts.tolerance {
        return Err(Error::NotConverged {
            iterations: found.iterations(),
            residual,
        });
    }
    Ok(Lowest {
        energy,
        state,
        residual,
        iterations: found.iterations(),
    })
}

/// A generic vector of the `dim` elements of the block at the position
/// `block` of the complete list, for the search of the state that follows
/// `taken` kept ones: the seeds of `diagonalize_thermal`. The `fallback`
/// tells the draw apart from the ones before it, a start vector that
/// lies in the span of the kept states being drawn again.
pub(super) fn generic(block: usize, taken: usize, dim: usize, fallback: usize) -> Vec<Complex> {
    let mut noise =
        Noise(mixed(SEED, block, taken) ^ (fallback as u64).wrapping_mul(0x1656_677B_19E3_7ADC));
    (0..dim).map(|_| noise.next()).collect()
}

/// The shifted weight `count e^{exponent}` as one exponential: the
/// states of a block that underflow one by one still weigh what the
/// block holds.
pub(super) fn shifted(count: f64, exponent: f64) -> f64 {
    (exponent + count.ln()).exp()
}

/// The orthonormal states of the level `energy`, of the half width
/// `width`, of the block: the `known` ones completed by Lanczos searches
/// from generic vectors orthogonal to them, until a search ends on
/// another level or falls back onto a known state `FALLBACKS` times.
///
/// The known partners are deflated: the start vector is orthogonal to
/// them, and so is every vector of the search, the start of the
/// verification search of a thick-restarted one included, which would
/// find a known partner again.
///
/// # Errors
/// Returns the errors of `deflated`.
fn complete_level(
    action: &Action,
    energy: f64,
    width: f64,
    mut known: Vec<Vec<Complex>>,
    opts: &EigensolverOpts,
    seed: u64,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = action.dim();
    let mut noise = Noise(seed);
    let mut fallbacks = 0;
    while known.len() < dim && fallbacks < FALLBACKS {
        let mut start: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
        if orthogonalize(&mut start, &known) < 1e-8 {
            // a generic vector on the known states: the next one
            fallbacks += 1;
            continue;
        }
        let found = solve(
            dim,
            |x| action.apply(x),
            block_diagonal(action, opts),
            &EigensolverOpts {
                n_eigen: 1,
                start: Some(start),
                ..opts.clone()
            },
            &known,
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
pub(super) fn orthogonalize(v: &mut [Complex], known: &[Vec<Complex>]) -> f64 {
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

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    use crate::basis::{Charge, FactorId, Sector, Spin};
    use crate::blocks::{Kind, Parity, Projection};
    use crate::diagonalization::{DiagOpts, Diagonalized, ThermalState};
    use crate::ops::Elem;
    use crate::shard::Shard;
    use crate::symmetry::Translation;
    use crate::symmetry::{PointGroup, SymmetryMethod, Z2};

    use crate::dense::Matrix;
    use crate::diagonalization::diagonalize;
    use crate::symmetry::build_blocks;

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{
        fock_blocks, ring_particle_hole, ring_symmetries, ring_translation, structured,
    };

    use super::super::partial_thermal::{PartialThermalState, Rule};

    use super::super::partial_thermal::{diagonalize_thermal, enumerate};

    /// Largest distance between the `low` eigenpairs of the blocks and
    /// the dense ones.
    fn against_dense(partial: &PartialSpectrum, dense: &Diagonalized) -> f64 {
        let mut worst = 0.0f64;
        for (low, full) in partial.blocks.iter().zip(&dense.blocks) {
            assert_eq!(low.basis, full.basis);
            for k in 0..low.evals.len() {
                worst = worst.max((low.evals[k] - full.evals[k]).abs());
                assert!(
                    low.residuals[k] <= partial.opts.tolerance,
                    "{}",
                    low.residuals[k]
                );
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
        let opts = EigensolverOpts {
            n_eigen: 3,
            ..EigensolverOpts::default()
        };
        let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        assert!(against_dense(&partial, &dense) < 1e-10);
    }

    /// A generic vector depends on the position of the block, on the
    /// states kept before it and on the fallback: the draw that follows
    /// a start vector lying in the span of the kept states is another
    /// one, so that the fallbacks of the enumeration are not the same
    /// vector again.
    #[test]
    fn a_fallback_draws_another_generic_vector() {
        let apart = |a: &[Complex], b: &[Complex]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (*x - *y).abs())
                .fold(0.0f64, f64::max)
        };
        let first = generic(1, 2, 16, 0);
        assert!(apart(&first, &generic(1, 2, 16, 0)) == 0.0);
        for fallback in 1..FALLBACKS {
            assert!(apart(&first, &generic(1, 2, 16, fallback)) > 1e-3);
        }
        // the block and the states kept still tell the draws apart
        assert!(apart(&first, &generic(0, 2, 16, 0)) > 1e-3);
        assert!(apart(&first, &generic(1, 3, 16, 0)) > 1e-3);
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
        let opts = EigensolverOpts::default();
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
            diagonalize_lowest(&h, &space, &blocks, &EigensolverOpts::default()).expect("lowest");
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

    /// No eigenpair, a negative degeneracy and a Hamiltonian that is not
    /// Hermitian are rejected; a block of a dense transform is taken, the
    /// identity giving the Fock block.
    #[test]
    fn rejects_what_it_cannot_take() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        assert!(empty.is_empty());
        let blocks = fock_blocks(&space);
        let opts = EigensolverOpts::default();
        // an empty block holds no pair and stops nothing
        let mut with_empty = blocks.clone();
        with_empty.push(BlockBasis::Fock(empty));
        let partial = diagonalize_lowest(&h, &space, &with_empty, &opts).expect("lowest");
        assert_eq!(partial.blocks.last().expect("block").evals.len(), 0);
        // the identity projection is a block of a dense transform: the
        // spectrum of the Fock block, by another path
        let all = Sector::new(&space, &[]).expect("sector");
        let projected = BlockBasis::Projected(Projection::identity(all.clone()));
        let through = diagonalize_lowest(&h, &space, &[projected], &opts).expect("projected");
        let fock =
            diagonalize_lowest(&h, &space, &[BlockBasis::Fock(all.clone())], &opts).expect("fock");
        agree_within(
            "the identity projection",
            &through.blocks[0].evals,
            &fock.blocks[0].evals,
            1e-10,
        );
        let err = diagonalize_lowest(
            &h,
            &space,
            &blocks,
            &EigensolverOpts {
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

    /// Through the entries the rows path and the transition table give
    /// the same spectrum of the 6-site chain: the lowest eigenvalues, the
    /// thermal enumeration and the expectation values, with an observable
    /// of complex matrix elements beside a real one; a non-Hermitian
    /// Hamiltonian and an operator leaving the blocks are refused on the
    /// rows path too.
    #[test]
    fn the_entries_agree_between_the_rows_path_and_the_table() {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        // the sectors of two, three and four fermions
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[2..=4].to_vec();
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let table = lowest(&h, &space, &blocks, &opts, true).expect("table");
        let rows = lowest(&h, &space, &blocks, &opts, false).expect("rows");
        for (a, b) in table.blocks.iter().zip(&rows.blocks) {
            assert_eq!(a.basis, b.basis);
            for (x, y) in a.evals.iter().zip(&b.evals) {
                assert!((x - y).abs() <= 1e-10, "{x} against {y}");
            }
        }

        let rule = Rule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 4,
        };
        let mut starts = |block: usize, taken: usize, dim: usize, fallback: usize| {
            let mut noise = Noise(
                SEED ^ (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (taken as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                    ^ (fallback as u64).wrapping_mul(0x1656_677B_19E3_7ADC),
            );
            (0..dim).map(|_| noise.next()).collect()
        };
        let heat_table =
            enumerate(&h, &space, &blocks, &rule, &opts, true, &mut starts).expect("table");
        let heat_rows =
            enumerate(&h, &space, &blocks, &rule, &opts, false, &mut starts).expect("rows");
        for (x, y) in [
            (heat_table.emin, heat_rows.emin),
            (heat_table.z_kept, heat_rows.z_kept),
            (heat_table.bound, heat_rows.bound),
        ] {
            assert!((x - y).abs() <= 1e-9 * x.abs(), "{x} against {y}");
        }

        // an observable of complex matrix elements beside a real one, on
        // the same spectrum
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let density = Expr::new(Complex::ONE, vec![Elem::Number(a)]);
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let level = table.ground_level(&h, 1e-8).expect("level");
        for op in [&density, &current] {
            let x = table.expectation(&level, op).expect("table");
            let y = table.expectation_as(&level, op, false).expect("rows");
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
            let x = heat_table.expectation(op).expect("table");
            let y = heat_table.expectation_as(op, false).expect("rows");
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }

        // refused on the rows path as on the table
        let one_way = Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)]);
        let lifting = Expr::new(Complex::ONE, vec![Elem::Create(a)]);
        for table in [true, false] {
            assert!(matches!(
                lowest(&one_way, &space, &blocks, &opts, table),
                Err(Error::HermiticityViolation { .. })
            ));
            let spectrum = lowest(&h, &space, &blocks, &opts, table).expect("spectrum");
            assert!(matches!(
                spectrum.expectation_as(&level, &lifting, table),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                enumerate(&one_way, &space, &blocks, &rule, &opts, table, &mut starts),
                Err(Error::HermiticityViolation { .. })
            ));
        }
    }

    /// The Davidson method through the entry: on every block the lowest
    /// pair is that of the Lanczos method within `1e-9`, every pair lies
    /// between the lowest level and the distinct level of its rank (a
    /// degenerate partner is a pair of its own here, where the Lanczos
    /// search reports one pair per distinct level), and every residual is
    /// the true one within the tolerance.
    #[test]
    fn the_davidson_method_through_the_entry() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let by_lanczos = diagonalize_lowest(
            &h,
            &space,
            &blocks,
            &EigensolverOpts {
                n_eigen: 2,
                ..Default::default()
            },
        )
        .expect("lanczos");
        let opts = EigensolverOpts {
            n_eigen: 2,
            block: 2,
            method: Eigensolver::Davidson,
            ..Default::default()
        };
        let by_davidson = diagonalize_lowest(&h, &space, &blocks, &opts).expect("davidson");
        assert_eq!(by_lanczos.blocks.len(), by_davidson.blocks.len());
        for (by_lanczos, by_davidson) in by_lanczos.blocks.iter().zip(&by_davidson.blocks) {
            assert_eq!(by_lanczos.evals.len(), by_davidson.evals.len());
            let sector = by_davidson.basis.sector();
            let action = Action::hermitian(&space, &h, sector).expect("action");
            let lowest = by_lanczos.evals[0];
            for (i, ((level, &theta), (state, &residual))) in by_lanczos
                .evals
                .iter()
                .zip(&by_davidson.evals)
                .zip(by_davidson.evecs.iter().zip(&by_davidson.residuals))
                .enumerate()
            {
                // no pair below the lowest level, the first one on it, and
                // the pair of a rank at most the distinct level of it
                assert!(
                    theta >= lowest - 1e-9,
                    "the pair {i}: {theta} below {lowest}"
                );
                if i == 0 {
                    assert!((theta - lowest).abs() <= 1e-9, "the lowest pair: {theta}");
                }
                assert!(
                    theta <= level + 1e-9,
                    "the pair {i}: {theta} above the level {level}"
                );
                let image = action.apply(state).expect("apply");
                let true_residual = state
                    .iter()
                    .zip(&image)
                    .map(|(&s, &hx)| (hx - s * Complex::from(theta)).abs_sqr())
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    true_residual <= opts.tolerance,
                    "the pair {i}: {true_residual}"
                );
                assert!((true_residual - residual).abs() <= 1e-12);
            }
        }
    }

    /// The dense spectrum of the `block` of `h`: the dense path on a
    /// clone of the block, so that the dense form of the block itself is
    /// never asked for.
    fn dense_spectrum(space: &Space, h: &Expr, block: &BlockBasis) -> Diagonalized {
        let reference = block.clone();
        diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense")
    }

    /// Whether the `found` are as many as the `expected` and each one
    /// within `tolerance` of that of its rank; `what` names the
    /// comparison in the failure.
    fn agree_within(what: &str, found: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(
            found.len(),
            expected.len(),
            "{what}: {found:?} against {expected:?}"
        );
        for (a, b) in found.iter().zip(expected) {
            assert!(
                (a - b).abs() <= tolerance * (1.0 + b.abs()),
                "{what}: {a} against {b}, the whole lists {found:?} and {expected:?}"
            );
        }
    }

    /// Whether the eigenvalues `found` by a search are the lowest ones
    /// of the ascending `evals` of the dense spectrum: a search gives
    /// one Ritz vector per distinct eigenvalue at least, a degenerate
    /// partner may come with it or from `ground_level`, so the distinct
    /// values of `found` are the first of the distinct values of
    /// `evals`; `what` names the comparison in the failure.
    fn agree_lowest(what: &str, found: &[f64], evals: &[f64], tolerance: f64) {
        let found = distinct(found);
        let expected = distinct(evals);
        agree_within(what, &found, &expected[..found.len()], tolerance);
    }

    /// The values of the ascending `evals` that differ from the one kept
    /// before, two within `1e-8` of each other counted once: what a
    /// search from one start vector reports.
    fn distinct(evals: &[f64]) -> Vec<f64> {
        let mut kept: Vec<f64> = Vec::new();
        for &e in evals {
            if kept
                .last()
                .is_none_or(|&last| (e - last).abs() > 1e-8 * (1.0 + e.abs()))
            {
                kept.push(e);
            }
        }
        kept
    }

    /// `<v|a|v>` for the dense `a` and the vector `v`.
    fn quadratic(a: &Matrix, v: &[Complex]) -> Complex {
        (0..a.nrows())
            .map(|r| v[r].conj() * (0..a.ncols()).map(|c| a.get(r, c) * v[c]).sum::<Complex>())
            .sum()
    }

    /// The structured `block` of `h` through `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level`: the two lowest
    /// eigenpairs are those of the dense spectrum within `1e-10` (a
    /// search gives one Ritz vector per distinct eigenvalue at least, a
    /// degenerate partner may come with it or from `ground_level`), and
    /// so are the three states the thermal enumeration keeps, degenerate
    /// partners included; the ground level
    /// returns vectors of the dimension of the block and as many
    /// partners as the dense spectrum counts, the expectation of the
    /// `op` over the level is the one of the dense eigenvectors within
    /// `1e-10`, and the dense form of the block was never generated.
    fn check_entries(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let dense = dense_spectrum(space, h, block);
        let expected = &dense.blocks[0].evals;
        assert_eq!(dense.blocks[0].evecs.nrows(), dim);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let low = diagonalize_lowest(h, space, std::slice::from_ref(block), &opts).expect("lowest");
        let found = &low.blocks[0];
        assert_eq!(found.evals.len(), 2);
        assert_eq!(found.evecs[0].len(), dim);
        agree_lowest("the lowest", &found.evals, expected, 1e-10);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= 1e-10 * (1.0 + e.abs()), "the residual {r}");
        }
        let thermal =
            diagonalize_thermal(h, space, std::slice::from_ref(block), 5.0, 1e-8, 3, &opts)
                .expect("thermal");
        let kept = &thermal.blocks[0];
        assert!(
            !kept.evals.is_empty() && kept.evals.len() <= 3,
            "{} states kept",
            kept.evals.len()
        );
        assert_eq!(kept.evecs[0].len(), dim);
        agree_within(
            "the thermal states",
            &kept.evals,
            &expected[..kept.evals.len()],
            1e-10,
        );
        // the ground level and its partners
        let level = low.ground_level(h, 1e-8).expect("level");
        let width = 1e-8 * (1.0 + level.energy.abs());
        let of_the_level: Vec<usize> = (0..expected.len())
            .filter(|&k| (expected[k] - level.energy).abs() <= width)
            .collect();
        assert_eq!(
            level.states.len(),
            of_the_level.len(),
            "the partners of the level"
        );
        for (_, state) in &level.states {
            assert_eq!(state.len(), dim);
        }
        // the expectation over the level against the dense eigenvectors
        let reference = block.clone();
        let dense_op = op
            .assemble_projected(space, &reference, &reference, 0.0)
            .expect("dense");
        let mut average = Complex::ZERO;
        for &k in &of_the_level {
            let v: Vec<Complex> = (0..dim).map(|r| dense.blocks[0].evecs.get(r, k)).collect();
            average += quadratic(&dense_op, &v);
        }
        let average = average.scale(1.0 / of_the_level.len() as f64);
        let value = low.expectation(&level, op).expect("expectation");
        assert!(
            (value - average).abs() <= 1e-10 * (1.0 + average.abs()),
            "{value} against {average}"
        );
        let BlockBasis::Projected(projection) = block else {
            panic!("a structured block");
        };
        assert!(
            projection.dense.get().is_none(),
            "the dense form was generated"
        );
    }

    /// The full thermal enumeration of a small structured `block` and
    /// the dense `ThermalState`: the expectations of the Hamiltonian and
    /// of the `op` agree within `1e-12`.
    fn check_thermal(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let full = diagonalize_thermal(
            h,
            space,
            std::slice::from_ref(block),
            5.0,
            0.0,
            dim,
            &EigensolverOpts::default(),
        )
        .expect("thermal");
        assert_eq!(full.blocks[0].evals.len(), dim);
        let state = ThermalState::new(dense_spectrum(space, h, block), 5.0).expect("state");
        for expr in [h, op] {
            let a = full.expectation(expr).expect("expectation");
            let b = state.expectation(expr).expect("expectation");
            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    /// The structured blocks of the 6-site Hubbard ring near half
    /// filling and the parity blocks of the 5-site ring through the
    /// entries: on every momentum block of the sectors `(3, 3)` and
    /// `(3, 2)`, on the parity blocks of the spin inversion of `(2, 2)`
    /// and `(3, 3)`, of the particle-hole transformation at half filling
    /// and of the spin inversion of the small sectors of the 5-site ring,
    /// `diagonalize_lowest`, `diagonalize_thermal` and `ground_level`
    /// agree with the dense `diagonalize`; the lowest eigenvalue of a
    /// sector is the lowest of its momentum blocks; the expectations of
    /// the full enumeration are those of the dense `ThermalState`;
    /// Davidson and Lanczos agree on the momentum blocks of a complex
    /// phase within `1e-9`; the dense form of no block was generated.
    #[test]
    fn the_structured_blocks_through_the_entries() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        for numbers in [[3usize, 3], [3, 2]] {
            let sector = Sector::new(space, &[Charge::NUp(numbers[0]), Charge::NDown(numbers[1])])
                .expect("sector");
            let translation = Translation::new(space, &sector, &ring_translation(&model, sites))
                .expect("translation");
            let mut lowest = f64::INFINITY;
            let mut momenta = 0;
            for k in 0..translation.order() {
                let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
                if block.is_empty() {
                    continue;
                }
                momenta += 1;
                let low = diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts)
                    .expect("lowest");
                lowest = lowest.min(low.blocks[0].evals[0]);
                check_entries(space, h, &block, &n0);
                if numbers == [3, 2] && k < 2 {
                    check_thermal(space, h, &block, &n0);
                }
            }
            assert_eq!(momenta, sites, "the momentum blocks of {numbers:?}");
            // the lowest eigenvalue of the sector is the lowest of its
            // momentum blocks
            let whole = BlockBasis::Fock(sector.clone());
            let full = diagonalize_lowest(h, space, &[whole], &opts).expect("lowest");
            assert!(
                (lowest - full.blocks[0].evals[0]).abs() <= 1e-10,
                "{lowest} against {}",
                full.blocks[0].evals[0]
            );
        }
        // Davidson and Lanczos on the momentum blocks of a complex phase
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let translation =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        for k in [1usize, 2] {
            let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
            let lanczos =
                diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts).expect("lanczos");
            let davidson = EigensolverOpts {
                n_eigen: 2,
                method: Eigensolver::Davidson,
                block: 2,
                ..opts.clone()
            };
            let davidson = diagonalize_lowest(h, space, std::slice::from_ref(&block), &davidson)
                .expect("davidson");
            let (by_davidson, by_lanczos) = (
                distinct(&davidson.blocks[0].evals),
                distinct(&lanczos.blocks[0].evals),
            );
            let common = by_davidson.len().min(by_lanczos.len());
            agree_within(
                "Davidson against Lanczos",
                &by_davidson[..common],
                &by_lanczos[..common],
                1e-9,
            );
        }
        // the parity blocks of the spin inversion and of the particle-hole
        // transformation, of at most 250 states
        let mut parities = Vec::new();
        for n in [2usize, 3] {
            let sector = Sector::new(space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let symmetry = Z2::new(space, &sector, &symmetries.involution).expect("symmetry");
            for parity in [Parity::Even, Parity::Odd] {
                parities.push(BlockBasis::Projected(
                    symmetry.projection(parity).expect("projection"),
                ));
            }
        }
        let symmetry = Z2::new(space, &half, &ring_particle_hole(&model, sites)).expect("symmetry");
        for parity in [Parity::Even, Parity::Odd] {
            parities.push(BlockBasis::Projected(
                symmetry.projection(parity).expect("projection"),
            ));
        }
        assert!(parities.iter().all(|b| (4..=250).contains(&b.len())));
        for block in &parities {
            check_entries(space, h, block, &n0);
        }
        // the small parity blocks of the 5-site ring
        let five = hubbard_ring(5, 1.0, 4.0, 2.0);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(five.mode(0, Spin::Up))]);
        let small = structured(
            build_blocks(
                &five.space,
                &five.hamiltonian,
                &ring_symmetries(&five, 5),
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
            )
            .expect("blocks"),
        );
        assert!(small.len() >= 6, "{} small parity blocks", small.len());
        for block in &small {
            if block.len() >= 4 {
                check_entries(&five.space, &five.hamiltonian, block, &n0);
            }
            if block.len() <= 20 {
                check_thermal(&five.space, &five.hamiltonian, block, &n0);
            }
        }
    }

    /// The momentum block `6` of the sector of 6 spin-up and 6 spin-down
    /// electrons of the 13-site Hubbard ring, 2,944,656 states, through
    /// `diagonalize_lowest` on its structured projection: recorded only
    /// (the seconds, the iterations, the peak memory), the peak under
    /// 8 GiB. In release.
    #[test]
    #[ignore = "minutes and some GiB in release: the (6, 6) sector of the 13-site Hubbard ring"]
    fn the_momentum_block_of_the_thirteen_site_ring() {
        let sites = 13;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let start = Instant::now();
        let sector =
            Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
        assert_eq!(sector.len(), 2_944_656);
        eprintln!("the sector: {:.3} s", start.elapsed().as_secs_f64());
        let start = Instant::now();
        let translation = Translation::new(&model.space, &sector, &ring_translation(&model, sites))
            .expect("translation");
        let block = BlockBasis::Projected(translation.projection(6).expect("projection"));
        eprintln!(
            "the translation and the block: {:.3} s, {} states in the block",
            start.elapsed().as_secs_f64(),
            block.len()
        );
        let start = Instant::now();
        let found = diagonalize_lowest(
            &model.hamiltonian,
            &model.space,
            std::slice::from_ref(&block),
            &EigensolverOpts::default(),
        )
        .expect("lowest");
        let found = &found.blocks[0];
        eprintln!(
            "diagonalize_lowest: {:.3} s, {} iterations, E0 = {:.9}, residual {:.3e}",
            start.elapsed().as_secs_f64(),
            found.iterations,
            found.evals[0],
            found.residuals[0]
        );
        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
        assert!(peak < 8 * 1_048_576, "{peak} kB");
    }

    /// The number of ways to choose `k` among `n`.
    fn choose(n: usize, k: usize) -> usize {
        (1..=k).fold(1, |count, i| count * (n - k + i) / i)
    }

    /// The block of the multiplets of total spin `spin` of the sector
    /// `(n, n)` of a ring of `sites` sites among the `blocks` of
    /// `[SymmetryMethod::Numbers, SymmetryMethod::Su2]`: a block that keeps its
    /// transform in a dense form, told by its number of states, the
    /// number of the states of `S_z = spin` less that of `S_z = spin + 1`
    /// (the singlets are `C(s, n)^2 - C(s, n + 1) C(s, n - 1)`).
    fn multiplets_of(sites: usize, n: usize, spin: usize, blocks: &[BlockBasis]) -> BlockBasis {
        let count = |dz: usize| choose(sites, n + dz) * choose(sites, n - dz);
        let dimension = count(spin) - count(spin + 1);
        blocks
            .iter()
            .find(|block| {
                matches!(
                    block,
                    BlockBasis::Projected(projection)
                        if matches!(projection.kind(), Kind::Dense(_))
                            && projection.from().len() == count(0)
                            && projection.len() == dimension
                )
            })
            .cloned()
            .unwrap_or_else(|| panic!("the block of S = {spin}, {dimension} states"))
    }

    /// The blocks of `S^2` that keep their transform in a dense form
    /// through the entries: the singlets of `(2, 2)` on the ring of 5
    /// sites (50 states) and the singlets (175) and the triplets (189)
    /// of `(3, 3)` on the ring of 6 sites. Every eigenvalue of the full
    /// enumeration is that of the dense `diagonalize` within `1e-10`, the
    /// expectations of the full enumeration are those of the dense
    /// `ThermalState` within `1e-12`, and `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level` agree as on the
    /// structured blocks.
    #[test]
    fn the_dense_blocks_through_the_entries() {
        for (sites, n, spins) in [(5usize, 2usize, &[0usize][..]), (6, 3, &[0, 1][..])] {
            let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
            let (space, h) = (&model.space, &model.hamiltonian);
            let blocks = build_blocks(
                space,
                h,
                &ring_symmetries(&model, sites),
                &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
            )
            .expect("blocks");
            let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
            for spin in spins {
                let block = multiplets_of(sites, n, *spin, &blocks);
                check_entries(space, h, &block, &n0);
                let dim = block.len();
                let full = diagonalize_thermal(
                    h,
                    space,
                    std::slice::from_ref(&block),
                    5.0,
                    0.0,
                    dim,
                    &EigensolverOpts::default(),
                )
                .expect("thermal");
                let mut found = full.blocks[0].evals.clone();
                found.sort_by(f64::total_cmp);
                let dense = dense_spectrum(space, h, &block);
                agree_within("every eigenvalue", &found, &dense.blocks[0].evals, 1e-10);
                let state = ThermalState::new(dense, 5.0).expect("state");
                for expr in [h, &n0] {
                    let a = full.expectation(expr).expect("expectation");
                    let b = state.expectation(expr).expect("expectation");
                    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
                }
            }
        }
    }

    /// `diagonalize_lowest` on a block of a dense transform of the
    /// 4,900-state sector against the dense path: the eigenvalues within
    /// `1e-10`, the residuals within the tolerance, and no thick
    /// restart, at most `max_iter` products.
    fn check_eight(space: &Space, h: &Expr, block: &BlockBasis, opts: &EigensolverOpts) {
        let start = Instant::now();
        let dense = dense_spectrum(space, h, block);
        let reference = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let found =
            diagonalize_lowest(h, space, std::slice::from_ref(block), opts).expect("lowest");
        let found = &found.blocks[0];
        eprintln!(
            "  a block of {} states: the dense path {reference:.1} s, the search {:.1} s, {} products",
            block.len(),
            start.elapsed().as_secs_f64(),
            found.iterations
        );
        agree_lowest("the block", &found.evals, &dense.blocks[0].evals, 1e-10);
        assert_eq!(found.evals.len(), opts.n_eigen);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= opts.tolerance * (1.0 + e.abs()), "the residual {r}");
        }
        assert!(
            found.iterations <= opts.max_iter,
            "{} products: a thick restart",
            found.iterations
        );
    }

    /// The blocks of the half-filled `(4, 4)` sector of the 8-site
    /// Hubbard ring, 4,900 states, that keep their transform in a dense
    /// form: every block of the point group, and the singlets (1,764
    /// states) and the triplets (2,352 states) of `S^2`.
    /// `diagonalize_lowest` gives the eigenvalues of the dense path
    /// within `1e-10` with its residuals within the tolerance; the lowest
    /// eigenvalue of the singlets is that of the sector; the searches of
    /// four pairs run without a thick restart. In release: the dense
    /// references of 4,900 states take minutes.
    #[test]
    #[ignore = "minutes in release: the dense references of the 4,900 states of the half-filled 8-site ring"]
    fn the_dense_blocks_of_the_eight_site_ring() {
        let sites = 8;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let sector = Sector::new(space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
        assert_eq!(sector.len(), 4900);
        let start = Instant::now();
        // the point group: every block of every irrep
        let group = PointGroup::new(space, &sector, &symmetries.rotation, &symmetries.reflection)
            .expect("point group");
        let point_group: Vec<BlockBasis> = group
            .irreps()
            .iter()
            .flat_map(|irrep| group.project(irrep).expect("subspaces"))
            .filter(|projection| !projection.is_empty())
            .map(BlockBasis::Projected)
            .collect();
        assert_eq!(point_group.iter().map(BlockBasis::len).sum::<usize>(), 4900);
        eprintln!(
            "the point group: {} blocks, {:.1} s",
            point_group.len(),
            start.elapsed().as_secs_f64()
        );
        let start = Instant::now();
        let blocks = build_blocks(
            space,
            h,
            &symmetries,
            &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
        )
        .expect("blocks");
        let spin = [
            multiplets_of(sites, 4, 0, &blocks),
            multiplets_of(sites, 4, 1, &blocks),
        ];
        assert_eq!(
            spin.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [1764, 2352]
        );
        eprintln!("S^2: {:.1} s", start.elapsed().as_secs_f64());
        let low = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let four = EigensolverOpts {
            n_eigen: 4,
            ..EigensolverOpts::default()
        };
        for block in &point_group {
            check_eight(space, h, block, &low);
        }
        for block in &spin {
            check_eight(space, h, block, &four);
        }
        // the lowest eigenvalue of the singlets is that of the sector
        let singlets =
            diagonalize_lowest(h, space, std::slice::from_ref(&spin[0]), &low).expect("lowest");
        let whole = diagonalize_lowest(h, space, &[BlockBasis::Fock(sector.clone())], &low)
            .expect("lowest");
        assert!(
            (singlets.blocks[0].evals[0] - whole.blocks[0].evals[0]).abs() <= 1e-10,
            "{} against {}",
            singlets.blocks[0].evals[0],
            whole.blocks[0].evals[0]
        );
        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
    }

    /// The sectors of 1 to 4 particles of the 6-site Hubbard chain: the
    /// blocks of 12, 66, 220 and 495 states.
    fn sharded_chain() -> (Space, Expr, Vec<BlockBasis>) {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = (1..=4)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        assert_eq!(
            blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [12, 66, 220, 495]
        );
        (space, h, blocks)
    }

    /// The positions of the blocks the shard `index` of `count` holds in
    /// a list of `len` blocks.
    fn held_of(len: usize, index: usize, count: usize) -> Vec<usize> {
        (0..len).filter(|b| b % count == index).collect()
    }

    /// The pairs of one block are those of the other: the basis, the
    /// eigenvalues, the vectors, the residuals and the iterations.
    fn same_pairs(one: &PartialBlock, other: &PartialBlock, what: &str) {
        assert_eq!(one.basis, other.basis, "{what}");
        assert_eq!(one.evals, other.evals, "{what}");
        assert_eq!(one.evecs, other.evecs, "{what}");
        assert_eq!(one.residuals, other.residuals, "{what}");
        assert_eq!(one.iterations, other.iterations, "{what}");
    }

    /// The shards of the lowest pairs are the spectrum cut in pieces:
    /// on the sectors of 1 to 4 particles of the 6-site Hubbard chain,
    /// for one, two, three and five shards, the spectrum of a shard
    /// holds the blocks at the positions of its residue class, in their
    /// order, and each block the pairs the call without shards gives,
    /// bit for bit; a shard that holds no block holds none, and its
    /// ground level is refused. The ground level of a shard is the
    /// lowest level among its blocks: on the shard that holds the lowest
    /// block of all, its states are those of the whole, bit for bit, the
    /// seed of the search for the partners coming from the position in
    /// the complete list; on another shard, it has as many states as
    /// that level has.
    #[test]
    fn the_shards_of_the_lowest_pairs_are_the_whole() {
        let (space, h, blocks) = sharded_chain();
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let whole = diagonalize_lowest(&h, &space, &blocks, &opts).expect("whole");
        let level = whole.ground_level(&h, 1e-8).expect("level");
        for count in [1usize, 2, 3, 5] {
            for index in 0..count {
                let part = diagonalize_lowest(
                    &h,
                    &space,
                    &blocks,
                    &EigensolverOpts {
                        shard: Some(Shard::new(index, count).expect("shard")),
                        ..opts.clone()
                    },
                )
                .expect("part");
                let held = held_of(blocks.len(), index, count);
                let what = format!("the shard {index} of {count}");
                assert_eq!(part.blocks.len(), held.len(), "{what}");
                for (one, &b) in part.blocks.iter().zip(&held) {
                    same_pairs(one, &whole.blocks[b], &format!("{what}, the block {b}"));
                }
                let own = part.ground_level(&h, 1e-8);
                if held.is_empty() {
                    assert!(matches!(own, Err(Error::InvalidInput(_))), "{what}");
                    continue;
                }
                let own = own.expect("level");
                let lowest = held
                    .iter()
                    .map(|&b| whole.blocks[b].evals[0])
                    .fold(f64::INFINITY, f64::min);
                assert_eq!(own.energy, lowest, "{what}");
                if lowest == level.energy {
                    assert_eq!(own.states.len(), level.states.len(), "{what}");
                    for ((one, state), (b, expected)) in own.states.iter().zip(&level.states) {
                        assert_eq!(held[*one], *b, "{what}");
                        assert_eq!(state, expected, "{what}, the block {b}");
                    }
                } else {
                    // the level of the lowest block of the shard has as
                    // many states on the same blocks as a list of their own
                    let listed: Vec<BlockBasis> = held.iter().map(|&b| blocks[b].clone()).collect();
                    let fresh = diagonalize_lowest(&h, &space, &listed, &opts).expect("fresh");
                    let fresh = fresh.ground_level(&h, 1e-8).expect("level");
                    assert_eq!(fresh.energy, own.energy, "{what}");
                    assert_eq!(fresh.states.len(), own.states.len(), "{what}");
                }
            }
        }
    }

    /// A shard without a block gives a spectrum without blocks; a shard
    /// whose blocks are all empty gives their empty pairs, and its
    /// thermal enumeration is refused as that of a list of empty blocks;
    /// a shard built through its fields, without shards or with an index
    /// beyond their number, is refused by both entries.
    #[test]
    fn a_shard_without_a_block_or_a_state() {
        let (space, h, blocks) = sharded_chain();
        let opts = EigensolverOpts::default();
        let refused = |found: Result<PartialThermalState, Error>, what: &str| match found {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("hold no state"), "{what}: {message}")
            }
            other => panic!("{what}: {other:?}"),
        };
        // no block
        let shard = EigensolverOpts {
            shard: Some(Shard::new(1, 2).expect("shard")),
            ..opts.clone()
        };
        let none = diagonalize_lowest(&h, &space, &blocks[..1], &shard).expect("lowest");
        assert!(none.blocks.is_empty());
        refused(
            diagonalize_thermal(&h, &space, &blocks[..1], 5.0, 1e-6, 6, &shard),
            "no block",
        );
        // empty blocks alone
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(13)]).expect("sector"));
        assert!(empty.is_empty());
        let listed = [empty.clone(), blocks[0].clone()];
        let shard = EigensolverOpts {
            shard: Some(Shard::new(0, 2).expect("shard")),
            ..opts.clone()
        };
        let bare = diagonalize_lowest(&h, &space, &listed, &shard).expect("lowest");
        assert_eq!(bare.blocks.len(), 1);
        assert_eq!(bare.blocks[0].basis, empty);
        assert!(bare.blocks[0].evals.is_empty());
        refused(
            diagonalize_thermal(&h, &space, &listed, 5.0, 1e-6, 6, &shard),
            "empty blocks",
        );
        // shards built through their fields
        for shard in [Shard { index: 0, count: 0 }, Shard { index: 3, count: 2 }] {
            let opts = EigensolverOpts {
                shard: Some(shard),
                ..opts.clone()
            };
            let lowest = diagonalize_lowest(&h, &space, &blocks, &opts).map(|_| ());
            let thermal = diagonalize_thermal(&h, &space, &blocks, 5.0, 1e-6, 6, &opts).map(|_| ());
            for (what, found) in [
                ("diagonalize_lowest:", lowest),
                ("diagonalize_thermal:", thermal),
            ] {
                match found {
                    Err(Error::InvalidInput(message)) => {
                        assert!(message.starts_with(what), "{message}");
                        assert!(
                            message.contains(&format!(
                                "the shard {} of {} shards",
                                shard.index, shard.count
                            )),
                            "{message}"
                        );
                    }
                    other => panic!("{what}: {other:?}"),
                }
            }
        }
    }

    /// The shards of projected blocks: a momentum block of `(3, 3)` on
    /// the 6-site ring held as orbits, the singlets of the same sector
    /// held as a dense transform, and the Fock sector `(3, 2)`: the
    /// spectra of the two shards, set side by side, are the spectrum
    /// without shards, bit for bit.
    #[test]
    fn the_shards_of_projected_blocks_are_the_whole() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let momentum =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        let singlets = build_blocks(
            space,
            h,
            &symmetries,
            &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
        )
        .expect("blocks");
        let blocks = vec![
            BlockBasis::Fock(
                Sector::new(space, &[Charge::NUp(3), Charge::NDown(2)]).expect("sector"),
            ),
            BlockBasis::Projected(momentum.projection(1).expect("projection")),
            singlets
                .iter()
                .find(|block| block.len() == 175)
                .cloned()
                .expect("the singlets"),
        ];
        let BlockBasis::Projected(orbits) = &blocks[1] else {
            panic!("a projected block");
        };
        assert!(matches!(orbits.kind(), Kind::Orbits(_)));
        let BlockBasis::Projected(dense) = &blocks[2] else {
            panic!("a projected block");
        };
        assert!(matches!(dense.kind(), Kind::Dense(_)));
        let opts = EigensolverOpts {
            n_eigen: 3,
            ..EigensolverOpts::default()
        };
        let whole = diagonalize_lowest(h, space, &blocks, &opts).expect("whole");
        for index in 0..2 {
            let part = diagonalize_lowest(
                h,
                space,
                &blocks,
                &EigensolverOpts {
                    shard: Some(Shard::new(index, 2).expect("shard")),
                    ..opts.clone()
                },
            )
            .expect("part");
            let held = held_of(blocks.len(), index, 2);
            assert_eq!(part.blocks.len(), held.len());
            for (one, &b) in part.blocks.iter().zip(&held) {
                same_pairs(one, &whole.blocks[b], "the projected blocks");
            }
        }
    }
}
