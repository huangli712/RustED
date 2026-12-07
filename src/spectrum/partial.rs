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
use crate::linalg::deflated;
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

/// The thermally relevant eigenpairs of a Hamiltonian on Fock blocks,
/// found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct PartialThermal {
    /// The space.
    pub space: Space,

    /// The kept eigenpairs of every block, ascending in a block, none
    /// in a block without a kept state.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: LanczosOpts,

    /// The inverse temperature.
    pub beta: f64,

    /// The lowest eigenvalue found, `E_ref`, the reference of the
    /// shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over `Z_K`: a conditional estimate, not a certificate, see
    /// `diagonalize_thermal`.
    pub bound: f64,

    /// The largest eigenvalue among the kept states.
    pub last: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left: false when every block is exhausted or the rule of the tail
    /// ended the enumeration.
    pub capped: bool,

    /// The blocks without a kept state, with the lowest eigenvalue of
    /// their probe: skipped as a whole by the rule of the block, or not
    /// reached when the enumeration ended.
    pub skipped: Vec<(usize, f64)>,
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

/// The thermally relevant eigenpairs of the Hermitian `h` on the Fock
/// `blocks` of `space` at the inverse temperature `beta`: the states of
/// a block in ascending order, each one the lowest state in the
/// orthogonal complement of the ones kept before, by a Lanczos search
/// from a generic vector. A first pass probes the lowest state `E_p^0`
/// of every block, `E_ref` their minimum. A block is then skipped as a
/// whole when its shifted weight `D_p e^{-beta (E_p^0 - E_ref)}` is at
/// most `cutoff Z_K`, `Z_K` the shifted partition function of the states
/// kept so far, and the enumeration ends once the omitted weight is at
/// most `cutoff Z_K`: `(D_p - k_p) e^{-beta (E_p,last - E_ref)}` in the
/// block under enumeration, the whole weight of the blocks not started
/// or skipped. Every state of normalized weight above `cutoff` is then
/// kept, and the omitted weight is at most `bound Z_K`.
///
/// The first state of a block that is not skipped is always kept; the
/// other ones count against `max_states`, and `capped` tells that the
/// limit ended the enumeration. The blocks are taken in the order they
/// are listed.
///
/// The bound holds when every search returns the lowest state of its
/// complement, which a generic start vector makes likely but proves
/// neither for a state orthogonal to the start nor for a search that
/// ends before the space is complete: `bound` is a conditional estimate
/// and not a certificate. No start vector can be given here.
///
/// # Errors
/// Returns `Error::InvalidInput` for a projected block, a `beta` that is
/// not finite and non-negative, a `cutoff` that is not finite and in
/// `[0, 1)`, no state allowed, and when `max_states` cannot hold the
/// first state of every block that is not skipped;
/// `Error::HermiticityViolation` when `h` is not Hermitian on a block,
/// `Error::CapacityExceeded` when a Krylov basis exceeds the default
/// budget of 2 GiB, `Error::NotConverged` when a search ends without a
/// pair within `opts.tol` of the sparse matrix, and the errors of
/// `lanczos`.
pub fn diagonalize_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    cutoff: f64,
    max_states: usize,
    opts: &LanczosOpts,
) -> Result<PartialThermal, Error> {
    let rule = Rule {
        beta,
        cutoff,
        max_states,
    };
    enumerate(h, space, blocks, &rule, opts, &mut |block, taken, dim| {
        let mut noise = Noise(
            SEED ^ (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (taken as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
        );
        (0..dim).map(|_| noise.next()).collect()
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

impl PartialThermal {
    /// `<O> = sum_n w_n <n|O|n> / Z_K` over the kept states, the weights
    /// `e^{-beta (E_n - E_ref)}`, by the sparse action of `O`. The
    /// omitted states change the thermal average by at most
    /// `2 max_n |<n|O|n>| bound / (1 + bound)`, `n` over every state,
    /// under the premise of `diagonalize_thermal`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, op: &Expr) -> Result<Complex, Error> {
        let mut sum = Complex::ZERO;
        for block in &self.blocks {
            if block.evals.is_empty() {
                continue;
            }
            let sector = block.basis.sector();
            let matrix = op
                .transitions(&self.space, sector, sector, 0.0)?
                .to_csr(sector.len(), sector.len())?;
            for (energy, state) in block.evals.iter().zip(&block.evecs) {
                let weight = (-self.beta * (energy - self.emin)).exp();
                let image = matrix.matvec(state)?;
                let value: Complex = state.iter().zip(&image).map(|(v, o)| v.conj() * *o).sum();
                sum += value.scale(weight);
            }
        }
        Ok(sum.scale(1.0 / self.z_kept))
    }
}

/// The rules of the thermal enumeration.
struct Rule {
    /// The inverse temperature.
    beta: f64,

    /// The bound on the omitted shifted weight over `Z_K`.
    cutoff: f64,

    /// The largest number of kept states.
    max_states: usize,
}

/// The lowest state of a block in the complement of the states kept
/// before.
struct Lowest {
    /// The eigenvalue.
    energy: f64,

    /// The eigenvector, of unit norm.
    state: Vec<Complex>,

    /// The residual `|H v - E v|` against the sparse matrix.
    residual: f64,

    /// Krylov iterations of the search.
    iterations: usize,
}

/// The states kept so far and the weight omitted per block.
struct Tally {
    /// `Z_K`.
    z_kept: f64,

    /// Number of the kept states.
    count: usize,

    /// The largest kept eigenvalue.
    last: f64,

    /// The omitted weight `b_p` of every block.
    tails: Vec<f64>,

    /// Whether the rule of the tail ended the enumeration.
    settled: bool,
}

impl Tally {
    /// The block `b` of `dim` states holds `kept` states once the state
    /// of the eigenvalue `energy` is kept.
    fn keep(&mut self, rule: &Rule, e_ref: f64, b: usize, dim: usize, kept: usize, energy: f64) {
        self.z_kept += (-rule.beta * (energy - e_ref)).exp();
        self.count += 1;
        self.last = energy;
        self.tails[b] = shifted((dim - kept) as f64, -rule.beta * (self.last - e_ref));
        if self.tails.iter().sum::<f64>() <= rule.cutoff * self.z_kept {
            self.settled = true;
        }
    }
}

/// `diagonalize_thermal` with the `starts` of the searches:
/// `starts(block, taken, dim)` is a generic vector of `dim` elements for
/// the block `block` that holds `taken` kept states, made orthogonal to
/// them before the search.
///
/// # Errors
/// Returns the errors of `diagonalize_thermal`, and
/// `Error::InvalidInput` when no generic vector orthogonal to the kept
/// states can be drawn.
fn enumerate(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    rule: &Rule,
    opts: &LanczosOpts,
    starts: &mut dyn FnMut(usize, usize, usize) -> Vec<Complex>,
) -> Result<PartialThermal, Error> {
    if !rule.beta.is_finite() || rule.beta < 0.0 {
        return Err(Error::InvalidInput(format!(
            "diagonalize_thermal: beta must be finite and non-negative, got {}",
            rule.beta
        )));
    }
    if !rule.cutoff.is_finite() || rule.cutoff < 0.0 || rule.cutoff >= 1.0 {
        return Err(Error::InvalidInput(format!(
            "diagonalize_thermal: cutoff must be finite and in [0, 1), got {}",
            rule.cutoff
        )));
    }
    if rule.max_states == 0 {
        return Err(Error::InvalidInput(
            "diagonalize_thermal: at least one state must be allowed".to_owned(),
        ));
    }
    let mut sectors: Vec<&Sector> = Vec::with_capacity(blocks.len());
    for basis in blocks {
        match basis {
            BlockBasis::Fock(sector) => sectors.push(sector),
            BlockBasis::Projected(_) => {
                return Err(Error::InvalidInput(
                    "diagonalize_thermal: the blocks must be Fock blocks, a projected one needs its transform on the operator"
                        .to_owned(),
                ));
            }
        }
    }

    // the lowest state of every block: a probe, kept only once its block is entered
    let mut lowest: Vec<Option<Lowest>> = Vec::with_capacity(blocks.len());
    for (b, sector) in sectors.iter().enumerate() {
        lowest.push(if sector.is_empty() {
            None
        } else {
            let matrix = sparse(h, space, sector)?;
            Some(search(&matrix, &[], starts(b, 0, sector.len()), opts)?)
        });
    }
    let e_ref = lowest
        .iter()
        .flatten()
        .map(|low| low.energy)
        .fold(f64::INFINITY, f64::min);
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "diagonalize_thermal: the blocks hold no state".to_owned(),
        ));
    }

    let mut kept: Vec<PartialBlock> = blocks
        .iter()
        .map(|basis| PartialBlock {
            basis: basis.clone(),
            evals: Vec::new(),
            evecs: Vec::new(),
            residuals: Vec::new(),
            iterations: 0,
        })
        .collect();
    let mut tally = Tally {
        z_kept: 0.0,
        count: 0,
        last: e_ref,
        // every block owes its whole weight until it is entered
        tails: lowest
            .iter()
            .zip(&sectors)
            .map(|(low, sector)| {
                low.as_ref().map_or(0.0, |low| {
                    shifted(sector.len() as f64, -rule.beta * (low.energy - e_ref))
                })
            })
            .collect(),
        settled: false,
    };
    let (mut capped, mut skipped) = (false, Vec::new());
    for (b, probe) in lowest.into_iter().enumerate() {
        // an empty block holds no state and no omitted weight
        let Some(probe) = probe else {
            continue;
        };
        let dim = sectors[b].len();
        // the block owes its whole weight unless it is entered
        let whole = shifted(dim as f64, -rule.beta * (probe.energy - e_ref));
        if tally.settled || capped || whole <= rule.cutoff * tally.z_kept {
            skipped.push((b, probe.energy));
            continue;
        }
        // the first state of an entered block is kept, whatever the limit
        if tally.count == rule.max_states {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: max_states {} cannot hold the first state of every block that carries weight",
                rule.max_states
            )));
        }
        let matrix = sparse(h, space, sectors[b])?;
        let block = &mut kept[b];
        block.iterations = probe.iterations;
        block.evals.push(probe.energy);
        block.evecs.push(probe.state.clone());
        block.residuals.push(probe.residual);
        let mut known: Vec<Vec<Complex>> = vec![probe.state];
        tally.keep(rule, e_ref, b, dim, known.len(), probe.energy);
        while known.len() < dim && !tally.settled {
            // the limit is checked before every state but the first of a block
            if tally.count == rule.max_states {
                capped = true;
                break;
            }
            // a generic vector orthogonal to the kept states
            let mut start = starts(b, known.len(), dim);
            let mut fallbacks = 0;
            while orthogonalize(&mut start, &known) < 1e-8 {
                fallbacks += 1;
                if fallbacks == FALLBACKS {
                    return Err(Error::InvalidInput(format!(
                        "diagonalize_thermal: no generic vector orthogonal to the kept states of block {b}"
                    )));
                }
                start = starts(b, known.len(), dim);
            }
            let low = search(&matrix, &known, start, opts)?;
            block.evals.push(low.energy);
            block.evecs.push(low.state.clone());
            block.residuals.push(low.residual);
            block.iterations += low.iterations;
            known.push(low.state);
            tally.keep(rule, e_ref, b, dim, known.len(), low.energy);
        }
        if known.len() == dim {
            // the block is exhausted
            tally.tails[b] = 0.0;
        }
    }
    Ok(PartialThermal {
        space: space.clone(),
        blocks: kept,
        opts: opts.clone(),
        beta: rule.beta,
        emin: e_ref,
        z_kept: tally.z_kept,
        bound: tally.tails.iter().sum::<f64>() / tally.z_kept,
        last: tally.last,
        capped,
        skipped,
    })
}

/// The lowest state of the sparse `matrix` in the orthogonal complement
/// of the orthonormal `known`, from the generic `start`: the residual of
/// the pair is taken against the matrix itself.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the Krylov basis exceeds the
/// default budget of 2 GiB, `Error::NotConverged` when the residual
/// exceeds `opts.tol`, and the errors of `lanczos` and of the product.
fn search(
    matrix: &Csr,
    known: &[Vec<Complex>],
    start: Vec<Complex>,
    opts: &LanczosOpts,
) -> Result<Lowest, Error> {
    let dim = matrix.nrows();
    ensure(
        opts.max_iter
            .min(dim - known.len())
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>()),
        DENSE_BUDGET,
    )?;
    let found = deflated(
        dim,
        |x| matrix.matvec(x),
        &LanczosOpts {
            n_eigen: 1,
            start: Some(start),
            ..opts.clone()
        },
        known,
    )?;
    let energy = found.eigenvalues()[0];
    let state = found.eigenvector(0).to_vec();
    let image = matrix.matvec(&state)?;
    let residual = state
        .iter()
        .zip(&image)
        .map(|(x, hx)| (*hx - *x * Complex::from(energy)).abs_sqr())
        .sum::<f64>()
        .sqrt();
    if residual > opts.tol {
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

/// The shifted weight `count e^{exponent}` as one exponential: the
/// states of a block that underflow one by one still weigh what the
/// block holds.
fn shifted(count: f64, exponent: f64) -> f64 {
    (exponent + count.ln()).exp()
}

/// The Hermitian sparse matrix of `h` on the Fock `sector` of `space`.
///
/// # Errors
/// Returns the errors of `Expr::transitions`, of `TransitionTable::to_csr`
/// and of `Csr::check_hermitian`.
pub(crate) fn sparse(h: &Expr, space: &Space, sector: &Sector) -> Result<Csr, Error> {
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
pub(crate) struct Noise(pub(crate) u64);

impl Noise {
    /// The next complex number, both parts uniform in `[-1, 1)`.
    pub(crate) fn next(&mut self) -> Complex {
        Complex::new(self.uniform() * 2.0 - 1.0, self.uniform() * 2.0 - 1.0)
    }

    /// The next uniform number in `[0, 1)`: the high 53 bits of the next
    /// state of the generator.
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Projection, Spin};
    use crate::ops::{Elem, Term};
    use crate::spectrum::{DiagOpts, Diagonalized, ThermalState};

    use crate::linalg::{Matrix, eigh};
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

    /// A space of `n` fermionic modes.
    fn modes(n: usize) -> Space {
        Space::new(
            (0..n)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }

    /// The diagonal Hamiltonian `sum_i levels[i] n_i`.
    fn diagonal(levels: &[f64]) -> Expr {
        Expr::from_terms(
            levels
                .iter()
                .enumerate()
                .map(|(i, level)| {
                    Term::new(Complex::from(*level), vec![Elem::Number(FactorId::new(i))])
                })
                .collect(),
        )
    }

    /// The Fock block of the fermion number `n` of the `space`.
    fn charged(space: &Space, n: usize) -> BlockBasis {
        BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(n)]).expect("sector"))
    }

    /// Number of the states kept by the thermal enumeration `found`.
    fn kept(found: &PartialThermal) -> usize {
        found.blocks.iter().map(|block| block.evals.len()).sum()
    }

    /// The dense spectra of the `blocks`, ascending.
    fn spectra(h: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<Vec<f64>> {
        blocks
            .iter()
            .map(|basis| {
                let sector = basis.sector();
                if sector.is_empty() {
                    return Vec::new();
                }
                let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
                eigh(&dense).expect("eigh").0
            })
            .collect()
    }

    /// What the thermal enumeration keeps, replayed on dense spectra.
    struct Replay {
        /// The kept states of every block.
        kept: Vec<usize>,

        /// The blocks without a kept state.
        skipped: Vec<usize>,

        /// Whether the limit ended the enumeration.
        capped: bool,

        /// `Z_K`.
        z_kept: f64,

        /// The bound.
        bound: f64,
    }

    /// Replay the thermal enumeration on the dense `spectra`: the blocks
    /// in order, a block skipped as a whole when its weight is at most
    /// `cutoff Z_K`, every state of a block that is entered kept in
    /// ascending order, the limit checked before every state but the
    /// first, the rule of the tail after every state.
    fn replay(
        spectra: &[Vec<f64>],
        beta: f64,
        cutoff: f64,
        max_states: usize,
    ) -> Result<Replay, Error> {
        let e_ref = spectra
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut kept = vec![0usize; spectra.len()];
        // every block owes its whole weight until it is entered
        let mut tails: Vec<f64> = spectra
            .iter()
            .map(|levels| {
                if levels.is_empty() {
                    0.0
                } else {
                    shifted(levels.len() as f64, -beta * (levels[0] - e_ref))
                }
            })
            .collect();
        let (mut skipped, mut z_kept) = (Vec::new(), 0.0f64);
        let (mut capped, mut done) = (false, false);
        for (b, levels) in spectra.iter().enumerate() {
            if levels.is_empty() {
                continue;
            }
            let whole = shifted(levels.len() as f64, -beta * (levels[0] - e_ref));
            if done || whole <= cutoff * z_kept {
                tails[b] = whole;
                skipped.push(b);
                continue;
            }
            if kept.iter().sum::<usize>() == max_states {
                return Err(Error::InvalidInput("replay: the limit".to_owned()));
            }
            while kept[b] < levels.len() && !done {
                if kept.iter().sum::<usize>() == max_states {
                    capped = true;
                    done = true;
                    break;
                }
                z_kept += (-beta * (levels[kept[b]] - e_ref)).exp();
                kept[b] += 1;
                let last = levels[kept[b] - 1];
                tails[b] = shifted((levels.len() - kept[b]) as f64, -beta * (last - e_ref));
                if tails.iter().sum::<f64>() <= cutoff * z_kept {
                    done = true;
                }
            }
            if kept[b] == levels.len() {
                tails[b] = 0.0;
            }
        }
        Ok(Replay {
            kept,
            skipped,
            capped,
            z_kept,
            bound: tails.iter().sum::<f64>() / z_kept,
        })
    }

    /// The largest distance between the kept eigenvalues of `found` and
    /// the lowest dense ones, once the kept states, the skipped blocks,
    /// `capped`, `Z_K` and the bound are those of the `replay`.
    fn against_replay(found: &PartialThermal, spectra: &[Vec<f64>], replay: &Replay) -> f64 {
        let kept: Vec<usize> = found.blocks.iter().map(|block| block.evals.len()).collect();
        assert_eq!(kept, replay.kept, "the kept states of every block");
        let skipped: Vec<usize> = found.skipped.iter().map(|(b, _)| *b).collect();
        assert_eq!(skipped, replay.skipped, "the skipped blocks");
        assert_eq!(found.capped, replay.capped, "capped");
        assert!(
            (found.z_kept - replay.z_kept).abs() <= 1e-9 * replay.z_kept,
            "{} against {}",
            found.z_kept,
            replay.z_kept
        );
        assert!(
            (found.bound - replay.bound).abs() <= 1e-6 * replay.bound + 1e-15,
            "{} against {}",
            found.bound,
            replay.bound
        );
        let mut worst = 0.0f64;
        for (block, levels) in found.blocks.iter().zip(spectra) {
            for ((kept, level), residual) in block.evals.iter().zip(levels).zip(&block.residuals) {
                worst = worst.max((kept - level).abs());
                assert!(*residual <= found.opts.tol, "{}", residual);
            }
        }
        worst
    }

    /// The largest `|<n|O|n>|` over the eigenstates of the dense `spectrum`.
    fn peak(op: &Expr, space: &Space, spectrum: &Diagonalized) -> f64 {
        let mut peak = 0.0f64;
        for block in &spectrum.blocks {
            let sector = block.basis.sector();
            let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
            let values = block.evecs.adjoint().matmul(&dense).matmul(&block.evecs);
            for n in 0..values.nrows() {
                peak = peak.max(values.get(n, n).abs());
            }
        }
        peak
    }

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// The levels of a block come one by one, each the lowest one of the
    /// complement of those kept before: `diag(1, 2, 3)` is enumerated as
    /// `1, 2, 3`, the last search in a complement of dimension one, and
    /// a negative level in the complement is no obstacle.
    #[test]
    fn the_levels_of_a_block_come_one_by_one() {
        let space = modes(3);
        let blocks = vec![charged(&space, 1)];
        let opts = LanczosOpts::default();
        for levels in [[1.0, 2.0, 3.0], [-2.0, -1.0, 3.0]] {
            let h = diagonal(&levels);
            let found =
                diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
            let kept = &found.blocks[0];
            assert_eq!(kept.evals.len(), 3);
            for (k, &level) in levels.iter().enumerate() {
                let missed = (kept.evals[k] - level).abs();
                assert!(missed <= 1e-12, "state {k}: {missed}");
            }
            assert!(!found.capped);
            assert!(found.skipped.is_empty());
            // at infinite temperature every weight is one
            assert_eq!((found.bound, found.z_kept), (0.0, 3.0));
            for (got, expected) in [(found.emin, levels[0]), (found.last, levels[2])] {
                assert!((got - expected).abs() <= 1e-12, "{got} against {expected}");
            }
        }
    }

    /// The Hubbard atom, the dimer and the three-site chain keep what the
    /// dense replay of the rules keeps, every state of normalized weight
    /// above the cutoff, with the omitted weight and the error of the
    /// expectation values within their bounds; the kept energies and
    /// weights are those of the thermal state.
    #[test]
    fn the_kept_states_are_the_dense_replay() {
        let (beta, cutoff, limit) = (20.0, 1e-6, 64);
        let opts = LanczosOpts::default();
        for (sites, t, u, mu) in [(1, 0.0, 4.0, 2.0), (2, 0.5, 1.0, 0.0), (3, 1.0, 4.0, 2.0)] {
            let (space, h) = hubbard(sites, t, u, mu);
            let blocks = fock_blocks(&space);
            let found = diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts)
                .expect("thermal");
            let dense = spectra(&h, &space, &blocks);
            let replay = replay(&dense, beta, cutoff, limit).expect("replay");
            let worst = against_replay(&found, &dense, &replay);
            assert!(worst <= 1e-9, "{sites} sites: {worst}");
            // every state of normalized weight above the cutoff is kept
            let full: f64 = dense
                .iter()
                .flatten()
                .map(|e| (-beta * (e - found.emin)).exp())
                .sum();
            for (b, levels) in dense.iter().enumerate() {
                for (k, e) in levels.iter().enumerate() {
                    let weight = (-beta * (e - found.emin)).exp() / full;
                    if weight > cutoff {
                        assert!(
                            k < found.blocks[b].evals.len(),
                            "{sites} sites, block {b}, state {k} of weight {weight}"
                        );
                    }
                }
            }
            // the weight actually omitted is within the bound
            let omitted: f64 = dense
                .iter()
                .enumerate()
                .map(|(b, levels)| {
                    levels[found.blocks[b].evals.len()..]
                        .iter()
                        .map(|e| (-beta * (e - found.emin)).exp())
                        .sum::<f64>()
                })
                .sum();
            assert!(
                omitted <= found.bound * found.z_kept * (1.0 + 1e-9),
                "{sites} sites: {omitted} omitted, {} bounded",
                found.bound * found.z_kept
            );
            // the kept energies and weights are those of the thermal state
            let spectrum = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
            let z = spectrum
                .blocks
                .iter()
                .map(|block| block.evals.len())
                .sum::<usize>();
            assert!(kept(&found) <= z);
            let state = ThermalState::new(spectrum, beta).expect("thermal state");
            for (b, block) in found.blocks.iter().enumerate() {
                for k in 0..block.evals.len() {
                    let energy = state.diagonalized().blocks[b].evals[k];
                    let missed = (block.evals[k] - energy).abs();
                    assert!(
                        missed <= 1e-12 * (1.0 + energy.abs()),
                        "{sites} sites: {missed}"
                    );
                    let weight = (-beta * (block.evals[k] - found.emin)).exp();
                    let reference = state.weights(b)[k];
                    let missed = (weight - reference).abs();
                    assert!(
                        missed <= 1e-12 * reference,
                        "{sites} sites, block {b}, state {k}: {weight} against {reference}"
                    );
                }
            }
            // the expectation value of the number is within its bound
            let op = number(&space);
            let bound =
                2.0 * peak(&op, &space, state.diagonalized()) * found.bound / (1.0 + found.bound);
            let missed = (found.expectation(&op).expect("partial")
                - state.expectation(&op).expect("full"))
            .abs();
            assert!(
                missed <= bound + 1e-12,
                "{sites} sites: {missed} against {bound}"
            );
        }
    }

    /// Two Hubbard dimers without a bond between them, on the modes
    /// `(site, spin)`.
    fn two_dimers(t: f64, u: f64) -> (Space, Expr) {
        let factors: Vec<Factor> = (0..4)
            .flat_map(|site| {
                [Spin::Up, Spin::Down].map(move |spin| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin,
                })
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let mut terms = Vec::new();
        for (a, b) in [(0usize, 2), (1, 3), (4, 6), (5, 7)] {
            for (x, y) in [(a, b), (b, a)] {
                terms.push(Term::new(
                    Complex::from(t),
                    vec![
                        Elem::Create(FactorId::new(x)),
                        Elem::Annihilate(FactorId::new(y)),
                    ],
                ));
            }
        }
        for a in [0usize, 2, 4, 6] {
            terms.push(Term::new(
                Complex::from(u),
                vec![
                    Elem::Number(FactorId::new(a)),
                    Elem::Number(FactorId::new(a + 1)),
                ],
            ));
        }
        (space, Expr::from_terms(terms))
    }

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the partners of every level kept come one by one, as many
    /// as the dense spectrum holds.
    #[test]
    fn the_partners_of_an_excited_level_are_all_taken() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = LanczosOpts::default();
        let found =
            diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts).expect("thermal");
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, beta, cutoff, limit).expect("replay");
        let worst = against_replay(&found, &dense, &replay);
        assert!(worst <= 1e-9, "{worst}");
        // the multiplicity of every kept level but the last is that of
        // the dense spectrum: the rule of the tail may stop the
        // enumeration inside the last one
        let kept = &found.blocks[0].evals;
        let mut complete = 0;
        let mut start = 0;
        while start < kept.len() {
            let mut end = start + 1;
            while end < kept.len() && kept[end] - kept[start] <= 1e-8 {
                end += 1;
            }
            if end < kept.len() {
                let partners = dense[0]
                    .iter()
                    .filter(|e| (**e - kept[start]).abs() <= 1e-8)
                    .count();
                assert_eq!(end - start, partners, "the level {}", kept[start]);
                if kept[start] > kept[0] + 1e-6 && end - start >= 2 {
                    complete += 1;
                }
            }
            start = end;
        }
        // an excited level is held with its partners
        assert!(complete >= 1, "{kept:?}");
    }

    /// At infinite temperature every weight is one: the rule of the tail
    /// never ends the enumeration, a small model is exhausted with no
    /// bound, and a limit cuts the block it reaches.
    #[test]
    fn at_infinite_temperature_only_the_limit_ends_the_enumeration() {
        let opts = LanczosOpts::default();
        // the atom: every block is exhausted
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 4, &opts).expect("thermal");
        assert_eq!(kept(&found), 4);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
        // the dimer under a limit of three states
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
        assert!(found.capped);
        assert_eq!(kept(&found), 3);
        let per_block: Vec<usize> = found.blocks.iter().map(|b| b.evals.len()).collect();
        assert_eq!(per_block, vec![1, 2, 0, 0, 0]);
        // `(4 - 2) + 6 + 4 + 1` omitted states over three kept ones
        assert!((found.bound - 13.0 / 3.0).abs() <= 1e-12, "{}", found.bound);
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, 0.0, 1e-6, 3).expect("replay");
        against_replay(&found, &dense, &replay);
    }

    /// Two blocks of one state at the same energy: the first state of a
    /// block that carries weight is always kept, so a limit of one state
    /// is refused and one of two keeps both.
    #[test]
    fn two_blocks_at_the_same_energy_need_two_states() {
        let space = modes(2);
        // `E(N = 0) = E(N = 2) = 0`
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(0))]),
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(1))]),
            Term::new(
                Complex::from(2.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            ),
        ]);
        let blocks = vec![charged(&space, 0), charged(&space, 2)];
        let opts = LanczosOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 2, &opts).expect("thermal");
        assert_eq!(kept(&found), 2);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
    }

    /// A block whose weight underflows is skipped as a whole, whatever
    /// its place: it takes no state of the limit.
    #[test]
    fn a_block_whose_weight_underflows_is_skipped() {
        let space = modes(1);
        let h = diagonal(&[1000.0]);
        // by the index of the blocks: the level `1000` first, the empty state then
        let blocks = vec![charged(&space, 1), charged(&space, 0)];
        let opts = LanczosOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts).expect("thermal");
        assert_eq!(found.skipped, vec![(0, 1000.0)]);
        assert_eq!(kept(&found), 1);
        assert!(!found.capped);
        let got = (found.emin, found.last, found.z_kept, found.bound);
        assert_eq!(got, (0.0, 0.0, 1.0, 0.0));
    }

    /// The limitation the bound rests on: a start vector orthogonal to a
    /// state keeps the search from finding it when the search ends
    /// before the space is complete, and the lowest state of the
    /// complement passes for the lowest one. `bound` is no certificate.
    #[test]
    fn a_state_orthogonal_to_the_starts_is_not_found() {
        // the one-particle block of 22 modes, `diag(0, 1, 50, 51, .., 69)`
        let space = modes(22);
        let mut levels = vec![0.0, 1.0];
        levels.extend((50..70).map(f64::from));
        let h = diagonal(&levels);
        let blocks = vec![charged(&space, 1)];
        let sector = blocks[0].sector();
        let dense = h.assemble(&space, sector, sector, 0.0).expect("assemble");
        // the ground state and the component on it of a fixed generic vector
        let (_, vectors) = eigh(&dense).expect("eigh");
        let ground: Vec<Complex> = (0..22).map(|i| vectors.get(i, 0)).collect();
        let generic: Vec<Complex> = (0..22).map(|i| Complex::new(i as f64 + 1.0, 0.5)).collect();
        let overlap: Complex = ground
            .iter()
            .zip(&generic)
            .map(|(g, r)| g.conj() * *r)
            .sum();
        // twenty iterations of a block of 22 states: the search ends before the space is complete
        let opts = LanczosOpts {
            max_iter: 20,
            ..LanczosOpts::default()
        };
        let rule = Rule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 1,
        };
        let found = enumerate(&h, &space, &blocks, &rule, &opts, &mut |_, _, _| {
            generic
                .iter()
                .zip(&ground)
                .map(|(r, g)| *r - *g * overlap)
                .collect()
        })
        .expect("thermal");
        assert!((found.emin - 1.0).abs() <= 1e-8, "{}", found.emin);
        assert!(found.blocks[0].evals.iter().all(|e| *e > 0.5));
    }

    /// A `beta` that is not finite and non-negative, a `cutoff` outside
    /// `[0, 1)`, no state allowed and a projected block are refused.
    #[test]
    fn the_thermal_enumeration_rejects_what_it_cannot_take() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let opts = LanczosOpts::default();
        for (beta, cutoff, max_states) in [
            (-1.0, 1e-6, 8),
            (f64::NAN, 1e-6, 8),
            (5.0, 1.0, 8),
            (5.0, -1e-6, 8),
            (5.0, f64::INFINITY, 8),
            (5.0, 1e-6, 0),
        ] {
            assert!(
                diagonalize_thermal(&h, &space, &blocks, beta, cutoff, max_states, &opts).is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projection = Projection::new(sector, Matrix::identity(6)).expect("projection");
        let projected = vec![BlockBasis::Projected(projection)];
        assert!(diagonalize_thermal(&h, &space, &projected, 5.0, 1e-6, 8, &opts).is_err());
        // blocks without a state
        let found = diagonalize_thermal(&h, &space, &[], 5.0, 1e-6, 8, &opts);
        assert!(found.is_err());
    }
}
