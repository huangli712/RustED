//
// Project : RustED (风荷)
// File    : src/diagonalization/search.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : low-energy searches and completion of degenerate levels
//

use fir::complex::Complex;
use fir::parallel::Shard;
use fir::rng::{Lcg, Rng};

use fir::rng::mix_seed;

use crate::assembly::Action;
use crate::error::Error;
use crate::krylov::{EigenMethod, EigensolverOpts};

use crate::krylov::solve;

/// Seed of the generic vectors of the searches for the partners of a
/// level.
pub(super) const SEED: u64 = 0x2545_F491_4F6C_DD1D;

/// Searches of a block that fell back onto a known state before the
/// searches for the partners of a level end.
pub(super) const FALLBACKS: usize = 3;

/// Two eigenvalues are of one level in the enumeration by weight when
/// they differ by at most `LEVEL (1 + |E|)`.
pub(super) const LEVEL: f64 = 1e-8;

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

/// Search a specific shard of blocks. Single-block solvers and callers
/// requiring the complete thermal trace take `EigensolverOpts` instead.
/// A sharded search cannot be passed to one of those callers.
///
/// ```compile_fail,E0308
/// use fir::parallel::Shard;
/// use rusted::diagonalization::BlockSearchOpts;
/// use rusted::impurity::LowEnergySolver;
/// let search = BlockSearchOpts { eigensolver: &Default::default(), shard: Shard::new(0, 2) };
/// let _ = LowEnergySolver { eigensolver: search, ..Default::default() };
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, dynamics::DynamicsZeroOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> DynamicsZeroOpts {
///     DynamicsZeroOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, dynamics::DynamicsLowOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> DynamicsLowOpts {
///     DynamicsLowOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, thermal::LtlmOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> LtlmOpts {
///     LtlmOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rusted::{diagonalization::BlockSearchOpts, transport::ConductivityOpts};
/// fn configure(search: BlockSearchOpts<'_>) -> ConductivityOpts {
///     ConductivityOpts { eigensolver: search, ..Default::default() }
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BlockSearchOpts<'a> {
    /// Numerical parameters of each single-block search.
    pub eigensolver: &'a EigensolverOpts,
    /// Blocks whose original indices belong to this shard.
    pub shard: Shard,
}

impl<'a> BlockSearchOpts<'a> {
    pub(super) fn whole(eigensolver: &'a EigensolverOpts) -> Self {
        Self {
            eigensolver,
            shard: Shard::whole(),
        }
    }
}

/// The diagonal of the block for the Davidson method, `None` for the
/// Lanczos one.
pub(super) fn block_diagonal<'a>(action: &'a Action, opts: &EigensolverOpts) -> Option<&'a [f64]> {
    (opts.method == EigenMethod::Davidson).then(|| action.diagonal())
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
    let mut noise = Lcg::new(
        mix_seed(SEED, block, taken) ^ (fallback as u64).wrapping_mul(0x1656_677B_19E3_7ADC),
    );
    (0..dim).map(|_| noise.rand_complex(2.0)).collect()
}

/// The shifted weight `count e^{exponent}` as one exponential: the
/// states of a block that underflow one by one still weigh what the
/// block holds.
pub(super) fn shifted(count: f64, exponent: f64) -> f64 {
    (exponent + count.ln()).exp()
}

/// The lowest Ritz vector from `start` if it lies on the requested level.
/// The caller projects the start and decides whether to deflate known
/// states throughout the search as well.
///
/// # Errors
/// Returns the errors of `solve`.
pub(super) fn level_partner(
    start: Vec<Complex>,
    matvec: impl Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
    diagonal: Option<&[f64]>,
    opts: &EigensolverOpts,
    deflate: &[Vec<Complex>],
    energy: f64,
    width: f64,
) -> Result<Option<Vec<Complex>>, Error> {
    let found = solve(
        start.len(),
        matvec,
        diagonal,
        &EigensolverOpts {
            n_eigen: 1,
            start: Some(start),
            ..opts.clone()
        },
        deflate,
    )?;
    if (found.eigenvalues()[0] - energy).abs() > width {
        return Ok(None);
    }
    Ok(Some(found.eigenvector(0).to_vec()))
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
pub(super) fn complete_level(
    action: &Action,
    energy: f64,
    width: f64,
    mut known: Vec<Vec<Complex>>,
    opts: &EigensolverOpts,
    seed: u64,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = action.dim();
    let mut noise = Lcg::new(seed);
    let mut fallbacks = 0;
    while known.len() < dim && fallbacks < FALLBACKS {
        let mut start: Vec<Complex> = (0..dim).map(|_| noise.rand_complex(2.0)).collect();
        if orthogonalize(&mut start, &known) < 1e-8 {
            // a generic vector on the known states: the next one
            fallbacks += 1;
            continue;
        }
        let Some(mut state) = level_partner(
            start,
            |x| action.apply(x),
            block_diagonal(action, opts),
            opts,
            &known,
            energy,
            width,
        )?
        else {
            break;
        };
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
    use super::*;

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
}
