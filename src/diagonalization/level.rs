//
// Project : RustED (风荷)
// File    : src/diagonalization/level.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : completion of a degenerate level from generic start vectors
//

use fir::complex::Complex;
use fir::rng::{Lcg, Rng};

use crate::assembly::Action;
use crate::error::Error;
use crate::krylov::EigensolverOpts;

use crate::krylov::dispatch;
use crate::vector::orthogonalize;

/// Searches of a block that fell back onto a known state before the
/// searches for the partners of a level end.
pub(super) const FALLBACKS: usize = 3;

/// The lowest Ritz vector from `start` if it lies on the requested level.
/// The caller projects the start and decides whether to deflate known
/// states throughout the search as well.
///
/// # Errors
/// Returns the errors of `dispatch`.
pub(super) fn level_partner(
    start: Vec<Complex>,
    matvec: impl Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
    diagonal: Option<&[f64]>,
    opts: &EigensolverOpts,
    deflate: &[Vec<Complex>],
    energy: f64,
    width: f64,
) -> Result<Option<Vec<Complex>>, Error> {
    let found = dispatch(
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
/// `width`, of the block applied through `action`, `diagonal` being the
/// diagonal of the block for the Davidson method: the `known` ones
/// completed by searches from generic vectors orthogonal to them, until
/// a search ends on another level or falls back onto a known state
/// `FALLBACKS` times.
///
/// The known partners are deflated: the start vector is orthogonal to
/// them, and so is every vector of the search, the start of the
/// verification search of a thick-restarted one included, which would
/// find a known partner again.
///
/// # Errors
/// Returns the errors of `dispatch`.
pub(super) fn complete_level(
    action: &Action,
    energy: f64,
    width: f64,
    mut known: Vec<Vec<Complex>>,
    opts: &EigensolverOpts,
    diagonal: Option<&[f64]>,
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
            diagonal,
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
