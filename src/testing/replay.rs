//
// Project : RustED (风荷)
// File    : src/testing/replay.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal enumeration replayed on dense spectra
//

use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;

/// What the thermal enumeration keeps, replayed on dense spectra.
pub(crate) struct Replay {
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

/// Sort the complete dense spectrum once, independently of the sparse
/// merge. After each complete level, bound each block's remaining weight
/// by its first missing eigenvalue. At the hard cap the last block has
/// not been probed again, so use its last retained level instead.
pub(crate) fn replay(
    spectra: &[Vec<f64>],
    beta: f64,
    cutoff: f64,
    max_states: usize,
) -> Result<Replay, Error> {
    let mut levels: Vec<_> = spectra
        .iter()
        .enumerate()
        .flat_map(|(b, values)| values.iter().map(move |&e| (e, b)))
        .collect();
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    let &(emin, _) = levels
        .first()
        .ok_or_else(|| Error::InvalidInput("empty spectrum".to_owned()))?;
    let mut kept = vec![0; spectra.len()];
    let mut z_kept = 0.0;
    for (i, &(energy, b)) in levels.iter().enumerate() {
        kept[b] += 1;
        z_kept += (-beta * (energy - emin)).exp();
        let limit = i + 1 == max_states;
        let boundary = levels
            .get(i + 1)
            .is_none_or(|&(next, _)| next - energy > 1e-8 * (1.0 + next.abs()));
        if !limit && !boundary {
            continue;
        }
        let mut omitted = 0.;
        for (other, spectrum) in spectra.iter().enumerate() {
            let rest = &spectrum[kept[other]..];
            if let Some(&first) = rest.first() {
                let floor = if limit && b == other { energy } else { first };
                omitted += rest.len() as f64 * (-beta * (floor - emin)).exp();
            }
        }
        let exhausted = i + 1 == levels.len();
        let probed = !limit || kept[b] == spectra[b].len();
        let settled = boundary && probed && cutoff > 0.0 && omitted <= cutoff * z_kept;
        if limit || exhausted || settled {
            let skipped = kept
                .iter()
                .enumerate()
                .filter(|(_, n)| **n == 0)
                .map(|(b, _)| b)
                .collect();
            return Ok(Replay {
                kept,
                skipped,
                capped: !exhausted && !settled,
                z_kept,
                bound: omitted / z_kept,
            });
        }
    }
    Err(Error::InvalidInput("replay: no stopping point".to_owned()))
}

/// The largest distance between the kept eigenvalues of `found` and
/// the lowest dense ones, once the kept states, the skipped blocks,
/// `capped`, `Z_K` and the bound are those of the `replay`.
pub(crate) fn against_replay(
    found: &ThermalSpectrum,
    spectra: &[Vec<f64>],
    replay: &Replay,
) -> f64 {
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
            assert!(*residual <= found.opts.tolerance, "{}", residual);
        }
    }
    worst
}
