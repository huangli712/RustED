//
// Project : RustED (风荷)
// File    : src/testing/replay.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal enumeration replayed on dense spectra
//

use crate::diagonalization::PartialThermalState;
use crate::error::Error;

use crate::diagonalization::shifted;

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

/// Replay the thermal enumeration on the dense `spectra`: the blocks
/// in order, a block skipped as a whole when its weight is at most
/// `cutoff Z_K`, every state of a block that is entered kept in
/// ascending order, the limit checked before every state but the
/// first, the rule of the tail after every state.
pub(crate) fn replay(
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
pub(crate) fn against_replay(
    found: &PartialThermalState,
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
