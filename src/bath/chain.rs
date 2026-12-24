//
// Project : RustED (风荷)
// File    : src/bath/chain.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the chain of a discretized bath: the tridiagonalization of the
//           star and the bath made of its levels
//

use fir::math::max_abs_real;

use crate::bath::star::Bath;
use crate::error::Error;

use crate::bath::star::BREAKDOWN;

/// The Lanczos tridiagonalization of the diagonal matrix of the `grid`
/// started from the square roots of the `weights`: the diagonal and the
/// off-diagonal of the Jacobi matrix.
pub(super) fn tridiagonalize(grid: &[f64], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let size = grid.len();
    let norm = weights.iter().sum::<f64>().sqrt();
    let scale = max_abs_real(grid).max(1.0);
    let mut current: Vec<f64> = weights.iter().map(|w| w.sqrt() / norm).collect();
    let mut previous = vec![0.0; size];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let (mut diagonal, mut off) = (Vec::new(), Vec::new());
    loop {
        basis.push(current.clone());
        let beta = off.last().copied().unwrap_or(0.0);
        let mut next: Vec<f64> = (0..size)
            .map(|k| grid[k] * current[k] - beta * previous[k])
            .collect();
        let alpha: f64 = next.iter().zip(&current).map(|(x, y)| x * y).sum();
        diagonal.push(alpha);
        for (x, &y) in next.iter_mut().zip(&current) {
            *x -= alpha * y;
        }
        for vector in &basis {
            let overlap: f64 = vector.iter().zip(&next).map(|(x, y)| x * y).sum();
            for (x, &y) in next.iter_mut().zip(vector) {
                *x -= overlap * y;
            }
        }
        let beta = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if beta <= BREAKDOWN * scale {
            break;
        }
        off.push(beta);
        previous = current;
        current = next.into_iter().map(|x| x / beta).collect();
    }
    (diagonal, off)
}

/// The chain of the star bath of the `levels` `(eps_k, w_k)`, the
/// measure `sum_k w_k / (z - eps_k)` tridiagonalized: the levels
/// ascending, those of one energy merged, the levels without weight
/// left out, and `Bath::residual` equal to `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an energy or a weight that is not
/// finite, for a negative weight and for a measure without positive
/// weight.
pub(crate) fn chain(levels: &[(f64, f64)], residual: f64) -> Result<Bath, Error> {
    let mut poles: Vec<(f64, f64)> = Vec::with_capacity(levels.len());
    for &(eps, w) in levels {
        if !eps.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidInput(
                "bath: the levels are finite energies with finite, not negative weights".to_owned(),
            ));
        }
        if w == 0.0 {
            continue;
        }
        match poles.iter_mut().find(|(found, _)| *found == eps) {
            Some(pole) => pole.1 += w,
            None => poles.push((eps, w)),
        }
    }
    let weight: f64 = poles.iter().map(|pole| pole.1).sum();
    if weight.is_nan() || weight <= 0.0 {
        return Err(Error::InvalidInput(
            "bath: the star bath has no positive weight".to_owned(),
        ));
    }
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (grid, weights): (Vec<f64>, Vec<f64>) = poles.into_iter().unzip();
    let (energies, hoppings) = tridiagonalize(&grid, &weights);
    Ok(Bath {
        energies,
        hoppings,
        weight,
        weights,
        grid,
        residual,
    })
}
