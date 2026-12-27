//
// Project : RustED (风荷)
// File    : src/bath/chain.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the chain bath of an impurity and the Lanczos
//           tridiagonalization of a star bath
//

use fir::complex::Complex;

use fir::math::max_abs_real;

use crate::error::Error;

/// A step of the Lanczos recursion ends when its off-diagonal falls
/// below this fraction of the largest energy of the grid: the Krylov
/// space is exhausted.
const BREAKDOWN: f64 = 1e-13;

/// The chain bath of a discretized hybridization function
/// `Delta(z) = sum_k w_k / (z - eps_k)`, a positive measure on a grid
/// of energies, tridiagonalized into a chain.
#[derive(Clone, Debug)]
pub struct ChainBath {
    /// On-site energies of the chain: the diagonal of the Jacobi
    /// matrix.
    pub energies: Vec<f64>,

    /// Hoppings of the chain: the off-diagonal of the Jacobi matrix,
    /// one less than the on-site energies.
    pub hoppings: Vec<f64>,

    /// Square of the coupling of the impurity to the first site of the
    /// chain: the zeroth moment `sum_k w_k` of the measure.
    pub weight: f64,

    /// The weights of the measure on the grid.
    pub weights: Vec<f64>,

    /// The energies of the grid.
    pub grid: Vec<f64>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
}

impl ChainBath {
    /// The hybridization function `Delta(z)` of the chain at `z`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` at a pole of the bath, within
    /// roundoff.
    pub fn delta(&self, z: Complex) -> Result<Complex, Error> {
        let size = self.energies.len();
        let mut pivots = Vec::with_capacity(size);
        let mut values = Vec::with_capacity(size);
        let mut reference = 0.0f64;
        for k in 0..size {
            let coupling = Complex::from(if k == 0 { 0.0 } else { self.hoppings[k - 1] });
            let mut pivot = z - Complex::from(self.energies[k]);
            if k > 0 {
                pivot -= coupling * coupling / pivots[k - 1];
            }
            reference = reference.max(coupling.abs()).max(pivot.abs());
            if pivot.abs() <= 1e-12 * reference {
                return Err(Error::InvalidInput(format!(
                    "ChainBath::delta: {z:?} is a pole of the bath"
                )));
            }
            values.push(if k == 0 {
                Complex::ONE / pivot
            } else {
                coupling * values[k - 1] / pivot
            });
            pivots.push(pivot);
        }
        // `x_k = d_k + (t_k / pivot_k) x_{k + 1}`
        let mut x = values[size - 1];
        for k in (0..size - 1).rev() {
            x = values[k] + Complex::from(self.hoppings[k]) * x / pivots[k];
        }
        Ok(x.scale(self.weight))
    }

    /// The moments `sum_k w_k eps_k^p` of the measure for `p` below
    /// `count`.
    pub fn moments(&self, count: usize) -> Vec<f64> {
        let mut moments = vec![0.0; count];
        for (k, &w) in self.weights.iter().enumerate() {
            let mut power = 1.0;
            for moment in moments.iter_mut().take(count) {
                *moment += w * power;
                power *= self.grid[k];
            }
        }
        moments
    }

    /// The chain of the star bath of the `levels` `(eps_k, w_k)`: the
    /// measure `sum_k w_k / (z - eps_k)` tridiagonalized, the levels
    /// ascending, those of one energy merged. `ChainBath::residual` is zero:
    /// nothing was fitted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an energy or a weight that is not
    /// finite, for a negative weight and for a measure without positive
    /// weight.
    pub fn from_star(levels: &[(f64, f64)]) -> Result<ChainBath, Error> {
        chain(levels, 0.0)
    }
}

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
/// left out, and `ChainBath::residual` equal to `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an energy or a weight that is not
/// finite, for a negative weight and for a measure without positive
/// weight.
fn chain(levels: &[(f64, f64)], residual: f64) -> Result<ChainBath, Error> {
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
    Ok(ChainBath {
        energies,
        hoppings,
        weight,
        weights,
        grid,
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::testing::reproduces;

    /// `ChainBath::from_star` is the chain of the star bath: the same
    /// function on the Matsubara axis and away from it and the same
    /// moments, the levels ascending and those of one energy merged, the
    /// levels without weight left out, and no residual: nothing was
    /// fitted. A negative weight, an energy or a weight that is not a
    /// number and a bath without weight are rejected.
    #[test]
    fn a_star_bath_given_directly_is_its_chain() {
        let beta = 10.0;
        let poles = [
            (-2.0, 0.25f64.sqrt()),
            (0.0, 0.5f64.sqrt()),
            (1.0, 0.125f64.sqrt()),
        ];
        let points: Vec<Complex> = (0..60)
            .map(|k| Complex::new(0.0, (2 * k + 1) as f64 * PI / beta))
            .chain([Complex::new(0.3, 0.7), Complex::new(-2.1, 0.05)])
            .collect();
        // the levels of one energy given apart, one without weight
        let levels = [
            (1.0, 0.0625),
            (0.0, 0.5),
            (7.0, 0.0),
            (-2.0, 0.25),
            (1.0, 0.0625),
        ];
        let bath = ChainBath::from_star(&levels).expect("bath");
        assert_eq!(bath.residual, 0.0);
        assert_eq!(bath.grid, vec![-2.0, 0.0, 1.0]);
        assert_eq!(bath.weights, vec![0.25, 0.5, 0.125]);
        assert_eq!(bath.weight, 0.875);
        assert_eq!(bath.energies.len(), 3);
        assert!(reproduces(&bath, &poles, &points, 1e-12));
        let exact: Vec<f64> = (0..5)
            .map(|p| levels.iter().map(|&(eps, w)| w * eps.powi(p)).sum())
            .collect();
        assert!(
            bath.moments(5) == exact,
            "{:?} vs {exact:?}",
            bath.moments(5)
        );
        for bad in [
            vec![(0.0, -1.0)],
            vec![(f64::NAN, 1.0)],
            vec![(0.0, f64::INFINITY)],
            vec![(1.0, 0.0)],
            Vec::new(),
        ] {
            assert!(
                matches!(ChainBath::from_star(&bad), Err(Error::InvalidInput(_))),
                "{bad:?}"
            );
        }
    }
}
