//
// Project : RustED (风荷)
// File    : src/greens/retarded.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectral function of the Lehmann representation
//

use std::f64::consts::PI;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::error::Error;
use crate::greens::SingleParticleGreen;

impl SingleParticleGreen {
    /// The spectral function `A(omega) = -(1/pi) Im G^R(omega + i eta)`
    /// of the channel `(a, b)` on the `grid`, with a Lorentzian of the
    /// half width `eta`:
    /// `(1/pi Z_shift) sum_{mn} (w_m + w_n) Re K_mn eta / ((omega + E_m - E_n)^2 + eta^2)`,
    /// the poles sitting at `E_n - E_m`.
    /// Terms of zero kernel or zero weight are skipped; off-diagonal
    /// channels give the Hermitian part.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed, a non-positive or non-finite `eta` or a non-finite
    /// frequency.
    pub fn spectral_function(
        &self,
        a: usize,
        b: usize,
        grid: &[f64],
        eta: f64,
    ) -> Result<Vec<f64>, Error> {
        let channel = self.channel(a, b, "SingleParticleGreen::spectral_function")?;
        if !eta.is_finite() || eta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "SingleParticleGreen::spectral_function: eta must be finite and positive, got {eta}"
            )));
        }
        for &omega in grid {
            if !omega.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "SingleParticleGreen::spectral_function: the frequency {omega} is not finite"
                )));
            }
        }
        let weights = self.weights();
        #[cfg(feature = "parallel")]
        let out: Vec<f64> = grid
            .par_iter()
            .map(|&omega| self.spectral(channel, &weights, omega, eta))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<f64> = grid
            .iter()
            .map(|&omega| self.spectral(channel, &weights, omega, eta))
            .collect();
        Ok(out)
    }

    /// The Boltzmann weights `e^{-beta E}` of the rows and of the
    /// columns of every pair of blocks, taken once for a grid; a masked
    /// state has the weight zero.
    pub(super) fn weights(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        self.pairs
            .iter()
            .map(|pair| {
                let weight = |e: f64, masked: bool| {
                    if masked { 0.0 } else { (-self.beta * e).exp() }
                };
                (
                    pair.rows
                        .iter()
                        .zip(&pair.row_masked)
                        .map(|(&em, &masked)| weight(em, masked))
                        .collect(),
                    pair.cols
                        .iter()
                        .zip(&pair.col_masked)
                        .map(|(&en, &masked)| weight(en, masked))
                        .collect(),
                )
            })
            .collect()
    }

    /// `A(omega)` at one frequency, the sum of the channel over the
    /// pairs of blocks.
    fn spectral(
        &self,
        channel: usize,
        weights: &[(Vec<f64>, Vec<f64>)],
        omega: f64,
        eta: f64,
    ) -> f64 {
        let mut acc = 0.0f64;
        for (pair, (rows, cols)) in self.pairs.iter().zip(weights) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            for (m, em) in pair.rows.iter().enumerate() {
                for (n, en) in pair.cols.iter().enumerate() {
                    let weight = rows[m] + cols[n];
                    let amp = kernel.get(m, n).re;
                    if weight == 0.0 || amp == 0.0 {
                        continue;
                    }
                    let d = omega + (em - en);
                    acc += amp * weight * eta / (d * d + eta * eta);
                }
            }
        }
        acc / (PI * self.z_shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::greens::LehmannOpts;

    use crate::greens::lehmann_single;

    use crate::testing::{hubbard, thermal};

    /// The spectral function of the Hubbard atom at low temperature
    /// integrates to the anticommutator and peaks at the removal pole
    /// `-mu` and the addition pole `U - mu`, each with half of the
    /// degenerate ground-state weight.
    #[test]
    fn atom_spectral_function() {
        let (u, mu, beta) = (1.7, 0.6, 40.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let (eta, step, half) = (0.05, 0.01, 3000);
        let grid: Vec<f64> = (-half..=half).map(|k| step * k as f64).collect();
        let spectral = lehmann
            .spectral_function(0, 0, &grid, eta)
            .expect("spectral function");
        let sum: f64 = spectral.iter().sum::<f64>() * step;
        assert!((sum - 1.0).abs() < 3e-3, "sum rule: {sum}");
        for pole in [-mu, -mu + u] {
            let k = ((pole / step).round() as isize + half) as usize;
            let peak = spectral[k];
            assert!(peak > 0.45 / (PI * eta), "pole at {pole}: {peak}");
            let wing = if pole < 0.0 { k - 40 } else { k + 40 };
            assert!(
                spectral[wing] < 0.03 * peak,
                "wing at {pole}: {}",
                spectral[wing]
            );
        }
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti.re - 1.0).abs() < 1e-12);
    }

    /// The spectral function of an off-diagonal channel is the
    /// Hermitian part: `A_01 = A_10` for a real hopping.
    #[test]
    fn off_diagonal_channel() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let state = thermal(&h, &space, 8.0);
        let ids = [space.storage_order()[0], space.storage_order()[2]];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[1]), (ids[1], ids[0])],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let grid = [-1.2, 0.0, 0.7];
        let a01 = lehmann.spectral_function(0, 1, &grid, 0.1).expect("A_01");
        let a10 = lehmann.spectral_function(1, 0, &grid, 0.1).expect("A_10");
        for k in 0..grid.len() {
            assert!((a01[k] - a10[k]).abs() < 1e-14);
            assert!(a01[k].abs() > 1e-3 || k == 1);
        }
    }

    /// Invalid inputs are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 4.0);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        assert!(lehmann.spectral_function(1, 1, &[0.0], 0.1).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], 0.0).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], -0.1).is_err());
        assert!(
            lehmann
                .spectral_function(0, 0, &[f64::INFINITY], 0.1)
                .is_err()
        );
    }
}
