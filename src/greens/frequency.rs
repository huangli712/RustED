//
// Project : RustED (风荷)
// File    : src/greens/frequency.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions on the Matsubara and the real frequency
//           axes
//

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices};

use crate::error::Error;
use crate::greens::LehmannTerms;
use crate::spectral::Matsubara;

use crate::spectral::check_retarded_grid;

impl LehmannTerms {
    /// `G(i omega_n)` at the Matsubara indices `ns`: the transform of
    /// `G(tau)` of `Self::tau` over `[0, beta]`, the sum of
    /// `(1/Z) (w_m + w_n) K_mn / (i omega_n - (E_n - E_m))` over the terms
    /// whose target eigenstate `m` is not masked, the weights being
    /// those before the masking. The values are independent sums,
    /// evaluated at the same time with the feature `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for `beta = 0`, an index outside
    /// `[-2^52, 2^52]` or a frequency that overflows.
    pub fn imfreq(&self, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        let axis = Matsubara::new(self.beta)?;
        let grid: Vec<_> = ns
            .iter()
            .map(|&n| axis.fermionic(n))
            .collect::<Result<_, _>>()?;
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| {
            self.transform(Complex::new(0.0, grid[k]))
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid
            .iter()
            .map(|&omega| self.transform(Complex::new(0.0, omega)))
            .collect();
        Ok(out)
    }

    /// The sum of the poles at `z` of the transform of the imaginary-time
    /// function: the rows of a masked target eigenstate are left out, a
    /// source eigenstate met on the way keeps its weight.
    fn transform(&self, z: Complex) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            // a masked state is no origin of a trace
            if row.masked {
                continue;
            }
            for term in &row.terms {
                sum += term.matsubara / (z - Complex::from(term.en - row.em));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The retarded Green's function `G^R(omega + i eta)` on the
    /// `grid`:
    /// `(1/Z) sum (w_m + w_n) K_mn / (omega + i eta - (E_n - E_m))`,
    /// its values evaluated at the same time with the feature
    /// `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a non-positive or non-finite
    /// `eta` or a non-finite frequency.
    pub fn retarded(&self, grid: &[f64], eta: f64) -> Result<Vec<Complex>, Error> {
        check_retarded_grid("LehmannTerms::retarded", grid, eta)?;
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| {
            self.pole_sum(Complex::new(grid[k], eta))
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid
            .iter()
            .map(|&omega| self.pole_sum(Complex::new(omega, eta)))
            .collect();
        Ok(out)
    }

    /// The sum of the poles at `z`:
    /// `(1/Z) sum (w_m + w_n) K_mn / (z - (E_n - E_m))`.
    fn pole_sum(&self, z: Complex) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            for term in &row.terms {
                sum += term.strength / (z - Complex::from(term.en - row.em));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The `k`-th high-frequency moment of the poles,
    /// `(1/Z) sum (w_m + w_n) K_mn (E_n - E_m)^k`: the coefficient of
    /// `omega^-(k+1)` in `G^R(omega)`. Its real part is the moment of
    /// the spectral function.
    pub fn moment(&self, k: usize) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            for term in &row.terms {
                sum += term.strength.scale((term.en - row.em).powi(k as i32));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::iomega;

    use crate::greens::LehmannOpts;
    use crate::hilbert::FactorId;

    use crate::greens::{green_moments, lehmann_single};
    use crate::testing::{hubbard, lehmann, quarter_level, thermal};

    /// The half-filled Hubbard atom: `G(i omega_n) = i omega_n /
    /// ((i omega_n)^2 - (U/2)^2)` within `1e-12`, and the moments
    /// `c_0 = 1`, `c_1 = 0`, `c_2 = (U/2)^2`.
    #[test]
    fn half_filled_atom_is_analytic() {
        let (u, beta) = (2.4, 7.3);
        let (space, h) = hubbard(1, 0.0, u, u / 2.0);
        let state = thermal(&h, &space, beta);
        let terms = lehmann(&state, 2)
            .term_list(0, 0, &Default::default())
            .expect("terms");
        let ns: Vec<i64> = (-12..=12).collect();
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns).expect("imfreq")) {
            let z = Complex::new(0.0, iomega(beta, n));
            let expected = z / (z * z - Complex::from(u * u / 4.0));
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {n}: {value} vs {expected}"
            );
        }
        let mu = green_moments(&state, &h, FactorId::new(0), FactorId::new(0), 4).expect("moments");
        for (k, &value) in mu.iter().enumerate() {
            let expected = if k.is_multiple_of(2) {
                Complex::from((u * u / 4.0).powi((k / 2) as i32))
            } else {
                Complex::ZERO
            };
            assert!((value - expected).abs() < 1e-12, "moment {k}");
            assert!(
                (terms.moment(k) - expected).abs() < 1e-12,
                "pole moment {k}"
            );
        }
    }

    /// A valid thermal trace at `beta = 0` has no Matsubara axis.
    #[test]
    fn the_fermionic_grid_requires_representable_frequencies() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        for (beta, n) in [
            (0.0, 0),
            (1.0, i64::MAX),
            (1.0, i64::MIN),
            (f64::MIN_POSITIVE, 1),
        ] {
            let state = thermal(&h, &space, beta);
            let terms = lehmann(&state, 1)
                .term_list(0, 0, &Default::default())
                .expect("terms");
            assert!(terms.tau(&[0.0]).expect("tau")[0].is_finite());
            assert!(matches!(terms.imfreq(&[n]), Err(Error::InvalidInput(_))));
            if beta > 0.0 {
                assert!(terms.imfreq(&[]).expect("empty").is_empty());
            }
        }
    }

    /// A non-positive `eta` and a non-finite frequency are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let state = thermal(&h, &space, 2.0);
        let terms = lehmann(&state, 1)
            .term_list(0, 0, &Default::default())
            .expect("terms");
        assert!(terms.retarded(&[], 0.1).expect("empty").is_empty());
        assert!(matches!(
            terms.retarded(&[], f64::INFINITY),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.retarded(&[0.0], 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.retarded(&[f64::NAN], 0.1),
            Err(Error::InvalidInput(_))
        ));
    }

    /// With the feature `parallel`, the values evaluated at the same
    /// time are those of the sums done alone, bit by bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_evaluation_is_the_serial_one() {
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, 5.0);
        let terms = lehmann(&state, 4)
            .term_list(0, 3, &Default::default())
            .expect("terms");
        let ns: Vec<i64> = (-200..200).collect();
        let found = terms.imfreq(&ns).expect("imfreq");
        let expected: Vec<Complex> = ns
            .iter()
            .map(|&n| terms.pole_sum(Complex::new(0.0, iomega(terms.beta, n))))
            .collect();
        assert_eq!(found, expected);
        let grid: Vec<f64> = (-150..150).map(|k| k as f64 / 9.0).collect();
        let found = terms.retarded(&grid, 0.2).expect("retarded");
        let expected: Vec<Complex> = grid
            .iter()
            .map(|&omega| terms.pole_sum(Complex::new(omega, 0.2)))
            .collect();
        assert_eq!(found, expected);
    }

    /// `exp(z) - 1` of a complex `z` away from the origin.
    fn exp_m1(z: Complex) -> Complex {
        let e = z.exp();
        Complex::new(e.re - 1.0, e.im)
    }

    /// The largest distance between two lists, relative to the values.
    fn gap(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0.0, f64::max)
    }

    /// The single level with `e^{-beta eps} = 1/4` truncated at `0.3`:
    /// `G(i w_n)` is the transform of the masked `G(tau)`,
    /// `1 / (i w_n - eps)`, while the retarded continuation weights both
    /// ends with the masked weights, `0.8 / (omega + i eta - eps)`: the
    /// two are different objects.
    #[test]
    fn the_single_level_after_truncation() {
        let (beta, eta) = (3.0, 0.2);
        let (space, h, mode) = quarter_level(beta);
        let state = thermal(&h, &space, beta);
        let cut = state.truncate(0.3).expect("truncate");
        assert!((cut.omitted - 0.2).abs() < 1e-12);
        let eps = 4f64.ln() / beta;
        let channels = LehmannOpts {
            channels: vec![(mode, mode)],
            ..Default::default()
        };
        let lehmann = lehmann_single(&cut.state, channels).expect("lehmann");
        let terms = lehmann.term_list(0, 0, &Default::default()).expect("terms");
        let ns = [-7, -1, 0, 1, 4];
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns).expect("imfreq")) {
            let expected = Complex::ONE / (Complex::new(0.0, iomega(beta, n)) - Complex::from(eps));
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {n}: {value} vs {expected}"
            );
        }
        let omegas = [-1.0, 0.0, eps, 2.0 + eps];
        let found = terms.retarded(&omegas, eta).expect("retarded");
        for (value, &omega) in found.iter().zip(&omegas) {
            let expected =
                Complex::from(1.0 - cut.omitted) / (Complex::new(omega, eta) - Complex::from(eps));
            assert!((*value - expected).abs() < 1e-12, "{value} vs {expected}");
        }
        // the spectral function integrates to `1 - omitted`, not to `1`
        assert!((terms.moment(0).re - (1.0 - cut.omitted)).abs() < 1e-12);
    }

    /// On a truncated dimer `G(i w_n)` is the transform of the masked
    /// `G(tau)`: every term integrated from its origin, the states met
    /// on the way keeping their weight, against a sum over the pairs of
    /// the representation written here. The retarded continuation is
    /// the sum with both ends weighted by the masked weights; the two
    /// differ.
    #[test]
    fn the_matsubara_function_of_a_truncated_state() {
        let (beta, eta, cutoff) = (5.0, 0.2, 0.05);
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, beta)
            .truncate(cutoff)
            .expect("truncate")
            .state;
        let lehmann = lehmann(&state, 4);
        assert!(
            lehmann
                .pairs
                .iter()
                .any(|pair| pair.row_masked.iter().any(|&m| m))
        );
        assert!(
            lehmann
                .pairs
                .iter()
                .any(|pair| pair.col_masked.iter().any(|&m| m))
        );
        let ns: Vec<i64> = (-6..=6).collect();
        let omegas: Vec<f64> = (-20..=20).map(|k| k as f64 * 0.3).collect();
        let mut apart = 0.0f64;
        for a in 0..4usize {
            for b in 0..4usize {
                let terms = lehmann.term_list(a, b, &Default::default()).expect("terms");
                let channel = lehmann
                    .channel(a, b, "SingleParticleGreen::test")
                    .expect("channel");
                // `G(i w_n)`: every term integrated from its origin, the
                // states met on the way keeping their weight
                let transform = |z: Complex| {
                    let mut sum = Complex::ZERO;
                    for pair in &lehmann.pairs {
                        let Some(kernel) = pair.kernels[channel].as_ref() else {
                            continue;
                        };
                        for (m, &em) in pair.rows.iter().enumerate() {
                            if pair.row_masked[m] {
                                continue;
                            }
                            for (k, &en) in pair.cols.iter().enumerate() {
                                let x = z - Complex::from(en - em);
                                let origin = (-beta * em).exp();
                                sum -= kernel.get(m, k).scale(origin) * exp_m1(x.scale(beta)) / x;
                            }
                        }
                    }
                    sum.scale(1.0 / lehmann.z_shift)
                };
                // the retarded continuation: both ends weighted by the
                // masked weights
                let continuation = |z: Complex| {
                    let mut sum = Complex::ZERO;
                    for pair in &lehmann.pairs {
                        let Some(kernel) = pair.kernels[channel].as_ref() else {
                            continue;
                        };
                        for (m, &em) in pair.rows.iter().enumerate() {
                            let wm = if pair.row_masked[m] {
                                0.0
                            } else {
                                (-beta * em).exp()
                            };
                            for (k, &en) in pair.cols.iter().enumerate() {
                                let wn = if pair.col_masked[k] {
                                    0.0
                                } else {
                                    (-beta * en).exp()
                                };
                                sum +=
                                    kernel.get(m, k).scale(wm + wn) / (z - Complex::from(en - em));
                            }
                        }
                    }
                    sum.scale(1.0 / lehmann.z_shift)
                };
                let found = terms.imfreq(&ns).expect("imfreq");
                let expected: Vec<Complex> = ns
                    .iter()
                    .map(|&n| transform(Complex::new(0.0, iomega(beta, n))))
                    .collect();
                assert!(gap(&found, &expected) < 1e-12, "({a}, {b})");
                let found = terms.retarded(&omegas, eta).expect("retarded");
                let expected: Vec<Complex> = omegas
                    .iter()
                    .map(|&omega| continuation(Complex::new(omega, eta)))
                    .collect();
                assert!(gap(&found, &expected) < 1e-12, "({a}, {b})");
                for &n in &ns {
                    let z = Complex::new(0.0, iomega(beta, n));
                    apart = apart.max((transform(z) - continuation(z)).abs());
                }
            }
        }
        assert!(apart > 1e-3, "the case is no test: {apart}");
    }
}
