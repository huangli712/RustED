//
// Project : RustED (风荷)
// File    : src/greens/frequency.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions on the Matsubara and the real frequency
//           axes, and their high-frequency moments
//

use std::collections::BTreeMap;

use std::f64::consts::PI;

use fir::complex::Complex;
#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::basis::{FactorId, Space};
use crate::diagonalization::ThermalState;
use crate::error::Error;
use crate::greens::LehmannTerms;
use crate::ops::{Elem, Expr, Term};

/// The sort key of an operator string.
type Key = Vec<(u8, usize, usize)>;

impl LehmannTerms {
    /// `G(i omega_n)` at the Matsubara indices `ns`: the transform of
    /// `G(tau)` of `Self::tau` over `[0, beta]`, the sum of
    /// `(1/Z) (w_m + w_n) K_mn / (i omega_n - (E_n - E_m))` over the terms
    /// whose target eigenstate `m` is not masked, the weights being
    /// those before the masking. The values are independent sums,
    /// evaluated at the same time with the feature `parallel`.
    pub fn imfreq(&self, ns: &[i64]) -> Vec<Complex> {
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = ns
            .par_iter()
            .map(|&n| self.transform(Complex::new(0.0, iomega(self.beta, n))))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = ns
            .iter()
            .map(|&n| self.transform(Complex::new(0.0, iomega(self.beta, n))))
            .collect();
        out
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
        if !eta.is_finite() || eta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "LehmannTerms::retarded: eta must be finite and positive, got {eta}"
            )));
        }
        for &omega in grid {
            if !omega.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "LehmannTerms::retarded: the frequency {omega} is not finite"
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = grid
            .par_iter()
            .map(|&omega| self.pole_sum(Complex::new(omega, eta)))
            .collect();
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

/// The fermionic Matsubara frequency `omega_n = (2 n + 1) pi / beta`.
pub fn iomega(beta: f64, n: i64) -> f64 {
    (2.0 * n as f64 + 1.0) * PI / beta
}

/// The high-frequency moments `mu_k = <{L^k c_a, c^dag_b}>` for
/// `k = 0..=kmax` of the Hamiltonian `h` at time 0, with the
/// generator of the Heisenberg picture `L X = X H - H X`: the Green's
/// function `G^R(omega)` expands as `sum_k mu_k / omega^(k+1)`. The
/// powers of `L` are products of the operator strings, put back in the
/// normal form of `Expr::normalize` after each step.
///
/// # Errors
/// Returns the errors of `ThermalState::expectation`.
pub fn green_moments(
    state: &ThermalState,
    h: &Expr,
    a: FactorId,
    b: FactorId,
    kmax: usize,
) -> Result<Vec<Complex>, Error> {
    let creation = Expr::new(Complex::ONE, vec![Elem::Create(b)]);
    powers(h, a, kmax, &state.diagonalized().space)
        .iter()
        .map(|x| state.expectation(&(product(x, &creation) + product(&creation, x))))
        .collect()
}

/// The powers `L^k c_a` for `k = 0..=kmax`, each in normal form.
fn powers(h: &Expr, a: FactorId, kmax: usize, space: &Space) -> Vec<Expr> {
    let mut x = Expr::new(Complex::ONE, vec![Elem::Annihilate(a)]);
    let mut out = Vec::with_capacity(kmax + 1);
    for _ in 0..=kmax {
        out.push(x.clone());
        x = (product(&x, h) - product(h, &x)).normalize(space);
    }
    out
}

/// The product `x y` of the expressions at time 0: the operator strings
/// are concatenated in the order of the product, and equal strings are
/// summed.
fn product(x: &Expr, y: &Expr) -> Expr {
    let mut merged: BTreeMap<Key, (Vec<Elem>, Complex)> = BTreeMap::new();
    for tx in x.terms().iter() {
        for ty in y.terms().iter() {
            let mut ops = tx.ops.clone();
            ops.extend_from_slice(&ty.ops);
            let coef = tx.coef.at(0.0) * ty.coef.at(0.0);
            merged.entry(key(&ops)).or_insert((ops, Complex::ZERO)).1 += coef;
        }
    }
    Expr::from_terms(
        merged
            .into_values()
            .filter(|(_, coef)| *coef != Complex::ZERO)
            .map(|(ops, coef)| Term::new(coef, ops))
            .collect(),
    )
}

/// The sort key of the operator string `ops`: the kind, the factor and
/// the projected occupation of each elementary operator.
fn key(ops: &[Elem]) -> Key {
    ops.iter()
        .map(|op| match op {
            Elem::Annihilate(id) => (0, id.index(), 0),
            Elem::Create(id) => (1, id.index(), 0),
            Elem::Number(id) => (2, id.index(), 0),
            Elem::Project(id, v) => (3, id.index(), *v),
            Elem::Splus(id) => (4, id.index(), 0),
            Elem::Sminus(id) => (5, id.index(), 0),
            Elem::Sz(id) => (6, id.index(), 0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::greens::{LehmannOpts, SingleParticleGreen};

    use crate::greens::lehmann_single;

    use crate::testing::{hubbard, quarter_level, thermal};

    /// The Lehmann representation of all the channels among the first
    /// `n` modes of the thermal state.
    fn lehmann(state: &ThermalState, n: usize) -> SingleParticleGreen {
        let channels = (0..n)
            .flat_map(|a| (0..n).map(move |b| (FactorId::new(a), FactorId::new(b))))
            .collect();
        lehmann_single(
            state,
            LehmannOpts {
                channels,
                ..Default::default()
            },
        )
        .expect("lehmann")
    }

    /// The half-filled Hubbard atom: `G(i omega_n) = i omega_n /
    /// ((i omega_n)^2 - (U/2)^2)` within `1e-12`, and the moments
    /// `c_0 = 1`, `c_1 = 0`, `c_2 = (U/2)^2`.
    #[test]
    fn half_filled_atom_is_analytic() {
        let (u, beta) = (2.4, 7.3);
        let (space, h) = hubbard(1, 0.0, u, u / 2.0);
        let state = thermal(&h, &space, beta);
        let terms = lehmann(&state, 2)
            .term_list(0, 0, &LehmannOpts::default())
            .expect("terms");
        let ns: Vec<i64> = (-12..=12).collect();
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns)) {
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

    /// On the dimer the moments of the operator strings are those of
    /// the poles and the anticommutator, the retarded and the spectral
    /// functions agree, and `G_ba(i omega_n)^* = G_ab(-i omega_n)`.
    #[test]
    fn dimer_moments_and_axes_are_consistent() {
        let (beta, eta) = (3.0, 0.2);
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann(&state, 4);
        let omegas: Vec<f64> = (-30..=30).map(|k| k as f64 * 0.2).collect();
        for a in 0..4usize {
            let powers = powers(&h, FactorId::new(a), 4, &space);
            for b in 0..4usize {
                let terms = lehmann
                    .term_list(a, b, &LehmannOpts::default())
                    .expect("terms");
                let creation = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(b))]);
                let mu: Vec<Complex> = powers
                    .iter()
                    .map(|x| {
                        state
                            .expectation(&(product(x, &creation) + product(&creation, x)))
                            .expect("moment")
                    })
                    .collect();
                for (k, &value) in mu.iter().enumerate() {
                    assert!(
                        (value - terms.moment(k)).abs() < 1e-12,
                        "({a}, {b}) moment {k}: {value} vs {}",
                        terms.moment(k)
                    );
                }
                let anticommutator = lehmann.anticommutator(a, b).expect("anticommutator");
                assert!((mu[0] - anticommutator).abs() < 1e-13);
                let retarded = terms.retarded(&omegas, eta).expect("retarded");
                let spectral = terms.spectral_function(&omegas, eta).expect("spectral");
                for (r, &s) in retarded.iter().zip(&spectral) {
                    assert!((-r.im / PI - s).abs() < 1e-13, "({a}, {b})");
                }
                let transposed = lehmann
                    .term_list(b, a, &LehmannOpts::default())
                    .expect("terms");
                for n in 0..=10 {
                    let value = transposed.imfreq(&[n])[0];
                    assert!(
                        (terms.imfreq(&[-n - 1])[0] - value.conj()).abs() < 1e-14,
                        "({a}, {b}) n = {n}"
                    );
                }
            }
        }
    }

    /// A non-positive `eta` and a non-finite frequency are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let state = thermal(&h, &space, 2.0);
        let terms = lehmann(&state, 1)
            .term_list(0, 0, &LehmannOpts::default())
            .expect("terms");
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
            .term_list(0, 3, &LehmannOpts::default())
            .expect("terms");
        let ns: Vec<i64> = (-200..200).collect();
        let found = terms.imfreq(&ns);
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
        let terms = lehmann
            .term_list(0, 0, &LehmannOpts::default())
            .expect("terms");
        let ns = [-7, -1, 0, 1, 4];
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns)) {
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
                let terms = lehmann
                    .term_list(a, b, &LehmannOpts::default())
                    .expect("terms");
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
                let found = terms.imfreq(&ns);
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
