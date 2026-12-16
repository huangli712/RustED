//
// Project : RustED (风荷)
// File    : src/atomic/angular.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Wigner 3j symbols and the Gaunt coefficients of the real
//           spherical harmonics
//

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use fir::complex::Complex;

use crate::error::Error;

/// The Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)` by Racah's formula, the
/// angular momenta and their projections given twice: `j1` is `2 j1`,
/// `m1` is `2 m1`, integers for every momentum, whole or half. The
/// factorials are taken on integers only. Zero when a selection rule
/// fails: a projection beyond its angular momentum or of another
/// parity, `m1 + m2 + m3` not zero, the triangle inequality, or
/// `j1 + j2 + j3` not a whole number.
pub fn wigner_3j(j1: i64, m1: i64, j2: i64, m2: i64, j3: i64, m3: i64) -> f64 {
    for &(j, m) in &[(j1, m1), (j2, m2), (j3, m3)] {
        if j < 0 || m.abs() > j || (j + m) % 2 != 0 {
            return 0.0;
        }
    }
    if m1 + m2 + m3 != 0 || (j1 - j2).abs() > j3 || j3 > j1 + j2 {
        return 0.0;
    }
    if (j1 + j2 + j3) % 2 != 0 {
        return 0.0;
    }
    // the arguments of the factorials of the triangle and of the sum
    let (a, b, c, d) = (
        (j1 + j2 - j3) / 2,
        (j1 - j2 + j3) / 2,
        (j2 + j3 - j1) / 2,
        (j1 + j2 + j3) / 2 + 1,
    );
    let (p, q) = ((j1 - m1) / 2, (j2 + m2) / 2);
    let (r, s) = ((j3 - j2 + m1) / 2, (j3 - j1 - m2) / 2);
    let triangle = (factorial(a) * factorial(b) * factorial(c) / factorial(d)).sqrt();
    let mut product = 1.0;
    for &(j, m) in &[(j1, m1), (j2, m2), (j3, m3)] {
        product *= factorial((j + m) / 2) * factorial((j - m) / 2);
    }
    let projection = product.sqrt();
    // `(-1)^(j1 - j2 - m3)`
    let phase = if ((j1 + m1) - (j2 - m2)) % 4 == 0 {
        1.0
    } else {
        -1.0
    };
    // the sum of Racah: `k` from the larger of the lower bounds to the
    // smaller of the upper ones
    let high = a.min(p).min(q);
    let low = 0.max(-r).max(-s);
    let mut sum = 0.0;
    for k in low..=high {
        let denominator = factorial(k)
            * factorial(a - k)
            * factorial(p - k)
            * factorial(q - k)
            * factorial(r + k)
            * factorial(s + k);
        sum += if k % 2 == 0 {
            1.0 / denominator
        } else {
            -1.0 / denominator
        };
    }
    phase * triangle * projection * sum
}

/// The Clebsch-Gordan coefficient `<j1 m1 j2 m2 | j3 m3>`, the angular
/// momenta and their projections given twice as in `wigner_3j`:
/// `delta_{m1 + m2, m3} (-1)^{(j1 - j2 + m3) / 2} sqrt(2 j3 + 1)
/// wigner_3j(j1, m1, j2, m2, j3, -m3)`, in the Condon-Shortley
/// convention, the highest weight of the total spin `J` being
/// `|j1, J - j2> |j2, j2>` with a positive sign. Zero when a selection
/// rule fails, as `wigner_3j`.
///
/// # Errors
/// Never: a coefficient that a selection rule forbids is zero.
pub fn clebsch_gordan(j1: i64, m1: i64, j2: i64, m2: i64, j3: i64, m3: i64) -> Result<f64, Error> {
    if m1 + m2 != m3 || j3 < 0 || (j1 - j2 + m3) % 2 != 0 {
        return Ok(0.0);
    }
    let sign = if ((j1 - j2 + m3) / 2) % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    Ok(sign * (j3 as f64 + 1.0).sqrt() * wigner_3j(j1, m1, j2, m2, j3, -m3))
}

/// The Gaunt coefficient of the real spherical harmonics,
/// `int Y_{l1,m1} Y_{l2,m2} Y_{l3,m3} dOmega`: the complex coefficients
/// under the unitary change of basis, the factorials of Wigner's formula
/// taken on integers only. Zero when a selection rule fails, among them
/// an odd sum of the three angular momenta, and for a projection beyond
/// its angular momentum. The angular momenta are supported up to `l = 4`.
///
/// The real harmonics follow the usual convention: `Y_{l,0}` is the
/// complex harmonic `Y_l^0` with the Condon-Shortley phase; for `m > 0`
/// `Y_{l,-m} = (Y_l^{-m} + (-1)^m Y_l^m) / sqrt(2)` is the harmonic of
/// the cosine, `x`, `xz`, `x^2 - y^2` for `l = 1`, `2`, and
/// `Y_{l,m} = i (Y_l^{-m} - (-1)^m Y_l^m) / sqrt(2)` the one of the sine,
/// `y`, `yz`, `xy`.
pub fn gaunt(l1: usize, m1: isize, l2: usize, m2: isize, l3: usize, m3: isize) -> f64 {
    let (j1, j2, j3) = (2 * l1 as i64, 2 * l2 as i64, 2 * l3 as i64);
    // the sum of the angular momenta must be even
    if (j1 + j2 + j3) % 4 != 0 {
        return 0.0;
    }
    let zero = wigner_3j(j1, 0, j2, 0, j3, 0);
    if zero == 0.0 {
        return 0.0;
    }
    let norm = ((2.0 * l1 as f64 + 1.0) * (2.0 * l2 as f64 + 1.0) * (2.0 * l3 as f64 + 1.0)
        / (4.0 * PI))
        .sqrt();
    let mut sum = Complex::ZERO;
    for mu1 in -(l1 as isize)..=(l1 as isize) {
        let first = real_transform(l1, m1, mu1);
        if first == Complex::ZERO {
            continue;
        }
        for mu2 in -(l2 as isize)..=(l2 as isize) {
            let second = real_transform(l2, m2, mu2);
            if second == Complex::ZERO {
                continue;
            }
            for mu3 in -(l3 as isize)..=(l3 as isize) {
                let third = real_transform(l3, m3, mu3);
                if third == Complex::ZERO {
                    continue;
                }
                // `int Y^mu1 Y^mu2 Y^mu3`: the third harmonic enters
                // without a conjugation, which removes the phase of the
                // complex Gaunt coefficient
                sum += first
                    * second
                    * third
                    * Complex::from(
                        norm * zero
                            * wigner_3j(j1, 2 * mu1 as i64, j2, 2 * mu2 as i64, j3, 2 * mu3 as i64),
                    );
            }
        }
    }
    sum.re
}

/// The element of the unitary change from the complex spherical
/// harmonics `Y_l^mu` to the real ones:
/// `Y_{l,m} = sum_mu real_transform(l, m, mu) Y_l^mu`, zero where `mu`
/// does not meet `m`.
pub(super) fn real_transform(l: usize, m: isize, mu: isize) -> Complex {
    if m.abs() > l as isize || mu.abs() > l as isize {
        return Complex::ZERO;
    }
    if m == 0 {
        return if mu == 0 { Complex::ONE } else { Complex::ZERO };
    }
    // `(-1)^m`, the same for `m` and `-m`
    let sign = if m.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    if m < 0 {
        // `(Y_l^m + (-1)^m Y_l^{-m}) / sqrt(2)`
        if mu == m {
            Complex::from(FRAC_1_SQRT_2)
        } else if mu == -m {
            Complex::from(sign * FRAC_1_SQRT_2)
        } else {
            Complex::ZERO
        }
    } else {
        // `i (Y_l^{-m} - (-1)^m Y_l^m) / sqrt(2)`
        if mu == -m {
            Complex::new(0.0, FRAC_1_SQRT_2)
        } else if mu == m {
            Complex::new(0.0, -sign * FRAC_1_SQRT_2)
        } else {
            Complex::ZERO
        }
    }
}

/// `n!`: exact on the integers up to `33!`, a product of the numbers
/// beyond.
fn factorial(n: i64) -> f64 {
    if n <= 33 {
        (1..=n).map(|k| k as i128).product::<i128>() as f64
    } else {
        (1..=n).map(|k| k as f64).product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    /// The symbols are orthonormal: `sum_{m1 m2} (j1 j2 j3; m1 m2 m3)
    /// (j1 j2 j3'; m1 m2 m3')` is `1 / (2 j3 + 1)` for `j3 = j3'` and
    /// `m3 = m3'`, zero otherwise, whole and half momenta alike.
    #[test]
    fn the_symbols_are_orthonormal() {
        for (j1, j2) in [(2i64, 2), (2, 6), (4, 8), (1, 2), (3, 5), (7, 1), (1, 1)] {
            for j3 in (j1 - j2).abs()..=j1 + j2 {
                if (j1 + j2 + j3) % 2 != 0 {
                    continue;
                }
                for j3b in (j1 - j2).abs()..=j1 + j2 {
                    if (j1 + j2 + j3b) % 2 != 0 {
                        continue;
                    }
                    for m3 in (-j3..=j3).step_by(2) {
                        for m3b in (-j3b..=j3b).step_by(2) {
                            let mut sum = 0.0;
                            for m1 in (-j1..=j1).step_by(2) {
                                for m2 in (-j2..=j2).step_by(2) {
                                    sum += wigner_3j(j1, m1, j2, m2, j3, m3)
                                        * wigner_3j(j1, m1, j2, m2, j3b, m3b);
                                }
                            }
                            let expected = if j3 == j3b && m3 == m3b {
                                1.0 / (j3 as f64 + 1.0)
                            } else {
                                0.0
                            };
                            assert!(
                                (sum - expected).abs() < 1e-13,
                                "({j1} {j2} {j3}; .. {m3}), {j3b} {m3b}: {sum} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// An odd permutation of the columns and the negation of the three
    /// projections multiply the symbol by `(-1)^(j1 + j2 + j3)`, an even
    /// permutation leaves it; the selection rules give zero.
    #[test]
    fn the_symbols_have_their_symmetries() {
        let cases = [
            (2i64, 0, 4, 2, 2, -2),
            (2, 2, 2, -2, 2, 0),
            (1, 1, 1, -1, 2, 0),
            (6, -2, 2, 2, 4, 0),
            (5, -1, 3, 3, 2, -2),
            (4, 0, 4, 0, 8, 0),
            (2, 2, 2, 0, 2, -2),
            (3, -1, 3, 1, 6, 0),
        ];
        for &(j1, m1, j2, m2, j3, m3) in &cases {
            let reference = wigner_3j(j1, m1, j2, m2, j3, m3);
            assert!(reference.abs() > 1e-3, "the case is no test: {reference}");
            let sign = if (j1 + j2 + j3) % 4 == 0 { 1.0 } else { -1.0 };
            // the odd permutations
            for value in [
                wigner_3j(j2, m2, j1, m1, j3, m3),
                wigner_3j(j1, m1, j3, m3, j2, m2),
                wigner_3j(j3, m3, j2, m2, j1, m1),
            ] {
                assert!((value - sign * reference).abs() < 1e-14);
            }
            // the even permutations
            for value in [
                wigner_3j(j3, m3, j1, m1, j2, m2),
                wigner_3j(j2, m2, j3, m3, j1, m1),
            ] {
                assert!((value - reference).abs() < 1e-14);
            }
            // the projections negated
            let value = wigner_3j(j1, -m1, j2, -m2, j3, -m3);
            assert!((value - sign * reference).abs() < 1e-14);
        }
        // the selection rules
        for (j1, m1, j2, m2, j3, m3) in [
            (2i64, 2, 2, 2, 2, 0),
            (2, 1, 2, 1, 2, 0),
            (2, 0, 2, 0, 6, 0),
            (2, 0, 2, 0, 2, 2),
            (2, 3, 2, -3, 4, 0),
            (2, 0, 8, 0, 2, 0),
            (-2, 0, 2, 0, 4, 0),
            (2, 0, 2, 0, 3, 0),
        ] {
            assert_eq!(
                wigner_3j(j1, m1, j2, m2, j3, m3),
                0.0,
                "({j1} {j2} {j3}; {m1} {m2} {m3})"
            );
        }
    }

    /// The literature: `(l l 0; 0 0 0)` is `(-1)^l / sqrt(2 l + 1)`,
    /// `(j j 0; m -m 0)` is `(-1)^(j - m) / sqrt(2 j + 1)`,
    /// `(1 1 2; 0 0 0) = sqrt(2 / 15)`, `(2 2 2; 0 0 0) = - sqrt(2 / 35)`
    /// and `(2 2 4; 0 0 0) = sqrt(2 / 35)`; the half-integer
    /// `(1/2 1/2 1; 1/2 -1/2 0)` is `1 / sqrt(6)`.
    #[test]
    fn the_symbols_match_the_literature() {
        for l in 0..8i64 {
            let expected = if l % 2 == 0 { 1.0 } else { -1.0 } / (2.0 * l as f64 + 1.0).sqrt();
            assert!((wigner_3j(2 * l, 0, 2 * l, 0, 0, 0) - expected).abs() < 1e-15);
        }
        assert!((wigner_3j(2, 0, 2, 0, 0, 0).powi(2) - 1.0 / 3.0).abs() < 1e-15);
        assert!((wigner_3j(4, 0, 4, 0, 0, 0).powi(2) - 1.0 / 5.0).abs() < 1e-15);
        assert!((wigner_3j(2, 0, 2, 0, 4, 0) - f64::sqrt(2.0 / 15.0)).abs() < 1e-15);
        assert!((wigner_3j(4, 0, 4, 0, 4, 0) + f64::sqrt(2.0 / 35.0)).abs() < 1e-15);
        assert!((wigner_3j(4, 0, 4, 0, 8, 0) - f64::sqrt(2.0 / 35.0)).abs() < 1e-15);
        for (j, m) in [(1i64, 1), (1, -1), (3, 1), (3, -3), (2, 0), (2, 2), (4, -2)] {
            let expected = if (j - m) % 4 == 0 { 1.0 } else { -1.0 } / (j as f64 + 1.0).sqrt();
            assert!((wigner_3j(j, m, j, -m, 0, 0) - expected).abs() < 1e-15);
        }
    }

    /// The complex spherical harmonic `Y_l^m`, Condon-Shortley phase, at
    /// the polar angle `theta` and the azimuth `phi`, by the recursion of
    /// the associated Legendre functions.
    fn complex_harmonic(l: usize, m: isize, theta: f64, phi: f64) -> Complex {
        let x = theta.cos();
        let associated = |l: usize, m: usize| -> f64 {
            // `P_m^m`
            let mut value = 1.0;
            for k in 1..=m {
                value *= -((2 * k - 1) as f64) * (1.0 - x * x).sqrt();
            }
            if l == m {
                return value;
            }
            let mut previous = value;
            let mut current = x * (2 * m + 1) as f64 * previous;
            for n in (m + 2)..=l {
                let next = ((2 * n - 1) as f64 * x * current - (n + m - 1) as f64 * previous)
                    / (n - m) as f64;
                previous = current;
                current = next;
            }
            current
        };
        let am = m.unsigned_abs();
        // `(l - m)! / (l + m)!`
        let mut ratio = 1.0;
        for k in (l - am + 1)..=(l + am) {
            ratio /= k as f64;
        }
        let norm = ((2.0 * l as f64 + 1.0) / (4.0 * PI) * ratio).sqrt();
        let value = Complex::new(0.0, am as f64 * phi)
            .exp()
            .scale(norm * associated(l, am));
        // `Y_l^{-m} = (-1)^m Y_l^{m *}`
        if m < 0 {
            value
                .conj()
                .scale(if am.is_multiple_of(2) { 1.0 } else { -1.0 })
        } else {
            value
        }
    }

    /// The real spherical harmonic `Y_{l,m}` of the convention of `gaunt`
    /// at the direction.
    fn real_harmonic(l: usize, m: isize, theta: f64, phi: f64) -> f64 {
        (-(l as isize)..=(l as isize))
            .map(|mu| real_transform(l, m, mu) * complex_harmonic(l, mu, theta, phi))
            .fold(Complex::ZERO, |sum, z| sum + z)
            .re
    }

    /// The real harmonics of the convention are the Cartesian ones, and
    /// the product of two harmonics expands in the harmonics with the
    /// Gaunt coefficients: `sum G(l1 m1, l2 m2, l3 m3) Y_{l1,m1}` is
    /// `Y_{l2,m2} Y_{l3,m3}` at three random directions.
    #[test]
    fn a_product_of_harmonics_expands_with_the_coefficients() {
        let mut rng = Xorshift64::new(1988);
        let directions: Vec<(f64, f64)> = (0..3)
            .map(|_| (PI * rng.next_f64(), 2.0 * PI * rng.next_f64()))
            .collect();
        // the Cartesian forms, the sine of the polar angle taken as the
        // recursion of the Legendre functions takes it
        for &(theta, phi) in &directions {
            let sine = (1.0 - theta.cos() * theta.cos()).sqrt();
            let (x, y, z) = (sine * phi.cos(), sine * phi.sin(), theta.cos());
            let cases = [
                (1usize, -1isize, (3.0 / (4.0 * PI)).sqrt() * x),
                (1, 1, (3.0 / (4.0 * PI)).sqrt() * y),
                (1, 0, (3.0 / (4.0 * PI)).sqrt() * z),
                (2, 0, (5.0 / (16.0 * PI)).sqrt() * (3.0 * z * z - 1.0)),
                (2, -1, (15.0 / (4.0 * PI)).sqrt() * x * z),
                (2, 1, (15.0 / (4.0 * PI)).sqrt() * y * z),
                (2, -2, (15.0 / (16.0 * PI)).sqrt() * (x * x - y * y)),
                (2, 2, 0.5 * (15.0 / PI).sqrt() * x * y),
            ];
            for (l, m, expected) in cases {
                let found = real_harmonic(l, m, theta, phi);
                assert!(
                    (found - expected).abs() < 1e-13 * (1.0 + expected.abs()),
                    "({l}, {m}): {found} vs {expected}"
                );
            }
            // the addition theorem of the complex harmonics
            for l in 0..=4usize {
                let total: f64 = (-(l as isize)..=(l as isize))
                    .map(|m| complex_harmonic(l, m, theta, phi).abs_sqr())
                    .sum();
                assert!((total - (2.0 * l as f64 + 1.0) / (4.0 * PI)).abs() < 1e-13);
            }
        }
        // the expansion of a product
        let pairs = [
            ((1usize, -1isize), (1, 1)),
            ((2, 2), (2, -2)),
            ((2, 0), (2, 1)),
            ((3, 2), (1, -1)),
            ((3, -3), (1, 0)),
            ((2, -1), (1, 1)),
            ((4, 4), (0, 0)),
            ((4, -3), (0, 0)),
        ];
        for &(a, b) in &pairs {
            for &(theta, phi) in &directions {
                let product =
                    real_harmonic(a.0, a.1, theta, phi) * real_harmonic(b.0, b.1, theta, phi);
                let mut sum = 0.0;
                for l1 in a.0.abs_diff(b.0)..=(a.0 + b.0) {
                    for m1 in -(l1 as isize)..=(l1 as isize) {
                        sum +=
                            gaunt(l1, m1, a.0, a.1, b.0, b.1) * real_harmonic(l1, m1, theta, phi);
                    }
                }
                assert!(
                    (sum - product).abs() < 1e-12 * (1.0 + product.abs()),
                    "{a:?} {b:?}: {sum} vs {product}"
                );
            }
        }
    }

    /// `int |Y_lm|^2 Y_00` is `1 / sqrt(4 pi)` for every real harmonic up
    /// to `l = 4`; the coefficients are symmetric in their three
    /// harmonics and zero for an odd sum of the angular momenta, for a
    /// broken triangle and for a projection beyond its angular momentum.
    #[test]
    fn the_real_coefficients_are_normalized_and_symmetric() {
        for l in 0..=4usize {
            for m in -(l as isize)..=l as isize {
                assert!((gaunt(l, m, l, m, 0, 0) - 1.0 / (4.0 * PI).sqrt()).abs() < 1e-14);
                assert_eq!(gaunt(l, m, l, l as isize + 1, 0, 0), 0.0);
            }
        }
        let triples = [
            ((2usize, 0isize), (2, 0), (2, 0)),
            ((2, -2), (2, 0), (2, -2)),
            ((2, 2), (2, 2), (2, 0)),
            ((3, 2), (1, -1), (2, 1)),
            ((4, 3), (2, -1), (2, 2)),
            ((1, 1), (1, 1), (2, -2)),
            ((3, -3), (1, 1), (4, 2)),
            ((4, -3), (2, 1), (2, 2)),
            ((3, -2), (2, 1), (1, 1)),
            ((3, 0), (3, 0), (2, 0)),
        ];
        for &(a, b, c) in &triples {
            let reference = gaunt(a.0, a.1, b.0, b.1, c.0, c.1);
            assert!(reference.abs() > 1e-3, "the case is no test: {reference}");
            for (x, y, z) in [
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            ] {
                assert!((gaunt(x.0, x.1, y.0, y.1, z.0, z.1) - reference).abs() < 1e-14);
            }
        }
        for (a, b, c) in [
            ((1usize, 0isize), (1, 0), (1, 0)),
            ((2, 1), (2, 1), (1, 0)),
            ((4, 0), (1, 0), (2, 0)),
            ((4, 4), (1, 1), (2, -2)),
            ((1, 0), (1, 1), (3, -1)),
            ((3, 1), (1, 0), (1, -1)),
        ] {
            assert_eq!(
                gaunt(a.0, a.1, b.0, b.1, c.0, c.1),
                0.0,
                "{a:?} {b:?} {c:?}"
            );
        }
    }

    /// The coefficients of the `p` and `d` harmonics by their Cartesian
    /// forms and the moments of the uniform sphere,
    /// `int x^a y^b z^c dOmega = 4 pi (a - 1)!! (b - 1)!! (c - 1)!! / (a + b + c + 1)!!`
    /// for even `a`, `b`, `c`, zero otherwise.
    #[test]
    fn the_real_coefficients_match_their_closed_forms() {
        let (five, fifteen) = ((5.0 / PI).sqrt(), (15.0 / PI).sqrt());
        for (a, b, c, expected) in [
            ((2usize, 0isize), (2, 0), (2, 0), five / 7.0),
            ((2, 0), (2, 2), (2, 2), -five / 7.0),
            ((2, 0), (2, -2), (2, -2), -five / 7.0),
            ((2, 0), (2, 1), (2, 1), five / 14.0),
            ((2, 0), (2, -1), (2, -1), five / 14.0),
            ((2, -1), (2, 1), (2, 2), fifteen / 14.0),
            ((1, 0), (1, 0), (2, 0), five / 5.0),
            ((1, -1), (1, -1), (2, 0), -five / 10.0),
            ((1, 1), (1, 1), (2, 0), -five / 10.0),
            ((1, -1), (1, -1), (2, -2), fifteen / 10.0),
            ((1, 1), (1, 1), (2, -2), -fifteen / 10.0),
            ((1, -1), (1, 1), (2, 2), fifteen / 10.0),
            ((1, 0), (1, -1), (2, -1), fifteen / 10.0),
            ((1, 0), (1, 1), (2, 1), fifteen / 10.0),
            ((1, -1), (1, 1), (2, -2), 0.0),
            ((1, -1), (1, 0), (2, 0), 0.0),
            ((2, -1), (2, -1), (2, -2), fifteen / 14.0),
            ((2, -1), (2, -1), (2, 0), five / 14.0),
        ] {
            let found = gaunt(a.0, a.1, b.0, b.1, c.0, c.1);
            assert!(
                (found - expected).abs() < 1e-14,
                "{a:?} {b:?} {c:?}: {found} vs {expected}"
            );
        }
    }

    /// The Clebsch-Gordan coefficients are those of the Condon-Shortley
    /// convention: two spin-1/2 give the triplet and the singlet of the
    /// stretched first spin positive, a spin 1 and a spin 1/2 follow;
    /// normalized and orthogonal, `sum_{m1 m2} <j1 m1 j2 m2
    /// | J M> <j1 m1 j2 m2 | J' M'>` being `delta_{J J'} delta_{M M'}`
    /// within `1e-14`, and zero when the projections do not add up.
    #[test]
    fn the_clebsch_gordan_coefficients_are_orthonormal() {
        let coefficient = |j1: i64, m1: i64, j2: i64, m2: i64, j3: i64, m3: i64| -> f64 {
            clebsch_gordan(j1, m1, j2, m2, j3, m3).expect("a coefficient")
        };
        for (a, b, big, m, expected) in [
            (1, 1, 2, 2, 1.0),
            (1, -1, 2, 0, FRAC_1_SQRT_2),
            (-1, 1, 2, 0, FRAC_1_SQRT_2),
            (-1, -1, 2, -2, 1.0),
            (1, -1, 0, 0, FRAC_1_SQRT_2),
            (-1, 1, 0, 0, -FRAC_1_SQRT_2),
        ] {
            let found = coefficient(1, a, 1, b, big, m);
            assert!(
                (found - expected).abs() <= 1e-15,
                "{found} against {expected}"
            );
        }
        let (two_thirds, one_third) = ((2.0_f64 / 3.0).sqrt(), (1.0_f64 / 3.0).sqrt());
        for (a, b, big, m, expected) in [
            (2, 1, 3, 3, 1.0),
            (0, 1, 3, 1, two_thirds),
            (2, -1, 3, 1, one_third),
            (0, 1, 1, 1, -one_third),
            (2, -1, 1, 1, two_thirds),
        ] {
            let found = coefficient(2, a, 1, b, big, m);
            assert!(
                (found - expected).abs() <= 1e-15,
                "{found} against {expected}"
            );
        }
        // the projections do not add up, and a total spin out of reach
        assert_eq!(coefficient(1, 1, 1, 1, 2, 0), 0.0);
        assert_eq!(coefficient(1, 1, 1, -1, 3, 0), 0.0);
        for (j1, j2) in [(1_i64, 1), (2, 1), (4, 3), (5, 5), (6, 0)] {
            for big in (j1 - j2).abs()..=j1 + j2 {
                if (j1 + j2 + big) % 2 != 0 {
                    continue;
                }
                for other in (j1 - j2).abs()..=j1 + j2 {
                    if (j1 + j2 + other) % 2 != 0 {
                        continue;
                    }
                    for m in (-big..=big).step_by(2) {
                        for n in (-other..=other).step_by(2) {
                            let mut sum = 0.0;
                            for m1 in (-j1..=j1).step_by(2) {
                                for m2 in (-j2..=j2).step_by(2) {
                                    sum += coefficient(j1, m1, j2, m2, big, m)
                                        * coefficient(j1, m1, j2, m2, other, n);
                                }
                            }
                            let expected = f64::from(big == other && m == n);
                            assert!(
                                (sum - expected).abs() <= 1e-14,
                                "{j1} {j2}: {big} {m} against {other} {n}"
                            );
                        }
                    }
                }
            }
        }
    }
}
