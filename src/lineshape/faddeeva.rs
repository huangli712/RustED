//
// Project : RustED (风荷)
// File    : src/lineshape/faddeeva.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Faddeeva function by the rational approximations of Humlicek
//

use fir::complex::Complex;

/// `1 / sqrt(pi)` as the listing of Humlicek writes it.
const OVER_ROOT_PI: f64 = 0.5641896;

/// The coefficients of the polynomials of region III, of the lowest
/// power up.
const P3: [f64; 5] = [16.4955, 20.20933, 11.96482, 3.778987, 0.5642236];
const Q3: [f64; 6] = [16.4955, 38.82363, 39.27121, 21.69274, 6.699398, 1.0];

/// Those of region IV, in `t^2`.
const P4: [f64; 7] = [
    36183.31, -3321.99, 1540.787, -219.031, 35.7668, -1.320522, 0.56419,
];
const Q4: [f64; 8] = [
    32066.6, -24322.84, 9022.228, -2186.181, 364.2191, -61.57037, 1.841439, -1.0,
];

/// The Faddeeva function `w(z) = e^{-z^2} erfc(-i z)` by the four
/// rational approximations of Humlicek (J. Quant. Spectrosc. Radiat.
/// Transfer 27 (1982) 437), in `t = y - i x`:
///
/// * `|x| + y >= 15`: `t / sqrt(pi) / (0.5 + t^2)`;
/// * `5.5 <= |x| + y < 15`: `t (1.410474 + t^2 / sqrt(pi)) /
///   (0.75 + t^2 (3 + t^2))`;
/// * `|x| + y < 5.5` and `y >= 0.195 |x| - 0.176`: the ratio `P_3(t) /
///   Q_3(t)` of the polynomials of `P3` and `Q3`;
/// * otherwise, near the real axis: `e^{t^2} - t P_4(t^2) / Q_4(t^2)`.
///
/// The lower half plane comes from `w(z) = 2 e^{-z^2} - w(-z)`, which
/// overflows below `Im z ~ -27`, where `e^{-z^2}` does. The relative
/// error is of the order of `1e-4`: `3.8e-5` at most over the two
/// hundred points of `tests/fixtures/lineshape.json`, `4.5e-5` at
/// `z = 1 + 0.02 i`; it grows below `Im z ~ 1e-6`.
pub(super) fn faddeeva(z: Complex) -> Complex {
    if z.im < 0.0 {
        return 2.0 * (-(z * z)).exp() - upper(-z);
    }
    upper(z)
}

/// The upper half plane, by regions.
fn upper(z: Complex) -> Complex {
    let (x, y) = (z.re, z.im);
    let t = Complex::new(y, -x);
    let u = t * t;
    let s = x.abs() + y;
    if s >= 15.0 {
        t * OVER_ROOT_PI / (0.5 + u)
    } else if s >= 5.5 {
        t * (1.410474 + u * OVER_ROOT_PI) / (0.75 + u * (3.0 + u))
    } else if y >= 0.195 * x.abs() - 0.176 {
        horner(t, &P3) / horner(t, &Q3)
    } else {
        u.exp() - t * horner(u, &P4) / horner(u, &Q4)
    }
}

/// The polynomial `c[0] + c[1] z + c[2] z^2 + ...`.
fn horner(z: Complex, coefficients: &[f64]) -> Complex {
    coefficients
        .iter()
        .rev()
        .fold(Complex::ZERO, |sum, &c| sum * z + c)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use serde_json::Value;

    use super::*;

    /// The fixture of SciPy, `tests/fixtures/lineshape.json`.
    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../tests/fixtures/lineshape.json"))
            .expect("lineshape.json")
    }

    /// The numbers of a list of the fixture.
    fn numbers(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    }

    /// The distance of `found` from `expected` in tolerances: the
    /// relative error over `1e-4`, the absolute one over `1e-16` below a
    /// modulus of `1e-12`.
    fn missed(found: Complex, expected: Complex) -> f64 {
        let distance = (found - expected).abs();
        if expected.abs() < 1e-12 {
            distance / 1e-16
        } else {
            distance / (1e-4 * expected.abs())
        }
    }

    /// The function agrees with SciPy on the two hundred points of the
    /// grid `x = -8 .. 8`, `y = 1e-3 .. 8`, and at `z = 1 + 0.02 i`.
    #[test]
    fn the_function_agrees_with_scipy() {
        let data = fixture();
        let (xs, ys) = (numbers(&data["w"]["x"]), numbers(&data["w"]["y"]));
        let (re, im) = (numbers(&data["w"]["re"]), numbers(&data["w"]["im"]));
        assert_eq!(re.len(), xs.len() * ys.len());
        let mut worst = (0.0, Complex::ZERO);
        for (iy, &y) in ys.iter().enumerate() {
            for (ix, &x) in xs.iter().enumerate() {
                let z = Complex::new(x, y);
                let k = iy * xs.len() + ix;
                let missed = missed(faddeeva(z), Complex::new(re[k], im[k]));
                if missed > worst.0 {
                    worst = (missed, z);
                }
            }
        }
        assert!(worst.0 <= 1.0, "{} tolerances at {}", worst.0, worst.1);

        let probe = &data["probe"];
        let expected = Complex::new(
            probe["w"][0].as_f64().expect("re"),
            probe["w"][1].as_f64().expect("im"),
        );
        let found = faddeeva(Complex::new(
            probe["z"][0].as_f64().expect("x"),
            probe["z"][1].as_f64().expect("y"),
        ));
        let relative = (found - expected).abs() / expected.abs();
        assert!(
            (4.4e-5..=4.6e-5).contains(&relative),
            "z = 1 + 0.02 i: {relative:e}"
        );
    }

    /// The lower half plane is the reflection of the upper one:
    /// `w(conj z) = conj(w(-z))`.
    #[test]
    fn the_lower_half_plane_is_the_reflection() {
        let data = fixture();
        let (xs, ys) = (numbers(&data["w"]["x"]), numbers(&data["w"]["y"]));
        let mut worst: f64 = 0.0;
        for &y in &ys {
            for &x in &xs {
                for z in [
                    Complex::new(x, -y),
                    Complex::new(-x, -y),
                    Complex::new(y, -x),
                ] {
                    let found = faddeeva(z.conj());
                    let expected = faddeeva(-z).conj();
                    let relative = (found - expected).abs() / expected.abs();
                    worst = worst.max(relative);
                }
            }
        }
        assert!(worst <= 1e-13, "the worst relative deviation {worst:e}");
    }

    /// Values known in closed form: `w(0) = 1`, `w(i) = e erfc(1)` on
    /// the imaginary axis, and the asymptotic series of `w(i y)` far up
    /// it.
    #[test]
    fn the_known_values_hold() {
        assert_eq!(faddeeva(Complex::ZERO), Complex::ONE);
        let known = 0.427583576155807;
        let relative = (faddeeva(Complex::new(0.0, 1.0)).re - known).abs() / known;
        assert!(relative <= 1e-4, "w(i): the relative error {relative:e}");

        // `w(i y) ~ (1 / (sqrt(pi) y)) (1 - 1 / (2 y^2) + 3 / (4 y^4))`
        for y in [20.0, 40.0] {
            let series =
                (1.0 - 1.0 / (2.0 * y * y) + (3.0 / (4.0 * y * y * y * y))) / (PI.sqrt() * y);
            let found = faddeeva(Complex::new(0.0, y)).re;
            let relative = (found - series).abs() / series;
            assert!(
                relative <= 1e-4,
                "w(i y) at y = {y}: the relative error {relative:e}"
            );
        }
    }
}
