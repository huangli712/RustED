//
// Project : RustED (风荷)
// File    : src/lineshape/broadening.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the line shapes of the spectra, Gaussian, Lorentzian and
//           Voigt
//

use std::f64::consts::{PI, SQRT_2};

use fir::complex::Complex;

use fir::math::{gaussian, lorentzian};

use crate::error::Error;

use crate::lineshape::faddeeva::faddeeva;

/// The line shape of the absorption and the emission spectra, of unit
/// integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Broadening {
    /// A Lorentzian of the half width `eta`,
    /// `(eta / pi) / (x^2 + eta^2)`.
    Lorentzian(f64),

    /// A Gaussian of the standard deviation `sigma`,
    /// `exp(-x^2 / (2 sigma^2)) / (sigma sqrt(2 pi))`.
    Gaussian(f64),

    /// A Voigt profile, the convolution of a Gaussian of the standard
    /// deviation `sigma` and a Lorentzian of the half width `gamma`:
    /// `Re w(z) / (sigma sqrt(2 pi))` with `z = (x + i gamma) / (sigma
    /// sqrt 2)`, `w` the Faddeeva function. It tends to the Gaussian as
    /// `gamma -> 0` and to the Lorentzian as `sigma -> 0`; its relative
    /// error is of the order of `1e-4`.
    Voigt {
        /// The standard deviation of the Gaussian.
        sigma: f64,

        /// The half width of the Lorentzian.
        gamma: f64,
    },
}

impl Broadening {
    /// The line shape at `x`, of unit integral.
    pub(crate) fn profile(&self, x: f64) -> f64 {
        match self {
            Broadening::Lorentzian(eta) => lorentzian(x, 0.0, *eta),
            Broadening::Gaussian(sigma) => gaussian(x, 0.0, *sigma),
            Broadening::Voigt { sigma, gamma } => {
                let (sigma, gamma) = (*sigma, *gamma);
                let scale = sigma * SQRT_2;
                faddeeva(Complex::new(x / scale, gamma / scale)).re / (sigma * (2.0 * PI).sqrt())
            }
        }
    }

    /// Refuse an unusable broadening.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a half width or a standard
    /// deviation of the line shape that is not finite and positive.
    pub(crate) fn check(&self, caller: &str) -> Result<(), Error> {
        let widths: &[(&str, f64)] = match self {
            Broadening::Lorentzian(eta) => &[("broadening", *eta)],
            Broadening::Gaussian(sigma) => &[("sigma of the broadening", *sigma)],
            Broadening::Voigt { sigma, gamma } => &[
                ("sigma of the broadening", *sigma),
                ("gamma of the broadening", *gamma),
            ],
        };
        for &(what, value) in widths {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the {what} must be finite and positive, got {value}"
                )));
            }
        }
        Ok(())
    }

    /// The half width of the broadening when it is a Lorentzian, `None`
    /// for the other profiles.
    pub(crate) fn lorentzian(&self) -> Option<f64> {
        match self {
            Broadening::Lorentzian(eta) => Some(*eta),
            _ => None,
        }
    }

    /// The narrower of the widths of the broadening: the half width of a
    /// Lorentzian, the standard deviation of a Gaussian and the smaller of
    /// the two of a Voigt profile.
    pub(crate) fn narrowest(&self) -> f64 {
        match self {
            Broadening::Lorentzian(eta) => *eta,
            Broadening::Gaussian(sigma) => *sigma,
            Broadening::Voigt { sigma, gamma } => sigma.min(*gamma),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::toml::Table;

    use fir::math::{gaussian, lorentzian, trapezoid};
    use fir::toml::parse;

    use crate::testing::{entry, number, numbers, tables};

    /// The fixture of SciPy, `tests/fixtures/lineshape.toml`.
    fn lineshape() -> Table {
        parse(include_str!("../../tests/fixtures/lineshape.toml")).expect("lineshape.toml")
    }

    /// A case of the fixture: its Voigt profile, its regular grid and
    /// the values of SciPy on it.
    fn voigt_case(case: &Table) -> (Broadening, Vec<f64>, Vec<f64>) {
        let broadening = Broadening::Voigt {
            sigma: number(entry(case, "sigma")),
            gamma: number(entry(case, "gamma")),
        };
        let start = number(entry(case, "start"));
        let step = number(entry(case, "step"));
        let values = numbers(entry(case, "value"));
        let grid: Vec<f64> = (0..values.len()).map(|k| start + step * k as f64).collect();
        (broadening, grid, values)
    }

    /// The Voigt profile agrees with the profile of SciPy.
    #[test]
    fn the_voigt_profile_agrees_with_scipy() {
        let data = lineshape();
        let cases = tables(entry(&data, "voigt"));
        assert_eq!(cases.len(), 2);
        let mut worst: f64 = 0.0;
        for case in cases {
            let (broadening, grid, values) = voigt_case(case);
            for (x, &expected) in grid.iter().zip(&values) {
                let relative = (broadening.profile(*x) - expected).abs() / expected.abs();
                worst = worst.max(relative);
            }
        }
        assert!(worst <= 1e-4, "the worst relative error {worst:e}");
    }

    /// As `gamma -> 0` the Voigt profile is the Gaussian on a bounded
    /// interval about the centre, as `sigma -> 0` the Lorentzian away
    /// from it.
    #[test]
    fn the_voigt_profile_has_its_limits() {
        let thin = Broadening::Voigt {
            sigma: 1.0,
            gamma: 1e-6,
        };
        let mut worst: f64 = 0.0;
        for step in -300..=300 {
            let x = 0.01 * f64::from(step);
            worst = worst.max((thin.profile(x) - gaussian(x, 0.0, 1.0)).abs());
        }
        assert!(worst <= 1e-4, "against the Gaussian on |x| <= 3: {worst:e}");
        // the exact profile parts from the Gaussian at `x = 3` already
        let data = lineshape();
        let (_, grid, values) = voigt_case(&tables(entry(&data, "voigt"))[0]);
        let k = 220;
        let relative =
            (values[k] - gaussian(grid[k], 0.0, 1.0)).abs() / gaussian(grid[k], 0.0, 1.0);
        assert!(
            (1.2e-5..=1.4e-5).contains(&relative),
            "at x = 3: {relative:e}"
        );

        let narrow = Broadening::Voigt {
            sigma: 1e-3,
            gamma: 1.0,
        };
        let mut worst: f64 = 0.0;
        for step in -80..=80 {
            let x = 0.1 * f64::from(step);
            if x.abs() >= 0.5 {
                let relative =
                    (narrow.profile(x) - lorentzian(x, 0.0, 1.0)).abs() / lorentzian(x, 0.0, 1.0);
                worst = worst.max(relative);
            }
        }
        assert!(
            worst <= 1e-4,
            "against the Lorentzian on 0.5 <= |x| <= 8: {worst:e}"
        );
    }

    /// The Voigt profile is of unit integral: its area over the wide
    /// grid of the fixture and the Lorentzian tail beyond it, and the
    /// area of the reference of SciPy the same way.
    #[test]
    fn the_voigt_profile_is_of_unit_integral() {
        let data = lineshape();
        let cases = tables(entry(&data, "area"));
        assert_eq!(cases.len(), 2);
        for case in cases {
            let (broadening, grid, values) = voigt_case(case);
            let gamma = number(entry(case, "gamma"));
            let step = number(entry(case, "step"));
            let end = grid[grid.len() - 1];
            let tail = 1. - (2. / PI) * (end / gamma).atan();
            let reference = trapezoid(&values, step) + tail;
            assert!((reference - 1.0).abs() <= 1e-9, "SciPy: {reference}");
            let ours: Vec<f64> = grid.iter().map(|&x| broadening.profile(x)).collect();
            let area = trapezoid(&ours, step) + tail;
            assert!((area - 1.0).abs() <= 1e-4, "the profile: {area}");
        }
    }

    /// A width that is not finite and positive is refused for every
    /// profile, the message naming the width and its value; the usable
    /// ones pass.
    #[test]
    fn an_unusable_broadening_is_refused() {
        for (broadening, what) in [
            (Broadening::Lorentzian(0.0), "broadening"),
            (Broadening::Gaussian(f64::NAN), "sigma of the broadening"),
            (
                Broadening::Voigt {
                    sigma: 1.0,
                    gamma: f64::INFINITY,
                },
                "gamma of the broadening",
            ),
        ] {
            let Err(Error::InvalidInput(message)) = broadening.check("xas") else {
                panic!("{broadening:?} is not refused");
            };
            let told = format!("xas: the {what} must be finite and positive, got");
            assert!(message.starts_with(&told), "{message}");
        }
        for broadening in [
            Broadening::Lorentzian(0.1),
            Broadening::Gaussian(0.2),
            Broadening::Voigt {
                sigma: 0.3,
                gamma: 0.4,
            },
        ] {
            broadening.check("xas").expect("usable");
        }
    }

    /// The half width is at hand for a Lorentzian alone; the narrowest
    /// width is the half width of a Lorentzian, the standard deviation of
    /// a Gaussian and the smaller of the two of a Voigt profile.
    #[test]
    fn the_half_width_is_at_hand_for_a_lorentzian_alone_and_the_narrowest_width_follows_the_profile()
     {
        assert_eq!(Broadening::Lorentzian(0.3).lorentzian(), Some(0.3));
        assert_eq!(Broadening::Gaussian(0.3).lorentzian(), None);
        let voigt = Broadening::Voigt {
            sigma: 0.2,
            gamma: 0.4,
        };
        assert_eq!(voigt.lorentzian(), None);

        assert_eq!(Broadening::Lorentzian(0.3).narrowest(), 0.3);
        assert_eq!(Broadening::Gaussian(0.3).narrowest(), 0.3);
        assert_eq!(voigt.narrowest(), 0.2);
        assert_eq!(
            Broadening::Voigt {
                sigma: 0.5,
                gamma: 0.4,
            }
            .narrowest(),
            0.4
        );
    }
}
