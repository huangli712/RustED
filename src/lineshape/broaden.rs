//
// Project : RustED (风荷)
// File    : src/lineshape/broaden.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the line shapes of the spectra, Gaussian, Lorentzian and
//           Voigt, and the width varying with the energy
//

use std::f64::consts::{PI, SQRT_2};

use fir::complex::Complex;

use fir::math::{gaussian, lorentzian};

use crate::error::Error;

use crate::lineshape::faddeeva;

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

/// Refuse an unusable broadening.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a half width or a standard
/// deviation of the line shape that is not finite and positive.
pub(crate) fn check_broadening(caller: &str, broadening: Broadening) -> Result<(), Error> {
    let widths: [(&str, f64); 2] = match broadening {
        Broadening::Lorentzian(eta) => [("broadening", eta), ("", 1.0)],
        Broadening::Gaussian(sigma) => [("sigma of the broadening", sigma), ("", 1.0)],
        Broadening::Voigt { sigma, gamma } => [
            ("sigma of the broadening", sigma),
            ("gamma of the broadening", gamma),
        ],
    };
    for (what, value) in widths {
        if !what.is_empty() && (!value.is_finite() || value <= 0.0) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the {what} must be finite and positive, got {value}"
            )));
        }
    }
    Ok(())
}

/// The width of the lines of the spectra of the X-ray spectroscopy, `L`
/// the line shape of the broadening of the options.
#[derive(Clone, Debug)]
pub enum LineWidth {
    /// Every line takes the width of `L`.
    Constant,

    /// The lines are Lorentzian, of the half width interpolated
    /// linearly between the `(energy, half width)` of the table at the
    /// position of the line and held at the ends of the table; `L` is
    /// then the Lorentzian alone.
    Table(Vec<(f64, f64)>),
}

impl LineWidth {
    /// The line shape of the line at the `position`. The width is
    /// usable: `check` accepted it with the `broadening`, as every
    /// spectrum does before its lines are drawn.
    pub(crate) fn at(&self, broadening: Broadening, position: f64) -> Broadening {
        match self {
            LineWidth::Constant => broadening,
            LineWidth::Table(table) => Broadening::Lorentzian(half_width(table, position)),
        }
    }

    /// The width is usable: a table is not empty, holds finite energies
    /// in strict ascent and finite positive half widths, and goes with
    /// the Lorentzian alone.
    pub(crate) fn check(&self, broadening: Broadening) -> Result<(), Error> {
        let LineWidth::Table(table) = self else {
            return Ok(());
        };
        let refuse = |what: &str| Error::InvalidInput(format!("the table of the widths {what}"));
        if !matches!(broadening, Broadening::Lorentzian(_)) {
            return Err(refuse("goes with the Lorentzian broadening alone"));
        }
        if table.is_empty() {
            return Err(refuse("is empty"));
        }
        if table
            .iter()
            .any(|&(energy, half)| !energy.is_finite() || !half.is_finite() || half <= 0.0)
        {
            return Err(refuse(
                "holds an energy that is not finite or a half width not finite and positive",
            ));
        }
        if table.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(refuse("holds energies that do not ascend strictly"));
        }
        Ok(())
    }
}

/// The half width of the `table` at the `energy`: linear between its
/// points, held at its ends. The table is not empty and ascends.
fn half_width(table: &[(f64, f64)], energy: f64) -> f64 {
    if energy <= table[0].0 {
        return table[0].1;
    }
    let last = table.len() - 1;
    if energy >= table[last].0 {
        return table[last].1;
    }
    let next = table
        .iter()
        .position(|&(point, _)| point >= energy)
        .unwrap_or(last);
    let (previous, following) = (table[next - 1], table[next]);
    let share = (energy - previous.0) / (following.0 - previous.0);
    previous.1 + share * (following.1 - previous.1)
}

/// The line shape at `x`, of unit integral.
pub(crate) fn line(broadening: Broadening, x: f64) -> f64 {
    match broadening {
        Broadening::Lorentzian(eta) => lorentzian(x, 0.0, eta),
        Broadening::Gaussian(sigma) => gaussian(x, 0.0, sigma),
        Broadening::Voigt { sigma, gamma } => {
            let scale = sigma * SQRT_2;
            faddeeva(Complex::new(x / scale, gamma / scale)).re / (sigma * (2.0 * PI).sqrt())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::{lorentzian, trapezoid};

    use crate::testing::{entry, number, numbers, tables};

    use std::f64::consts::PI;

    use fir::toml::{Table, parse};

    /// The fixture of SciPy, `tests/fixtures/lineshape.toml`.
    fn lineshape() -> Table {
        parse(include_str!("../../tests/fixtures/lineshape.toml")).expect("lineshape.toml")
    }

    /// The Gaussian of unit integral.
    fn gaussian(x: f64, sigma: f64) -> f64 {
        (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
    }

    /// A case of the fixture: its Voigt profile, its regular grid and
    /// the values of SciPy on it.
    fn profile(case: &Table) -> (Broadening, Vec<f64>, Vec<f64>) {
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
            let (broadening, grid, values) = profile(case);
            for (x, &expected) in grid.iter().zip(&values) {
                let relative = (line(broadening, *x) - expected).abs() / expected.abs();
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
            worst = worst.max((line(thin, x) - gaussian(x, 1.0)).abs());
        }
        assert!(worst <= 1e-4, "against the Gaussian on |x| <= 3: {worst:e}");
        // the exact profile parts from the Gaussian at `x = 3` already
        let data = lineshape();
        let (_, grid, values) = profile(&tables(entry(&data, "voigt"))[0]);
        let k = 220;
        let relative = (values[k] - gaussian(grid[k], 1.0)).abs() / gaussian(grid[k], 1.0);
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
                    (line(narrow, x) - lorentzian(x, 0.0, 1.0)).abs() / lorentzian(x, 0.0, 1.0);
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
            let (broadening, grid, values) = profile(case);
            let gamma = number(entry(case, "gamma"));
            let step = number(entry(case, "step"));
            let end = grid[grid.len() - 1];
            let tail = 1. - (2. / PI) * (end / gamma).atan();
            let reference = trapezoid(&values, step) + tail;
            assert!((reference - 1.0).abs() <= 1e-9, "SciPy: {reference}");
            let ours: Vec<f64> = grid.iter().map(|&x| line(broadening, x)).collect();
            let area = trapezoid(&ours, step) + tail;
            assert!((area - 1.0).abs() <= 1e-4, "the profile: {area}");
        }
    }

    /// The table of the widths gives the Lorentzian of the half width
    /// interpolated linearly at the position of the line and held at the
    /// ends of the table; the constant width leaves the broadening.
    #[test]
    fn the_table_of_the_widths_interpolates() {
        let broadening = Broadening::Gaussian(0.3);
        assert!(matches!(
            LineWidth::Constant.at(broadening, 7.0),
            Broadening::Gaussian(0.3)
        ));
        assert!(
            LineWidth::Constant
                .check(Broadening::Voigt {
                    sigma: 1.0,
                    gamma: 0.1
                })
                .is_ok()
        );

        let table = LineWidth::Table(vec![(0.0, 0.1), (4.0, 0.5), (6.0, 0.5)]);
        for (position, half) in [
            (-3.0, 0.1),
            (0.0, 0.1),
            (1.0, 0.2),
            (2.0, 0.3),
            (4.0, 0.5),
            (5.0, 0.5),
            (9.0, 0.5),
        ] {
            let Broadening::Lorentzian(eta) = table.at(Broadening::Lorentzian(0.3), position)
            else {
                panic!("at {position}: the table does not give a Lorentzian");
            };
            assert!(
                (eta - half).abs() <= 1e-15,
                "at {position}: {eta} against {half}"
            );
        }
    }

    /// A table that is empty, out of order, of a half width that is not
    /// finite and positive, or that goes with another profile than the
    /// Lorentzian is refused.
    #[test]
    fn a_bad_table_of_the_widths_is_refused() {
        let table = |entries: &[(f64, f64)]| LineWidth::Table(entries.to_vec());
        for width in [
            table(&[]),
            table(&[(1.0, 0.1), (0.0, 0.2)]),
            table(&[(0.0, 0.1), (0.0, 0.2)]),
            table(&[(0.0, 0.0)]),
            table(&[(0.0, -0.1)]),
            table(&[(f64::NAN, 0.1)]),
            table(&[(0.0, f64::INFINITY)]),
        ] {
            assert!(
                matches!(
                    width.check(Broadening::Lorentzian(0.3)),
                    Err(Error::InvalidInput(_))
                ),
                "{width:?}"
            );
        }
        for broadening in [
            Broadening::Gaussian(0.3),
            Broadening::Voigt {
                sigma: 1.0,
                gamma: 0.1,
            },
        ] {
            assert!(matches!(
                table(&[(0.0, 0.1)]).check(broadening),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
