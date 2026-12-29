//
// Project : RustED (风荷)
// File    : src/xray/width.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the half width of the X-ray lines varying with the energy
//

use crate::error::Error;
use crate::lineshape::Broadening;

/// How the X-ray spectrum uses its broadening. A table of `(energy,
/// half width)` pairs is interpolated linearly and held at the ends.
/// Tables require a Lorentzian; the sampling rules are not interchangeable.
#[derive(Clone, Debug)]
pub enum LineWidth {
    /// Use the width of the broadening throughout the spectrum.
    Constant,

    /// Broaden each line at its own position: the photon energy in `xas`
    /// and `xas_vibronic`, or the energy loss in RIXS.
    AtLinePosition(Vec<(f64, f64)>),

    /// Set the imaginary shift of the `xas_lanczos` resolvent at each
    /// observed photon energy. This need not preserve the area of a line.
    AtObservationFrequency(Vec<(f64, f64)>),
}

impl LineWidth {
    /// Interpolate at the energy of the sampling rule checked by the caller.
    pub(crate) fn at(&self, broadening: Broadening, energy: f64) -> Broadening {
        match self {
            Self::Constant => broadening,
            Self::AtLinePosition(table) | Self::AtObservationFrequency(table) => {
                Broadening::Lorentzian(half_width(table, energy))
            }
        }
    }

    /// A line sum samples a table only at the position of each line.
    pub(crate) fn check_lines(&self, broadening: Broadening) -> Result<(), Error> {
        match self {
            Self::Constant => Ok(()),
            Self::AtLinePosition(table) => check_table(table, broadening),
            Self::AtObservationFrequency(_) => Err(Error::InvalidInput(
                "a sum of lines requires widths at line positions, not observation frequencies"
                    .to_owned(),
            )),
        }
    }

    /// A resolvent samples a table only at the observation frequencies.
    pub(crate) fn check_shifts(&self, broadening: Broadening) -> Result<(), Error> {
        match self {
            Self::Constant => Ok(()),
            Self::AtObservationFrequency(table) => check_table(table, broadening),
            Self::AtLinePosition(_) => Err(Error::InvalidInput(
                "a resolvent requires shifts at observation frequencies, not line positions"
                    .to_owned(),
            )),
        }
    }
}

/// A table is nonempty, with finite energies in strict ascent and finite
/// positive half widths. It goes with the Lorentzian alone.
fn check_table(table: &[(f64, f64)], broadening: Broadening) -> Result<(), Error> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
                .check_lines(Broadening::Voigt {
                    sigma: 1.0,
                    gamma: 0.1
                })
                .is_ok()
        );

        let table = LineWidth::AtLinePosition(vec![(0.0, 0.1), (4.0, 0.5), (6.0, 0.5)]);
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
        let lorentzian = Broadening::Lorentzian(0.3);
        for table in [
            vec![],
            vec![(1.0, 0.1), (0.0, 0.2)],
            vec![(0.0, 0.1), (0.0, 0.2)],
            vec![(0.0, 0.0)],
            vec![(0.0, -0.1)],
            vec![(f64::NAN, 0.1)],
            vec![(0.0, f64::INFINITY)],
        ] {
            let width = LineWidth::AtLinePosition(table.clone());
            let shift = LineWidth::AtObservationFrequency(table);
            assert!(
                matches!(width.check_lines(lorentzian), Err(Error::InvalidInput(_))),
                "{width:?}"
            );
            assert!(
                matches!(shift.check_shifts(lorentzian), Err(Error::InvalidInput(_))),
                "{shift:?}"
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
                LineWidth::AtLinePosition(vec![(0.0, 0.1)]).check_lines(broadening),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                LineWidth::AtObservationFrequency(vec![(0.0, 0.1)]).check_shifts(broadening),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
