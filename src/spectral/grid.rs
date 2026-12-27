//
// Project : RustED (风荷)
// File    : src/spectral/grid.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : validation of frequency and inverse-temperature grids for spectral calculations
//

use std::f64::consts::PI;

use fir::math::iomega;

use crate::error::Error;

/// The imaginary-frequency axis needs a strictly positive inverse
/// temperature, unlike the thermal state itself.
pub(crate) struct Matsubara {
    beta: f64,
}

impl Matsubara {
    /// Keep the index range of the two-point transform for both statistics.
    const MAX_INDEX: i64 = 1 << 52;

    pub(crate) fn new(beta: f64) -> Result<Self, Error> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "Matsubara: beta must be finite and positive, got {beta}"
            )));
        }
        Ok(Self { beta })
    }

    /// `(2 n + 1) pi / beta`. At the positive endpoint `2 n + 1` alone
    /// rounds to `2 n`; fuse the addition of the half step instead.
    pub(crate) fn fermionic(&self, n: i64) -> Result<f64, Error> {
        let omega = if n == Self::MAX_INDEX {
            (2.0 * n as f64).mul_add(PI, PI) / self.beta
        } else {
            iomega(self.beta, n)
        };
        self.checked(n, omega)
    }

    /// `2 n pi / beta`, including the static frequency at `n = 0`.
    pub(crate) fn bosonic(&self, n: i64) -> Result<f64, Error> {
        self.checked(n, 2.0 * n as f64 * PI / self.beta)
    }

    fn checked(&self, n: i64, omega: f64) -> Result<f64, Error> {
        if !(-Self::MAX_INDEX..=Self::MAX_INDEX).contains(&n) {
            return Err(Error::InvalidInput(format!(
                "Matsubara: the index {n} is out of range"
            )));
        }
        if !omega.is_finite() {
            return Err(Error::InvalidInput(format!(
                "Matsubara: the frequency at index {n} overflows for beta {}",
                self.beta
            )));
        }
        Ok(omega)
    }
}

/// Refuse unusable frequencies.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite.
pub(crate) fn check_frequency(caller: &str, omega: &[f64]) -> Result<(), Error> {
    if omega.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one frequency is needed"
        )));
    }
    check_finite_frequencies(caller, omega)
}

/// Check the real axis without requiring any points.
pub(crate) fn check_finite_frequencies(caller: &str, omega: &[f64]) -> Result<(), Error> {
    if omega.iter().any(|omega| !omega.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the frequencies must be finite"
        )));
    }
    Ok(())
}

/// A retarded grid lies strictly above the real axis and may be empty.
pub(crate) fn check_retarded_grid(caller: &str, omega: &[f64], eta: f64) -> Result<(), Error> {
    if !eta.is_finite() || eta <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: eta must be finite and positive, got {eta}"
        )));
    }
    check_finite_frequencies(caller, omega)
}

/// Reject unusable inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an inverse temperature that is not
/// usable.
pub(crate) fn check_betas(caller: &str, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one inverse temperature is needed"
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the inverse temperatures must be finite and non-negative"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matsubara_axis_preserves_statistics_and_checks_bounds() {
        for beta in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(matches!(Matsubara::new(beta), Err(Error::InvalidInput(_))));
        }
        let axis = Matsubara::new(1.0).expect("axis");
        for n in [-11, -1, 0, 1, 10] {
            assert_eq!(axis.fermionic(n).expect("fermion"), (2 * n + 1) as f64 * PI);
            assert_eq!(axis.bosonic(n).expect("boson"), (2 * n) as f64 * PI);
        }
        let last = 1 << 52;
        assert!(axis.fermionic(last).expect("fermion") > axis.bosonic(last).expect("boson"));
        for n in [i64::MIN, -last - 1, last + 1, i64::MAX] {
            assert!(matches!(axis.fermionic(n), Err(Error::InvalidInput(_))));
            assert!(matches!(axis.bosonic(n), Err(Error::InvalidInput(_))));
        }
        let hot = Matsubara::new(f64::MIN_POSITIVE).expect("axis");
        assert_eq!(hot.bosonic(0).expect("static"), 0.0);
        assert!(hot.fermionic(0).expect("lowest").is_finite());
        assert!(matches!(hot.fermionic(1), Err(Error::InvalidInput(_))));
        assert!(matches!(hot.bosonic(1), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn empty_axes_depend_on_the_observable() {
        assert!(check_frequency("test", &[]).is_err());
        assert!(check_retarded_grid("test", &[], 0.1).is_ok());
        assert!(check_retarded_grid("test", &[], 0.0).is_err());
        assert!(check_betas("test", &[0.0]).is_ok());
    }
}
