//
// Project : RustED (风荷)
// File    : src/correlation/scattering.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operators of the dynamical structure factors: the
//           spin and the density at a wave number
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::operators::{Elem, Expr, Term};

/// The component of the spin in the operator of the dynamical structure
/// factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinComponent {
    /// `S^z_j`.
    Z,

    /// `S^+_j`.
    Plus,
}

/// The operator `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} O_j` of the
/// dynamical structure factor
/// `S_A(omega) = sum_n p_n sum_m |<m|A|n>|^2 delta(omega - (E_m - E_n))`
/// over the spin `sites` at the positions `x_j`, `O_j` being `S^z_j` or
/// `S^+_j`: `S(q, omega)` is the correlation function `dynamics_*` gives
/// for it. With `S^z_j` the integral of the spectrum is a third of the
/// static structure factor of `spin_structure_factor`,
/// `S(q) = (1 / N) sum_{ij} e^{iq (r_i - r_j)} <S_i . S_j>`, on a state
/// invariant under the rotations of the spin.
///
/// # Errors
/// Returns `Error::InvalidInput` without a site or without one position
/// per site, for a site that is not a spin site, and for a position or a
/// `q` that is not finite.
pub fn spin_scattering(
    space: &Space,
    sites: &[FactorId],
    positions: &[f64],
    q: f64,
    component: SpinComponent,
) -> Result<Expr, Error> {
    const CALLER: &str = "spin_scattering";
    let count = check_scattering(CALLER, sites.len(), positions, q)?;
    for &site in sites {
        if !matches!(space.factor(site), Factor::Spin { .. }) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the factor {site:?} is not a spin site"
            )));
        }
    }
    let scale = 1.0 / (count as f64).sqrt();
    Ok(Expr::from_terms(
        sites
            .iter()
            .zip(positions)
            .map(|(&site, &x)| {
                let elem = match component {
                    SpinComponent::Z => Elem::Sz(site),
                    SpinComponent::Plus => Elem::Splus(site),
                };
                Term::new(Complex::from_polar(scale, q * x), vec![elem])
            })
            .collect(),
    ))
}

/// The operator `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} n_j` of the
/// dynamical structure factor over the fermionic `modes` at the
/// positions `x_j`, `n_j` their number operators: `S(q, omega)` is the
/// correlation function `dynamics_*` gives for it.
///
/// # Errors
/// Returns `Error::InvalidInput` without a mode or without one position
/// per mode, for a mode that is not a fermionic one, and for a position
/// or a `q` that is not finite.
pub fn density_scattering(
    space: &Space,
    modes: &[FactorId],
    positions: &[f64],
    q: f64,
) -> Result<Expr, Error> {
    const CALLER: &str = "density_scattering";
    let count = check_scattering(CALLER, modes.len(), positions, q)?;
    for &mode in modes {
        if !matches!(space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the factor {mode:?} is not a fermionic mode"
            )));
        }
    }
    let scale = 1.0 / (count as f64).sqrt();
    Ok(Expr::from_terms(
        modes
            .iter()
            .zip(positions)
            .map(|(&mode, &x)| {
                Term::new(Complex::from_polar(scale, q * x), vec![Elem::Number(mode)])
            })
            .collect(),
    ))
}

/// Check the lengths and the finiteness of a scattering operator, and
/// give its number of factors.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a length or a factor of the scattering
/// operator that is not usable.
fn check_scattering(
    caller: &str,
    factors: usize,
    positions: &[f64],
    q: f64,
) -> Result<usize, Error> {
    if factors == 0 || factors != positions.len() {
        return Err(Error::InvalidInput(format!(
            "{caller}: one position per factor, got {} for {factors}",
            positions.len()
        )));
    }
    if !q.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: q must be finite, got {q}"
        )));
    }
    if positions.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the positions must be finite"
        )));
    }
    Ok(factors)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::linalg::DenseMat;

    use fir::testing::is_close_complex;

    use crate::hilbert::Sector;

    use crate::testing::{chain, spinless};

    /// `sum_j e^{i q x_j} O_j / sqrt(L)` densely on the `sector`.
    fn told(
        space: &Space,
        sector: &Sector,
        modes: &[FactorId],
        positions: &[f64],
        q: f64,
        elem: fn(FactorId) -> Elem,
    ) -> DenseMat {
        let scale = 1.0 / (modes.len() as f64).sqrt();
        Expr::from_terms(
            modes
                .iter()
                .zip(positions)
                .map(|(&mode, &x)| Term::new(Complex::from_polar(scale, q * x), vec![elem(mode)]))
                .collect(),
        )
        .assemble(space, sector, sector, 0.0)
        .expect("assemble")
    }

    /// Two dense blocks are the same, within `1e-14`.
    fn same(found: &DenseMat, expected: &DenseMat, what: &str) {
        assert_eq!(
            (found.nrows(), found.ncols()),
            (expected.nrows(), expected.ncols()),
            "{what}"
        );
        for m in 0..found.nrows() {
            for n in 0..found.ncols() {
                assert!(
                    is_close_complex(found.get(m, n), expected.get(m, n), 1e-14, 0.0),
                    "{what} at ({m}, {n}): {} against {}",
                    found.get(m, n),
                    expected.get(m, n)
                );
            }
        }
    }

    /// The operators of the structure factor are written as told:
    /// `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} O_j` for `S^z_j`, `S^+_j`
    /// and the density `n_j`, and the dagger of `S^+_q` is `S^-_{-q}`.
    #[test]
    fn the_operators_of_the_structure_factor_are_written_as_told() {
        let model = chain(4, 0.0, false);
        let space = &model.space;
        let sector = Sector::new(space, &[]).expect("sector");
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0];
        let q = 2.0 * PI / 3.0;
        let dense = |found: Result<Expr, Error>| -> DenseMat {
            found
                .expect("operator")
                .assemble(space, &sector, &sector, 0.0)
                .expect("assemble")
        };
        same(
            &dense(spin_scattering(
                space,
                &sites,
                &positions,
                q,
                SpinComponent::Z,
            )),
            &told(space, &sector, &sites, &positions, q, Elem::Sz),
            "S^z_q",
        );
        same(
            &dense(spin_scattering(
                space,
                &sites,
                &positions,
                q,
                SpinComponent::Plus,
            )),
            &told(space, &sector, &sites, &positions, q, Elem::Splus),
            "S^+_q",
        );
        let plus =
            spin_scattering(space, &sites, &positions, q, SpinComponent::Plus).expect("operator");
        same(
            &dense(Ok(plus.dagger())),
            &told(space, &sector, &sites, &positions, -q, Elem::Sminus),
            "the dagger of S^+_q",
        );

        // the density on the ring of six spinless fermions
        let (free, _, _, _) = spinless(6, -1.0);
        let sector = Sector::new(&free, &[]).expect("sector");
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        same(
            &density_scattering(&free, &modes, &positions, q)
                .expect("operator")
                .assemble(&free, &sector, &sector, 0.0)
                .expect("assemble"),
            &told(&free, &sector, &modes, &positions, q, Elem::Number),
            "n_q",
        );
    }

    /// What cannot be taken is refused, with the name of the function
    /// first in the message.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, _, _, _) = spinless(6, -1.0);
        // the operators of the structure factor
        let model = chain(4, 0.0, false);
        let spin = &model.space;
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let message = |found: Result<Expr, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            Err(other) => panic!("{other:?}, wanted a refusal"),
            Ok(_) => panic!("taken, wanted a refusal"),
        };
        assert_eq!(
            message(spin_scattering(spin, &[], &[], 0.0, SpinComponent::Z)),
            "spin_scattering: one position per factor, got 0 for 0"
        );
        assert_eq!(
            message(spin_scattering(spin, &sites, &[0.0], 0.0, SpinComponent::Z)),
            "spin_scattering: one position per factor, got 1 for 4"
        );
        let not_spin = message(spin_scattering(
            &space,
            &[FactorId::new(0)],
            &[0.0],
            0.0,
            SpinComponent::Z,
        ));
        assert!(
            not_spin.starts_with("spin_scattering: the factor ")
                && not_spin.ends_with(" is not a spin site"),
            "{not_spin}"
        );
        assert_eq!(
            message(spin_scattering(
                spin,
                &sites,
                &[0.0; 4],
                f64::NAN,
                SpinComponent::Plus
            )),
            "spin_scattering: q must be finite, got NaN"
        );
        assert_eq!(
            message(spin_scattering(
                spin,
                &sites,
                &[0.0, f64::NAN, 0.0, 0.0],
                0.0,
                SpinComponent::Z
            )),
            "spin_scattering: the positions must be finite"
        );
        assert_eq!(
            message(density_scattering(&space, &[], &[], 0.0)),
            "density_scattering: one position per factor, got 0 for 0"
        );
        let not_mode = message(density_scattering(spin, &sites, &[0.0; 4], 0.0));
        assert!(
            not_mode.starts_with("density_scattering: the factor ")
                && not_mode.ends_with(" is not a fermionic mode"),
            "{not_mode}"
        );
    }
}
