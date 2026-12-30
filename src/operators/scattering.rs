//
// Project : RustED (风荷)
// File    : src/operators/scattering.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operators of the dynamical structure factors: the
//           spin and the density at a wave number
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::operators::{Elem, Expr, Term};

use crate::hilbert::check_distinct;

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
/// per site, for a site outside `space`, that is not a spin site or that
/// is named twice, and for a position or a `q` that is not finite.
pub fn spin_scattering(
    space: &Space,
    sites: &[FactorId],
    positions: &[f64],
    q: f64,
    component: SpinComponent,
) -> Result<Expr, Error> {
    const CALLER: &str = "spin_scattering";
    check_scattering(CALLER, sites.len(), positions, q)?;
    check_factors(
        space,
        CALLER,
        sites,
        |factor| matches!(factor, Factor::Spin { .. }),
        "a spin site",
    )?;
    Ok(Expr::from_terms(polar_terms(
        sites,
        positions,
        q,
        |site| match component {
            SpinComponent::Z => Elem::Sz(site),
            SpinComponent::Plus => Elem::Splus(site),
        },
    )))
}

/// The operator `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} n_j` of the
/// dynamical structure factor over the fermionic `modes` at the
/// positions `x_j`, `n_j` their number operators: `S(q, omega)` is the
/// correlation function `dynamics_*` gives for it.
///
/// # Errors
/// Returns `Error::InvalidInput` without a mode or without one position
/// per mode, for a mode outside `space`, that is not a fermionic one or
/// that is named twice, and for a position or a `q` that is not finite.
pub fn density_scattering(
    space: &Space,
    modes: &[FactorId],
    positions: &[f64],
    q: f64,
) -> Result<Expr, Error> {
    const CALLER: &str = "density_scattering";
    check_scattering(CALLER, modes.len(), positions, q)?;
    check_factors(
        space,
        CALLER,
        modes,
        |factor| matches!(factor, Factor::Fermion { .. }),
        "a fermionic mode",
    )?;
    Ok(Expr::from_terms(polar_terms(
        modes,
        positions,
        q,
        Elem::Number,
    )))
}

/// Check the lengths and the finiteness of a scattering operator.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a length or a factor of the scattering
/// operator that is not usable.
fn check_scattering(caller: &str, factors: usize, positions: &[f64], q: f64) -> Result<(), Error> {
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
    Ok(())
}

/// Require the `factors` to lie in the `space`, to be of the kind `is`
/// names, `what` in the message of a refusal, and to be distinct.
///
/// # Errors
///
/// Returns `Error::InvalidInput` otherwise, the message starting with
/// `caller`.
fn check_factors(
    space: &Space,
    caller: &str,
    factors: &[FactorId],
    is: fn(&Factor) -> bool,
    what: &str,
) -> Result<(), Error> {
    for &id in factors {
        if id.index() >= space.n_factors() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the factor {id:?} is outside the space, which has {}",
                space.n_factors()
            )));
        }
        if !is(space.factor(id)) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the factor {id:?} is not {what}"
            )));
        }
    }
    check_distinct(factors, caller)
}

/// The terms of `(1 / sqrt(L)) sum_j e^{i q x_j} O_j`, one per factor,
/// `elem` being the operator `O_j` of the factor.
fn polar_terms(
    factors: &[FactorId],
    positions: &[f64],
    q: f64,
    elem: impl Fn(FactorId) -> Elem,
) -> Vec<Term> {
    let scale = 1.0 / (factors.len() as f64).sqrt();
    factors
        .iter()
        .zip(positions)
        .map(|(&id, &x)| Term::new(Complex::from_polar(scale, q * x), vec![elem(id)]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::linalg::DenseMat;

    use crate::dense::MatrixExt;
    use crate::hilbert::Sector;

    use crate::operators::{constant, spin_sz};
    use crate::testing::{chain, matrices_close, spinless};

    /// `O_q` holds one term per factor, `e^{i q x_j} O_j / sqrt(L)` with
    /// the operator of the component or the density, and the dagger of
    /// `S^+_q` is `S^-_{-q}`.
    #[test]
    fn the_terms_are_one_per_factor() {
        let model = chain(4, 0.0, false);
        let space = &model.space;
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0];
        let q = 2.0 * PI / 3.0;
        let scale = 0.5;
        for (component, elem) in [
            (SpinComponent::Z, Elem::Sz as fn(FactorId) -> Elem),
            (SpinComponent::Plus, Elem::Splus),
        ] {
            let op = spin_scattering(space, &sites, &positions, q, component).expect("operator");
            assert_eq!(op.n_terms(), 4);
            for (k, term) in op.terms().iter().enumerate() {
                assert_eq!(term.ops, [elem(sites[k])]);
                assert_eq!(
                    term.coef.at(0.0),
                    Complex::from_polar(scale, q * positions[k])
                );
            }
        }
        let plus = spin_scattering(space, &sites, &positions, q, SpinComponent::Plus)
            .expect("operator")
            .dagger();
        assert_eq!(plus.n_terms(), 4);
        for (k, term) in plus.terms().iter().enumerate() {
            assert_eq!(term.ops, [Elem::Sminus(sites[k])]);
            assert_eq!(
                term.coef.at(0.0),
                Complex::from_polar(scale, -q * positions[k])
            );
        }

        // the density on the ring of six spinless fermions
        let (free, _, _, _) = spinless(6, -1.0);
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let density = density_scattering(&free, &modes, &positions, q).expect("operator");
        assert_eq!(density.n_terms(), 6);
        for (k, term) in density.terms().iter().enumerate() {
            assert_eq!(term.ops, [Elem::Number(modes[k])]);
            assert_eq!(
                term.coef.at(0.0),
                Complex::from_polar(1.0 / 6.0f64.sqrt(), q * positions[k])
            );
        }
    }

    /// `sum_q O_q^dag O_q = sum_j O_j^2` over the wave numbers of the
    /// ring: the phases cancel for every pair of distinct factors, which
    /// fixes the normalization `1 / sqrt(L)`. On the ring of four
    /// spin-1/2 sites `sum_j (S^z_j)^2 = L / 4` and
    /// `sum_j S^-_j S^+_j = L / 2 - sum_j S^z_j`; on the ring of six
    /// spinless fermions `sum_j n_j^2 = sum_j n_j`.
    #[test]
    fn the_phases_cancel_over_the_wave_numbers() {
        let model = chain(4, 0.0, false);
        let space = &model.space;
        let sector = Sector::new(space, &[]).expect("sector");
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0];
        let dense = |expr: &Expr| expr.assemble(space, &sector, &sector, 0.0).expect("block");
        let sz = |q: f64| {
            dense(
                &spin_scattering(space, &sites, &positions, q, SpinComponent::Z).expect("operator"),
            )
        };
        let mut sz_total = DenseMat::zeros(sector.len());
        for k in 0..4 {
            let block = sz(2.0 * PI * k as f64 / 4.0);
            sz_total = sz_total.add(&block.adjoint().matmul(&block));
        }
        assert!(
            matrices_close(&sz_total, &DenseMat::identity(sector.len()), 1e-13),
            "sum_q S^z_q S^z_q is not L / 4"
        );

        let plus = |q: f64| {
            dense(
                &spin_scattering(space, &sites, &positions, q, SpinComponent::Plus)
                    .expect("operator"),
            )
        };
        let mut flip_total = DenseMat::zeros(sector.len());
        for k in 0..4 {
            let block = plus(2.0 * PI * k as f64 / 4.0);
            flip_total = flip_total.add(&block.adjoint().matmul(&block));
        }
        let expected = dense(
            &(constant(Complex::from(2.0))
                - sites
                    .iter()
                    .fold(Expr::from_terms(Vec::new()), |sum, &site| {
                        sum + spin_sz(site)
                    })),
        );
        assert!(
            matrices_close(&flip_total, &expected, 1e-13),
            "sum_q S^+dag S^+ is not L / 2 - sum_j S^z_j"
        );

        let (free, _, _, _) = spinless(6, -1.0);
        let sector = Sector::new(&free, &[]).expect("sector");
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut density_total = DenseMat::zeros(sector.len());
        for k in 0..6 {
            let block = density_scattering(&free, &modes, &positions, 2.0 * PI * k as f64 / 6.0)
                .expect("operator")
                .assemble(&free, &sector, &sector, 0.0)
                .expect("block");
            density_total = density_total.add(&block.adjoint().matmul(&block));
        }
        let number = modes
            .iter()
            .fold(Expr::from_terms(Vec::new()), |sum, &mode| {
                sum + Expr::new(Complex::ONE, vec![Elem::Number(mode)])
            });
        let expected = number
            .assemble(&free, &sector, &sector, 0.0)
            .expect("block");
        assert!(
            matrices_close(&density_total, &expected, 1e-13),
            "sum_q n_q n_q is not sum_j n_j"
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
                &[FactorId::new(4)],
                &[0.0],
                0.0,
                SpinComponent::Z
            )),
            "spin_scattering: the factor FactorId(4) is outside the space, which has 4"
        );
        let twice = [sites[0], sites[1], sites[0], sites[2]];
        assert_eq!(
            message(spin_scattering(
                spin,
                &twice,
                &[0.0; 4],
                0.0,
                SpinComponent::Z
            )),
            "spin_scattering: the factor FactorId(0) is named twice"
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
        assert_eq!(
            message(density_scattering(&space, &[FactorId::new(6)], &[0.0], 0.0)),
            "density_scattering: the factor FactorId(6) is outside the space, which has 6"
        );
    }
}
