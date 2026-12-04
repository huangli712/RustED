//
// Project : RustED (风荷)
// File    : src/spectrum/spin_obs.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spin operators as expressions and their thermal
//           correlation functions and static structure factor
//

use crate::basis::{Factor, FactorId, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::spectrum::ThermalState;

use crate::ops::constant;

/// The correlations of two spin sites: `<S_i^z S_j^z>`,
/// `<S_i^+ S_j^->` and `<S_i . S_j>`.
#[derive(Clone, Copy, Debug)]
pub struct SpinCorrelation {
    /// `<S_i^z S_j^z>`.
    pub szsz: f64,

    /// `<S_i^+ S_j^->`.
    pub flip: Complex,

    /// `<S_i . S_j>`, the exchange of the two sites.
    pub dot: f64,
}

/// The `S^z` operator of the spin `site`.
pub fn spin_sz(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sz(site)])
}

/// The raising operator `S^+` of the spin `site`.
pub fn spin_splus(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Splus(site)])
}

/// The lowering operator `S^-` of the spin `site`.
pub fn spin_sminus(site: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sminus(site)])
}

/// The exchange `S_i . S_j` of two distinct spin sites `i` and `j`,
/// `S_i^z S_j^z + (S_i^+ S_j^- + S_i^- S_j^+) / 2`.
pub fn spin_dot(i: FactorId, j: FactorId) -> Expr {
    let half = Complex::from(0.5);
    Expr::new(Complex::ONE, vec![Elem::Sz(i), Elem::Sz(j)])
        + Expr::new(half, vec![Elem::Splus(i), Elem::Sminus(j)])
        + Expr::new(half, vec![Elem::Sminus(i), Elem::Splus(j)])
}

/// Twice the spin of the `site` of the `space`, which must be a spin
/// site.
fn spin_of(space: &Space, site: FactorId) -> Result<usize, Error> {
    match space.factor(site) {
        Factor::Spin { s2, .. } => Ok(*s2),
        _ => Err(Error::InvalidInput(format!(
            "spin_obs: the factor {site:?} is not a spin site"
        ))),
    }
}

/// The square of the total spin of the `sites` of the `space`,
/// `sum_i s_i (s_i + 1) + 2 sum_{i < j} S_i . S_j`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a site that is not a spin site.
pub fn spin_total_squared(space: &Space, sites: &[FactorId]) -> Result<Expr, Error> {
    let mut isotropic = 0.0;
    for &site in sites {
        let s = spin_of(space, site)? as f64 / 2.0;
        isotropic += s * (s + 1.0);
    }
    let mut expr = constant(Complex::from(isotropic));
    for (a, &i) in sites.iter().enumerate() {
        for &j in &sites[a + 1..] {
            expr = expr + spin_dot(i, j).scale(Complex::from(2.0));
        }
    }
    Ok(expr)
}

/// The magnetization `<S_i^z>` of the spin `site`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a site that is not a spin site,
/// and the errors of the expectation value.
pub fn spin_magnetization(thermal: &ThermalState, site: FactorId) -> Result<f64, Error> {
    spin_of(&thermal.diagonalized().space, site)?;
    Ok(thermal.expectation(&spin_sz(site))?.re)
}

/// The correlations of two distinct spin sites `i` and `j`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a site that is not a spin site and
/// for two equal sites, and the errors of the expectation values.
pub fn spin_correlation(
    thermal: &ThermalState,
    i: FactorId,
    j: FactorId,
) -> Result<SpinCorrelation, Error> {
    let space = &thermal.diagonalized().space;
    spin_of(space, i)?;
    spin_of(space, j)?;
    if i == j {
        return Err(Error::InvalidInput(
            "spin_correlation: the two sites must be distinct".to_owned(),
        ));
    }
    let szsz = thermal
        .expectation(&Expr::new(Complex::ONE, vec![Elem::Sz(i), Elem::Sz(j)]))?
        .re;
    let flip = thermal.expectation(&Expr::new(
        Complex::ONE,
        vec![Elem::Splus(i), Elem::Sminus(j)],
    ))?;
    Ok(SpinCorrelation {
        szsz,
        flip,
        dot: szsz + flip.re,
    })
}

/// The static structure factor of the spin `sites` at the positions
/// `r_i` of a chain,
/// `S(q) = (1 / N) sum_{ij} e^{iq (r_i - r_j)} <S_i . S_j>`.
///
/// # Errors
/// Returns `Error::InvalidInput` without a site or without one position
/// per site and for a site that is not a spin site, and the errors of
/// the correlations.
pub fn spin_structure_factor(
    thermal: &ThermalState,
    sites: &[FactorId],
    positions: &[f64],
    q: f64,
) -> Result<f64, Error> {
    let space = &thermal.diagonalized().space;
    if sites.is_empty() || sites.len() != positions.len() {
        return Err(Error::InvalidInput(
            "spin_structure_factor: one position per site".to_owned(),
        ));
    }
    let mut total = 0.0;
    for (a, &i) in sites.iter().enumerate() {
        let s = spin_of(space, i)? as f64 / 2.0;
        total += s * (s + 1.0);
        for (b, &j) in sites.iter().enumerate().skip(a + 1) {
            let exchange = spin_correlation(thermal, i, j)?.dot;
            total += 2.0 * exchange * (q * (positions[a] - positions[b])).cos();
        }
    }
    Ok(total / sites.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::basis::{BlockBasis, Sector, Spin};
    use crate::models::{Heisenberg, Model};
    use crate::spectrum::DiagOpts;

    use crate::models::heisenberg_model;
    use crate::spectrum::diagonalize;

    /// The thermal state at the inverse temperature `beta` of the
    /// `model` on the whole space.
    fn state(model: &Model, beta: f64) -> ThermalState {
        let sector = Sector::new(&model.space, &[]).expect("sector");
        let diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        ThermalState::new(diagonalized, beta).expect("thermal state")
    }

    /// The dimer of two spin-1/2 sites `j S_1 . S_2`.
    fn dimer(j: f64, field: f64) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1, 1],
            bonds: vec![(0, 1, j, 1.0)],
            field,
        })
        .expect("model")
    }

    /// The correlations of the spin-1/2 dimer are
    /// `<S_1^z S_2^z> = (w_t - w_s) / (4 Z)` and
    /// `<S_1^+ S_2^-> = (w_t - w_s) / (2 Z)` over the weights `w_s` and
    /// `w_t` of its singlet and triplet, `Z = w_s + 3 w_t`; the exchange
    /// is three times `<S_1^z S_2^z>` and the magnetization vanishes.
    #[test]
    fn dimer_correlations_follow_the_closed_form() {
        for (j, beta) in [(1.3, 1.7), (-0.6, 0.4), (2.0, 60.0)] {
            let thermal = state(&dimer(j, 0.0), beta);
            let (one, two) = (FactorId::new(0), FactorId::new(1));
            let (w_s, w_t) = ((3.0 * beta * j / 4.0).exp(), (-beta * j / 4.0).exp());
            let partition = w_s + 3.0 * w_t;
            let szsz = (w_t - w_s) / (4.0 * partition);
            let correlation = spin_correlation(&thermal, one, two).expect("correlation");
            assert!((correlation.szsz - szsz).abs() < 1e-13, "{j} {beta}");
            assert!(
                (correlation.flip - Complex::from(2.0 * szsz)).abs() < 1e-13,
                "{j} {beta}"
            );
            assert!((correlation.dot - 3.0 * szsz).abs() < 1e-13, "{j} {beta}");
            let direct = thermal
                .expectation(&spin_dot(one, two))
                .expect("exchange")
                .re;
            assert!((direct - correlation.dot).abs() < 1e-13, "{j} {beta}");
            let magnetization = spin_magnetization(&thermal, one).expect("magnetization");
            assert!(magnetization.abs() < 1e-13, "{magnetization}");
        }
    }

    /// In the field `h` the magnetization of the dimer is half the
    /// average of `S_tot^z`, its exchange
    /// `(- 3 w_s + w_0 + w_+ + w_-) / (4 Z)` over the singlet and the
    /// three triplet weights, twice `S(0)` is `<S_tot^2>` and
    /// `S(q) = 3 / 4 + cos(q) <S_1 . S_2>` for the sites at `0` and `1`.
    #[test]
    fn dimer_in_a_field_and_its_structure_factor() {
        let (j, h, beta) = (1.1, 0.5, 1.9);
        let model = dimer(j, h);
        let thermal = state(&model, beta);
        let sites = [FactorId::new(0), FactorId::new(1)];
        let positions = [0.0, 1.0];
        let (w_s, w_0) = ((3.0 * beta * j / 4.0).exp(), (-beta * j / 4.0).exp());
        let (w_p, w_m) = ((-beta * (j / 4.0 + h)).exp(), (-beta * (j / 4.0 - h)).exp());
        let partition = w_s + w_0 + w_p + w_m;
        let magnetization = (w_p - w_m) / (2.0 * partition);
        let exchange = (-3.0 * w_s + w_0 + w_p + w_m) / (4.0 * partition);
        for &site in &sites {
            let value = spin_magnetization(&thermal, site).expect("magnetization");
            assert!((value - magnetization).abs() < 1e-13, "{value}");
        }
        let total = thermal
            .expectation(&spin_total_squared(&model.space, &sites).expect("total spin"))
            .expect("expectation")
            .re;
        assert!((total - (1.5 + 2.0 * exchange)).abs() < 1e-13, "{total}");
        for q in [0.0, 0.7, PI, 2.5] {
            let factor =
                spin_structure_factor(&thermal, &sites, &positions, q).expect("structure factor");
            assert!(
                (factor - (0.75 + q.cos() * exchange)).abs() < 1e-13,
                "q = {q}: {factor}"
            );
        }
    }

    /// The ground state of the spin-1/2 Heisenberg ring of 4 sites is
    /// the singlet at `- 2 j`, `j` above it the triplet, and every
    /// nearest-neighbour exchange is `- j / 2`; the open chain has its
    /// ground state at `- (3 + 2 sqrt(3)) j / 4`. The exchanges on the
    /// bonds add up to the ground-state energy over `j`, and `S(0)`
    /// vanishes on the singlets.
    #[test]
    fn chain_ground_states_match_the_literature() {
        let (j, beta) = (1.0, 60.0);
        let ring = [(0, 1), (1, 2), (2, 3), (3, 0)];
        let chain = [(0, 1), (1, 2), (2, 3)];
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0];
        let open = -(3.0 + 2.0 * 3.0f64.sqrt()) * j / 4.0;
        for (bonds, ground) in [(&ring[..], -2.0 * j), (&chain[..], open)] {
            let model = heisenberg_model(&Heisenberg {
                sites: vec![1; 4],
                bonds: bonds.iter().map(|&(i, k)| (i, k, j, 1.0)).collect(),
                field: 0.0,
            })
            .expect("model");
            let thermal = state(&model, beta);
            let energy = thermal.energy_min();
            assert!((energy - ground).abs() < 1e-12, "{energy} vs {ground}");
            let mut sum = 0.0;
            for &(i, k) in bonds {
                let correlation = spin_correlation(&thermal, FactorId::new(i), FactorId::new(k))
                    .expect("correlation");
                sum += correlation.dot;
            }
            assert!((j * sum - ground).abs() < 1e-12, "{sum}");
            let zero =
                spin_structure_factor(&thermal, &sites, &positions, 0.0).expect("structure factor");
            assert!(zero.abs() < 1e-12, "{zero}");
        }
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 4],
            bonds: ring.iter().map(|&(i, k)| (i, k, j, 1.0)).collect(),
            field: 0.0,
        })
        .expect("model");
        let thermal = state(&model, beta);
        for &(i, k) in &ring {
            let correlation = spin_correlation(&thermal, FactorId::new(i), FactorId::new(k))
                .expect("correlation");
            assert!(
                (correlation.dot + j / 2.0).abs() < 1e-12,
                "{}",
                correlation.dot
            );
        }
        let mut evals = thermal.diagonalized().blocks[0].evals.clone();
        evals.sort_by(f64::total_cmp);
        assert!((evals[1] + j).abs() < 1e-12, "{}", evals[1]);
    }

    /// A spin 1 and a spin 1/2 coupled by `j > 0` have the doublet of
    /// the total spin 1/2 as their ground state, in which
    /// `<S_1^z S_2^z> = - 1 / 3`, `<S_1^+ S_2^-> = - 2 / 3` and
    /// `<S_1 . S_2> = - 1`, the ground-state energy over `j`.
    #[test]
    fn unequal_spins_at_zero_temperature() {
        let model = heisenberg_model(&Heisenberg {
            sites: vec![2, 1],
            bonds: vec![(0, 1, 2.0, 1.0)],
            field: 0.0,
        })
        .expect("model");
        let thermal = state(&model, 60.0);
        let correlation =
            spin_correlation(&thermal, FactorId::new(0), FactorId::new(1)).expect("correlation");
        assert!(
            (correlation.szsz + 1.0 / 3.0).abs() < 1e-12,
            "{}",
            correlation.szsz
        );
        assert!(
            (correlation.flip + 2.0 / 3.0).abs() < 1e-12,
            "{}",
            correlation.flip
        );
        assert!((correlation.dot + 1.0).abs() < 1e-12, "{}", correlation.dot);
    }

    /// Sites that are not spins, two equal sites and a structure factor
    /// without one position per site are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let space = Space::new(vec![
            Factor::Spin { site: 0, s2: 1 },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let diagonalized = diagonalize(
            &constant(Complex::ZERO),
            &space,
            &[BlockBasis::Fock(sector)],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, 1.0).expect("thermal state");
        // the ids follow the order of the caller, not the storage order
        let (spin, fermion) = (FactorId::new(0), FactorId::new(1));
        assert!(matches!(
            spin_magnetization(&thermal, fermion),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spin_correlation(&thermal, spin, spin),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spin_correlation(&thermal, spin, fermion),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spin_total_squared(&space, &[spin, fermion]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spin_structure_factor(&thermal, &[spin], &[0.0, 1.0], 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spin_structure_factor(&thermal, &[], &[], 0.0),
            Err(Error::InvalidInput(_))
        ));
    }
}
