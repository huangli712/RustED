//
// Project : RustED (风荷)
// File    : examples/nio/spectra.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the static spectra of the ion: its lines, its absorption and
//           scattering curves and the measures of a curve
//

//! The static spectra of the ion: the ion with its two spectra
//! diagonalized, the absorption operators of the polarization channels,
//! the lines of the absorption and of the scattering, the curves the
//! library broadens them into, and the measures of a curve.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::diagonalization::{DiagonalizationOpts, Diagonalized};
use rusted::error::Error;
use rusted::hilbert::Space;
use rusted::lineshape::{Broadening, LineWidth};
use rusted::operators::Expr;
use rusted::thermal::ThermalState;
use rusted::xray::{
    IncidentLight, PolarizationAnalyzer, RixsOpts, ScatteringGeometry, SpectralCurve,
    SpectralCurve2D, TransientState, Transition, XasOpts,
};

use crate::model::Ion;

use rusted::diagonalization::diagonalize;
use rusted::xray::{
    incoming_operators, outgoing_operators, rixs, rixs_transient, xas, xas_transient,
};

/// The scattering angle of the experiment, in radians.
pub const SCATTERING_ANGLE: f64 = 125.0 * PI / 180.0;

/// The ion with its two spectra diagonalized.
pub struct Solved {
    /// The ion.
    pub ion: Ion,

    /// The states without a core hole.
    pub first: Diagonalized,

    /// The states with one `2p` hole.
    pub hole: Diagonalized,
}

impl Solved {
    /// The `ion` with its two spectra diagonalized.
    ///
    /// # Errors
    /// Returns the errors of `diagonalize`.
    pub fn new(ion: Ion) -> Result<Solved, Error> {
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&ion.h_initial, &ion.space, &ion.initial, &opts)?;
        let hole = diagonalize(&ion.h_hole, &ion.space, &ion.holes, &opts)?;
        Ok(Solved { ion, first, hole })
    }

    /// The thermal state of the states without a core hole at the
    /// inverse temperature `beta`.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::new`.
    pub fn thermal(&self, beta: f64) -> Result<ThermalState, Error> {
        ThermalState::new(self.first.clone(), beta)
    }

    /// The ensemble of the populations `population[block][m]` of the
    /// eigenstates of the states without a core hole: a diagonal density
    /// matrix in their basis, for the spectra out of chosen levels.
    ///
    /// # Errors
    /// Returns the errors of `TransientState::new`.
    pub fn ensemble(&self, population: &[Vec<f64>]) -> Result<TransientState, Error> {
        let rho = self
            .first
            .blocks()
            .iter()
            .enumerate()
            .map(|(b, block)| {
                let mut matrix = DenseMat::zeros(block.evals.len());
                for (m, &weight) in population[b].iter().enumerate() {
                    matrix.set(m, m, Complex::from(weight));
                }
                matrix
            })
            .collect();
        TransientState::new(self.first.clone(), rho)
    }
}

/// The absorption operators of the linear polarizations `x`, `y` and
/// `z`.
///
/// # Errors
/// Returns the errors of `incoming_operators`.
pub fn channels(ion: &Ion) -> Result<[Expr; 3], Error> {
    channels_of(&ion.space, &ion.transition)
}

/// The absorption operators of the linear polarizations `x`, `y` and
/// `z` of the `transition` on the `space`.
///
/// # Errors
/// Returns the errors of `incoming_operators`.
pub fn channels_of(space: &Space, transition: &Transition) -> Result<[Expr; 3], Error> {
    let mut out: Vec<Expr> = Vec::new();
    for epsilon in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let light = IncidentLight::Linear { epsilon };
        let operators = incoming_operators(space, transition, &light, None)?;
        out.push(operators[0].clone());
    }
    Ok([out.remove(0), out.remove(0), out.remove(0)])
}

/// A line of the absorption.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// The photon energy, the edge apart.
    pub position: f64,

    /// The initial eigenstate, `(block, index)`.
    pub initial: (usize, usize),

    /// The intermediate eigenstate, `(block, index)`.
    pub intermediate: (usize, usize),

    /// The intensity of the polarization channels `x`, `y` and `z`, the
    /// population of the initial state included.
    pub intensity: [f64; 3],
}

/// The lines of the absorption from the states of the populations
/// `population[block][m]`, by ascending photon energy.
///
/// # Errors
/// Returns the errors of `Diagonalized::cross`.
pub fn lines(
    solved: &Solved,
    channels: &[Expr; 3],
    population: &[Vec<f64>],
) -> Result<Vec<Line>, Error> {
    let mut found: BTreeMap<(usize, usize, usize, usize), [f64; 3]> = BTreeMap::new();
    for (c, d) in channels.iter().enumerate() {
        for (b, states) in population.iter().enumerate() {
            for (q, matrix) in solved.first.cross(&solved.hole, d, b, 0.0)? {
                for (m, &p) in states.iter().enumerate() {
                    if p == 0.0 {
                        continue;
                    }
                    for n in 0..matrix.nrows() {
                        let value = matrix.get(n, m);
                        if value == Complex::ZERO {
                            continue;
                        }
                        found.entry((b, m, q, n)).or_insert([0.0; 3])[c] += p * value.abs_sqr();
                    }
                }
            }
        }
    }
    let mut out: Vec<Line> = found
        .into_iter()
        .map(|((b, m, q, n), intensity)| Line {
            position: solved.hole.blocks()[q].evals[n] - solved.first.blocks()[b].evals[m],
            initial: (b, m),
            intermediate: (q, n),
            intensity,
        })
        .collect();
    out.sort_by(|a, b| a.position.total_cmp(&b.position));
    Ok(out)
}

/// The options of an absorption spectrum on the grid `omega`, the edge
/// apart, with the Lorentzian half width `gamma`.
fn absorption_options(omega: &[f64], gamma: f64) -> XasOpts {
    XasOpts {
        omega: omega.to_vec(),
        edge: 0.0,
        cutoff: 0.0,
        broadening: Broadening::Lorentzian(gamma),
        width: LineWidth::Constant,
    }
}

/// The options of a scattering spectrum at the incident energies
/// `omega_in` on the losses `loss`, the edge apart: the half width
/// `gamma_h` of the core hole, the Gaussian width `sigma` of the final
/// states, the elastic channel kept when `elastic`.
pub fn scattering_options(
    omega_in: &[f64],
    loss: &[f64],
    gamma_h: f64,
    sigma: f64,
    elastic: bool,
) -> RixsOpts {
    RixsOpts {
        omega_in: omega_in.to_vec(),
        loss: loss.to_vec(),
        edge: 0.0,
        gamma_h,
        cutoff: 0.0,
        broadening: Broadening::Gaussian(sigma),
        width: LineWidth::Constant,
        elastic,
        elastic_tolerance: 1e-8,
    }
}

/// The absorption of the `state` under the operator `d` on the grid
/// `omega`, the edge apart, with the Lorentzian half width `gamma`.
///
/// # Errors
/// Returns the errors of `xas`.
pub fn absorption(
    solved: &Solved,
    state: &ThermalState,
    d: &Expr,
    omega: &[f64],
    gamma: f64,
) -> Result<SpectralCurve, Error> {
    xas(state, &solved.hole, d, &absorption_options(omega, gamma))
}

/// The broadening of a scattering spectrum and its elastic channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Broaden {
    /// The half width `gamma_h` of the core hole, in eV.
    pub gamma_h: f64,

    /// The Gaussian width `sigma` of the final states, in eV.
    pub sigma: f64,

    /// The elastic channel is kept.
    pub elastic: bool,
}

/// The scattering of the `state` for one pair of polarization channels
/// of the incident and the outgoing light, at the incident energies
/// `omega_in` on the losses `loss`, broadened as `broaden`.
///
/// # Errors
/// Returns the errors of `rixs`.
pub fn scattering(
    solved: &Solved,
    state: &ThermalState,
    d_in: &Expr,
    d_out: &Expr,
    omega_in: &[f64],
    loss: &[f64],
    broaden: Broaden,
) -> Result<SpectralCurve2D, Error> {
    rixs(
        state,
        &solved.hole,
        d_in,
        d_out,
        &scattering_options(
            omega_in,
            loss,
            broaden.gamma_h,
            broaden.sigma,
            broaden.elastic,
        ),
    )
}

/// The incident `pi` light on the (001) surface: the beam in the `xz`
/// plane at the `incidence` from the surface normal, its polarization in
/// that plane, scattered by `SCATTERING_ANGLE` in it.
pub fn pi(incidence: f64) -> (IncidentLight, ScatteringGeometry) {
    let (s, c) = incidence.sin_cos();
    (
        IncidentLight::Linear {
            epsilon: [c, 0.0, s],
        },
        ScatteringGeometry {
            incoming: [s, 0.0, -c],
            angle: SCATTERING_ANGLE,
            azimuth: 0.0,
            analysis: PolarizationAnalyzer::Unanalyzed,
        },
    )
}

/// The absorption of the `ensemble` under the operator `d`, on the grid
/// `omega`, the edge apart, with the Lorentzian half width `gamma`.
///
/// # Errors
/// Returns the errors of `xas_transient`.
pub fn absorption_of(
    solved: &Solved,
    ensemble: &TransientState,
    d: &Expr,
    omega: &[f64],
    gamma: f64,
) -> Result<SpectralCurve, Error> {
    xas_transient(ensemble, &solved.hole, d, &absorption_options(omega, gamma))
}

/// The scattering of the `ensemble` for one pair of polarization
/// channels of the incident and the outgoing light.
///
/// # Errors
/// Returns the errors of `rixs_transient`.
pub fn scattering_of(
    solved: &Solved,
    ensemble: &TransientState,
    d_in: &Expr,
    d_out: &Expr,
    omega_in: &[f64],
    loss: &[f64],
    broaden: Broaden,
) -> Result<SpectralCurve2D, Error> {
    rixs_transient(
        ensemble,
        &solved.hole,
        d_in,
        d_out,
        &scattering_options(
            omega_in,
            loss,
            broaden.gamma_h,
            broaden.sigma,
            broaden.elastic,
        ),
    )
}

/// The `curve` scaled by the `factor`.
pub fn scaled(curve: &SpectralCurve, factor: f64) -> SpectralCurve {
    SpectralCurve {
        omega: curve.omega.clone(),
        intensity: curve.intensity.iter().map(|&i| factor * i).collect(),
    }
}

/// The combination `sum_k weights[k] * curves[k]`, on the grid of the
/// first curve.
///
/// # Panics
/// Panics without a curve or for a weight without its curve.
pub fn combine(curves: &[&SpectralCurve], weights: &[f64]) -> SpectralCurve {
    let mut intensity = vec![0.0; curves[0].omega.len()];
    for (curve, &weight) in curves.iter().zip(weights) {
        for (a, &i) in intensity.iter_mut().zip(&curve.intensity) {
            *a += weight * i;
        }
    }
    SpectralCurve {
        omega: curves[0].omega.clone(),
        intensity,
    }
}

/// The absorption operator of the incident `pi` light and the emission
/// operators of the outgoing light, both linear channels counted, for
/// the beam at the `incidence` from the surface normal.
///
/// # Errors
/// Returns the errors of `incoming_operators` and `outgoing_operators`.
pub fn geometry(ion: &Ion, incidence: f64) -> Result<(Expr, Vec<Expr>), Error> {
    geometry_of(&ion.space, &ion.transition, incidence)
}

/// The absorption operator of the incident `pi` light and the emission
/// operators of the outgoing light, both linear channels counted, of the
/// `transition` on the `space`, for the beam at the `incidence` from the
/// surface normal.
///
/// # Errors
/// Returns the errors of `incoming_operators` and `outgoing_operators`.
pub fn geometry_of(
    space: &Space,
    transition: &Transition,
    incidence: f64,
) -> Result<(Expr, Vec<Expr>), Error> {
    let (light, scattering) = pi(incidence);
    let incoming = incoming_operators(space, transition, &light, None)?;
    let outgoing = outgoing_operators(space, transition, &light, scattering)?;
    Ok((incoming[0].clone(), outgoing))
}

/// The momentum transfer `k_out - k_in` of the `pi` geometry at the
/// `incidence` from the surface normal `z`: the beam scattered by
/// `SCATTERING_ANGLE` in the scattering plane towards the surface
/// normal, the outgoing direction the emission operators of `geometry`
/// take.
pub fn transfer(incidence: f64) -> [f64; 3] {
    let (s, c) = incidence.sin_cos();
    let (incoming, polarization) = ([s, 0.0, -c], [c, 0.0, s]);
    let (sin, cos) = SCATTERING_ANGLE.sin_cos();
    std::array::from_fn(|i| sin * polarization[i] + (cos - 1.0) * incoming[i])
}

/// The mean of the `curves`, on the grid of the first.
pub fn mean(curves: &[SpectralCurve]) -> SpectralCurve {
    let mut intensity = vec![0.0; curves[0].omega.len()];
    for curve in curves {
        for (a, &b) in intensity.iter_mut().zip(&curve.intensity) {
            *a += b;
        }
    }
    for a in &mut intensity {
        *a /= curves.len() as f64;
    }
    SpectralCurve {
        omega: curves[0].omega.clone(),
        intensity,
    }
}

/// The mean of the `maps`, on the grids of the first.
pub fn mean_maps(maps: &[SpectralCurve2D]) -> SpectralCurve2D {
    let mut intensity = vec![vec![0.0; maps[0].loss.len()]; maps[0].omega_in.len()];
    for map in maps {
        for (a, b) in intensity.iter_mut().zip(&map.intensity) {
            for (x, &y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }
    for a in &mut intensity {
        for x in a {
            *x /= maps.len() as f64;
        }
    }
    SpectralCurve2D {
        omega_in: maps[0].omega_in.clone(),
        loss: maps[0].loss.clone(),
        intensity,
    }
}

/// The sum of the `curves`, on the grid of the first.
pub fn sum(curves: &[SpectralCurve]) -> SpectralCurve {
    let mut intensity = vec![0.0; curves[0].omega.len()];
    for curve in curves {
        for (a, &b) in intensity.iter_mut().zip(&curve.intensity) {
            *a += b;
        }
    }
    SpectralCurve {
        omega: curves[0].omega.clone(),
        intensity,
    }
}

/// The cut of the `map` at the incident energy of the index `i`.
pub fn cut(map: &SpectralCurve2D, i: usize) -> SpectralCurve {
    SpectralCurve {
        omega: map.loss.clone(),
        intensity: map.intensity[i].clone(),
    }
}

/// The energy and the intensity of the maximum of the `curve` between
/// `lo` and `hi`, `None` without a point of the grid there.
pub fn peak(curve: &SpectralCurve, lo: f64, hi: f64) -> Option<(f64, f64)> {
    curve
        .omega
        .iter()
        .copied()
        .zip(curve.intensity.iter().copied())
        .filter(|&(omega, _)| lo <= omega && omega <= hi)
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// The maxima of the `curve` between `lo` and `hi`: `(energy,
/// intensity)`, a point above its neighbours.
pub fn maxima(curve: &SpectralCurve, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    (1..curve.omega.len() - 1)
        .filter(|&k| {
            lo <= curve.omega[k]
                && curve.omega[k] <= hi
                && curve.intensity[k] > curve.intensity[k - 1]
                && curve.intensity[k] >= curve.intensity[k + 1]
        })
        .map(|k| (curve.omega[k], curve.intensity[k]))
        .collect()
}

/// The intensity of the `curve` at the point of its grid nearest to the
/// `energy`.
pub fn value_at(curve: &SpectralCurve, energy: f64) -> f64 {
    curve
        .omega
        .iter()
        .zip(&curve.intensity)
        .min_by(|a, b| (a.0 - energy).abs().total_cmp(&(b.0 - energy).abs()))
        .map_or(0.0, |(_, &i)| i)
}

/// The grid from `lo` to `hi` by the step `step`, both ends included
/// when they lie on it.
pub fn stepped(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let n = ((hi - lo) / step).round() as usize;
    (0..=n).map(|k| lo + step * k as f64).collect()
}

/// The `sticks` `(position, weight)` of a positive weight gathered into
/// the groups whose gaps exceed `gap`: `(centroid, weight)` of each.
pub fn gather(mut sticks: Vec<(f64, f64)>, gap: f64) -> Vec<(f64, f64)> {
    sticks.retain(|&(_, weight)| weight > 0.0);
    sticks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64, f64)> = Vec::new();
    for (position, weight) in sticks {
        match out.last_mut() {
            Some((moment, total, last)) if position - *last <= gap => {
                *moment += position * weight;
                *total += weight;
                *last = position;
            }
            _ => out.push((position * weight, weight, position)),
        }
    }
    out.into_iter()
        .map(|(moment, weight, _)| (moment / weight, weight))
        .collect()
}

/// The `sticks` `(position, weight)` broadened by the unit Gaussian of
/// the width `sigma`, on the `points`.
pub fn gaussian(points: &[f64], sticks: &[(f64, f64)], sigma: f64) -> Vec<f64> {
    let norm = sigma * (2.0 * PI).sqrt();
    points
        .iter()
        .map(|x| {
            sticks
                .iter()
                .map(|&(position, weight)| {
                    weight * (-((x - position) * (x - position)) / (2.0 * sigma * sigma)).exp()
                })
                .sum::<f64>()
                / norm
        })
        .collect()
}

/// A line of the scattering at one incident energy.
#[derive(Clone, Debug, PartialEq)]
pub struct Scatter {
    /// The energy loss.
    pub loss: f64,

    /// The initial eigenstate, `(block, index)`.
    pub initial: (usize, usize),

    /// The final eigenstate, `(block, index)`.
    pub final_state: (usize, usize),

    /// The intensity per pair of polarization channels, the population
    /// of the initial state included.
    pub intensity: Vec<f64>,
}

/// The lines of the scattering at the incident energy `omega_in`, the
/// edge apart, with the core hole of the half width `gamma`, from the
/// states of the populations `population`, for the pairs `(incident,
/// outgoing)` of polarization channels: the same sum as the scattering
/// of the library before its broadening, the elastic channel included.
///
/// # Errors
/// Returns the errors of `Diagonalized::cross`.
pub fn scattering_lines(
    solved: &Solved,
    pairs: &[(Expr, Expr)],
    population: &[Vec<f64>],
    omega_in: f64,
    gamma: f64,
) -> Result<Vec<Scatter>, Error> {
    let mut found: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    for (c, (d_in, d_out)) in pairs.iter().enumerate() {
        let emission: Vec<Vec<(usize, DenseMat)>> = (0..solved.hole.blocks().len())
            .map(|q| solved.hole.cross(&solved.first, d_out, q, 0.0))
            .collect::<Result<_, _>>()?;
        for (b, block) in solved.first.blocks().iter().enumerate() {
            let absorbed = solved.first.cross(&solved.hole, d_in, b, 0.0)?;
            for (m, &p) in population[b].iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let energy = block.evals[m];
                let mut amplitude: BTreeMap<(usize, usize), Complex> = BTreeMap::new();
                for (q, matrix) in &absorbed {
                    let target = &solved.hole.blocks()[*q];
                    for (n, &excited) in target.evals.iter().enumerate() {
                        let value = matrix.get(n, m);
                        if value == Complex::ZERO {
                            continue;
                        }
                        // `1 / (omega - (E_n - E_m) + i gamma)`
                        let denominator = Complex::new(omega_in - excited + energy, gamma);
                        let propagated = value * denominator.conj() * (1.0 / denominator.abs_sqr());
                        for (r, emitted) in &emission[*q] {
                            for f in 0..solved.first.blocks()[*r].evals.len() {
                                *amplitude.entry((*r, f)).or_insert(Complex::ZERO) +=
                                    emitted.get(f, n) * propagated;
                            }
                        }
                    }
                }
                for ((r, f), scattered) in amplitude {
                    found.entry((b, m, r, f)).or_insert(vec![0.0; pairs.len()])[c] +=
                        p * scattered.abs_sqr();
                }
            }
        }
    }
    let mut out: Vec<Scatter> = found
        .into_iter()
        .map(|((b, m, r, f), intensity)| Scatter {
            loss: solved.first.blocks()[r].evals[f] - solved.first.blocks()[b].evals[m],
            initial: (b, m),
            final_state: (r, f),
            intensity,
        })
        .collect();
    out.sort_by(|a, b| a.loss.total_cmp(&b.loss));
    Ok(out)
}
