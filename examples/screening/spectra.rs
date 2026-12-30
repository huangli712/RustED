//
// Project : RustED (风荷)
// File    : examples/screening/spectra.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the diagonalized spectra of a cluster, the laser pulse and the
//           measures of the absorption and the scattering
//

//! A model with its states without and with a core hole diagonalized,
//! the absorption and the scattering of a thermal or a transient state,
//! the evolution of a state under a laser pulse, and the peak and the
//! centroid of a curve.

use std::f64::consts::PI;

use fir::complex::Complex;

use rusted::blocks::BlockBasis;
use rusted::diagonalization::{DiagonalizationOpts, Diagonalized};
use rusted::error::Error;
use rusted::lineshape::Broadening;
use rusted::operators::{Elem, Expr};
use rusted::realtime::{StateEvolution, StateEvolutionOpts};
use rusted::thermal::ThermalState;
use rusted::xray::{LineWidth, RixsOpts, SpectralCurve, SpectralCurve2D, TransientState, XasOpts};

use rusted::diagonalization::diagonalize;
use rusted::operators::constant;
use rusted::realtime::{evolve_state, midpoint_steps};
use rusted::xray::{rixs, rixs_transient, xas, xas_transient};

use crate::model::Model;

/// A model with its states without and with a core hole diagonalized.
pub struct Solved {
    /// The model.
    pub model: Model,

    /// The states without a core hole.
    pub first: Diagonalized,

    /// The states with one core hole.
    pub hole: Diagonalized,
}

impl Solved {
    /// The `model` with its two spectra.
    ///
    /// # Errors
    /// Returns the errors of `diagonalize`.
    pub fn new(model: Model) -> Result<Solved, Error> {
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&model.h, &model.space, &model.initial, &opts)?;
        let hole = diagonalize(&model.h, &model.space, &model.holes, &opts)?;
        Ok(Solved { model, first, hole })
    }

    /// The eigenstates of the states without a core hole whose energy
    /// lies within `tol` of the lowest one: `(block, index)`.
    pub fn ground(&self, tol: f64) -> Vec<(usize, usize)> {
        let mut ground = Vec::new();
        for (b, block) in self.first.blocks().iter().enumerate() {
            for (m, &energy) in block.evals.iter().enumerate() {
                if energy - self.first.emin <= tol {
                    ground.push((b, m));
                }
            }
        }
        ground
    }

    /// The eigenstate `index` of the block `block`, in the basis of the
    /// block.
    pub fn eigenvector(&self, block: usize, index: usize) -> Vec<Complex> {
        let evecs = &self.first.blocks()[block].evecs;
        (0..evecs.nrows()).map(|r| evecs.get(r, index)).collect()
    }

    /// The thermal state of the states without a core hole.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::new`.
    pub fn thermal(&self, beta: f64) -> Result<ThermalState, Error> {
        ThermalState::new(self.first.clone(), beta)
    }

    /// The transient state of the pure `states`: `(weight, block,
    /// amplitudes)` in the basis of the block.
    ///
    /// # Errors
    /// Returns the errors of `TransientState::from_states`.
    pub fn transient(
        &self,
        states: Vec<(f64, usize, Vec<Complex>)>,
    ) -> Result<TransientState, Error> {
        TransientState::from_states(self.first.clone(), states)
    }

    /// The absorption of the thermal `initial` at the energies `omega`,
    /// the Lorentzian half width `gamma` of the core hole.
    ///
    /// # Errors
    /// Returns the errors of `xas`.
    pub fn absorption(
        &self,
        initial: &ThermalState,
        omega: &[f64],
        gamma: f64,
    ) -> Result<SpectralCurve, Error> {
        xas(initial, &self.hole, &self.model.d, &xas_opts(omega, gamma))
    }

    /// The absorption of the transient `rho`.
    ///
    /// # Errors
    /// Returns the errors of `xas_transient`.
    pub fn absorption_transient(
        &self,
        rho: &TransientState,
        omega: &[f64],
        gamma: f64,
    ) -> Result<SpectralCurve, Error> {
        xas_transient(rho, &self.hole, &self.model.d, &xas_opts(omega, gamma))
    }

    /// The scattering of the thermal `initial` at the incident energies
    /// `omega_in` and the losses `loss`: the half width `gamma_h` of the
    /// core hole, the Gaussian width `sigma` of the final states, and the
    /// elastic channel kept when `elastic`.
    ///
    /// # Errors
    /// Returns the errors of `rixs`.
    pub fn scattering(
        &self,
        initial: &ThermalState,
        omega_in: &[f64],
        loss: &[f64],
        gamma_h: f64,
        sigma: f64,
        elastic: bool,
    ) -> Result<SpectralCurve2D, Error> {
        rixs(
            initial,
            &self.hole,
            &self.model.d,
            &self.model.d.dagger(),
            &rixs_opts(omega_in, loss, gamma_h, sigma, elastic),
        )
    }

    /// The scattering of the transient `rho`, as `Solved::scattering`.
    ///
    /// # Errors
    /// Returns the errors of `rixs_transient`.
    pub fn scattering_transient(
        &self,
        rho: &TransientState,
        omega_in: &[f64],
        loss: &[f64],
        gamma_h: f64,
        sigma: f64,
        elastic: bool,
    ) -> Result<SpectralCurve2D, Error> {
        rixs_transient(
            rho,
            &self.hole,
            &self.model.d,
            &self.model.d.dagger(),
            &rixs_opts(omega_in, loss, gamma_h, sigma, elastic),
        )
    }
}

/// The options of an absorption spectrum on the grid `omega`.
fn xas_opts(omega: &[f64], gamma: f64) -> XasOpts {
    XasOpts {
        omega: omega.to_vec(),
        edge: 0.0,
        cutoff: 0.0,
        broadening: Broadening::Lorentzian(gamma),
        width: LineWidth::Constant,
    }
}

/// The options of a scattering spectrum.
fn rixs_opts(omega_in: &[f64], loss: &[f64], gamma_h: f64, sigma: f64, elastic: bool) -> RixsOpts {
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

/// The grid from `lo` to `hi` by the step `step`, both ends included.
pub fn grid(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let n = ((hi - lo) / step).round() as usize;
    (0..=n).map(|k| lo + step * k as f64).collect()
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

/// The intensity weighted mean of the energy of the `curve` between `lo`
/// and `hi`, by the trapezoid rule, `None` without weight there.
pub fn centroid(curve: &SpectralCurve, lo: f64, hi: f64) -> Option<f64> {
    let mut weight = 0.0;
    let mut moment = 0.0;
    for k in 1..curve.omega.len() {
        let (a, b) = (curve.omega[k - 1], curve.omega[k]);
        if !(lo <= a && b <= hi) {
            continue;
        }
        let (ya, yb) = (curve.intensity[k - 1], curve.intensity[k]);
        let w = 0.5 * (ya + yb) * (b - a);
        weight += w;
        moment += w * 0.5 * (a + b);
    }
    (weight > 0.0).then(|| moment / weight)
}

/// The integral of the `curve` between `lo` and `hi`, by the trapezoid
/// rule.
pub fn integral(curve: &SpectralCurve, lo: f64, hi: f64) -> f64 {
    let mut weight = 0.0;
    for k in 1..curve.omega.len() {
        let (a, b) = (curve.omega[k - 1], curve.omega[k]);
        if !(lo <= a && b <= hi) {
            continue;
        }
        weight += 0.5 * (curve.intensity[k - 1] + curve.intensity[k]) * (b - a);
    }
    weight
}

/// The cut of the two-dimensional `map` at the incident energy of the
/// index `i`.
pub fn cut(map: &SpectralCurve2D, i: usize) -> SpectralCurve {
    SpectralCurve {
        omega: map.loss.clone(),
        intensity: map.intensity[i].clone(),
    }
}

/// The largest difference of the curves `found` and `reference`, and
/// the largest value of the latter.
pub fn compare(found: &[f64], reference: &[f64]) -> (f64, f64) {
    let gap = found
        .iter()
        .zip(reference)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    (gap, reference.iter().copied().fold(0.0, f64::max))
}

/// The absorption options on the grid `omega` with the Lorentzian half
/// width `gamma`.
pub fn absorption_options(omega: &[f64], gamma: f64) -> XasOpts {
    xas_opts(omega, gamma)
}

/// The weight of the transient `rho` on the eigenstates `states`:
/// `(block, index)`.
pub fn weight(rho: &TransientState, states: &[(usize, usize)]) -> f64 {
    states
        .iter()
        .map(|&(b, m)| {
            rho.density_matrix(b)
                .map(|matrix| matrix.get(m, m).re)
                .unwrap_or(0.0)
        })
        .sum()
}

/// The frequency and the dipole strength of the strongest transition of
/// the eigenstate `ground` `(block, index)` under the dipole of the pump.
pub fn strongest(solved: &Solved, ground: (usize, usize)) -> (f64, f64) {
    let (b, m) = ground;
    let block = &solved.first.blocks()[b];
    let j = solved
        .first
        .op_in_eigenbasis(&solved.model.j, &block.basis, &block.basis, 0.0)
        .expect("the dipole stays in the block");
    let mut best = (0.0, 0.0_f64);
    for (e, &energy) in block.evals.iter().enumerate() {
        let strength = j.get(e, m).abs_sqr();
        if e != m && strength > best.1 {
            best = (energy - block.evals[m], strength);
        }
    }
    best
}

/// A laser pulse `E(t) = e0 exp[-(t - t0)^2 / (2 sigma^2)] cos(omega (t - t0))`.
#[derive(Clone, Copy, Debug)]
pub struct Pulse {
    /// The amplitude of the field.
    pub e0: f64,

    /// The carrier frequency.
    pub omega: f64,

    /// The width of the envelope.
    pub sigma: f64,

    /// The centre of the envelope.
    pub t0: f64,
}

impl Pulse {
    /// The field at the time `t`.
    pub fn field(&self, t: f64) -> f64 {
        let u = t - self.t0;
        self.e0 * (-u * u / (2.0 * self.sigma * self.sigma)).exp() * (self.omega * u).cos()
    }

    /// The pulse of the frequency `omega` whose weakest-order excitation
    /// of the transition of the dipole strength `strength` is the
    /// `probability`: `|integral E(t) e^{i omega t} dt|^2` is
    /// `e0^2 pi sigma^2 / 2`.
    pub fn resonant(probability: f64, strength: f64, omega: f64, sigma: f64, t0: f64) -> Pulse {
        let e0 = (2.0 * probability / (strength * PI * sigma * sigma)).sqrt();
        Pulse {
            e0,
            omega,
            sigma,
            t0,
        }
    }
}

/// The evolution of the state `psi` of the block `basis` under the
/// Hamiltonian and the `pulse`: `nt` steps of `dt`, recorded every
/// `stride` steps with the state kept, the dipole, the valence density of
/// the metal site, its double occupation and the phonon number measured.
///
/// # Errors
/// Returns the errors of `evolve_state`.
pub fn excite(
    solved: &Solved,
    basis: &BlockBasis,
    psi: &[Complex],
    pulse: &Pulse,
    dt: f64,
    nt: usize,
    stride: usize,
) -> Result<StateEvolution, Error> {
    let model = &solved.model;
    let number = |id| Expr::new(Complex::ONE, vec![Elem::Number(id)]);
    let metal = model.metal;
    let density = number(metal[0]) + number(metal[1]);
    let double = Expr::new(
        Complex::ONE,
        vec![Elem::Number(metal[0]), Elem::Number(metal[1])],
    );
    let phonons = model
        .bosons
        .iter()
        .fold(constant(Complex::ZERO), |sum, &b| sum + number(b));
    let opts = StateEvolutionOpts {
        observables: vec![model.j.clone(), density, double, phonons],
        keep_state: true,
        ..StateEvolutionOpts::default()
    };
    let (h, j) = (&model.h, &model.j);
    let steps = midpoint_steps(nt, dt, |t| {
        h.clone() + j.clone().scale(Complex::from(pulse.field(t)))
    });
    evolve_state(&model.space, &steps, basis, psi, dt, stride, &opts)
}
