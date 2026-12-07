//
// Project : RustED (风荷)
// File    : src/dmft/bath_fit.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a star bath fitted to a hybridization function by the
//           Levenberg-Marquardt method with an analytic Jacobian
//

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::complex::Complex;
use crate::dmft::Bath;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::dmft::fit_matsubara;
use crate::linalg::eigh;

/// Relative tolerance of the eigenvalues of the damped normal matrix:
/// the smaller ones are discarded.
const RANK_CUTOFF: f64 = 1e-14;

/// How a fit ended.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FitStatus {
    /// The residual is below the tolerance.
    Solved,

    /// The method stalled above the tolerance: a local minimum of the
    /// objective that is not a solution.
    LocalMinimum,

    /// The step bound was reached above the tolerance.
    Exhausted,
}

/// The settings of the fit.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BathFitOpts {
    /// The root mean square relative residual below which a fit is a
    /// solution.
    pub tolerance: f64,

    /// Maximal number of steps of one Levenberg-Marquardt run.
    pub max_steps: usize,
}

impl BathFitOpts {
    /// The default settings: the tolerance `1e-10` and `400` steps.
    pub fn new() -> BathFitOpts {
        BathFitOpts {
            tolerance: 1e-10,
            max_steps: 400,
        }
    }
}

impl Default for BathFitOpts {
    /// The default settings.
    fn default() -> BathFitOpts {
        BathFitOpts::new()
    }
}

/// A star bath `sum_k w_k / (z - eps_k)` fitted to a hybridization
/// function on the Matsubara axis; one deserialized holds a weight for
/// every energy, the energies ascending and the weights not negative.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "BathFitData")]
pub struct BathFit {
    /// The on-site energies of the star bath, ascending.
    pub energies: Vec<f64>,

    /// The weights `w_k` of the poles, not negative, in the order of
    /// the energies.
    pub weights: Vec<f64>,

    /// The root mean square relative distance to the data.
    pub residual: f64,

    /// How the fit ended.
    pub status: FitStatus,
}

/// `BathFit` as deserialized, before its parts are checked.
#[derive(Deserialize)]
struct BathFitData {
    /// On-site energies of the star bath.
    energies: Vec<f64>,

    /// Weights of the poles.
    weights: Vec<f64>,

    /// Root mean square relative distance to the data.
    residual: f64,

    /// How the fit ended.
    status: FitStatus,
}

impl TryFrom<BathFitData> for BathFit {
    type Error = String;

    fn try_from(raw: BathFitData) -> Result<BathFit, String> {
        if raw.energies.len() != raw.weights.len() {
            return Err(format!(
                "BathFit: {} energies and {} weights",
                raw.energies.len(),
                raw.weights.len()
            ));
        }
        if raw.energies.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err("BathFit: the energies are out of order".to_owned());
        }
        let numbers = raw
            .energies
            .iter()
            .chain(&raw.weights)
            .copied()
            .chain([raw.residual]);
        if numbers.clone().any(|x| !x.is_finite()) {
            return Err("BathFit: an energy, a weight or the residual is not finite".to_owned());
        }
        if raw.weights.iter().any(|w| *w < 0.0) {
            return Err("BathFit: a negative weight".to_owned());
        }
        if raw.residual < 0.0 {
            return Err("BathFit: a negative residual".to_owned());
        }
        Ok(BathFit {
            energies: raw.energies,
            weights: raw.weights,
            residual: raw.residual,
            status: raw.status,
        })
    }
}

/// Whether the data can be fitted.
fn check_data(beta: f64, delta: &[Complex]) -> Result<(), Error> {
    if !beta.is_finite()
        || beta <= 0.0
        || delta.is_empty()
        || delta.iter().any(|d| !d.re.is_finite() || !d.im.is_finite())
    {
        return Err(Error::InvalidInput(
            "bath fit: beta must be finite and positive, the data finite and not empty".to_owned(),
        ));
    }
    Ok(())
}

/// The Matsubara frequencies and the relative scales of the data.
fn axes(beta: f64, delta: &[Complex]) -> (Vec<f64>, Vec<f64>) {
    let omegas: Vec<f64> = (0..delta.len())
        .map(|n| (2 * n + 1) as f64 * PI / beta)
        .collect();
    let scales: Vec<f64> = delta
        .iter()
        .map(|d| if d.abs() > 0.0 { 1.0 / d.abs() } else { 1.0 })
        .collect();
    (omegas, scales)
}

/// The residuals and the Jacobian of the parameters
/// `p = (energies, weights)` of a star bath: the residuals are the real
/// and the imaginary part of the scaled `Delta_disc - Delta`, the
/// Jacobian is row-major with a row per residual and the derivatives
/// with respect to the energies, then to the weights.
fn evaluate(omegas: &[f64], scales: &[f64], delta: &[Complex], p: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let sites = p.len() / 2;
    let (energies, weights) = p.split_at(sites);
    let mut residuals = Vec::with_capacity(2 * omegas.len());
    let mut jacobian = Vec::with_capacity(2 * omegas.len() * p.len());
    for ((&omega, &scale), &datum) in omegas.iter().zip(scales).zip(delta) {
        let z = Complex::new(0.0, omega);
        let inverses: Vec<Complex> = energies
            .iter()
            .map(|&eps| Complex::ONE / (z - Complex::from(eps)))
            .collect();
        let model = inverses
            .iter()
            .zip(weights)
            .fold(Complex::ZERO, |acc, (inv, &w)| acc + inv.scale(w));
        let residual = (model - datum).scale(scale);
        residuals.push(residual.re);
        residuals.push(residual.im);
        for real in [true, false] {
            // `d / d eps of w / (z - eps)` is `w / (z - eps)^2`
            for (k, inv) in inverses.iter().enumerate() {
                let entry = (*inv * *inv).scale(weights[k] * scale);
                jacobian.push(if real { entry.re } else { entry.im });
            }
            for inv in &inverses {
                let entry = if real { inv.re } else { inv.im };
                jacobian.push(entry * scale);
            }
        }
    }
    (residuals, jacobian)
}

/// The parameters brought back to the admissible set: the weights not
/// negative, the energies ascending with their weights.
fn project(p: &[f64]) -> Vec<f64> {
    let sites = p.len() / 2;
    let mut poles: Vec<(f64, f64)> = p[..sites]
        .iter()
        .zip(&p[sites..])
        .map(|(&eps, &w)| (eps, w.max(0.0)))
        .collect();
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::with_capacity(p.len());
    out.extend(poles.iter().map(|&(eps, _)| eps));
    out.extend(poles.iter().map(|&(_, w)| w));
    out
}

/// The Levenberg-Marquardt step solving
/// `(J^T J + lambda diag) step = -J^T r` for the row-major `jacobian`
/// and the `residuals`.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(super) fn step(jacobian: &[f64], residuals: &[f64], lambda: f64) -> Result<Vec<f64>, Error> {
    let rows = residuals.len();
    let size = jacobian.len() / rows;
    let mut normal = Matrix::zeros_shape(size, size);
    for i in 0..size {
        for j in 0..size {
            let entry: f64 = (0..rows)
                .map(|r| jacobian[r * size + i] * jacobian[r * size + j])
                .sum();
            let entry = if i == j {
                entry * (1.0 + lambda)
            } else {
                entry
            };
            normal.set(i, j, Complex::from(entry));
        }
    }
    let right: Vec<f64> = (0..size)
        .map(|i| {
            -(0..rows)
                .map(|r| jacobian[r * size + i] * residuals[r])
                .sum::<f64>()
        })
        .collect();
    let (values, vectors) = eigh(&normal)?;
    let largest = values
        .iter()
        .fold(0.0f64, |high, value| high.max(value.abs()));
    let mut out = vec![0.0; size];
    for (k, &value) in values.iter().enumerate() {
        if value > RANK_CUTOFF * largest {
            let projection: f64 = (0..size).map(|i| vectors.get(i, k).re * right[i]).sum();
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += projection / value * vectors.get(i, k).re;
            }
        }
    }
    Ok(out)
}

/// The star bath of the `start` `(eps_k, w_k)` refined by the
/// Levenberg-Marquardt method: the objective is the relative squared
/// distance to the data `delta[n] = Delta(i omega_n)` on the Matsubara
/// axis, the parameters the energies and the weights of the poles, kept
/// ascending and not negative. The run ends below the tolerance of
/// `opts` (`FitStatus::Solved`), when it stalls above it
/// (`FitStatus::LocalMinimum`) or at the step bound (`FitStatus::Exhausted`).
///
/// # Errors
/// Returns `Error::InvalidInput` for data that cannot be fitted, for an
/// empty or not finite start and for settings that are not positive and
/// finite, and the errors of `eigh`.
pub fn refine_star(
    beta: f64,
    delta: &[Complex],
    start: &[(f64, f64)],
    opts: &BathFitOpts,
) -> Result<BathFit, Error> {
    check_data(beta, delta)?;
    if start.is_empty()
        || start
            .iter()
            .any(|&(eps, w)| !eps.is_finite() || !w.is_finite())
    {
        return Err(Error::InvalidInput(
            "refine_star: the start must hold finite poles and not be empty".to_owned(),
        ));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 || opts.max_steps == 0 {
        return Err(Error::InvalidInput(
            "refine_star: the tolerance must be finite and positive, the step bound not zero"
                .to_owned(),
        ));
    }
    let (omegas, scales) = axes(beta, delta);
    let sites = start.len();
    let mut raw = Vec::with_capacity(2 * sites);
    raw.extend(start.iter().map(|&(eps, _)| eps));
    raw.extend(start.iter().map(|&(_, w)| w));
    let mut p = project(&raw);
    let (mut residuals, mut jacobian) = evaluate(&omegas, &scales, delta, &p);
    let mut cost: f64 = residuals.iter().map(|r| r * r).sum();
    let rms = |cost: f64| (cost / omegas.len() as f64).sqrt();
    let (mut lambda, mut stalled) = (1e-3, false);
    for _ in 0..opts.max_steps {
        if rms(cost) <= opts.tolerance {
            break;
        }
        let displacement = step(&jacobian, &residuals, lambda)?;
        let norm = displacement.iter().map(|s| s * s).sum::<f64>().sqrt();
        let trial = project(
            &p.iter()
                .zip(&displacement)
                .map(|(x, s)| x + s)
                .collect::<Vec<f64>>(),
        );
        let (trial_residuals, trial_jacobian) = evaluate(&omegas, &scales, delta, &trial);
        let trial_cost = trial_residuals.iter().map(|r| r * r).sum();
        if trial_cost < cost {
            let gain = (cost - trial_cost) / cost;
            (p, residuals, jacobian, cost) = (trial, trial_residuals, trial_jacobian, trial_cost);
            lambda = (lambda / 3.0).max(1e-15);
            if gain <= 1e-15 || norm <= 1e-14 {
                stalled = true;
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda >= 1e12 {
                stalled = true;
                break;
            }
        }
    }
    let status = if rms(cost) <= opts.tolerance {
        FitStatus::Solved
    } else if stalled {
        FitStatus::LocalMinimum
    } else {
        FitStatus::Exhausted
    };
    Ok(BathFit {
        energies: p[..sites].to_vec(),
        weights: p[sites..].to_vec(),
        residual: rms(cost),
        status,
    })
}

/// The energy below which the `fraction` of the `total` weight of the
/// `poles`, ascending, lies.
fn quantile(poles: &[(f64, f64)], total: f64, fraction: f64) -> f64 {
    let mut before = 0.0;
    for (k, &(eps, w)) in poles.iter().enumerate() {
        if w > 0.0 && before + w >= fraction * total {
            let next = poles.get(k + 1).map_or(eps, |pole| pole.0);
            let width = if next > eps { next - eps } else { 1.0 };
            return eps + width * (fraction * total - before) / w;
        }
        before += w;
    }
    poles.last().map_or(0.0, |pole| pole.0)
}

/// The star bath of `sites` poles fitted to the data
/// `delta[n] = Delta(i omega_n)` on the Matsubara axis: the measure on
/// the `grid` of `fit_matsubara` gives a warm start, its largest
/// weights, and three deterministic spreads of the poles over the
/// energies, the uniform, the quantile and the Gaussian one; the run of
/// `refine_star` with the smallest residual is returned, a solved one
/// at once.
///
/// # Errors
/// Returns `Error::InvalidInput` without a pole and the errors of
/// `fit_matsubara` and `refine_star`.
pub fn fit_star(
    beta: f64,
    delta: &[Complex],
    grid: &[f64],
    sites: usize,
    opts: &BathFitOpts,
) -> Result<BathFit, Error> {
    check_data(beta, delta)?;
    if sites == 0 {
        return Err(Error::InvalidInput(
            "fit_star: at least one pole".to_owned(),
        ));
    }
    let measure: Bath = fit_matsubara(beta, delta, grid)?;
    let total = measure.weight;
    let ordered: Vec<(f64, f64)> = measure
        .grid
        .iter()
        .zip(&measure.weights)
        .map(|(&eps, &w)| (eps, w))
        .collect();
    let mean = ordered.iter().map(|&(eps, w)| eps * w).sum::<f64>() / total;
    let spread = (ordered
        .iter()
        .map(|&(eps, w)| w * (eps - mean) * (eps - mean))
        .sum::<f64>()
        / total)
        .sqrt();
    // the warm start: the largest weights of the measure
    let mut by_weight = ordered.clone();
    by_weight.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.total_cmp(&b.0)));
    let mut warm: Vec<(f64, f64)> = by_weight.iter().take(sites).copied().collect();
    let equal = total / sites as f64;
    for k in warm.len()..sites {
        warm.push((
            quantile(&ordered, total, (k as f64 + 0.5) / sites as f64),
            0.0,
        ));
    }
    let (low, high) = (grid[0], grid[grid.len() - 1]);
    let starts = [
        warm,
        (0..sites)
            .map(|k| (low + (high - low) * (k as f64 + 0.5) / sites as f64, equal))
            .collect(),
        (0..sites)
            .map(|k| {
                (
                    quantile(&ordered, total, (k as f64 + 0.5) / sites as f64),
                    equal,
                )
            })
            .collect(),
        (0..sites)
            .map(|k| {
                (
                    mean + 3.0f64.sqrt() * spread * (2.0 * (k as f64 + 0.5) / sites as f64 - 1.0),
                    equal,
                )
            })
            .collect(),
    ];
    let mut best: Option<BathFit> = None;
    for start in &starts {
        let fit = refine_star(beta, delta, start, opts)?;
        if best.as_ref().is_none_or(|b| fit.residual < b.residual) {
            best = Some(fit);
        }
        if best.as_ref().is_some_and(|b| b.status == FitStatus::Solved) {
            break;
        }
    }
    best.ok_or_else(|| Error::InvalidInput("fit_star: no start".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dmft::uniform_grid;

    /// The Matsubara data of the star bath `poles` `(eps_a, v_a)`:
    /// `n` frequencies at the inverse temperature `beta`.
    fn matsubara(poles: &[(f64, f64)], beta: f64, n: usize) -> Vec<Complex> {
        (0..n)
            .map(|k| {
                let z = Complex::new(0.0, (2 * k + 1) as f64 * PI / beta);
                poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
                    acc + Complex::from(v * v) / (z - Complex::from(eps))
                })
            })
            .collect()
    }

    /// Whether the `fit` is the star `poles` to `tolerance`: solved,
    /// the residual, the energies and the weights.
    fn assert_star(fit: &BathFit, poles: &[(f64, f64)], tolerance: f64) {
        assert_eq!(fit.status, FitStatus::Solved, "residual {}", fit.residual);
        assert!(fit.residual < tolerance, "{}", fit.residual);
        let mut exact: Vec<(f64, f64)> = poles.iter().map(|&(eps, v)| (eps, v * v)).collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(fit.energies.len(), exact.len());
        assert_eq!(fit.weights.len(), exact.len());
        for (&found, &(eps, _)) in fit.energies.iter().zip(&exact) {
            assert!((found - eps).abs() < tolerance, "{found} vs {eps}");
        }
        for (&found, &(_, w)) in fit.weights.iter().zip(&exact) {
            assert!((found - w).abs() < tolerance, "{found} vs {w}");
        }
    }

    /// A star bath with its poles on the grid is recovered by the fit
    /// and by a single warm-started run from unsorted poles off the
    /// grid.
    #[test]
    fn a_star_bath_on_the_grid_is_recovered() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-2.0, 0.5f64.sqrt()),
            (0.0, 1.5f64.sqrt()),
            (1.0, 0.8f64.sqrt()),
        ];
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let data = matsubara(&poles, beta, n);
        // the data are exact: the runs are pushed to the roundoff
        let tight = BathFitOpts {
            tolerance: 1e-13,
            ..BathFitOpts::default()
        };
        let fit = fit_star(beta, &data, &grid, 3, &tight).expect("fit");
        assert_star(&fit, &poles, 1e-10);
        let warm = [(0.2, 0.9), (-2.1, 0.4), (0.9, 0.9)];
        let fit = refine_star(beta, &data, &warm, &tight).expect("fit");
        assert_star(&fit, &poles, 1e-10);
    }

    /// A star bath with poles off the grid is recovered pole by pole:
    /// the Levenberg-Marquardt method moves the poles off the grid,
    /// which the measure on the grid could not.
    #[test]
    fn a_star_bath_off_the_grid_is_recovered() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-1.7, 0.9f64.sqrt()),
            (0.35, 1.1f64.sqrt()),
            (2.55, 0.7f64.sqrt()),
        ];
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let data = matsubara(&poles, beta, n);
        let fit = fit_star(beta, &data, &grid, 3, &BathFitOpts::default()).expect("fit");
        assert_star(&fit, &poles, 1e-7);
    }

    /// Data that no star bath with positive weights reproduces end in a
    /// reported local minimum: the residual stays above the tolerance,
    /// the weights are not negative and the energies ascending.
    #[test]
    fn a_local_minimum_is_reported() {
        let (beta, n) = (10.0, 256);
        let data: Vec<Complex> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, (2 * k + 1) as f64 * PI / beta);
                Complex::from(0.8) / (z - Complex::from(0.5))
                    - Complex::from(0.6) / (z - Complex::from(-1.0))
            })
            .collect();
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let fit = fit_star(beta, &data, &grid, 3, &BathFitOpts::default()).expect("fit");
        assert_eq!(fit.status, FitStatus::LocalMinimum);
        assert!(fit.residual > 1e-3, "{}", fit.residual);
        assert!(fit.weights.iter().all(|&w| w >= 0.0));
        assert!(fit.energies.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    /// A fit without a pole, an empty start, settings that are not
    /// positive and data that cannot be fitted are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let (beta, n) = (10.0, 64);
        let data = matsubara(&[(0.0, 1.0)], beta, n);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let opts = BathFitOpts::default();
        assert!(matches!(
            fit_star(beta, &data, &grid, 0, &opts),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            fit_star(-1.0, &data, &grid, 2, &opts),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            refine_star(beta, &data, &[], &opts),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            refine_star(
                beta,
                &data,
                &[(0.0, 1.0)],
                &BathFitOpts {
                    tolerance: 0.0,
                    ..opts
                }
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A fitted bath is JSON and comes back, its energies, weights,
    /// residual and status; a weight without an energy, a negative
    /// weight and energies out of order are refused. The status and the
    /// settings are JSON too.
    #[test]
    fn a_fit_is_json_and_comes_back() {
        let fit = BathFit {
            energies: vec![-1.0, 2.0],
            weights: vec![0.5, 0.25],
            residual: 1e-12,
            status: FitStatus::Solved,
        };
        let json = serde_json::to_string(&fit).expect("serialize");
        assert_eq!(
            json,
            r#"{"energies":[-1.0,2.0],"weights":[0.5,0.25],"residual":1e-12,"status":"Solved"}"#
        );
        let back: BathFit = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.energies, fit.energies);
        assert_eq!(back.weights, fit.weights);
        assert_eq!(back.residual, fit.residual);
        assert_eq!(back.status, fit.status);
        let value = serde_json::to_value(&fit).expect("value");
        for (field, bad) in [
            ("weights", serde_json::json!([0.5])),
            ("weights", serde_json::json!([0.5, -0.25])),
            ("energies", serde_json::json!([2.0, -1.0])),
            ("residual", serde_json::json!(-1.0)),
        ] {
            let mut broken = value.clone();
            broken[field] = bad;
            let err = serde_json::from_value::<BathFit>(broken).expect_err(field);
            assert!(err.to_string().contains("BathFit"), "{err}");
        }
        assert_eq!(
            serde_json::to_string(&FitStatus::LocalMinimum).expect("status"),
            r#""LocalMinimum""#
        );
        let opts = BathFitOpts::new();
        let back: BathFitOpts = serde_json::to_string(&opts)
            .map(|json| serde_json::from_str(&json).expect("settings"))
            .expect("settings");
        assert_eq!(
            (back.tolerance, back.max_steps),
            (opts.tolerance, opts.max_steps)
        );
    }
}
