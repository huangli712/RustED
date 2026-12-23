//
// Project : RustED (风荷)
// File    : examples/screening/atomic.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-site benchmarks against the closed forms and the
//           published NCA results
//

//! The single site, which a pulse cannot excite: the bosonic modes
//! against closed forms, at the parameters of the published NCA results.

use std::error::Error;
use std::f64::consts::PI;

use fir::complex::Complex;

use rusted::spectroscopy::CoreHolePhonon;

use rusted::spectroscopy::xas_vibronic;

use crate::model::{Core, Mode, Target};
use crate::spectra::Solved;
use crate::tables::{Table, Tables};

use crate::Check;
use crate::model::{core_phonon, site};
use crate::spectra::{absorption_options, centroid, compare, cut, grid, integral, peak};
use crate::tables::{f, s, u};

/// The single-site benchmarks, their tables and their checks.
pub fn run(tables: &Tables) -> Result<Vec<Check>, Box<dyn Error>> {
    let mut checks = Vec::new();
    let mut xas = tables.open("atomic_xas", &["case", "omega", "intensity", "reference"])?;
    let mut lines = tables.open(
        "atomic_lines",
        &[
            "case",
            "m",
            "omega",
            "weight",
            "rixs",
            "reference",
            "omega_in",
        ],
    )?;
    let mut scattering = tables.open(
        "atomic_rixs",
        &["case", "omega_in", "loss", "intensity", "reference"],
    )?;
    let mut peaks = tables.open(
        "atomic_peaks",
        &["case", "peak", "mean", "redshift", "e_ex"],
    )?;
    let mut modes = tables.open(
        "bath_modes",
        &[
            "case",
            "mode",
            "omega",
            "coupling_sq",
            "lambda",
            "relaxation",
            "tail",
            "dimension",
        ],
    )?;
    golez(
        &mut xas,
        &mut lines,
        &mut scattering,
        &mut peaks,
        &mut checks,
    )?;
    werner_eckstein(&mut xas, &mut scattering, &mut checks)?;
    core_hole(&mut xas, &mut scattering, &mut checks)?;
    damped(&mut xas, &mut scattering, &mut modes, &mut checks)?;
    Ok(checks)
}

/// The unit Lorentzian of the half width `gamma`.
fn lorentzian(x: f64, gamma: f64) -> f64 {
    (gamma / PI) / (x * x + gamma * gamma)
}

/// The unit Gaussian of the standard deviation `sigma`.
fn gaussian(x: f64, sigma: f64) -> f64 {
    (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
}

/// The Poisson weight `e^{-lambda} lambda^m / m!`.
fn poisson_weight(lambda: f64, m: usize) -> f64 {
    let mut weight = (-lambda).exp();
    for k in 1..=m {
        weight *= lambda / k as f64;
    }
    weight
}

/// The absorption of the harmonic screening mode of Golež, Paprotzki,
/// Werner and Eckstein, PRB 111, 045147 (2025), Eq. (15): the lines
/// `first + m omega0`, `m` phonons left in the final state, of the
/// Poisson weights of the parameter `lambda`, each a unit Lorentzian of
/// the half width `gamma`.
fn poisson(omega: f64, first: f64, omega0: f64, lambda: f64, gamma: f64) -> f64 {
    let mut sum = 0.0;
    for m in 0..400 {
        let weight = poisson_weight(lambda, m);
        if weight < 1e-16 {
            break;
        }
        sum += weight * lorentzian(omega - first - m as f64 * omega0, gamma);
    }
    sum
}

/// The smallest phonon number beyond which the Poisson distribution of
/// the parameter `lambda` carries less than `tail`.
fn phonon_cap(lambda: f64, tail: f64) -> usize {
    let mut n = 1;
    while 1.0 - (0..=n).map(|m| poisson_weight(lambda, m)).sum::<f64>() > tail {
        n += 1;
    }
    n
}

/// The points and the weights of Simpson's rule on `[0, t_max]` with the
/// even number `n` of the steps.
fn simpson(n: usize, t_max: f64) -> (f64, Vec<f64>) {
    let dt = t_max / n as f64;
    let weights = (0..=n)
        .map(|k| match k {
            k if k == 0 || k == n => dt / 3.0,
            k if k % 2 == 1 => 4.0 * dt / 3.0,
            _ => 2.0 * dt / 3.0,
        })
        .collect();
    (dt, weights)
}

/// The absorption that puts a valence electron on a level coupled to the
/// independent bosonic modes `(omega_a, g_a)`, per absorption path and
/// of unit area: the oscillator of every mode in its thermal state at
/// the inverse temperature `beta` before the absorption, the core hole
/// of the half width `gamma`, by Simpson's rule in time,
/// `Re integral_0^inf dt e^{i (omega - e_ex + shift) t - gamma t} exp(phi(t))`
/// with `shift = sum_a g_a^2 / omega_a` and
/// `phi(t) = -sum_a lambda_a [(1 - cos(omega_a t)) coth(beta omega_a / 2) + i sin(omega_a t)]`,
/// `lambda_a = (g_a / omega_a)^2`.
fn independent_boson(
    omega: &[f64],
    e_ex: f64,
    modes: &[(f64, f64)],
    beta: f64,
    gamma: f64,
) -> Vec<f64> {
    let shift: f64 = modes.iter().map(|&(w, g)| g * g / w).sum();
    let modes: Vec<(f64, f64, f64)> = modes
        .iter()
        .map(|&(w, g)| (w, (g / w) * (g / w), 1.0 / (0.5 * beta * w).tanh()))
        .collect();
    let n = 200_000;
    let (dt, weights) = simpson(n, 40.0 / gamma);
    // the boson factor of every time, shared by the energies
    let factor: Vec<Complex> = (0..=n)
        .map(|k| {
            let t = k as f64 * dt;
            let mut phase = Complex::ZERO;
            for &(w, lambda, coth) in &modes {
                phase -= Complex::new(
                    lambda * (1.0 - (w * t).cos()) * coth,
                    lambda * (w * t).sin(),
                );
            }
            Complex::from_polar(phase.re.exp(), phase.im)
        })
        .collect();
    omega
        .iter()
        .map(|&w| {
            let mut sum = Complex::ZERO;
            for k in 0..=n {
                let t = k as f64 * dt;
                let kernel = factor[k].scale(weights[k])
                    * Complex::from_polar((-gamma * t).exp(), (w - e_ex + shift) * t);
                sum += kernel;
            }
            sum.re / PI
        })
        .collect()
}

/// The RIXS of a single bosonic mode of the frequency `omega0` whose
/// coupling to the valence charge changes by `g` while the core hole is
/// there, the oscillator in its vacuum before the absorption: the
/// weights `|A_m(omega_in)|^2` of the `m`-th phonon level of the final
/// state, `m` up to `m_max`, the amplitude being the integral
/// `A_m = integral_0^inf dt e^{i (omega_in - e_ex) t - gamma t} e^{i lambda (omega0 t - sin(omega0 t))} e^{-|alpha|^2 / 2} alpha^m / sqrt(m!)`
/// with `lambda = (g / omega0)^2` and
/// `alpha(t) = (g / omega0) (1 - e^{-i omega0 t})`, the displaced
/// oscillator of the intermediate state, by Simpson's rule in time.
fn atomic_rixs(
    omega_in: &[f64],
    e_ex: f64,
    omega0: f64,
    g: f64,
    gamma: f64,
    m_max: usize,
) -> Vec<Vec<f64>> {
    let lambda = (g / omega0).powi(2);
    let n = 200_000;
    let (dt, weights) = simpson(n, 40.0 / gamma);
    let factor: Vec<Complex> = (0..=n)
        .map(|k| {
            let x = omega0 * k as f64 * dt;
            Complex::from_polar((-lambda * (1.0 - x.cos())).exp(), lambda * (x - x.sin()))
        })
        .collect();
    omega_in
        .iter()
        .map(|&w| {
            let mut amplitude_sums = vec![Complex::ZERO; m_max + 1];
            for k in 0..=n {
                let t = k as f64 * dt;
                let x = omega0 * t;
                let kernel = factor[k].scale(weights[k])
                    * Complex::from_polar((-gamma * t).exp(), (w - e_ex) * t);
                let alpha = Complex::new((g / omega0) * (1.0 - x.cos()), (g / omega0) * x.sin());
                let mut amplitude = kernel;
                amplitude_sums[0] += amplitude;
                for (sum, m) in amplitude_sums.iter_mut().skip(1).zip(1..) {
                    amplitude *= alpha.scale(1.0 / (m as f64).sqrt());
                    *sum += amplitude;
                }
            }
            amplitude_sums.iter().map(|z| z.abs_sqr()).collect()
        })
        .collect()
}

/// A curve with the reference of its every point.
fn curve(
    table: &mut Table,
    case: &str,
    omega: &[f64],
    found: &[f64],
    reference: &[f64],
) -> std::io::Result<()> {
    for k in 0..omega.len() {
        table.row(&[s(case), f(omega[k]), f(found[k]), f(reference[k])])?;
    }
    Ok(())
}

/// The minimal model of Golež, Paprotzki, Werner and Eckstein, PRB 111,
/// 045147 (2025), Eqs. (11) and (15): one d electron on the level
/// `-U / 2`, no screening excitation, the screening mode of the coupling
/// `gamma` to `n_d - 1`. The unit of energy is `gamma^2 / omega0`, fixed
/// to `1`: the static redshift `gamma^2 / omega0` of `1` and
/// `lambda = (gamma / omega0)^2 = 1 / omega0`, at the frequencies
/// `omega0` of their Fig. 8, `0.09` to `4`; the inverse temperature `100`
/// in units of `omega0`, the core-hole half width `0.1` (their Fig. 8:
/// the exact spectrum against NCA). The absorption is the Poisson
/// series; the scattering carries the atomic amplitudes.
fn golez(
    xas: &mut Table,
    lines: &mut Table,
    scattering: &mut Table,
    peaks: &mut Table,
    checks: &mut Vec<Check>,
) -> Result<(), Box<dyn Error>> {
    let (repulsion, gamma) = (8.0, 0.1);
    let e_ex = repulsion / 2.0;
    for omega0 in [0.09f64, 0.25, 0.49, 0.81, 1.0, 2.25, 4.0] {
        // the unit of energy: `gamma^2 / omega0 = 1`
        let g = omega0.sqrt();
        let lambda = 1.0 / omega0;
        let tail = lambda + 8.0 * lambda.sqrt() + 4.0;
        let case = format!("golez_omega{omega0:.2}");
        // the bare phonon levels the excited states of the displaced
        // oscillator occupy reach beyond the phonon numbers of its lines
        let n_max = (4.0 * (lambda + 8.0 * lambda.sqrt()) + 32.0) as usize;
        let cluster = site(
            &case,
            -repulsion / 2.0,
            repulsion,
            1,
            Core {
                eps: 0.0,
                u: 0.0,
                u_cd: 0.0,
            },
            vec![Mode {
                omega: omega0,
                g: -g,
                n_max,
                target: Target::Site(0),
                offset: 1.0,
            }],
        );
        let solved = Solved::new(cluster.build()?)?;
        // the exact spectrum of the paper is at zero temperature
        let thermal = solved.thermal(100.0 / omega0)?;
        let shift = g * g / omega0;
        // the step resolves the core-hole half width, which is `0.1` in
        // these units at every frequency `omega0`. The grid is symmetric
        // about `e_ex`: the first moment of Lorentzian lines diverges
        // logarithmically, so on an asymmetric grid the mean of the
        // distribution moves (by `0.09` at `omega0 = 4` on a grid reaching
        // `2` above the last line and `3` below the first)
        let half = (shift + 2.0).max(tail * omega0 - shift + 2.0);
        let omega = grid(e_ex - half, e_ex + half, 0.01);
        let found = solved.absorption(&thermal, &omega, gamma)?;
        let reference: Vec<f64> = omega
            .iter()
            .map(|&w| poisson(w, e_ex - shift, omega0, lambda, gamma))
            .collect();
        let (gap, top) = compare(&found.intensity, &reference);
        checks.push(Check::new(
            format!("{case}: the absorption against the Poisson series, Eq. (15)"),
            gap / top,
            1e-9,
        ));
        curve(xas, &case, &omega, &found.intensity, &reference)?;
        // the peak and the mean of the distribution over the grid, and the
        // static redshift of the paper
        let (position, _) = peak(&found, f64::NEG_INFINITY, f64::INFINITY)
            .ok_or("the minimal model does not absorb")?;
        let mean = centroid(&found, f64::NEG_INFINITY, f64::INFINITY)
            .ok_or("the minimal model does not absorb")?;
        peaks.row(&[s(&case), f(position), f(mean), f(e_ex - shift), f(e_ex)])?;

        // the scattering at the maximum of the absorption and around it
        let m_max = tail as usize;
        let at = peak(&found, f64::NEG_INFINITY, f64::INFINITY)
            .map(|p| p.0)
            .unwrap_or(e_ex - shift);
        let omega_in = grid(at - 2.0 * omega0, at + 2.0 * omega0, 0.2 * omega0);
        let sigma = 0.03 * omega0;
        let map = solved.scattering(
            &thermal,
            &omega_in,
            &loss(m_max, omega0),
            gamma,
            sigma,
            true,
        )?;
        let reference = atomic_rixs(&omega_in, e_ex, omega0, g, gamma, m_max);
        let top = reference.iter().flatten().cloned().fold(0.0, f64::max);
        let mut gap: f64 = 0.0;
        for (i, weights) in reference.iter().enumerate() {
            let slice = cut(&map, i);
            for (m, &expected) in weights.iter().enumerate() {
                let found = integral(
                    &slice,
                    (m as f64 - 0.35) * omega0,
                    (m as f64 + 0.35) * omega0,
                );
                gap = gap.max((found - expected).abs());
            }
        }
        checks.push(Check::new(
            format!("{case}: the RIXS weights against the atomic amplitudes"),
            gap / top,
            1e-8,
        ));
        let i = omega_in
            .iter()
            .position(|w| (w - at).abs() < 0.05 * omega0)
            .unwrap_or(omega_in.len() / 2);
        let slice = cut(&map, i);
        for (j, &ell) in map.loss.iter().enumerate() {
            let reference_j: f64 = (0..=m_max)
                .map(|m| reference[i][m] * gaussian(ell - m as f64 * omega0, sigma))
                .sum();
            scattering.row(&[
                s(&case),
                f(omega_in[i]),
                f(ell),
                f(slice.intensity[j]),
                f(reference_j),
            ])?;
        }
        for (m, &expected) in reference[i].iter().enumerate() {
            let weight = integral(
                &slice,
                (m as f64 - 0.35) * omega0,
                (m as f64 + 0.35) * omega0,
            );
            lines.row(&[
                s(&case),
                u(m),
                f(e_ex - shift + m as f64 * omega0),
                f(poisson_weight(lambda, m)),
                f(weight),
                f(expected),
                f(omega_in[i]),
            ])?;
        }
    }
    Ok(())
}

/// The losses of the phonon levels `0..=m_max` of the mode `omega0`.
fn loss(m_max: usize, omega0: f64) -> Vec<f64> {
    grid(-0.3 * omega0, (m_max as f64 + 0.5) * omega0, 0.02 * omega0)
}

/// The impurity of Werner and Eckstein, PRB 104, 085155 (2021), Eqs.
/// (3)-(5): the levels `-4` and `-14`, `U = 8.5`, `U_c = U_cd = 0.5`,
/// the phonon of the frequency `1` coupled by `g` to the total charge
/// `n_d + n_c`, `beta = 5`. The core hole leaves the displacement of the
/// oscillator what it was: one absorption line at `18`, whatever `g`, and
/// no inelastic scattering.
fn werner_eckstein(
    xas: &mut Table,
    scattering: &mut Table,
    checks: &mut Vec<Check>,
) -> Result<(), Box<dyn Error>> {
    for g in [0.5, 1.0] {
        let case = format!("we_g{g:.1}");
        let cluster = site(
            &case,
            -4.0,
            8.5,
            1,
            Core {
                eps: -14.0,
                u: 0.5,
                u_cd: 0.5,
            },
            vec![Mode {
                omega: 1.0,
                g,
                n_max: 12,
                target: Target::Charge(0),
                offset: 0.0,
            }],
        );
        let solved = Solved::new(cluster.build()?)?;
        let thermal = solved.thermal(5.0)?;
        let omega = grid(16.0, 20.0, 0.01);
        let found = solved.absorption(&thermal, &omega, 0.1)?;
        let reference: Vec<f64> = omega.iter().map(|&w| lorentzian(w - 18.0, 0.1)).collect();
        let (gap, top) = compare(&found.intensity, &reference);
        checks.push(Check::new(
            format!("{case}: one absorption line at 18, against the unit Lorentzian"),
            gap / top,
            1e-9,
        ));
        curve(xas, &case, &omega, &found.intensity, &reference)?;

        let omega_in = [17.8, 18.0, 18.2];
        let losses = grid(-1.0, 6.0, 0.025);
        let with = solved.scattering(&thermal, &omega_in, &losses, 0.2, 0.05, true)?;
        let without = solved.scattering(&thermal, &omega_in, &losses, 0.2, 0.05, false)?;
        let top = with.intensity.iter().flatten().cloned().fold(0.0, f64::max);
        let inelastic = without
            .intensity
            .iter()
            .flatten()
            .cloned()
            .fold(0.0, f64::max);
        checks.push(Check::new(
            format!("{case}: the inelastic RIXS against the elastic peak"),
            inelastic / top,
            1e-10,
        ));
        let slice = cut(&with, 1);
        for (j, &ell) in losses.iter().enumerate() {
            scattering.row(&[s(&case), f(18.0), f(ell), f(slice.intensity[j]), f(0.0)])?;
        }
    }
    Ok(())
}

/// The core-hole phonon, the control of the clusters: one d electron on
/// the level `-2` with `U = 4`, the core-valence repulsion `1`, the
/// phonon of the frequency `1` coupled by `0.5` to the number of core
/// holes. The absorption is the Franck-Condon series of `xas_vibronic`
/// and the independent boson form; the scattering shows its progressions.
fn core_hole(
    xas: &mut Table,
    scattering: &mut Table,
    checks: &mut Vec<Check>,
) -> Result<(), Box<dyn Error>> {
    let (m, omega0, gamma) = (0.5, 1.0, 0.2);
    let case = "corehole_site";
    let core = Core {
        eps: 0.0,
        u: 0.0,
        u_cd: 1.0,
    };
    let cluster = site(case, -2.0, 4.0, 1, core, vec![core_phonon(m, 12)]);
    let solved = Solved::new(cluster.build()?)?;
    let thermal = solved.thermal(100.0)?;
    let omega = grid(-1.0, 8.0, 0.01);
    let found = solved.absorption(&thermal, &omega, gamma)?;
    // the absorption puts the core electron on the d level: `eps_d + U`
    let reference = independent_boson(&omega, -2.0 + 4.0, &[(omega0, m)], 100.0, gamma);
    let (gap, top) = compare(&found.intensity, &reference);
    checks.push(Check::new(
        "corehole_site: the absorption against the independent boson form".to_owned(),
        gap / top,
        1e-9,
    ));
    // the electronic companion and its Franck-Condon series
    let bare = Solved::new(site(case, -2.0, 4.0, 1, core, Vec::new()).build()?)?;
    let series = xas_vibronic(
        &bare.thermal(100.0)?,
        &bare.hole,
        &bare.model.d,
        &CoreHolePhonon {
            omega0,
            coupling: m,
            n_max: 24,
        },
        &absorption_options(&omega, gamma),
    )?;
    let (gap, top) = compare(&found.intensity, &series.intensity);
    checks.push(Check::new(
        "corehole_site: the absorption against the Franck-Condon series".to_owned(),
        gap / top,
        5e-6,
    ));
    curve(xas, case, &omega, &found.intensity, &reference)?;

    let at = peak(&found, f64::NEG_INFINITY, f64::INFINITY)
        .map(|p| p.0)
        .unwrap_or(0.0);
    let losses = grid(-1.0, 6.0, 0.025);
    let map = solved.scattering(&thermal, &[at], &losses, gamma, 0.05, true)?;
    let slice = cut(&map, 0);
    for (j, &ell) in losses.iter().enumerate() {
        scattering.row(&[s(case), f(at), f(ell), f(slice.intensity[j]), f(0.0)])?;
    }
    Ok(())
}

/// The bosonic modes of the damped oscillator of Paprotzki and Eckstein,
/// PRB 112, 205126 (2025), Eq. (32): the spectrum `A_b` of the frequency
/// `omega0` and the width `delta`, coupled by `gamma` to the valence
/// density, cut into `n` modes of an equal relaxation energy: the
/// coupling squared of a mode is the spectral weight
/// `J = 2 gamma^2 A_b` of its bin and its frequency that weight over the
/// relaxation energy of the bin, the integral of `J / omega`. The bins
/// end where the relaxation energy beyond them is below `1e-5` of the
/// whole, `gamma^2 omega0 / (omega0^2 + delta^2)`.
fn bath(gamma: f64, omega0: f64, delta: f64, n: usize) -> Vec<(f64, f64)> {
    let l = |x: f64| delta / (x * x + delta * delta);
    let j = |w: f64| (gamma * gamma / PI) * (l(w - omega0) - l(w + omega0));
    let step = 0.001;
    let points: Vec<f64> = (0..=80_000).map(|k| step * k as f64).collect();
    let relaxation: Vec<f64> = points
        .iter()
        .map(|&w| {
            if w == 0.0 {
                (gamma * gamma / PI) * 4.0 * omega0 * delta
                    / (omega0 * omega0 + delta * delta).powi(2)
            } else {
                j(w) / w
            }
        })
        .collect();
    let spectrum: Vec<f64> = points.iter().map(|&w| j(w)).collect();
    let mut cumulative = vec![0.0];
    for k in 1..points.len() {
        let last = cumulative[k - 1];
        cumulative.push(last + 0.5 * (relaxation[k - 1] + relaxation[k]) * step);
    }
    let whole = gamma * gamma * omega0 / (omega0 * omega0 + delta * delta);
    let end = cumulative
        .iter()
        .position(|&c| c >= whole * (1.0 - 1e-5))
        .unwrap_or(points.len() - 1);
    let part = cumulative[end] / n as f64;
    let mut edges = vec![0];
    for i in 1..n {
        let target = part * i as f64;
        edges.push(cumulative.iter().position(|&c| c >= target).unwrap_or(end));
    }
    edges.push(end);
    (0..n)
        .map(|i| {
            let (a, b) = (edges[i], edges[i + 1]);
            let mut weight = 0.0;
            for k in a + 1..=b {
                weight += 0.5 * (spectrum[k - 1] + spectrum[k]) * step;
            }
            let relaxation = cumulative[b] - cumulative[a];
            (weight / relaxation, weight)
        })
        .collect()
}

/// The damped screening mode of Paprotzki and Eckstein, PRB 112, 205126
/// (2025), Eqs. (1) and (32): the empty valence level, `E_ex = 0`, the
/// oscillator of `Omega0` damped by `delta`, coupled by `gamma`,
/// `beta = 50` and the core-hole half width `0.1`, at the four points of
/// their Fig. 9, the panels (a) to (d): `(Omega0, gamma)` of `(0.4,
/// 0.716)`, `(0.4, 0.5)`, `(1, 0.79)` and `(1, 0.5)`, all at `delta =
/// 0.5`, the parameters written in the headers of their figure data (ZFDM
/// repository, record 18067). The three discrete modes reproduce the
/// independent boson form of the bath.
fn damped(
    xas: &mut Table,
    scattering: &mut Table,
    modes: &mut Table,
    checks: &mut Vec<Check>,
) -> Result<(), Box<dyn Error>> {
    let gamma = 0.1;
    let core = Core {
        eps: 0.0,
        u: 0.0,
        u_cd: 0.0,
    };
    // `(omega0, gamma, delta)`, the panels (a) to (d)
    for (omega0, coupling, delta) in [
        (0.4, 0.716, 0.5),
        (0.4, 0.5, 0.5),
        (1.0, 0.79, 0.5),
        (1.0, 0.5, 0.5),
    ] {
        let case = format!("bath_omega{omega0:.1}_gamma{coupling:.3}_delta{delta:.1}");
        let bath = bath(coupling, omega0, delta, 3);
        let relaxation: f64 = bath.iter().map(|&(w, g2)| g2 / w).sum();
        checks.push(Check::new(
                format!("{case}: the relaxation energy of the modes against gamma^2 omega0 / (omega0^2 + delta^2)"),
                (relaxation - coupling * coupling * omega0 / (omega0 * omega0 + delta * delta)).abs()
                    / relaxation,
                1e-4,
            ));
        // the phonon numbers of the modes: three above the smallest
        // number whose Poisson tail is below `tail`, because the
        // excited states of the displaced oscillators reach beyond
        // the phonon numbers of their lines; `tail` is relaxed until
        // a block holds at most 2000 states
        let mut tail = 1e-9;
        let (bosons, dimension) = loop {
            let bosons: Vec<Mode> = bath
                .iter()
                .map(|&(w, g2)| Mode {
                    omega: w,
                    g: -g2.sqrt(),
                    n_max: phonon_cap(g2 / (w * w), tail) + 3,
                    target: Target::Site(0),
                    offset: 0.0,
                })
                .collect();
            let dimension: usize = bosons.iter().map(|b| b.n_max + 1).product();
            if dimension <= 2_000 {
                break (bosons, dimension);
            }
            tail *= 3.0;
        };
        println!("{case}: {dimension} states in a block, phonon tail {tail:.1e}");
        for (a, &(w, g2)) in bath.iter().enumerate() {
            modes.row(&[
                s(&case),
                u(a),
                f(w),
                f(g2),
                f(g2 / (w * w)),
                f(g2 / w),
                f(tail),
                u(dimension),
            ])?;
        }
        let cluster = site(&case, 0.0, 0.0, 0, core, bosons);
        let solved = Solved::new(cluster.build()?)?;
        let thermal = solved.thermal(50.0)?;
        // the step resolves the core-hole half width `0.1`
        let omega = grid(-4.0, 8.0, 0.01);
        let found = solved.absorption(&thermal, &omega, gamma)?;
        // two spin paths leave the empty level
        let oscillators: Vec<(f64, f64)> = bath.iter().map(|&(w, g2)| (w, g2.sqrt())).collect();
        let reference: Vec<f64> = independent_boson(&omega, 0.0, &oscillators, 50.0, gamma)
            .iter()
            .map(|x| 2.0 * x)
            .collect();
        let (gap, top) = compare(&found.intensity, &reference);
        // the limit is that of the relaxation energy above: the excited
        // states of a displaced oscillator spread over the bare phonon
        // numbers, `m + lambda` of mean and `sqrt(lambda (2m + 1))` of
        // width for the state `m`, so three levels above the Poisson cap
        // cut the Franck-Condon weights of the lines near the cap. At the
        // point of the softest mode this misses `3.5e-5` of the peak with
        // 1920 states in a block, `3e-8` with nine levels more, 3861
        // states; the independent boson form is the exact curve of the
        // comparison with the published NCA
        checks.push(Check::new(
            format!("{case}: the absorption against the independent boson form of the three modes"),
            gap / top,
            1e-4,
        ));
        curve(xas, &case, &omega, &found.intensity, &reference)?;

        let at = peak(&found, f64::NEG_INFINITY, f64::INFINITY)
            .map(|p| p.0)
            .unwrap_or(0.0);
        let losses = grid(-1.0, 8.0, 0.05);
        let map = solved.scattering(&thermal, &[at], &losses, gamma, 0.05, true)?;
        let slice = cut(&map, 0);
        for (j, &ell) in losses.iter().enumerate() {
            scattering.row(&[s(&case), f(at), f(ell), f(slice.intensity[j]), f(0.0)])?;
        }
    }
    Ok(())
}
