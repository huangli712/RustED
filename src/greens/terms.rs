//
// Project : RustED (风荷)
// File    : src/greens/terms.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the materialized Lehmann terms of one channel: their
//           construction, with the optional pruning of terms and merging
//           of poles, and their evaluation
//

use std::f64::consts::PI;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices};

use crate::error::Error;
use crate::spectral::MatsubaraAxis;

use crate::spectral::{check_eta, check_retarded_grid};

/// The terms of one target eigenstate with its weight.
#[derive(Clone, Debug)]
pub(super) struct LehmannRow {
    /// Shifted energy `E_m - E_min` of the target eigenstate.
    pub(super) em: f64,

    /// Its thermal weight `exp(-beta (E_m - E_min))`, zero when masked.
    pub(super) wm: f64,

    /// Whether the weight of the target eigenstate is masked: the row
    /// is then no origin of a trace.
    pub(super) masked: bool,

    /// One term per source eigenstate.
    pub(super) terms: Vec<LehmannTerm>,
}

/// The term `c exp(-(beta - tau) (E_m - E_min)) exp(-tau (E_n -
/// E_min))` of the imaginary-time Green's function, a pole at
/// `E_n - E_m`.
#[derive(Clone, Copy, Debug)]
pub(super) struct LehmannTerm {
    /// Shifted energy `E_n - E_min` of the source eigenstate.
    pub(super) en: f64,

    /// The kernel element `<m|c_a|n><n|c^dag_b|m>`.
    pub(super) coeff: Complex,

    /// The thermal weight `w_m + w_n`, a masked end counting zero.
    pub(super) weight: f64,

    /// The coefficient times the weight: the residue at the pole, the
    /// real part being the strength in the spectral function.
    pub(super) strength: Complex,

    /// The coefficient times the weight before the masking: the
    /// residue of the pole in the Matsubara transform of `LehmannTerms::tau`,
    /// which leaves the weights of the states met on the way unchanged.
    pub(super) matsubara: Complex,

    /// Whether the weight of the source eigenstate is masked.
    pub(super) masked: bool,
}

/// The terms of one channel of a Lehmann representation, materialized
/// row by row, with the approximations of the options applied and
/// their error bounds. A zero tolerance switches its approximation
/// off: the evaluations are then those of `SingleParticleGreen`, bit by bit. The
/// weights are taken as stored, a merged term is not one of a single
/// pair of eigenstates.
///
/// A state whose weight is masked (`ThermalState::truncate`) keeps
/// its terms with the weight zero: they count for `retarded`,
/// `spectral_function` and `moment`, which weight both ends, and are
/// left out by `tau` and `imfreq`, which take it as the origin of the
/// trace; the poles touching a masked state are not merged.
#[derive(Clone, Debug)]
pub struct LehmannTerms {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The rows, in the traversal order of the representation.
    pub(super) rows: Vec<LehmannRow>,

    /// Number of terms before the approximations.
    pub(super) original: usize,

    /// Sum of `|c| (w_m + w_n)` over the pruned terms.
    pub(super) pruned: f64,

    /// Sum over the merged groups of their pole spread, times
    /// `exp(beta * spread)` and the sum of `|c| (w_m + w_n)` over the
    /// group.
    pub(super) merged: f64,

    /// Sum of `w_m + w_n` over the terms dropped by the thermal cutoff.
    pub(super) omitted: f64,
}

/// Optional approximations applied only when building a channel's term
/// list. The default preserves every pole and coefficient.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoleReductionOpts {
    /// Maximum separation from the first pole in a merged group.
    pub pole_tol: f64,
    /// Prune terms at or below this normalized absolute strength.
    pub coeff_tol: f64,
    /// Prune terms with both endpoint populations below this value.
    pub thermal_cutoff: f64,
}

/// A term located by its pole, while poles are merged.
struct MergedTerm {
    /// The pole `E_n - E_m`.
    omega: f64,

    /// Shifted energy of the target eigenstate.
    em: f64,

    /// The coefficient.
    coeff: Complex,

    /// The thermal weight `w_m + w_n`.
    weight: f64,
}

impl LehmannTerms {
    /// Number of terms, the approximations applied.
    pub fn len(&self) -> usize {
        self.rows.iter().map(|row| row.terms.len()).sum()
    }

    /// Whether the list holds no term.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of terms before the approximations.
    pub fn original_len(&self) -> usize {
        self.original
    }

    /// Upper bound of the error of `Self::tau` on `[0, beta]`: the
    /// pruned coefficients and `beta` times the merged-pole bound. The
    /// thermal cutoff is not covered, it guarantees `Self::omitted_weight`
    /// only.
    pub fn tau_error(&self) -> f64 {
        (self.pruned + self.beta * self.merged) / self.z_shift
    }

    /// Upper bound of the error of `Self::spectral_function` with the
    /// half width `eta`: the pruned coefficients times the bound `1 /
    /// eta` of the Lorentzian kernel and the merged-pole bound times
    /// the smaller of the bounds `1 / eta^2` of the derivative of the
    /// retarded kernel and `3 sqrt(3) / (8 eta^2)` of the derivative of
    /// the Lorentzian, over `pi`. The thermal cutoff is not covered.
    pub fn spectral_error(&self, eta: f64) -> f64 {
        // the merged weights and the slope of the Lorentzian are divided
        // by `eta` one after the other: `eta^2` may underflow
        let slope = 0.649_519_052_838_329 / eta;
        (self.pruned / eta + (self.merged / eta) * slope) / (PI * self.z_shift)
    }

    /// The pruned coefficients `sum |c| (w_m + w_n) / Z_shift`.
    pub fn prune_bound(&self) -> f64 {
        self.pruned / self.z_shift
    }

    /// The merged-pole bound: the sum over the groups of their pole
    /// spread times the coefficient sum, divided by `Z_shift`.
    pub fn merge_bound(&self) -> f64 {
        self.merged / self.z_shift
    }

    /// The thermal weight dropped by the cutoff,
    /// `sum (w_m + w_n) / Z_shift` over the dropped terms.
    pub fn omitted_weight(&self) -> f64 {
        self.omitted / self.z_shift
    }

    /// `G(tau)` on the `grid`, as `SingleParticleGreen::tau` evaluates it: the
    /// values are independent sums, evaluated at the same time with the
    /// feature `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `tau` outside `[0, beta]`.
    pub fn tau(&self, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "LehmannTerms::tau: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| self.at(grid[k]));
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid.iter().map(|&tau| self.at(tau)).collect();
        Ok(out)
    }

    /// `G(tau)` at one `tau`: the sum over the rows of terms.
    fn at(&self, tau: f64) -> Complex {
        let mut sum = Complex::ZERO;
        for pair in &self.rows {
            // a masked state is no origin of a trace
            if pair.masked {
                continue;
            }
            let row = (-(self.beta - tau) * pair.em).exp();
            if row == 0.0 {
                continue;
            }
            let mut acc = Complex::ZERO;
            for term in &pair.terms {
                acc += term.coeff.scale((-tau * term.en).exp());
            }
            sum += acc.scale(row);
        }
        sum.scale(-1.0 / self.z_shift)
    }

    /// The spectral function on the `grid` with a Lorentzian of the
    /// half width `eta`, as `SingleParticleGreen::spectral_function` evaluates it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a non-positive or non-finite
    /// `eta` or a non-finite frequency.
    pub fn spectral_function(&self, grid: &[f64], eta: f64) -> Result<Vec<f64>, Error> {
        check_eta("LehmannTerms::spectral_function", eta)?;
        for &omega in grid {
            if !omega.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "LehmannTerms::spectral_function: the frequency {omega} is not finite"
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<f64> = map_indices(available_threads(), grid.len(), |k| {
            self.spectral_at(grid[k], eta)
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<f64> = grid
            .iter()
            .map(|&omega| self.spectral_at(omega, eta))
            .collect();
        Ok(out)
    }

    /// The spectral function at one `omega` with the Lorentzian of the
    /// half width `eta`: the sum over the terms.
    fn spectral_at(&self, omega: f64, eta: f64) -> f64 {
        let mut acc = 0.0f64;
        for pair in &self.rows {
            for term in &pair.terms {
                let strength = term.strength.re;
                if strength == 0.0 {
                    continue;
                }
                let d = omega + (pair.em - term.en);
                acc += strength * eta / (d * d + eta * eta);
            }
        }
        acc / (PI * self.z_shift)
    }

    /// `G(i omega_n)` at the Matsubara indices `ns`: the transform of
    /// `G(tau)` of `Self::tau` over `[0, beta]`, the sum of
    /// `(1/Z) (w_m + w_n) K_mn / (i omega_n - (E_n - E_m))` over the terms
    /// whose target eigenstate `m` is not masked, the weights being
    /// those before the masking. The values are independent sums,
    /// evaluated at the same time with the feature `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for `beta = 0`, an index outside
    /// `[-2^52, 2^52]` or a frequency that overflows.
    pub fn imfreq(&self, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        let axis = MatsubaraAxis::new(self.beta)?;
        let grid: Vec<_> = ns
            .iter()
            .map(|&n| axis.fermionic(n))
            .collect::<Result<_, _>>()?;
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| {
            self.imfreq_at(Complex::new(0.0, grid[k]))
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid
            .iter()
            .map(|&omega| self.imfreq_at(Complex::new(0.0, omega)))
            .collect();
        Ok(out)
    }

    /// The sum of the poles at `z` of the transform of the imaginary-time
    /// function: the rows of a masked target eigenstate are left out, a
    /// source eigenstate met on the way keeps its weight.
    fn imfreq_at(&self, z: Complex) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            // a masked state is no origin of a trace
            if row.masked {
                continue;
            }
            for term in &row.terms {
                sum += term.matsubara / (z - Complex::from(term.en - row.em));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The retarded Green's function `G^R(omega + i eta)` on the
    /// `grid`:
    /// `(1/Z) sum (w_m + w_n) K_mn / (omega + i eta - (E_n - E_m))`,
    /// its values evaluated at the same time with the feature
    /// `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a non-positive or non-finite
    /// `eta` or a non-finite frequency.
    pub fn retarded(&self, grid: &[f64], eta: f64) -> Result<Vec<Complex>, Error> {
        check_retarded_grid("LehmannTerms::retarded", grid, eta)?;
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| {
            self.pole_sum(Complex::new(grid[k], eta))
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid
            .iter()
            .map(|&omega| self.pole_sum(Complex::new(omega, eta)))
            .collect();
        Ok(out)
    }

    /// The sum of the poles at `z`:
    /// `(1/Z) sum (w_m + w_n) K_mn / (z - (E_n - E_m))`.
    fn pole_sum(&self, z: Complex) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            for term in &row.terms {
                sum += term.strength / (z - Complex::from(term.en - row.em));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The `k`-th high-frequency moment of the poles,
    /// `(1/Z) sum (w_m + w_n) K_mn (E_n - E_m)^k`: the coefficient of
    /// `omega^-(k+1)` in `G^R(omega)`. Its real part is the moment of
    /// the spectral function.
    pub fn moment(&self, k: usize) -> Complex {
        let mut sum = Complex::ZERO;
        for row in &self.rows {
            for term in &row.terms {
                sum += term.strength.scale((term.en - row.em).powi(k as i32));
            }
        }
        sum.scale(1.0 / self.z_shift)
    }
}

/// The row of the target eigenstate of shifted energy `em`, its weight
/// being `masked`: the `(source energy, coefficient, masked)` terms of
/// the source eigenstates with their weights.
pub(super) fn row(
    beta: f64,
    em: f64,
    masked: bool,
    terms: Vec<(f64, Complex, bool)>,
) -> LehmannRow {
    let full = (-beta * em).exp();
    let wm = if masked { 0.0 } else { full };
    LehmannRow {
        em,
        wm,
        masked,
        terms: terms
            .into_iter()
            .map(|(en, coeff, masked)| {
                let column = (-beta * en).exp();
                let weight = if masked { wm } else { wm + column };
                let unmasked = full + column;
                LehmannTerm {
                    en,
                    coeff,
                    weight,
                    strength: coeff * Complex::from(weight),
                    matsubara: coeff * Complex::from(unmasked),
                    masked,
                }
            })
            .collect(),
    }
}

/// The term list of the `rows` with the approximations of `opts`: the
/// thermal cutoff, then the coefficient pruning, then the pole merging.
///
/// # Errors
/// Returns `Error::InvalidInput` for a tolerance that is not finite
/// and non-negative.
pub(super) fn build(
    beta: f64,
    z_shift: f64,
    rows: Vec<LehmannRow>,
    opts: &PoleReductionOpts,
) -> Result<LehmannTerms, Error> {
    for (name, value) in [
        ("pole_tol", opts.pole_tol),
        ("coeff_tol", opts.coeff_tol),
        ("thermal_cutoff", opts.thermal_cutoff),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "LehmannTerms: {name} must be finite and non-negative, got {value}"
            )));
        }
    }
    let original: usize = rows.iter().map(|row| row.terms.len()).sum();
    // the terms free to merge, and those touching a masked state: the
    // latter keep their exact weight, a merged row would rebuild it from
    // the energies
    let mut kept: Vec<LehmannRow> = Vec::new();
    let mut pinned: Vec<LehmannRow> = Vec::new();
    let mut pruned = 0.0;
    let mut omitted = 0.0;
    for row in rows {
        let mut free = Vec::new();
        let mut fixed = Vec::new();
        for term in row.terms {
            let strength = term.coeff.abs() * term.weight;
            let wn = term.weight - row.wm;
            if opts.thermal_cutoff > 0.0
                && row.wm / z_shift < opts.thermal_cutoff
                && wn / z_shift < opts.thermal_cutoff
            {
                omitted += term.weight;
            } else if opts.coeff_tol > 0.0 && strength / z_shift <= opts.coeff_tol {
                pruned += strength;
            } else if row.masked || term.masked {
                fixed.push(term);
            } else {
                free.push(term);
            }
        }
        let (em, wm, masked) = (row.em, row.wm, row.masked);
        if !free.is_empty() {
            kept.push(LehmannRow {
                em,
                wm,
                masked,
                terms: free,
            });
        }
        if !fixed.is_empty() {
            pinned.push(LehmannRow {
                em,
                wm,
                masked,
                terms: fixed,
            });
        }
    }
    let mut merged = 0.0;
    if opts.pole_tol > 0.0 {
        let (rows, bound) = merge(beta, kept, opts.pole_tol);
        kept = rows;
        merged = bound;
    }
    kept.extend(pinned);
    Ok(LehmannTerms {
        beta,
        z_shift,
        rows: kept,
        original,
        pruned,
        merged,
        omitted,
    })
}

/// Merge the terms whose poles lie within `pole_tol` of the first pole
/// of their group: one term per group at the mean pole weighted by the
/// coefficients. Returns the merged rows and the error bound before
/// the division by `Z_shift`: over the groups, the pole spread times
/// `exp(beta * spread)` and the sum of `|c| (w_m + w_n)`.
fn merge(beta: f64, rows: Vec<LehmannRow>, pole_tol: f64) -> (Vec<LehmannRow>, f64) {
    let mut poles: Vec<MergedTerm> = rows
        .iter()
        .flat_map(|row| {
            row.terms.iter().map(move |term| MergedTerm {
                omega: term.en - row.em,
                em: row.em,
                coeff: term.coeff,
                weight: term.weight,
            })
        })
        .collect();
    poles.sort_by(|a, b| a.omega.total_cmp(&b.omega));
    let mut out: Vec<LehmannRow> = Vec::new();
    let mut bound = 0.0;
    let mut first = 0;
    while first < poles.len() {
        let mut last = first + 1;
        while last < poles.len() && poles[last].omega - poles[first].omega <= pole_tol {
            last += 1;
        }
        let group = &poles[first..last];
        first = last;
        let strength = |pole: &MergedTerm| pole.coeff.abs() * (-beta * pole.em).exp();
        let total: f64 = group.iter().map(strength).sum();
        let pole = if total > 0.0 {
            group.iter().map(|p| strength(p) * p.omega).sum::<f64>() / total
        } else {
            group.iter().map(|p| p.omega).sum::<f64>() / group.len() as f64
        };
        let spread = group
            .iter()
            .map(|p| (p.omega - pole).abs())
            .fold(0.0, f64::max);
        // the lowest target energy of the group keeps both weights at
        // most one
        let base = group.iter().map(|p| p.em).fold(f64::INFINITY, f64::min);
        let coeff = group.iter().fold(Complex::ZERO, |sum, p| {
            sum + p.coeff * Complex::from((-beta * (p.em - base)).exp())
        });
        let strength = group.iter().fold(Complex::ZERO, |sum, p| {
            sum + p.coeff * Complex::from(p.weight)
        });
        bound += spread
            * (beta * spread).exp()
            * group.iter().map(|p| p.coeff.abs() * p.weight).sum::<f64>();
        let wm = (-beta * base).exp();
        let en = base + pole;
        let weight = wm + (-beta * en).exp();
        out.push(LehmannRow {
            em: base,
            wm,
            masked: false,
            terms: vec![LehmannTerm {
                en,
                coeff,
                weight,
                strength,
                matsubara: strength,
                masked: false,
            }],
        });
    }
    (out, bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    use fir::math::{iomega, linspace, max_abs_diff, max_abs_diff_real};

    use crate::greens::LehmannOpts;
    use crate::hilbert::FactorId;

    use crate::greens::{high_frequency_moments, lehmann_single};
    use crate::testing::{hubbard, lehmann, quarter_level, thermal};

    /// Assert two lists are equal bit by bit.
    fn assert_same_bits(a: &[Complex], b: &[Complex]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(
                (x.re.to_bits(), x.im.to_bits()),
                (y.re.to_bits(), y.im.to_bits()),
                "{x} vs {y}"
            );
        }
    }

    /// With every tolerance zero the term list is the `SingleParticleGreen`
    /// representation bit by bit, on the imaginary-time and the
    /// frequency axes, also for a channel that vanishes exactly.
    #[test]
    fn default_terms_are_the_lehmann_representation() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let beta = 5.0;
        let state = thermal(&h, &space, beta);
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let channels = modes
            .iter()
            .flat_map(|a| modes.iter().map(move |b| (*a, *b)))
            .collect();
        let opts = LehmannOpts {
            channels,
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts).expect("lehmann");
        let taus = linspace(0.0, beta, 11);
        let omegas: Vec<f64> = (-10..=10).map(|k| k as f64).collect();
        for a in 0..6 {
            for b in 0..6 {
                let terms = lehmann.terms(a, b, &Default::default()).expect("terms");
                assert_eq!(terms.len(), terms.original_len());
                assert_eq!(terms.tau_error(), 0.0);
                assert_eq!(terms.omitted_weight(), 0.0);
                assert_same_bits(
                    &terms.tau(&taus).expect("tau"),
                    &lehmann.tau(a, b, &taus).expect("lehmann"),
                );
                assert_eq!(
                    terms.spectral_function(&omegas, 0.3).expect("spectral"),
                    lehmann
                        .spectral_function(a, b, &omegas, 0.3)
                        .expect("lehmann")
                );
            }
        }
    }

    /// With the feature `parallel`, the values of a grid evaluated at
    /// the same time are those of the sums done alone, bit by bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_evaluation_is_the_serial_one() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(0)),
                    (FactorId::new(0), FactorId::new(2)),
                ],
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        for (a, b) in [(0, 0), (0, 1)] {
            let list = lehmann.terms(a, b, &Default::default()).expect("term list");
            let times = linspace(0.0, beta, 200);
            let found = list.tau(&times).expect("tau");
            let expected: Vec<Complex> = times.iter().map(|&tau| list.at(tau)).collect();
            assert_same_bits(&found, &expected);
            let frequencies: Vec<f64> = (-50..50).map(|k| k as f64 / 7.0).collect();
            let found = list
                .spectral_function(&frequencies, 0.1)
                .expect("spectral function");
            let expected: Vec<f64> = frequencies
                .iter()
                .map(|&omega| list.spectral_at(omega, 0.1))
                .collect();
            assert_eq!(found, expected);
        }
    }

    /// The half-filled Hubbard atom: `G(i omega_n) = i omega_n /
    /// ((i omega_n)^2 - (U/2)^2)` within `1e-12`, and the moments
    /// `c_0 = 1`, `c_1 = 0`, `c_2 = (U/2)^2`.
    #[test]
    fn half_filled_atom_is_analytic() {
        let (u, beta) = (2.4, 7.3);
        let (space, h) = hubbard(1, 0.0, u, u / 2.0);
        let state = thermal(&h, &space, beta);
        let terms = lehmann(&state, 2)
            .terms(0, 0, &Default::default())
            .expect("terms");
        let ns: Vec<i64> = (-12..=12).collect();
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns).expect("imfreq")) {
            let z = Complex::new(0.0, iomega(beta, n));
            let expected = z / (z * z - Complex::from(u * u / 4.0));
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {n}: {value} vs {expected}"
            );
        }
        let mu = high_frequency_moments(&state, &h, FactorId::new(0), FactorId::new(0), 4)
            .expect("moments");
        for (k, &value) in mu.iter().enumerate() {
            let expected = if k.is_multiple_of(2) {
                Complex::from((u * u / 4.0).powi((k / 2) as i32))
            } else {
                Complex::ZERO
            };
            assert!((value - expected).abs() < 1e-12, "moment {k}");
            assert!(
                (terms.moment(k) - expected).abs() < 1e-12,
                "pole moment {k}"
            );
        }
    }

    /// A valid thermal trace at `beta = 0` has no Matsubara axis.
    #[test]
    fn the_fermionic_grid_requires_representable_frequencies() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        for (beta, n) in [
            (0.0, 0),
            (1.0, i64::MAX),
            (1.0, i64::MIN),
            (f64::MIN_POSITIVE, 1),
        ] {
            let state = thermal(&h, &space, beta);
            let terms = lehmann(&state, 1)
                .terms(0, 0, &Default::default())
                .expect("terms");
            assert!(terms.tau(&[0.0]).expect("tau")[0].is_finite());
            assert!(matches!(terms.imfreq(&[n]), Err(Error::InvalidInput(_))));
            if beta > 0.0 {
                assert!(terms.imfreq(&[]).expect("empty").is_empty());
            }
        }
    }

    /// A non-positive `eta` and a non-finite frequency are refused.
    #[test]
    fn a_non_positive_eta_and_a_non_finite_frequency_are_refused() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let state = thermal(&h, &space, 2.0);
        let terms = lehmann(&state, 1)
            .terms(0, 0, &Default::default())
            .expect("terms");
        assert!(terms.retarded(&[], 0.1).expect("empty").is_empty());
        assert!(matches!(
            terms.retarded(&[], f64::INFINITY),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.retarded(&[0.0], 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.retarded(&[f64::NAN], 0.1),
            Err(Error::InvalidInput(_))
        ));
    }

    #[cfg(feature = "parallel")]
    mod frequency {
        use super::*;

        /// With the feature `parallel`, the values evaluated at the same
        /// time are those of the sums done alone, bit by bit.
        #[test]
        fn the_parallel_evaluation_is_the_serial_one() {
            let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
            let state = thermal(&h, &space, 5.0);
            let terms = lehmann(&state, 4)
                .terms(0, 3, &Default::default())
                .expect("terms");
            let ns: Vec<i64> = (-200..200).collect();
            let found = terms.imfreq(&ns).expect("imfreq");
            let expected: Vec<Complex> = ns
                .iter()
                .map(|&n| terms.pole_sum(Complex::new(0.0, iomega(terms.beta, n))))
                .collect();
            assert_eq!(found, expected);
            let grid: Vec<f64> = (-150..150).map(|k| k as f64 / 9.0).collect();
            let found = terms.retarded(&grid, 0.2).expect("retarded");
            let expected: Vec<Complex> = grid
                .iter()
                .map(|&omega| terms.pole_sum(Complex::new(omega, 0.2)))
                .collect();
            assert_eq!(found, expected);
        }
    }

    /// `exp(z) - 1` of a complex `z` away from the origin.
    fn exp_m1(z: Complex) -> Complex {
        let e = z.exp();
        Complex::new(e.re - 1.0, e.im)
    }

    /// The largest distance between two lists, relative to the values.
    fn gap(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0.0, f64::max)
    }

    /// The single level with `e^{-beta eps} = 1/4` truncated at `0.3`:
    /// `G(i w_n)` is the transform of the masked `G(tau)`,
    /// `1 / (i w_n - eps)`, while the retarded continuation weights both
    /// ends with the masked weights, `0.8 / (omega + i eta - eps)`: the
    /// two are different objects.
    #[test]
    fn the_truncated_level_keeps_its_transform() {
        let (beta, eta) = (3.0, 0.2);
        let (space, h, mode) = quarter_level(beta);
        let state = thermal(&h, &space, beta);
        let cut = state.truncate(0.3).expect("truncate");
        assert!((cut.omitted - 0.2).abs() < 1e-12);
        let eps = 4f64.ln() / beta;
        let channels = LehmannOpts {
            channels: vec![(mode, mode)],
            ..Default::default()
        };
        let lehmann = lehmann_single(&cut.state, channels).expect("lehmann");
        let terms = lehmann.terms(0, 0, &Default::default()).expect("terms");
        let ns = [-7, -1, 0, 1, 4];
        for (&n, value) in ns.iter().zip(terms.imfreq(&ns).expect("imfreq")) {
            let expected = Complex::ONE / (Complex::new(0.0, iomega(beta, n)) - Complex::from(eps));
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {n}: {value} vs {expected}"
            );
        }
        let omegas = [-1.0, 0.0, eps, 2.0 + eps];
        let found = terms.retarded(&omegas, eta).expect("retarded");
        for (value, &omega) in found.iter().zip(&omegas) {
            let expected =
                Complex::from(1.0 - cut.omitted) / (Complex::new(omega, eta) - Complex::from(eps));
            assert!((*value - expected).abs() < 1e-12, "{value} vs {expected}");
        }
        // the spectral function integrates to `1 - omitted`, not to `1`
        assert!((terms.moment(0).re - (1.0 - cut.omitted)).abs() < 1e-12);
    }

    /// On a truncated dimer `G(i w_n)` is the transform of the masked
    /// `G(tau)`: every term integrated from its origin, the states met
    /// on the way keeping their weight, against a sum over the pairs of
    /// the representation written here. The retarded continuation is
    /// the sum with both ends weighted by the masked weights; the two
    /// differ.
    #[test]
    fn the_matsubara_function_of_a_truncated_state() {
        let (beta, eta, cutoff) = (5.0, 0.2, 0.05);
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, beta)
            .truncate(cutoff)
            .expect("truncate")
            .state;
        let lehmann = lehmann(&state, 4);
        assert!(
            lehmann
                .pairs
                .iter()
                .any(|pair| pair.row_masked.iter().any(|&m| m))
        );
        assert!(
            lehmann
                .pairs
                .iter()
                .any(|pair| pair.col_masked.iter().any(|&m| m))
        );
        let ns: Vec<i64> = (-6..=6).collect();
        let omegas: Vec<f64> = (-20..=20).map(|k| k as f64 * 0.3).collect();
        let mut apart = 0.0f64;
        for a in 0..4usize {
            for b in 0..4usize {
                let terms = lehmann.terms(a, b, &Default::default()).expect("terms");
                let channel = lehmann
                    .channel(a, b, "SingleParticleGreen::test")
                    .expect("channel");
                // `G(i w_n)`: every term integrated from its origin, the
                // states met on the way keeping their weight
                let transform = |z: Complex| {
                    let mut sum = Complex::ZERO;
                    for pair in &lehmann.pairs {
                        let Some(kernel) = pair.kernels[channel].as_ref() else {
                            continue;
                        };
                        for (m, &em) in pair.rows.iter().enumerate() {
                            if pair.row_masked[m] {
                                continue;
                            }
                            for (k, &en) in pair.cols.iter().enumerate() {
                                let x = z - Complex::from(en - em);
                                let origin = (-beta * em).exp();
                                sum -= kernel.get(m, k).scale(origin) * exp_m1(x.scale(beta)) / x;
                            }
                        }
                    }
                    sum.scale(1.0 / lehmann.z_shift)
                };
                // the retarded continuation: both ends weighted by the
                // masked weights
                let continuation = |z: Complex| {
                    let mut sum = Complex::ZERO;
                    for pair in &lehmann.pairs {
                        let Some(kernel) = pair.kernels[channel].as_ref() else {
                            continue;
                        };
                        for (m, &em) in pair.rows.iter().enumerate() {
                            let wm = if pair.row_masked[m] {
                                0.0
                            } else {
                                (-beta * em).exp()
                            };
                            for (k, &en) in pair.cols.iter().enumerate() {
                                let wn = if pair.col_masked[k] {
                                    0.0
                                } else {
                                    (-beta * en).exp()
                                };
                                sum +=
                                    kernel.get(m, k).scale(wm + wn) / (z - Complex::from(en - em));
                            }
                        }
                    }
                    sum.scale(1.0 / lehmann.z_shift)
                };
                let found = terms.imfreq(&ns).expect("imfreq");
                let expected: Vec<Complex> = ns
                    .iter()
                    .map(|&n| transform(Complex::new(0.0, iomega(beta, n))))
                    .collect();
                assert!(gap(&found, &expected) < 1e-12, "({a}, {b})");
                let found = terms.retarded(&omegas, eta).expect("retarded");
                let expected: Vec<Complex> = omegas
                    .iter()
                    .map(|&omega| continuation(Complex::new(omega, eta)))
                    .collect();
                assert!(gap(&found, &expected) < 1e-12, "({a}, {b})");
                for &n in &ns {
                    let z = Complex::new(0.0, iomega(beta, n));
                    apart = apart.max((transform(z) - continuation(z)).abs());
                }
            }
        }
        assert!(apart > 1e-3, "the case is no test: {apart}");
    }

    /// Random rows of `cols` terms each.
    fn random_rows(beta: f64, rows: usize, cols: usize, rng: &mut Xorshift64) -> Vec<LehmannRow> {
        (0..rows)
            .map(|_| {
                let em = 4.0 * rng.next_f64();
                let terms = (0..cols)
                    .map(|_| {
                        let en = 4.0 * rng.next_f64();
                        (
                            en,
                            Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                            false,
                        )
                    })
                    .collect();
                row(beta, em, false, terms)
            })
            .collect()
    }

    /// On random terms, the pruned and merged evaluations differ from
    /// the exact list by no more than `tau_error` and `spectral_error`.
    #[test]
    fn pruning_and_merging_bounds_hold() {
        let mut rng = Xorshift64::new(101);
        let (beta, z) = (3.0, 1.7);
        let taus = linspace(0.0, beta, 25);
        let omegas: Vec<f64> = (-40..=40).map(|k| k as f64 * 0.25).collect();
        for (pole_tol, coeff_tol) in [
            (0.2, 0.0),
            (0.0, 0.05),
            (0.3, 0.03),
            (1.0, 0.0),
            (0.05, 0.2),
        ] {
            let rows = random_rows(beta, 12, 9, &mut rng);
            let exact = build(beta, z, rows.clone(), &PoleReductionOpts::default()).expect("exact");
            let opts = PoleReductionOpts {
                pole_tol,
                coeff_tol,
                ..Default::default()
            };
            let terms = build(beta, z, rows, &opts).expect("approximated");
            assert!(terms.len() <= terms.original_len());
            let error = max_abs_diff(
                &exact.tau(&taus).expect("tau"),
                &terms.tau(&taus).expect("tau"),
            );
            assert!(
                error <= terms.tau_error() * (1.0 + 1e-12) + 1e-15,
                "tau, tolerances ({pole_tol}, {coeff_tol}): {error} > {}",
                terms.tau_error()
            );
            for eta in [0.05, 0.5] {
                let a = exact.spectral_function(&omegas, eta).expect("exact");
                let b = terms.spectral_function(&omegas, eta).expect("approximated");
                let error = max_abs_diff_real(&a, &b);
                assert!(
                    error <= terms.spectral_error(eta) * (1.0 + 1e-12) + 1e-15,
                    "spectral, tolerances ({pole_tol}, {coeff_tol}), eta {eta}: {error} > {}",
                    terms.spectral_error(eta)
                );
            }
        }
    }

    /// The bound of the spectral error counts the slope of the
    /// Lorentzian, `3 sqrt(3) / (8 eta^2)`: two poles of opposite
    /// coefficients a hair apart annihilate on merging, and the error is
    /// their strength times the spread times that slope.
    #[test]
    fn the_spectral_bound_follows_the_slope_of_the_lorentzian() {
        let (beta, z, eta, spread) = (3.0, 1.0, 0.05, 1e-3);
        let (em, pole, c) = (0.5, 1.0, 0.7);
        let rows = vec![row(
            beta,
            em,
            false,
            vec![
                (em + pole - spread / 2.0, Complex::from(c), false),
                (em + pole + spread / 2.0, Complex::from(-c), false),
            ],
        )];
        let exact = build(beta, z, rows.clone(), &PoleReductionOpts::default()).expect("exact");
        let opts = PoleReductionOpts {
            pole_tol: spread,
            ..Default::default()
        };
        let terms = build(beta, z, rows, &opts).expect("merged");
        let omegas: Vec<f64> = (-2000..=2000).map(|k| pole + k as f64 * 1e-4).collect();
        let merged = terms.spectral_function(&omegas, eta).expect("merged");
        let error = max_abs_diff_real(
            &exact.spectral_function(&omegas, eta).expect("exact"),
            &merged,
        );
        let bound = terms.spectral_error(eta);
        assert!(
            error > 0.25 * bound,
            "the case is no test: {error} vs {bound}"
        );
        assert!(
            error <= bound * (1.0 + 1e-12),
            "spectral, eta {eta}: {error} > {bound}"
        );
    }

    /// The bound is a number for a half width whose square is not:
    /// `eta = 1e-200` underflows `eta^2`. A list without merged poles
    /// keeps the finite bound of its pruned coefficients.
    #[test]
    fn the_spectral_bound_survives_a_tiny_half_width() {
        let (beta, z, eta) = (3.0, 1.0, 1e-200);
        let rows = two_rows(beta);
        let exact = build(beta, z, rows.clone(), &PoleReductionOpts::default()).expect("exact");
        assert_eq!(exact.spectral_error(eta), 0.0);
        let opts = PoleReductionOpts {
            coeff_tol: 0.5,
            ..Default::default()
        };
        let pruned = build(beta, z, rows, &opts).expect("pruned");
        assert_eq!(pruned.merge_bound(), 0.0);
        let bound = pruned.spectral_error(eta);
        assert!(bound.is_finite(), "{bound}");
        let expected = pruned.prune_bound() / (eta * PI);
        assert!(
            (bound - expected).abs() <= 1e-12 * bound,
            "{bound} vs {expected}"
        );
    }

    /// The four terms of two rows of energies 0 and 2.
    fn two_rows(beta: f64) -> Vec<LehmannRow> {
        vec![
            row(
                beta,
                0.0,
                false,
                vec![(0.0, Complex::ONE, false), (2.0, Complex::from(2.0), false)],
            ),
            row(
                beta,
                2.0,
                false,
                vec![
                    (0.0, Complex::from(3.0), false),
                    (2.0, Complex::from(4.0), false),
                ],
            ),
        ]
    }

    /// The cutoff drops the terms whose two weights lie below it and
    /// reports their weight alone.
    #[test]
    fn cutoff_reports_the_omitted_weight() {
        let (beta, z) = (4.0, 1.0);
        let opts = PoleReductionOpts {
            thermal_cutoff: 1e-3,
            ..Default::default()
        };
        let terms = build(beta, z, two_rows(beta), &opts).expect("terms");
        // the term (2, 2) alone has both weights exp(-8) below the cutoff
        assert_eq!(terms.len(), 3);
        assert!((terms.omitted_weight() - 2.0 * (-8f64).exp()).abs() < 1e-18);
        assert_eq!(terms.tau_error(), 0.0);
        assert_eq!(terms.prune_bound(), 0.0);
    }

    /// The pruning drops the terms of strength at most `coeff_tol` and
    /// bounds the error by their strength.
    #[test]
    fn pruning_bounds_the_dropped_strength() {
        let (beta, z) = (4.0, 1.0);
        let opts = PoleReductionOpts {
            coeff_tol: 0.01,
            ..Default::default()
        };
        let terms = build(beta, z, two_rows(beta), &opts).expect("terms");
        // the term (2, 2) alone: |4| 2 exp(-8) = 2.7e-3
        assert_eq!(terms.len(), 3);
        assert!((terms.prune_bound() - 8.0 * (-8f64).exp()).abs() < 1e-18);
        assert_eq!(terms.tau_error(), terms.prune_bound());
        assert!((terms.spectral_error(0.5) - terms.prune_bound() / (0.5 * PI)).abs() < 1e-18);
    }

    /// Poles within `pole_tol` of the first pole of their group merge
    /// into one term at their mean pole; equal poles merge exactly.
    #[test]
    fn merging_groups_the_nearby_poles() {
        let (beta, z) = (4.0, 1.0);
        let rows = two_rows(beta);
        // the poles are 0, 2, -2 and 0
        let opts = PoleReductionOpts {
            pole_tol: 0.5,
            ..Default::default()
        };
        let terms = build(beta, z, rows.clone(), &opts).expect("terms");
        assert_eq!(terms.len(), 3);
        assert_eq!(terms.merge_bound(), 0.0);
        let exact = build(beta, z, rows, &PoleReductionOpts::default()).expect("exact");
        let taus = linspace(0.0, beta, 17);
        assert!(
            max_abs_diff(
                &exact.tau(&taus).expect("tau"),
                &terms.tau(&taus).expect("tau")
            ) < 1e-14
        );

        let opts = PoleReductionOpts {
            pole_tol: 2.5,
            ..Default::default()
        };
        let terms = build(beta, z, two_rows(beta), &opts).expect("terms");
        assert_eq!(terms.len(), 2);
        assert!(terms.merge_bound() > 0.0);
    }

    /// Negative or non-finite tolerances, a `tau` outside `[0, beta]`,
    /// a non-positive `eta` and a non-finite frequency are refused.
    #[test]
    fn the_approximations_refuse_invalid_inputs() {
        let (beta, z) = (4.0, 1.0);
        for (pole_tol, coeff_tol, thermal_cutoff) in [
            (-1.0, 0.0, 0.0),
            (0.0, f64::NAN, 0.0),
            (0.0, 0.0, f64::INFINITY),
        ] {
            let opts = PoleReductionOpts {
                pole_tol,
                coeff_tol,
                thermal_cutoff,
            };
            assert!(matches!(
                build(beta, z, two_rows(beta), &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        let terms = build(beta, z, two_rows(beta), &PoleReductionOpts::default()).expect("terms");
        assert!(matches!(terms.tau(&[-0.1]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            terms.tau(&[beta + 0.1]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.spectral_function(&[0.0], 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            terms.spectral_function(&[f64::NAN], 0.1),
            Err(Error::InvalidInput(_))
        ));
    }
}
