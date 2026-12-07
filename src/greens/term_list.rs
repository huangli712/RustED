//
// Project : RustED (风荷)
// File    : src/greens/term_list.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : materialized Lehmann terms of one channel with optional
//           approximations and their error bounds
//

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use serde::{Deserialize, Serialize};

use std::f64::consts::PI;

use crate::complex::Complex;
use crate::error::Error;
use crate::greens::{Lehmann, LehmannOpts};

/// The terms of one channel of a Lehmann representation, materialized
/// row by row, with the approximations of the options applied and
/// their error bounds. A zero tolerance switches its approximation
/// off: the evaluations are then those of `Lehmann`, bit by bit. The
/// list is serialized with every quantity its evaluations and bounds
/// read, a deserialized one holding them finite, the weights and the
/// bounds non-negative and at most `original` terms: the weights are
/// taken as stored, a merged term is not one of a single pair of
/// eigenstates.
///
/// A state whose weight is masked (`ThermalState::truncate`) keeps
/// its terms with the weight zero: they count for `retarded`,
/// `spectral_function` and `moment`, which weight both ends, and are
/// left out by `tau` and `iomega`, which take it as the origin of the
/// trace; the poles touching a masked state are not merged.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "TermListData")]
pub struct TermList {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The rows, in the traversal order of the representation.
    pub(super) rows: Vec<Row>,

    /// Number of terms before the approximations.
    original: usize,

    /// Sum of `|c| (w_m + w_n)` over the pruned terms.
    pruned: f64,

    /// Sum over the merged groups of their pole spread, times
    /// `exp(beta * spread)` and the sum of `|c| (w_m + w_n)` over the
    /// group.
    merged: f64,

    /// Sum of `w_m + w_n` over the terms dropped by the thermal cutoff.
    omitted: f64,
}

/// A term list as deserialized, before its counts are checked against
/// its rows.
#[derive(Deserialize)]
struct TermListData {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The rows.
    rows: Vec<Row>,

    /// Number of terms before the approximations.
    original: usize,

    /// Sum of the pruned coefficients.
    pruned: f64,

    /// The merged-pole bound.
    merged: f64,

    /// Sum of the weights dropped by the thermal cutoff.
    omitted: f64,
}

impl TryFrom<TermListData> for TermList {
    type Error = String;

    fn try_from(raw: TermListData) -> Result<TermList, String> {
        if !raw.beta.is_finite() || raw.beta < 0.0 {
            return Err(format!(
                "TermList: beta must be finite and non-negative, got {}",
                raw.beta
            ));
        }
        if !raw.z_shift.is_finite() || raw.z_shift <= 0.0 {
            return Err(format!(
                "TermList: z_shift must be finite and positive, got {}",
                raw.z_shift
            ));
        }
        for (name, value) in [
            ("pruned", raw.pruned),
            ("merged", raw.merged),
            ("omitted", raw.omitted),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "TermList: {name} must be finite and non-negative, got {value}"
                ));
            }
        }
        let len: usize = raw.rows.iter().map(|row| row.terms.len()).sum();
        if raw.original < len {
            return Err(format!(
                "TermList: {len} terms for {} before the approximations",
                raw.original
            ));
        }
        Ok(TermList {
            beta: raw.beta,
            z_shift: raw.z_shift,
            rows: raw.rows,
            original: raw.original,
            pruned: raw.pruned,
            merged: raw.merged,
            omitted: raw.omitted,
        })
    }
}

impl TermList {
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

    /// `G(tau)` on the `grid`, as `Lehmann::tau` evaluates it: the
    /// values are independent sums, evaluated at the same time with the
    /// feature `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `tau` outside `[0, beta]`.
    pub fn tau(&self, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "TermList::tau: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = grid.par_iter().map(|&tau| self.at(tau)).collect();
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
    /// half width `eta`, as `Lehmann::spectral_function` evaluates it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a non-positive or non-finite
    /// `eta` or a non-finite frequency.
    pub fn spectral_function(&self, grid: &[f64], eta: f64) -> Result<Vec<f64>, Error> {
        if !eta.is_finite() || eta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "TermList::spectral_function: eta must be finite and positive, got {eta}"
            )));
        }
        for &omega in grid {
            if !omega.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "TermList::spectral_function: the frequency {omega} is not finite"
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<f64> = grid
            .par_iter()
            .map(|&omega| self.spectral_at(omega, eta))
            .collect();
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
}

/// The terms of one target eigenstate, serialized with its weight. A
/// deserialized row holds a finite energy and a finite, non-negative
/// weight.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "RowData")]
pub(super) struct Row {
    /// Shifted energy `E_m - E_min` of the target eigenstate.
    pub(super) em: f64,

    /// Its thermal weight `exp(-beta (E_m - E_min))`, zero when masked.
    wm: f64,

    /// Whether the weight of the target eigenstate is masked: the row
    /// is then no origin of a trace. A row without a mask is not
    /// written.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) masked: bool,

    /// One term per source eigenstate.
    pub(super) terms: Vec<Term>,
}

/// Whether the flag is false.
fn is_false(flag: &bool) -> bool {
    !*flag
}

/// A row as deserialized, before its weight is checked.
#[derive(Deserialize)]
struct RowData {
    /// Shifted energy of the target eigenstate.
    em: f64,

    /// Its thermal weight.
    wm: f64,

    /// Whether the weight is masked.
    #[serde(default)]
    masked: bool,

    /// One term per source eigenstate.
    terms: Vec<Term>,
}

impl TryFrom<RowData> for Row {
    type Error = String;

    fn try_from(raw: RowData) -> Result<Row, String> {
        if !raw.em.is_finite() {
            return Err(format!("TermList: em must be finite, got {}", raw.em));
        }
        if !raw.wm.is_finite() || raw.wm < 0.0 {
            return Err(format!(
                "TermList: wm must be finite and non-negative, got {}",
                raw.wm
            ));
        }
        Ok(Row {
            em: raw.em,
            wm: raw.wm,
            masked: raw.masked,
            terms: raw.terms,
        })
    }
}

/// The term `c exp(-(beta - tau) (E_m - E_min)) exp(-tau (E_n -
/// E_min))` of the imaginary-time Green's function, a pole at
/// `E_n - E_m`. It is serialized with every quantity the evaluations
/// and the bounds read, a deserialized one holding them finite, with a
/// non-negative weight.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(try_from = "TermData")]
pub(super) struct Term {
    /// Shifted energy `E_n - E_min` of the source eigenstate.
    pub(super) en: f64,

    /// The kernel element `<m|c_a|n><n|c^dag_b|m>`.
    coeff: Complex,

    /// The thermal weight `w_m + w_n`, a masked end counting zero.
    weight: f64,

    /// The coefficient times the weight: the residue at the pole, the
    /// real part being the strength in the spectral function.
    pub(super) strength: Complex,

    /// The coefficient times the weight before the masking: the
    /// residue of the pole in the Matsubara transform of `TermList::tau`,
    /// which leaves the weights of the states met on the way unchanged.
    pub(super) matsubara: Complex,

    /// Whether the weight of the source eigenstate is masked.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) masked: bool,
}

/// A term as deserialized, before its weight is checked.
#[derive(Deserialize)]
struct TermData {
    /// Shifted energy of the source eigenstate.
    en: f64,

    /// The kernel element.
    coeff: Complex,

    /// The thermal weight `w_m + w_n`.
    weight: f64,

    /// The coefficient times the weight.
    strength: Complex,

    /// The residue in the Matsubara transform, `None` in a list written
    /// before the masking existed.
    #[serde(default)]
    matsubara: Option<Complex>,

    /// Whether the weight of the source eigenstate is masked.
    #[serde(default)]
    masked: bool,
}

impl TryFrom<TermData> for Term {
    type Error = String;

    fn try_from(raw: TermData) -> Result<Term, String> {
        if !raw.en.is_finite() || !raw.coeff.is_finite() || !raw.strength.is_finite() {
            return Err("TermList: a term is not finite".to_owned());
        }
        if !raw.weight.is_finite() || raw.weight < 0.0 {
            return Err(format!(
                "TermList: weight must be finite and non-negative, got {}",
                raw.weight
            ));
        }
        let matsubara = raw
            .matsubara
            .unwrap_or_else(|| raw.coeff * Complex::from(raw.weight));
        if !matsubara.is_finite() {
            return Err("TermList: a term is not finite".to_owned());
        }
        Ok(Term {
            en: raw.en,
            coeff: raw.coeff,
            weight: raw.weight,
            strength: raw.strength,
            matsubara,
            masked: raw.masked,
        })
    }
}

/// A term located by its pole, while poles are merged.
struct Pole {
    /// The pole `E_n - E_m`.
    omega: f64,

    /// Shifted energy of the target eigenstate.
    em: f64,

    /// The coefficient.
    coeff: Complex,

    /// The thermal weight `w_m + w_n`.
    weight: f64,
}

impl Lehmann {
    /// The terms of the channel `(a, b)`, `a` and `b` being indices
    /// into `Lehmann::modes`, with the approximations of `opts` applied.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a tolerance that is not finite and non-negative.
    pub fn term_list(&self, a: usize, b: usize, opts: &LehmannOpts) -> Result<TermList, Error> {
        let channel = self.channel(a, b, "term_list")?;
        let mut rows = Vec::new();
        for pair in &self.pairs {
            // without a kernel on the pair the row keeps its terms, zero
            let kernel = pair.kernels[channel].as_ref();
            for (m, &em) in pair.rows.iter().enumerate() {
                let terms = pair
                    .cols
                    .iter()
                    .enumerate()
                    .map(|(n, &en)| {
                        (
                            en,
                            kernel.map_or(Complex::ZERO, |k| k.get(m, n)),
                            pair.col_masked[n],
                        )
                    })
                    .collect();
                rows.push(row(self.beta, em, pair.row_masked[m], terms));
            }
        }
        build(self.beta, self.z_shift, rows, opts)
    }
}

/// The row of the target eigenstate of shifted energy `em`, its weight
/// being `masked`: the `(source energy, coefficient, masked)` terms of
/// the source eigenstates with their weights.
fn row(beta: f64, em: f64, masked: bool, terms: Vec<(f64, Complex, bool)>) -> Row {
    let full = (-beta * em).exp();
    let wm = if masked { 0.0 } else { full };
    Row {
        em,
        wm,
        masked,
        terms: terms
            .into_iter()
            .map(|(en, coeff, masked)| {
                let column = (-beta * en).exp();
                let weight = if masked { wm } else { wm + column };
                let unmasked = full + column;
                Term {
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
fn build(beta: f64, z_shift: f64, rows: Vec<Row>, opts: &LehmannOpts) -> Result<TermList, Error> {
    for (name, value) in [
        ("pole_tol", opts.pole_tol),
        ("coeff_tol", opts.coeff_tol),
        ("thermal_cutoff", opts.thermal_cutoff),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "TermList: {name} must be finite and non-negative, got {value}"
            )));
        }
    }
    let original: usize = rows.iter().map(|row| row.terms.len()).sum();
    // the terms free to merge, and those touching a masked state: the
    // latter keep their exact weight, a merged row would rebuild it from
    // the energies
    let mut kept: Vec<Row> = Vec::new();
    let mut pinned: Vec<Row> = Vec::new();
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
            kept.push(Row {
                em,
                wm,
                masked,
                terms: free,
            });
        }
        if !fixed.is_empty() {
            pinned.push(Row {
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
    Ok(TermList {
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
fn merge(beta: f64, rows: Vec<Row>, pole_tol: f64) -> (Vec<Row>, f64) {
    let mut poles: Vec<Pole> = rows
        .iter()
        .flat_map(|row| {
            row.terms.iter().map(move |term| Pole {
                omega: term.en - row.em,
                em: row.em,
                coeff: term.coeff,
                weight: term.weight,
            })
        })
        .collect();
    poles.sort_by(|a, b| a.omega.total_cmp(&b.omega));
    let mut out: Vec<Row> = Vec::new();
    let mut bound = 0.0;
    let mut first = 0;
    while first < poles.len() {
        let mut last = first + 1;
        while last < poles.len() && poles[last].omega - poles[first].omega <= pole_tol {
            last += 1;
        }
        let group = &poles[first..last];
        first = last;
        let strength = |pole: &Pole| pole.coeff.abs() * (-beta * pole.em).exp();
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
        out.push(Row {
            em: base,
            wm,
            masked: false,
            terms: vec![Term {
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

    use crate::basis::FactorId;
    use crate::greens::LehmannOpts;

    use crate::greens::lehmann_single;

    use crate::testing::Rng;

    use crate::testing::{hubbard, thermal};

    /// `n` points on `[0, beta]`.
    fn grid(beta: f64, n: usize) -> Vec<f64> {
        (0..n).map(|k| beta * k as f64 / (n - 1) as f64).collect()
    }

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

    /// Random rows of `cols` terms each.
    fn random_rows(beta: f64, rows: usize, cols: usize, rng: &mut Rng) -> Vec<Row> {
        (0..rows)
            .map(|_| {
                let em = 4.0 * rng.next();
                let terms = (0..cols)
                    .map(|_| {
                        let en = 4.0 * rng.next();
                        (en, Complex::new(rng.next() - 0.5, rng.next() - 0.5), false)
                    })
                    .collect();
                row(beta, em, false, terms)
            })
            .collect()
    }

    /// The largest distance between two lists.
    fn gap(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// With every tolerance zero the term list is the `Lehmann`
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
        let lehmann = lehmann_single(&state, opts.clone()).expect("lehmann");
        let taus = grid(beta, 11);
        let omegas: Vec<f64> = (-10..=10).map(|k| k as f64).collect();
        for a in 0..6 {
            for b in 0..6 {
                let terms = lehmann.term_list(a, b, &opts).expect("terms");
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

    /// On random terms, the pruned and merged evaluations differ from
    /// the exact list by no more than `tau_error` and `spectral_error`.
    #[test]
    fn pruning_and_merging_bounds_hold() {
        let mut rng = Rng(101);
        let (beta, z) = (3.0, 1.7);
        let taus = grid(beta, 25);
        let omegas: Vec<f64> = (-40..=40).map(|k| k as f64 * 0.25).collect();
        for (pole_tol, coeff_tol) in [
            (0.2, 0.0),
            (0.0, 0.05),
            (0.3, 0.03),
            (1.0, 0.0),
            (0.05, 0.2),
        ] {
            let rows = random_rows(beta, 12, 9, &mut rng);
            let exact = build(beta, z, rows.clone(), &LehmannOpts::default()).expect("exact");
            let opts = LehmannOpts {
                pole_tol,
                coeff_tol,
                ..Default::default()
            };
            let terms = build(beta, z, rows, &opts).expect("approximated");
            assert!(terms.len() <= terms.original_len());
            let error = gap(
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
                let error = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max);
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
        let exact = build(beta, z, rows.clone(), &LehmannOpts::default()).expect("exact");
        let opts = LehmannOpts {
            pole_tol: spread,
            ..Default::default()
        };
        let terms = build(beta, z, rows, &opts).expect("merged");
        let omegas: Vec<f64> = (-2000..=2000).map(|k| pole + k as f64 * 1e-4).collect();
        let error = exact
            .spectral_function(&omegas, eta)
            .expect("exact")
            .iter()
            .zip(terms.spectral_function(&omegas, eta).expect("merged"))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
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
        let exact = build(beta, z, rows.clone(), &LehmannOpts::default()).expect("exact");
        assert_eq!(exact.spectral_error(eta), 0.0);
        let opts = LehmannOpts {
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
    fn two_rows(beta: f64) -> Vec<Row> {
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
        let opts = LehmannOpts {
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
        let opts = LehmannOpts {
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
        let opts = LehmannOpts {
            pole_tol: 0.5,
            ..Default::default()
        };
        let terms = build(beta, z, rows.clone(), &opts).expect("terms");
        assert_eq!(terms.len(), 3);
        assert_eq!(terms.merge_bound(), 0.0);
        let exact = build(beta, z, rows, &LehmannOpts::default()).expect("exact");
        let taus = grid(beta, 17);
        assert!(
            gap(
                &exact.tau(&taus).expect("tau"),
                &terms.tau(&taus).expect("tau")
            ) < 1e-14
        );

        let opts = LehmannOpts {
            pole_tol: 2.5,
            ..Default::default()
        };
        let terms = build(beta, z, two_rows(beta), &opts).expect("terms");
        assert_eq!(terms.len(), 2);
        assert!(terms.merge_bound() > 0.0);
    }

    /// Negative or non-finite tolerances, a `tau` outside `[0, beta]`,
    /// a non-positive `eta` and a non-finite frequency are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (beta, z) = (4.0, 1.0);
        for (pole_tol, coeff_tol, thermal_cutoff) in [
            (-1.0, 0.0, 0.0),
            (0.0, f64::NAN, 0.0),
            (0.0, 0.0, f64::INFINITY),
        ] {
            let opts = LehmannOpts {
                pole_tol,
                coeff_tol,
                thermal_cutoff,
                ..Default::default()
            };
            assert!(matches!(
                build(beta, z, two_rows(beta), &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        let terms = build(beta, z, two_rows(beta), &LehmannOpts::default()).expect("terms");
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
            let list = lehmann
                .term_list(a, b, &LehmannOpts::default())
                .expect("term list");
            let times = grid(beta, 200);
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

    /// A list is JSON and comes back with the same evaluations and the
    /// same bounds, the floats within the rounding of the parser, with
    /// and without the approximations and for a channel of noise.
    #[test]
    fn a_list_is_json_and_comes_back() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let beta = 6.0;
        let state = thermal(&h, &space, beta);
        let plain = LehmannOpts {
            channels: vec![
                (FactorId::new(0), FactorId::new(0)),
                (FactorId::new(0), FactorId::new(1)),
                (FactorId::new(0), FactorId::new(2)),
            ],
            ..Default::default()
        };
        let rough = LehmannOpts {
            pole_tol: 1e-3,
            coeff_tol: 1e-4,
            thermal_cutoff: 1e-6,
            ..plain.clone()
        };
        let lehmann = lehmann_single(&state, plain.clone()).expect("lehmann");
        let times = grid(beta, 25);
        let ns: Vec<i64> = (0..8).map(|n| n as i64).collect();
        let omegas: Vec<f64> = (-4..=4).map(|k| k as f64).collect();
        // the channel `(0, 1)` is noise, of one site and both spins: it
        // is kept term by term, then pruned to an empty list
        for (a, b, opts) in [
            (0, 0, &plain),
            (0, 1, &plain),
            (0, 2, &rough),
            (0, 1, &rough),
        ] {
            let found = lehmann.term_list(a, b, opts).expect("terms");
            let json = serde_json::to_string(&found).expect("serialize");
            let back: TermList = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back.len(), found.len());
            assert_eq!(back.original_len(), found.original_len());
            assert_eq!(back.rows.len(), found.rows.len());
            assert!(
                gap(
                    &found.tau(&times).expect("tau"),
                    &back.tau(&times).expect("tau")
                ) <= 1e-13
            );
            let x = found.iomega(&ns);
            let y = back.iomega(&ns);
            assert!(gap(&x, &y) <= 1e-13);
            let x = found
                .spectral_function(&omegas, 0.1)
                .expect("spectral function");
            let y = back
                .spectral_function(&omegas, 0.1)
                .expect("spectral function");
            assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() <= 1e-13));
            for (x, y) in [
                (found.tau_error(), back.tau_error()),
                (found.spectral_error(0.1), back.spectral_error(0.1)),
                (found.prune_bound(), back.prune_bound()),
                (found.merge_bound(), back.merge_bound()),
                (found.omitted_weight(), back.omitted_weight()),
            ] {
                assert!((x - y).abs() <= 1e-13 * x.abs().max(1e-300));
            }
        }
    }

    /// A list that comes back is refused with a negative `beta`, a
    /// partition function that is not positive, a negative bound or
    /// weight, or more terms than before the approximations.
    #[test]
    fn a_list_is_checked_when_it_comes_back() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, 6.0);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(FactorId::new(0), FactorId::new(0))],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let found = lehmann
            .term_list(0, 0, &LehmannOpts::default())
            .expect("terms");
        assert!(!found.rows.is_empty());
        let refused = |change: fn(&mut serde_json::Value), what: &str| {
            let mut value = serde_json::to_value(&found).expect("value");
            change(&mut value);
            let error = serde_json::from_value::<TermList>(value).expect_err(what);
            assert!(error.to_string().contains(what), "{error}");
        };
        refused(|v| v["beta"] = serde_json::json!(-1.0), "beta must be");
        refused(|v| v["z_shift"] = serde_json::json!(0.0), "z_shift must be");
        refused(|v| v["pruned"] = serde_json::json!(-1.0), "pruned must be");
        refused(|v| v["merged"] = serde_json::json!(-1.0), "merged must be");
        refused(
            |v| v["omitted"] = serde_json::json!(-1.0),
            "omitted must be",
        );
        refused(|v| v["original"] = serde_json::json!(0), "terms for");
        refused(
            |v| v["rows"][0]["wm"] = serde_json::json!(-1.0),
            "wm must be",
        );
        refused(
            |v| v["rows"][0]["terms"][0]["weight"] = serde_json::json!(-1.0),
            "weight must be",
        );
    }
}
