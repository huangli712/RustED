//
// Project : RustED (风荷)
// File    : src/greens/pole_reduction.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : build the Lehmann terms of a channel, optionally pruning
//           terms and merging nearby poles
//

use fir::complex::Complex;

use crate::error::Error;

use crate::greens::SingleParticleGreen;

use crate::greens::lehmann_terms::{LehmannPole, LehmannRow, LehmannTerms};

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

impl SingleParticleGreen {
    /// The terms of the channel `(a, b)`, `a` and `b` being indices
    /// into `SingleParticleGreen::modes`, with the approximations of `opts` applied.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a tolerance that is not finite and non-negative.
    pub fn term_list(
        &self,
        a: usize,
        b: usize,
        opts: &PoleReductionOpts,
    ) -> Result<LehmannTerms, Error> {
        let channel = self.channel(a, b, "SingleParticleGreen::terms")?;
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
                LehmannPole {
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
        out.push(LehmannRow {
            em: base,
            wm,
            masked: false,
            terms: vec![LehmannPole {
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

    use std::f64::consts::PI;

    use fir::rng::{Rng, Xorshift64};

    use fir::math::{linspace, max_abs_diff, max_abs_diff_real};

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
    /// a non-positive `eta` and a non-finite frequency are rejected.
    #[test]
    fn rejects_invalid_inputs() {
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
