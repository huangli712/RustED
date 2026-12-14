//
// Project : RustED (风荷)
// File    : src/spectroscopy/vibronic.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the absorption coupled to a phonon, the Franck-Condon series
//

use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::ops::Expr;
use crate::spectroscopy::{SpectralCurve, XasOpts};

use crate::lineshape::line;
use crate::spectroscopy::common::collect;
use crate::spectroscopy::xas::check;

/// The cumulative Franck-Condon weight at which the copies of a line
/// stop.
const CARRIED: f64 = 0.999_999;

/// A dispersionless phonon coupled to the number of the core holes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreHolePhonon {
    /// The frequency `omega0`, finite and positive.
    pub omega0: f64,

    /// The coupling `M` of the phonon to the number of the core holes,
    /// finite.
    pub coupling: f64,

    /// The number of the copies of a line at most, at least one.
    pub n_max: usize,
}

/// The Franck-Condon factors `FC_k = e^{-g} g^k / k!` of `k < n`, the
/// first `n` of them, not normalized: their sum is one minus the tail
/// `sum_{k >= n} FC_k`, which is at most `FC_n / (1 - g / (n + 1))` for
/// `g < n + 1`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `g` that is not finite or is
/// negative.
pub fn franck_condon(g: f64, n: usize) -> Result<Vec<f64>, Error> {
    if !g.is_finite() || g < 0.0 {
        return Err(Error::InvalidInput(format!(
            "franck_condon: g must be finite and non-negative, got {g}"
        )));
    }
    let mut factors = Vec::with_capacity(n);
    // `FC_0`, then `FC_k = FC_{k - 1} g / k`
    let mut factor = (-g).exp();
    for k in 0..n {
        if k > 0 {
            factor *= g / k as f64;
        }
        factors.push(factor);
    }
    Ok(factors)
}

/// The Franck-Condon weights of the copies of a line: the first
/// `n_max` factors at most, and fewer when they have accumulated the
/// weight `CARRIED` before.
///
/// # Errors
///
/// Returns the errors of `franck_condon`.
fn copies(g: f64, n_max: usize) -> Result<Vec<f64>, Error> {
    let all = franck_condon(g, n_max)?;
    let mut kept = all.len();
    let mut total = 0.0;
    for (k, &factor) in all.iter().enumerate() {
        total += factor;
        if total >= CARRIED {
            kept = k + 1;
            break;
        }
    }
    Ok(all[..kept].to_vec())
}

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d` on the one-core-hole spectrum `hole`, the
/// core hole coupled to the phonon of `phonon`: the final states see
/// `H_f + omega0 b^dag b + M (b^dag + b)`, the oscillator being in its
/// vacuum before the absorption, so that every electronic line
/// `w delta(omega - omega_i)` becomes its Franck-Condon series, the
/// copy `n` at `omega_i - M^2 / omega0 + n omega0` of the weight
/// `w e^{-g} g^n / n!` with `g = (M / omega0)^2`. The copies of a line
/// stop where the factors have accumulated `0.999999` or at
/// `phonon.n_max`, the first reached, and are not normalized to what
/// is left; a coupling `M = 0` gives the absorption itself. The lines
/// come from the electronic spectra by `collect`, then every copy takes
/// the line shape of the broadening at its own position, the half width
/// of a table of widths included, and the spectrum is broadened once.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options, for a frequency of the phonon that is not finite and
/// positive, a coupling that is not finite and a number of the copies
/// of zero, for spectra that do not come from the same space, and the
/// errors of `Diagonalized::cross`.
pub fn xas_vibronic(
    initial: &ThermalState,
    hole: &Diagonalized,
    d: &Expr,
    phonon: &CoreHolePhonon,
    opts: &XasOpts,
) -> Result<SpectralCurve, Error> {
    check(opts)?;
    let g = check_phonon(phonon)?;
    if initial.diagonalized().space != hole.space {
        return Err(Error::InvalidInput(
            "xas_vibronic: the initial and the intermediate states do not come from the same space"
                .to_owned(),
        ));
    }
    // the electronic lines, and the relaxation of the oscillator
    let electronic = collect(initial, hole, d, opts.edge, opts.cutoff)?;
    let shift = phonon.coupling * phonon.coupling / phonon.omega0;
    let factors = copies(g, phonon.n_max)?;
    let mut lines = Vec::new();
    for &(position, weight) in &electronic {
        for (n, &factor) in factors.iter().enumerate() {
            if factor == 0.0 {
                continue;
            }
            let at = position - shift + n as f64 * phonon.omega0;
            let shape = opts.width.at(opts.broadening, at)?;
            lines.push((at, weight * factor, shape));
        }
    }
    let intensity = opts
        .omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(position, intensity, shape)| intensity * line(shape, omega - position))
                .sum()
        })
        .collect();
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The phonon is usable; `g`, the displacement squared.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a frequency of the phonon that is not
/// finite and positive, for a coupling that is not finite and for a number of
/// the copies of a line that is zero.
fn check_phonon(phonon: &CoreHolePhonon) -> Result<f64, Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("xas_vibronic: {what}"));
    if !phonon.omega0.is_finite() || phonon.omega0 <= 0.0 {
        return Err(refuse(&format!(
            "the frequency of the phonon is finite and positive, got {}",
            phonon.omega0
        )));
    }
    if !phonon.coupling.is_finite() {
        return Err(refuse(&format!(
            "the coupling of the phonon is finite, got {}",
            phonon.coupling
        )));
    }
    if phonon.n_max == 0 {
        return Err(refuse("the number of the copies of a line is at least one"));
    }
    Ok((phonon.coupling / phonon.omega0).powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::atomic::{CoulombTensor, SlaterShell, SlaterShells};
    use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::DiagOpts;
    use crate::lineshape::{Broadening, LineWidth};
    use crate::ops::{Elem, Term};

    use crate::atomic::{coulomb_expr, spin_orbit};
    use crate::diagonalization::diagonalize;
    use crate::spectroscopy::xas;

    /// The inverse temperature: the phonon of the tests, of the
    /// frequency `0.2`, lies `80` over its vacuum.
    const BETA: f64 = 400.0;

    /// The frequency of the phonon of the tests.
    const OMEGA0: f64 = 0.2;

    /// The spin-orbit coupling of the ion.
    const ZETA: f64 = 0.3;

    /// The coupling of the plan: `g = 0.4`.
    fn coupling() -> f64 {
        0.4_f64.sqrt() * OMEGA0
    }

    /// `coef` times the number operator of the mode `a`.
    fn number(coef: f64, a: usize) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            vec![Elem::Number(FactorId::new(a))],
        )])
    }

    /// `c_a^dag c_b`.
    fn excitation(a: usize, b: usize) -> Expr {
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(a)),
                Elem::Annihilate(FactorId::new(b)),
            ],
        )
    }

    /// The space of the eight spin orbitals of the ion, with a boson of
    /// the occupations `0..=n_max` on the site `1` when `boson` is
    /// given.
    fn space(boson: Option<usize>) -> Space {
        let mut factors: Vec<Factor> = (0..8)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect();
        if let Some(n_max) = boson {
            factors.push(Factor::Boson {
                site: 1,
                orbital: 0,
                n_max,
            });
        }
        Space::new(factors).expect("Space::new")
    }

    /// The electronic Hamiltonian and the dipole of the ion on the
    /// `space`: a `p` valence shell, the spin orbitals `0 .. 6`, of the
    /// Slater integrals `4` and `2` and the spin-orbit coupling `zeta`,
    /// over an `s` core shell, the spin orbitals `6` and `7`, at `-5`;
    /// the core electron of a spin reaches the valence orbital `0` of
    /// its spin.
    fn electronic(space: &Space, zeta: f64) -> (Expr, Expr) {
        let ids: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let shells = SlaterShells {
            shells: vec![SlaterShell {
                l: 1,
                f: vec![4.0, 2.0],
            }],
            inter: vec![],
        };
        let h = coulomb_expr(
            space,
            &CoulombTensor::from_shells(&shells).expect("tensor"),
            &ids,
        )
        .expect("coulomb")
            + Expr::from_one_body(space, &ids, &spin_orbit(1, zeta)).expect("spin orbit")
            + number(-5.0, 6)
            + number(-5.0, 7);
        (h, excitation(0, 6) + excitation(1, 7))
    }

    /// The Fock block of the electronic states with `valence`
    /// electrons in the valence shell over `core` electrons in the core
    /// shell.
    fn block(space: &Space, valence: usize, core: usize) -> BlockBasis {
        let shell = |first: usize, count: usize| -> Vec<FactorId> {
            (first..first + count).map(FactorId::new).collect()
        };
        BlockBasis::Fock(
            Sector::from_occupations(
                space,
                &[
                    (shell(0, 6).as_slice(), valence),
                    (shell(6, 2).as_slice(), core),
                ],
            )
            .expect("sector"),
        )
    }

    /// The diagonalization of `h` on the `blocks`.
    fn solved(space: &Space, h: &Expr, blocks: &[BlockBasis]) -> Diagonalized {
        diagonalize(h, space, blocks, &DiagOpts::default()).expect("diagonalize")
    }

    /// The explicit model of the ion coupled to the phonon: the space
    /// with the boson, the Hamiltonian
    /// `h + omega0 b^dag b + M n_h (b^dag + b)` with `n_h` the number of
    /// the core holes, the Fock blocks of the states of the full core
    /// shell and of one core hole, and the dipole. The ion holds three
    /// electrons: the charges `(NUp(u), NDown(3 - u))` span its states
    /// and every occupation of the boson, and the core shell tells the
    /// initial from the final ones.
    fn explicit(
        zeta: f64,
        omega0: f64,
        m: f64,
        n_max: usize,
    ) -> (Space, Expr, Vec<BlockBasis>, Vec<BlockBasis>, Expr) {
        let space = space(Some(n_max));
        let (h, d) = electronic(&space, zeta);
        let (boson, core) = (FactorId::new(8), [FactorId::new(6), FactorId::new(7)]);
        let mut terms = vec![Term::new(Complex::from(omega0), vec![Elem::Number(boson)])];
        for b in [Elem::Annihilate(boson), Elem::Create(boson)] {
            // `M (2 - n_{c up} - n_{c down}) (b^dag + b)`
            terms.push(Term::new(Complex::from(2.0 * m), vec![b]));
            for id in core {
                terms.push(Term::new(Complex::from(-m), vec![Elem::Number(id), b]));
            }
        }
        let full = h + Expr::from_terms(terms);
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for up in 0..=3 {
            let sector =
                Sector::new(&space, &[Charge::NUp(up), Charge::NDown(3 - up)]).expect("sector");
            let (mut filled, mut one_hole) = (Vec::new(), Vec::new());
            for &state in sector.states() {
                let holes = core
                    .iter()
                    .filter(|id| state >> space.bit_offset(**id) & 1 == 0)
                    .count();
                match holes {
                    0 => filled.push(state),
                    1 => one_hole.push(state),
                    _ => {}
                }
            }
            if !filled.is_empty() {
                first.push(BlockBasis::Fock(
                    Sector::from_states(&space, filled).expect("sector"),
                ));
            }
            if !one_hole.is_empty() {
                last.push(BlockBasis::Fock(
                    Sector::from_states(&space, one_hole).expect("sector"),
                ));
            }
        }
        (space, full, first, last, d)
    }

    /// The states of the `blocks` in all.
    fn states(blocks: &[BlockBasis]) -> usize {
        blocks.iter().map(BlockBasis::len).sum()
    }

    /// The largest distance between the two spectra.
    fn distance(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// The options of a grid of `701` points by `0.01` from `2` to `9`,
    /// the broadening `shape`.
    fn opts(shape: Broadening) -> XasOpts {
        XasOpts {
            omega: (0..701).map(|k| 2.0 + 0.01 * k as f64).collect(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: shape,
            width: LineWidth::Constant,
            tolerance: 1e-10,
            krylov: 300,
        }
    }

    /// The factors are the Poisson law `e^{-g} g^k / k!` to `1e-15`,
    /// and their sum is one minus a tail below `1e-12`.
    #[test]
    fn the_factors_are_the_poisson_law() {
        let (g, n) = (0.4, 13);
        let found = franck_condon(g, n).expect("factors");
        assert_eq!(found.len(), n);
        let (mut factorial, mut power, mut total) = (1.0_f64, 1.0_f64, 0.0_f64);
        for (k, &factor) in found.iter().enumerate() {
            if k > 0 {
                factorial *= k as f64;
                power *= g;
            }
            let closed = (-g).exp() * power / factorial;
            assert!(
                (factor - closed).abs() <= 1e-15,
                "k {k}: {factor} against {closed}"
            );
            assert!(total + factor <= 1.0, "k {k}: the sum goes over one");
            total += factor;
        }
        assert!(1.0 - total < 1e-12, "the tail {total}");
        assert!(franck_condon(g, 0).expect("no factor").is_empty());
        assert_eq!(
            franck_condon(0.0, 4).expect("factors"),
            vec![1.0, 0.0, 0.0, 0.0]
        );
    }

    /// The Franck-Condon series is the explicit solution: the ion with
    /// the phonon of the frequency `0.2` and the coupling
    /// `sqrt(0.4) * 0.2`, diagonalized with a boson of thirteen
    /// occupations, against the series of thirteen copies at the most,
    /// under a Lorentzian and under a Voigt profile, within `1e-6` of
    /// the truncation of the series. The copies carry `- M^2 / omega0`:
    /// without it the series would stand `0.08` away.
    #[test]
    fn the_series_is_the_explicit_diagonalization() {
        let m = coupling();
        let bare = space(None);
        let (h, d) = electronic(&bare, ZETA);
        let first = block(&bare, 1, 2);
        let last = block(&bare, 2, 1);
        let initial = ThermalState::new(solved(&bare, &h, &[first]), BETA).expect("thermal");
        let hole = solved(&bare, &h, &[last]);
        let (wide, full, first_wide, last_wide, d_wide) = explicit(ZETA, OMEGA0, m, 12);
        // the sectors of the charges hold every occupation of the boson:
        // six electronic states of the full core shell and thirty of one
        // core hole, thirteen occupations each
        assert_eq!(states(&first_wide), 6 * 13);
        assert_eq!(states(&last_wide), 30 * 13);
        let initial_wide =
            ThermalState::new(solved(&wide, &full, &first_wide), BETA).expect("thermal");
        let hole_wide = solved(&wide, &full, &last_wide);
        for shape in [
            Broadening::Lorentzian(0.1),
            Broadening::Voigt {
                sigma: 0.08,
                gamma: 0.05,
            },
        ] {
            let opts = opts(shape);
            let series = xas_vibronic(
                &initial,
                &hole,
                &d,
                &CoreHolePhonon {
                    omega0: OMEGA0,
                    coupling: m,
                    n_max: 13,
                },
                &opts,
            )
            .expect("the series");
            let diagonalized =
                xas(&initial_wide, &hole_wide, &d_wide, &opts).expect("the explicit");
            let worst = distance(&series.intensity, &diagonalized.intensity);
            assert!(
                worst <= 1e-6,
                "{shape:?}: the series misses the explicit solution by {worst}"
            );
        }
    }

    /// The copies of a line stop where the factors have accumulated
    /// `0.999999`: seven of them for `g = 0.4`, the seventh carrying
    /// the sum from `0.999996` over the threshold, so thirteen copies
    /// at the most give the spectrum of seven; five give another one;
    /// no coupling gives the absorption itself, to the bit.
    #[test]
    fn the_copies_stop_at_the_carried_weight() {
        assert_eq!(copies(0.4, 13).expect("copies").len(), 7);
        assert_eq!(copies(0.4, 5).expect("copies").len(), 5);
        assert_eq!(copies(0.0, 13).expect("copies").len(), 1);
        assert_eq!(copies(50.0, 13).expect("copies").len(), 13);
        let m = coupling();
        let bare = space(None);
        let (h, d) = electronic(&bare, ZETA);
        let initial =
            ThermalState::new(solved(&bare, &h, &[block(&bare, 1, 2)]), BETA).expect("thermal");
        let hole = solved(&bare, &h, &[block(&bare, 2, 1)]);
        let opts = opts(Broadening::Lorentzian(0.1));
        let series = |n_max: usize, m: f64| -> SpectralCurve {
            xas_vibronic(
                &initial,
                &hole,
                &d,
                &CoreHolePhonon {
                    omega0: OMEGA0,
                    coupling: m,
                    n_max,
                },
                &opts,
            )
            .expect("the series")
        };
        assert_eq!(series(13, m).intensity, series(7, m).intensity);
        assert!(distance(&series(13, m).intensity, &series(5, m).intensity) > 1e-6);
        assert!(distance(&series(13, m).intensity, &series(6, m).intensity) > 1e-8);
        // no coupling: the absorption itself
        let plain = xas(&initial, &hole, &d, &opts).expect("xas");
        assert_eq!(series(13, 0.0).intensity, plain.intensity);
    }

    /// The copies stand at the relaxed positions: one copy alone is the
    /// absorption on the grid moved by `M^2 / omega0`, of every weight
    /// times `e^{-g}`.
    #[test]
    fn the_copies_stand_at_the_relaxed_positions() {
        let m = coupling();
        let bare = space(None);
        let (h, d) = electronic(&bare, ZETA);
        let initial =
            ThermalState::new(solved(&bare, &h, &[block(&bare, 1, 2)]), BETA).expect("thermal");
        let hole = solved(&bare, &h, &[block(&bare, 2, 1)]);
        let opts = opts(Broadening::Lorentzian(0.1));
        let one = xas_vibronic(
            &initial,
            &hole,
            &d,
            &CoreHolePhonon {
                omega0: OMEGA0,
                coupling: m,
                n_max: 1,
            },
            &opts,
        )
        .expect("one copy");
        let shift = m * m / OMEGA0;
        let moved = XasOpts {
            omega: opts.omega.iter().map(|&omega| omega + shift).collect(),
            ..opts
        };
        let plain = xas(&initial, &hole, &d, &moved).expect("xas");
        let peak = plain.intensity.iter().fold(0.0_f64, |top, &x| top.max(x));
        for (x, &y) in one.intensity.iter().zip(&plain.intensity) {
            assert!(
                (x - y * (-0.4_f64).exp()).abs() <= 1e-12 * (1.0 + peak),
                "{x} against {} times e^{{-g}}",
                y
            );
        }
        assert!(peak > 1.0);
    }

    /// A table of widths follows the copies: every copy takes the half
    /// width of the table at its own position, the spectrum being the
    /// sum of the copies under the shape of the table, to the bit, and
    /// not the spectrum of a constant width; with no coupling the table
    /// gives the absorption of `xas` itself.
    #[test]
    fn a_table_of_widths_follows_the_copies() {
        let m = coupling();
        let bare = space(None);
        let (h, d) = electronic(&bare, ZETA);
        let initial =
            ThermalState::new(solved(&bare, &h, &[block(&bare, 1, 2)]), BETA).expect("thermal");
        let hole = solved(&bare, &h, &[block(&bare, 2, 1)]);
        let mut opts = opts(Broadening::Lorentzian(0.1));
        opts.width = LineWidth::Table(vec![(2.0, 0.05), (9.0, 0.4)]);
        let phonon = CoreHolePhonon {
            omega0: OMEGA0,
            coupling: m,
            n_max: 13,
        };
        let found = xas_vibronic(&initial, &hole, &d, &phonon, &opts).expect("the series");
        // the electronic lines, every copy under the shape of the table
        // at its own position
        let electronic = collect(&initial, &hole, &d, opts.edge, opts.cutoff).expect("collect");
        let shift = m * m / OMEGA0;
        let factors = franck_condon(0.4, 7).expect("factors");
        let expected: Vec<f64> = opts
            .omega
            .iter()
            .map(|&omega| {
                electronic
                    .iter()
                    .flat_map(|&(position, weight)| {
                        factors.iter().enumerate().map(move |(n, &factor)| {
                            (position - shift + n as f64 * OMEGA0, weight * factor)
                        })
                    })
                    .map(|(at, weight)| {
                        let shape = opts.width.at(opts.broadening, at).expect("the shape");
                        weight * line(shape, omega - at)
                    })
                    .sum()
            })
            .collect();
        assert_eq!(found.intensity, expected);
        let constant = xas_vibronic(
            &initial,
            &hole,
            &d,
            &phonon,
            &XasOpts {
                width: LineWidth::Constant,
                ..opts.clone()
            },
        )
        .expect("a constant width");
        assert!(distance(&found.intensity, &constant.intensity) > 1e-3);
        // no coupling
        let plain = xas(&initial, &hole, &d, &opts).expect("xas");
        let uncoupled = xas_vibronic(
            &initial,
            &hole,
            &d,
            &CoreHolePhonon {
                coupling: 0.0,
                ..phonon
            },
            &opts,
        )
        .expect("no coupling");
        assert_eq!(uncoupled.intensity, plain.intensity);
    }

    /// What cannot serve is refused: a frequency of zero or not finite,
    /// a coupling that is not finite, no copy at all, a negative or a
    /// non-finite `g`, the options of `xas` that are not usable, and
    /// spectra of two spaces.
    #[test]
    fn bad_phonons_and_bad_factors_are_refused() {
        fn refused<T>(found: Result<T, Error>) -> bool {
            matches!(found, Err(Error::InvalidInput(_)))
        }
        assert!(refused(franck_condon(-0.1, 3)));
        assert!(refused(franck_condon(f64::NAN, 3)));
        assert!(refused(franck_condon(f64::INFINITY, 3)));
        assert!(franck_condon(0.0, 3).is_ok());

        let m = coupling();
        let bare = space(None);
        let (h, d) = electronic(&bare, ZETA);
        let initial =
            ThermalState::new(solved(&bare, &h, &[block(&bare, 1, 2)]), BETA).expect("thermal");
        let hole = solved(&bare, &h, &[block(&bare, 2, 1)]);
        let opts = opts(Broadening::Lorentzian(0.1));
        let phonon = |omega0: f64, coupling: f64, n_max: usize| CoreHolePhonon {
            omega0,
            coupling,
            n_max,
        };
        for bad in [
            phonon(0.0, m, 13),
            phonon(-OMEGA0, m, 13),
            phonon(f64::INFINITY, m, 13),
            phonon(OMEGA0, f64::NAN, 13),
            phonon(OMEGA0, m, 0),
        ] {
            assert!(
                refused(xas_vibronic(&initial, &hole, &d, &bad, &opts)),
                "{bad:?}"
            );
        }
        assert!(xas_vibronic(&initial, &hole, &d, &phonon(OMEGA0, m, 13), &opts).is_ok());
        // the options of `xas`
        for opts in [
            XasOpts {
                omega: vec![],
                ..opts.clone()
            },
            XasOpts {
                cutoff: 1.5,
                ..opts.clone()
            },
            XasOpts {
                broadening: Broadening::Lorentzian(0.0),
                ..opts.clone()
            },
        ] {
            assert!(refused(xas_vibronic(
                &initial,
                &hole,
                &d,
                &phonon(OMEGA0, m, 13),
                &opts
            )));
        }
        // the spectra of two spaces
        let (wide, full, first_wide, ..) = explicit(ZETA, OMEGA0, m, 12);
        let elsewhere =
            ThermalState::new(solved(&wide, &full, &first_wide), BETA).expect("thermal");
        assert!(refused(xas_vibronic(
            &elsewhere,
            &hole,
            &d,
            &phonon(OMEGA0, m, 13),
            &opts
        )));
    }
}
