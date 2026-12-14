//
// Project : RustED (风荷)
// File    : src/spectroscopy/xps.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the core-level photoemission spectrum
//

use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::ops::{Elem, Expr};
use crate::spectroscopy::SpectralCurve;

use crate::lineshape::line;
use crate::spectroscopy::common::{check_common, check_grid, collect};

/// The options of a core-level photoemission spectrum.
#[derive(Clone, Debug)]
pub struct XpsOpts {
    /// The binding energies `Omega`, at least one.
    pub omega: Vec<f64>,

    /// The energy added to the binding energies `E_f - E_n`: it places
    /// the spectrum when the Hamiltonians do not carry the binding
    /// energy of the core level.
    pub edge: f64,

    /// The initial states of a population below it are left out.
    pub cutoff: f64,

    /// The line shape of every line, of unit integral.
    pub broadening: Broadening,
}

/// The core-level photoemission spectrum of the `initial` thermal
/// state: the removal of a core electron by each of the `cores`, an
/// operator of one annihilation, reaching the eigenstates of
/// `final_spectrum`, the states of one core electron fewer,
/// `I(Omega) = sum_c sum_n p_n sum_f |<f| c_core |n>|^2 L(Omega - edge -
/// E_f + E_n)` over the initial eigenstates `n` of the population `p_n`
/// and the final ones `f`, `L` the unit line shape of the broadening: a
/// single step of a constant cross section, the channels adding
/// incoherently, a spin sum being two channels of the caller. The
/// populations are those of the `ThermalState`: a masked state weighs
/// nothing, a state of a population below `opts.cutoff` is left out. The
/// energies are the absolute eigenvalues of the two spectra.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty or non-finite grid, a
/// non-finite edge, a `cutoff` outside `[0, 1)`, a width of the
/// broadening that is not finite and positive, no core operator, a core
/// operator that is not the removal of one electron, spectra that do
/// not come from the same space, and the errors of `Diagonalized::cross`
/// for an operator that maps an initial state outside the blocks of
/// `final_spectrum`. The messages begin with `xps:`.
pub fn xps(
    initial: &ThermalState,
    final_spectrum: &Diagonalized,
    cores: &[Expr],
    opts: &XpsOpts,
) -> Result<SpectralCurve, Error> {
    check(cores, opts)?;
    if initial.diagonalized().space != final_spectrum.space {
        return Err(Error::InvalidInput(
            "xps: the initial and the final states do not come from the same space".to_owned(),
        ));
    }
    // the lines of every channel: the channels add incoherently
    let mut lines = Vec::new();
    for core in cores {
        lines.extend(collect(
            initial,
            final_spectrum,
            core,
            opts.edge,
            opts.cutoff,
        )?);
    }
    let intensity = opts
        .omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(position, intensity)| intensity * line(opts.broadening, omega - position))
                .sum()
        })
        .collect();
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The options and the removals are usable; the messages name the
/// spectrum.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a grid of binding energies, an edge, a
/// cutoff or a broadening that is not usable, for no core operator and for a
/// core operator that is not the removal of one electron, the messages naming
/// `xps`.
fn check(cores: &[Expr], opts: &XpsOpts) -> Result<(), Error> {
    if let Err(found) = check_grid(&opts.omega, "binding energies")
        .and_then(|()| check_common(opts.edge, opts.cutoff, opts.broadening))
    {
        return Err(match found {
            Error::InvalidInput(what) => Error::InvalidInput(format!("xps: {what}")),
            other => other,
        });
    }
    let refuse = |what: &str| Error::InvalidInput(format!("xps: {what}"));
    if cores.is_empty() {
        return Err(refuse("no core operator was given"));
    }
    for (c, core) in cores.iter().enumerate() {
        // the removal of one electron: terms of one annihilation alone
        if core.terms().is_empty()
            || core
                .terms()
                .iter()
                .any(|term| !matches!(term.ops.as_slice(), [Elem::Annihilate(_)]))
        {
            return Err(refuse(&format!(
                "the core operator {c} is not the removal of one electron"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use serde_json::Value;

    use crate::atomic::{CoulombTensor, InterShell, SlaterShell, SlaterShells};
    use crate::basis::{Factor, FactorId, Sector, Space, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::DiagOpts;
    use crate::models::{Hopping, Lattice};
    use crate::ops::Term;

    use crate::atomic::{coulomb_expr, spin_orbit};
    use crate::diagonalization::diagonalize;
    use crate::lineshape::line;
    use crate::models::hubbard_lattice;
    use crate::spectroscopy::common::collect;

    /// The reference of `ref_xps.py`.
    const REFERENCE: &str = include_str!("../../tests/fixtures/xps.json");

    /// The reference of the photoemission.
    fn reference() -> Value {
        serde_json::from_str(REFERENCE).expect("the reference parses")
    }

    /// The list `name` of the `value`.
    fn numbers(value: &Value, name: &str) -> Vec<f64> {
        value[name]
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    }

    /// The number `name` of the `value`.
    fn number(value: &Value, name: &str) -> f64 {
        value[name].as_f64().expect("a number")
    }

    /// The ring of two Hubbard sites of the reference: the hopping `1`
    /// on each of its two bonds, `U = 4` and `mu = 0`; the space, the
    /// Hamiltonian and the modes `2 j + s`.
    fn ring() -> (Space, Expr, Vec<FactorId>) {
        let lattice = Lattice::chain(2, true).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let model = hubbard_lattice(&lattice, &hopping, &[4.0, 4.0], 0.0).expect("model");
        let modes = (0..4).map(FactorId::new).collect();
        (model.space, model.hamiltonian, modes)
    }

    /// The impurity of the reference: an `s` valence orbital at `0.5`
    /// holding one electron over a full `p` core shell at `-16`, the
    /// spin-orbit coupling `0.5` of the core shell and the Slater
    /// integrals of the case `spectra_siam`; the space, the Hamiltonian,
    /// the valence modes and the core ones.
    fn impurity() -> (Space, Expr, Vec<FactorId>, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|id| Factor::Fermion {
                    site: 0,
                    orbital: id.index() / 2,
                    spin: if id.index() % 2 == 0 {
                        Spin::Up
                    } else {
                        Spin::Down
                    },
                })
                .collect(),
        )
        .expect("Space::new");
        let (valence, core) = (ids[..2].to_vec(), ids[2..].to_vec());
        let shells = SlaterShells {
            shells: vec![
                SlaterShell { l: 0, f: vec![3.0] },
                SlaterShell {
                    l: 1,
                    f: vec![4.0, 2.0],
                },
            ],
            inter: vec![InterShell {
                a: 0,
                b: 1,
                f: vec![1.5],
                g: vec![0.8],
            }],
        };
        let levels = |modes: &[FactorId], level: f64| -> Expr {
            Expr::from_terms(
                modes
                    .iter()
                    .map(|id| Term::new(Complex::from(level), vec![Elem::Number(*id)]))
                    .collect(),
            )
        };
        let h = coulomb_expr(
            &space,
            &CoulombTensor::from_shells(&shells).expect("tensor"),
            &ids,
        )
        .expect("Coulomb")
            + levels(&valence, 0.5)
            + levels(&core, -16.0)
            + Expr::from_one_body(&space, &core, &spin_orbit(1, 0.5)).expect("spin orbit");
        (space, h, valence, core)
    }

    /// The Hamiltonian `h` diagonalized on the Fock blocks of the
    /// `sectors`.
    fn solved(space: &Space, h: &Expr, sectors: &[Sector]) -> Diagonalized {
        let blocks: Vec<BlockBasis> = sectors.iter().cloned().map(BlockBasis::Fock).collect();
        diagonalize(h, space, &blocks, &DiagOpts::default()).expect("diagonalize")
    }

    /// The removals of the electrons of the `modes`, one operator each.
    fn removals(modes: &[FactorId]) -> Vec<Expr> {
        modes
            .iter()
            .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
            .collect()
    }

    /// The case of the reference, the ring (`false`) or the impurity
    /// (`true`), at the inverse temperature `beta`: its thermal state,
    /// its final states and the removals.
    fn case(impurity_case: bool, beta: f64) -> (ThermalState, Diagonalized, Vec<Expr>) {
        if impurity_case {
            let (space, h, valence, core) = impurity();
            let first = solved(
                &space,
                &h,
                &[Sector::from_occupations(
                    &space,
                    &[(valence.as_slice(), 1), (core.as_slice(), 6)],
                )
                .expect("sector")],
            );
            let last = solved(
                &space,
                &h,
                &[
                    Sector::from_occupations(
                        &space,
                        &[(valence.as_slice(), 0), (core.as_slice(), 5)],
                    )
                    .expect("sector"),
                    Sector::from_occupations(
                        &space,
                        &[(valence.as_slice(), 1), (core.as_slice(), 5)],
                    )
                    .expect("sector"),
                ],
            );
            (
                ThermalState::new(first, beta).expect("thermal state"),
                last,
                removals(&core),
            )
        } else {
            let (space, h, modes) = ring();
            let first = solved(
                &space,
                &h,
                &[Sector::from_occupations(&space, &[(modes.as_slice(), 2)]).expect("sector")],
            );
            let last = solved(
                &space,
                &h,
                &[Sector::from_occupations(&space, &[(modes.as_slice(), 1)]).expect("sector")],
            );
            (
                ThermalState::new(first, beta).expect("thermal state"),
                last,
                removals(&modes),
            )
        }
    }

    /// The lines of the removals by the collector, no state cut off, in
    /// the order of the channels and of the collector.
    fn collected(
        initial: &ThermalState,
        last: &Diagonalized,
        cores: &[Expr],
        edge: f64,
    ) -> Vec<(f64, f64)> {
        let mut found = Vec::new();
        for core in cores {
            found.extend(collect(initial, last, core, edge, 0.0).expect("collect"));
        }
        found
    }

    /// The lines of `collected` within `1e-9` of a position as one of
    /// the summed weight, by position: the lines of the reference are
    /// merged the same way.
    fn lines(
        initial: &ThermalState,
        last: &Diagonalized,
        cores: &[Expr],
        edge: f64,
    ) -> Vec<(f64, f64)> {
        let mut found = collected(initial, last, cores, edge);
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (position, weight) in found {
            match merged.last_mut() {
                Some(last) if (position - last.0).abs() <= 1e-9 => last.1 += weight,
                _ => merged.push((position, weight)),
            }
        }
        merged
    }

    /// The largest amount by which `found` misses `expected`,
    /// `|x - y| - atol - rtol |y|`: at most zero when they agree.
    fn miss(found: &[f64], expected: &[f64], atol: f64, rtol: f64) -> f64 {
        assert_eq!(found.len(), expected.len());
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (x - y).abs() - atol - rtol * y.abs())
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The grid of an integral: the step `1e-4` from `low` to `high`,
    /// then points whose distance from the ends grows by the ratio
    /// `1.002` out to `1e7`, where the tails of a Lorentzian of the half
    /// width `1e-3` are below `1e-10` in all.
    fn wide(low: f64, high: f64) -> Vec<f64> {
        let (step, ratio, reach): (f64, f64, f64) = (1e-4, 1.002, 1e7);
        let count = ((high - low) / step).round() as usize;
        let mut grid: Vec<f64> = (0..=count).map(|k| low + step * k as f64).collect();
        let tail = |end: f64, sign: f64| -> Vec<f64> {
            let mut points = Vec::new();
            let mut k = 1.0;
            loop {
                let distance = step * (ratio.powf(k) - 1.0) / (ratio - 1.0);
                if distance > reach {
                    break;
                }
                points.push(end + sign * distance);
                k += 1.0;
            }
            points
        };
        grid.extend(tail(low, -1.0));
        grid.extend(tail(high, 1.0));
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        grid
    }

    /// The trapezoid integral of `y` on the grid of any step.
    fn integral(grid: &[f64], y: &[f64]) -> f64 {
        grid.windows(2)
            .zip(y.windows(2))
            .map(|(x, v)| (x[1] - x[0]) * (v[0] + v[1]) * 0.5)
            .sum()
    }

    /// The spectra are those of the reference, by a dense
    /// diagonalization and an explicit Lehmann sum of numpy: the ring
    /// with a valence electron removed under a Gaussian and the edge
    /// `0.5`, the impurity with a core electron removed under a
    /// Lorentzian and the edge `16`, point by point within the
    /// tolerances of the reference; the lines of the collector are those
    /// of the reference too, their weights summing to two and to six.
    #[test]
    fn the_spectra_agree_with_the_reference() {
        let reference = reference();
        let (atol, rtol) = (number(&reference, "atol"), number(&reference, "rtol"));
        for impurity_case in [false, true] {
            let name = if impurity_case { "siam" } else { "hubbard" };
            let data = &reference[name];
            let (initial, last, cores) = case(impurity_case, number(data, "beta"));
            let opts = XpsOpts {
                omega: numbers(data, "omega"),
                edge: number(data, "edge"),
                cutoff: 0.0,
                broadening: if impurity_case {
                    Broadening::Lorentzian(number(data, "eta"))
                } else {
                    Broadening::Gaussian(number(data, "sigma"))
                },
            };
            let found = xps(&initial, &last, &cores, &opts).expect("xps");
            let worst = miss(&found.intensity, &numbers(data, "intensity"), atol, rtol);
            assert!(
                worst <= 0.0,
                "{name}: the spectrum misses the reference by {worst}"
            );
            let theirs: Vec<(f64, f64)> = data["lines"]
                .as_array()
                .expect("the lines")
                .iter()
                .map(|line| {
                    let pair = line.as_array().expect("a line");
                    (
                        pair[0].as_f64().expect("a position"),
                        pair[1].as_f64().expect("a weight"),
                    )
                })
                .collect();
            let ours = lines(&initial, &last, &cores, opts.edge);
            assert_eq!(ours.len(), theirs.len(), "{name}: the number of the lines");
            let total = ours.iter().map(|line| line.1).sum::<f64>();
            for ((a, x), (b, y)) in ours.iter().zip(&theirs) {
                assert!(
                    (a - b).abs() <= atol && (x - y).abs() <= atol + rtol * y.abs(),
                    "{name}: the line {a} of the weight {x} against {b} of {y}"
                );
            }
            assert!(
                (total - if impurity_case { 6.0 } else { 2.0 }).abs() <= 1e-12,
                "{name}: {total}"
            );
        }
    }

    /// With no state cut off the spectrum integrates to the thermal
    /// occupation of the removed electrons, `<c^dag c>_T` over the
    /// channels: two for the ring and six for the impurity. The grid is
    /// fine over the lines and reaches far for the tails of the
    /// Lorentzian of the half width `1e-3`.
    #[test]
    fn the_integral_is_the_occupation() {
        for impurity_case in [false, true] {
            let name = if impurity_case { "siam" } else { "hubbard" };
            let reference = &reference()[name];
            let (initial, last, cores) = case(impurity_case, number(reference, "beta"));
            let all = lines(&initial, &last, &cores, 0.0);
            let grid = wide(
                all.first().expect("a line").0 - 1.0,
                all.last().expect("a line").0 + 1.0,
            );
            let opts = XpsOpts {
                omega: grid.clone(),
                edge: 0.0,
                cutoff: 0.0,
                broadening: Broadening::Lorentzian(1e-3),
            };
            let found = xps(&initial, &last, &cores, &opts).expect("xps");
            let total = integral(&grid, &found.intensity);
            // the number operators of the removed modes
            let counted = Expr::from_terms(
                cores
                    .iter()
                    .filter_map(
                        |core| match core.terms().first().map(|term| term.ops.as_slice()) {
                            Some([Elem::Annihilate(id)]) => Some(*id),
                            _ => None,
                        },
                    )
                    .map(|id| Term::new(Complex::ONE, vec![Elem::Number(id)]))
                    .collect(),
            );
            let expected = initial.expectation(&counted).expect("expectation").re;
            assert!(
                (total - expected).abs() <= 1e-8,
                "{name}: the integral {total} against the occupation {expected}, on {} points",
                grid.len()
            );
        }
    }

    /// The Voigt profile is taken as it is: the spectrum is the sum of
    /// the lines under `line`, to the bit; a Gaussian part of a size
    /// changes the Lorentzian of the same half width, and a negligible
    /// one leaves it.
    #[test]
    fn a_voigt_profile_is_taken() {
        let (initial, last, cores) = case(false, 5.0);
        let opts = XpsOpts {
            omega: (0..801).map(|k| -2.0 + 0.01 * k as f64).collect(),
            edge: 0.5,
            cutoff: 0.0,
            broadening: Broadening::Voigt {
                sigma: 0.15,
                gamma: 0.2,
            },
        };
        let found = xps(&initial, &last, &cores, &opts).expect("xps");
        // the lines as the collector gives them, not merged: the same
        // sum, operation by operation
        let all = collected(&initial, &last, &cores, opts.edge);
        let expected: Vec<f64> = opts
            .omega
            .iter()
            .map(|&omega| {
                all.iter()
                    .map(|&(position, weight)| weight * line(opts.broadening, omega - position))
                    .sum()
            })
            .collect();
        assert_eq!(found.intensity, expected);

        let peak = found.intensity.iter().fold(0.0_f64, |top, &x| top.max(x));
        let lorentzian = |gamma: f64| -> SpectralCurve {
            xps(
                &initial,
                &last,
                &cores,
                &XpsOpts {
                    broadening: Broadening::Lorentzian(gamma),
                    ..opts.clone()
                },
            )
            .expect("xps")
        };
        // a Gaussian part of a size lowers the peak and fills the space
        // between the lines
        let changed = miss(&found.intensity, &lorentzian(0.2).intensity, 0.0, 0.0);
        assert!(changed >= 1e-2 * peak, "{changed} against the peak {peak}");
        // a negligible Gaussian part is the Lorentzian, within the `1e-4`
        // of the approximation of the Faddeeva function
        let thin = xps(
            &initial,
            &last,
            &cores,
            &XpsOpts {
                broadening: Broadening::Voigt {
                    sigma: 1e-4,
                    gamma: 0.2,
                },
                ..opts.clone()
            },
        )
        .expect("xps");
        let worst = miss(&thin.intensity, &lorentzian(0.2).intensity, 0.0, 0.0);
        assert!(worst <= 1e-4 * peak, "{worst} against the peak {peak}");
    }

    /// What cannot serve is refused, the messages naming the spectrum:
    /// no core operator, a number operator, a creation, two removals in
    /// one term, an empty operator, a good operator among the bad ones,
    /// a `cutoff` outside `[0, 1)`, an empty or non-finite grid, a
    /// non-finite edge, a width of zero, and final states of another
    /// space.
    #[test]
    fn bad_options_and_bad_removals_are_refused() {
        let (initial, last, cores) = case(false, 5.0);
        let good = XpsOpts {
            omega: vec![-1.0, 0.0, 1.0],
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
        };
        let refused = |found: Result<SpectralCurve, Error>| match found {
            Err(Error::InvalidInput(what)) => {
                assert!(what.starts_with("xps:"), "{what}");
                true
            }
            _ => false,
        };
        let operator = |ops: Vec<Elem>| Expr::new(Complex::ONE, ops);
        let mode = FactorId::new(0);
        let count = FactorId::new(0);
        let other = FactorId::new(1);
        for (c, bad) in [
            vec![],
            vec![operator(vec![Elem::Number(count)])],
            vec![operator(vec![Elem::Create(mode)])],
            vec![operator(vec![
                Elem::Annihilate(mode),
                Elem::Annihilate(other),
            ])],
            vec![Expr::default()],
            vec![cores[0].clone(), operator(vec![Elem::Number(count)])],
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                refused(xps(&initial, &last, &bad, &good)),
                "the core operators {c}"
            );
        }
        assert!(xps(&initial, &last, &cores, &good).is_ok());
        for opts in [
            XpsOpts {
                cutoff: 1.5,
                ..good.clone()
            },
            XpsOpts {
                cutoff: 1.0,
                ..good.clone()
            },
            XpsOpts {
                omega: vec![],
                ..good.clone()
            },
            XpsOpts {
                omega: vec![0.0, f64::NAN],
                ..good.clone()
            },
            XpsOpts {
                edge: f64::INFINITY,
                ..good.clone()
            },
            XpsOpts {
                broadening: Broadening::Lorentzian(0.0),
                ..good.clone()
            },
        ] {
            assert!(refused(xps(&initial, &last, &cores, &opts)), "{opts:?}");
        }
        // final states of another space
        let elsewhere = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("Space::new");
        let lone = operator(vec![Elem::Number(count)]);
        let other = solved(
            &elsewhere,
            &lone,
            &[Sector::new(&elsewhere, &[]).expect("sector")],
        );
        assert!(refused(xps(&initial, &other, &cores, &good)));
    }
}
