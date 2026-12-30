//
// Project : RustED (风荷)
// File    : src/xray/xps.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the core-level photoemission spectrum
//

use fir::complex::Complex;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::operators::{Elem, Expr};
use crate::thermal::ThermalState;
use crate::xray::{SpectralCurve, TransientState};

use crate::lineshape::profile;
use crate::xray::lines::{broaden, thermal_lines};
use crate::xray::transient::coherence;
use crate::xray::validation::{check_common, check_grid};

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
        lines.extend(thermal_lines(
            initial,
            final_spectrum,
            core,
            opts.edge,
            opts.cutoff,
        )?);
    }
    let intensity = broaden(&opts.omega, &lines, |_| opts.broadening);
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The transient core-level photoemission spectrum of the density
/// matrix `rho`: the amplitudes of `xps`, `<f| c_core |n>` between every
/// initial eigenstate `n` of the blocks of the spectrum of `rho` and
/// every final eigenstate `f`, are carried by the whole density matrix
/// and not by populations alone, and the line shape enters as the real
/// amplitude `g = sqrt(L)` on the path `(n, f)`,
/// `I(Omega) = sum_c sum_f sum_{n n'} <f| c_core |n> rho_{n n'} conj(<f|
/// c_core |n'>) g(Omega - edge - E_f + E_n) g(Omega - edge - E_f +
/// E_{n'})`: the paths towards one final state interfere, the model of
/// `rixs_transient`; the phases the line shape leaves open are fixed by
/// it. The channels add incoherently. The `cutoff` is not applied: a
/// coherence carries the weight of both of its states. For a diagonal
/// `rho` this is `xps` without any cutoff.
///
/// # Errors
/// Returns the errors of `xps` about the options and the removals, their
/// messages headed by `xps:`, `Error::InvalidInput` for a
/// `final_spectrum` of another space than the spectrum of `rho`, and the
/// errors of `Diagonalized::cross` for an operator that maps a state
/// outside the blocks of `final_spectrum`.
pub fn xps_transient(
    rho: &TransientState,
    final_spectrum: &Diagonalized,
    cores: &[Expr],
    opts: &XpsOpts,
) -> Result<SpectralCurve, Error> {
    check(cores, opts)?;
    let first = rho.spectrum();
    if first.space != final_spectrum.space {
        return Err(Error::InvalidInput(
            "xps_transient: the states without a core hole and the final states do not come from the same space"
                .to_owned(),
        ));
    }
    let mut intensity = vec![0.0; opts.omega.len()];
    // the amplitude of one final state towards every initial eigenstate,
    // at one energy
    let mut row = Vec::new();
    for core in cores {
        for (p, block) in first.blocks().iter().enumerate() {
            let density = rho.rho(p).expect("a block of the spectrum");
            for (q, matrix) in first.cross(final_spectrum, core, p, 0.0)? {
                let target = &final_spectrum.blocks()[q];
                for (f, &final_energy) in target.evals.iter().enumerate() {
                    for (i, &omega) in opts.omega.iter().enumerate() {
                        row.clear();
                        for (n, &initial) in block.evals.iter().enumerate() {
                            // `g(Omega - edge - E_f + E_n)` on the path `(n, f)`
                            let shape = profile(
                                opts.broadening,
                                omega - opts.edge - final_energy + initial,
                            );
                            row.push(matrix.get(f, n) * Complex::from(shape.sqrt()));
                        }
                        intensity[i] += coherence(density, &row);
                    }
                }
            }
        }
    }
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

    use std::f64::consts::FRAC_1_SQRT_2;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;
    use fir::toml::{Table, Value};

    use fir::math::max_abs_diff_real;
    use fir::toml::parse;

    use crate::atomic::{CoulombTensor, ShellPair, SlaterShell, SlaterShells};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{BlockSpectrum, DiagonalizationOpts, Diagonalized};
    use crate::hilbert::{Factor, FactorId, Sector, Space, Spin};
    use crate::models::{Hopping, Lattice};
    use crate::operators::Term;

    use crate::atomic::spin_orbit;
    use crate::diagonalization::diagonalize;
    use crate::lineshape::profile;
    use crate::models::hubbard_lattice;
    use crate::testing::{entry, list};
    use crate::xray::lines::thermal_lines;

    /// The table of the `value`.
    fn table(value: &Value) -> &Table {
        match value {
            Value::Table(found) => found,
            other => panic!("a table, not {}", other.type_name()),
        }
    }

    /// The reference of `ref_xps.py`.
    const REFERENCE: &str = include_str!("../../tests/fixtures/xps.toml");

    /// The reference of the photoemission.
    fn reference() -> Table {
        parse(REFERENCE).expect("the reference parses")
    }

    /// The list `name` of the `value`.
    fn numbers(value: &Value, name: &str) -> Vec<f64> {
        crate::testing::numbers(entry(table(value), name))
    }

    /// The number `name` of the `value`.
    fn number(value: &Value, name: &str) -> f64 {
        crate::testing::number(entry(table(value), name))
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
            pairs: vec![ShellPair {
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
        let h = Expr::from_coulomb(
            &space,
            &CoulombTensor::from_slater(&shells).expect("tensor"),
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
        diagonalize(h, space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize")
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
            found.extend(
                thermal_lines(initial, last, core, edge, 0.0)
                    .expect("the lines")
                    .into_iter()
                    .map(|line| (line.position, line.intensity)),
            );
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
        let (atol, rtol) = (
            crate::testing::number(entry(&reference, "atol")),
            crate::testing::number(entry(&reference, "rtol")),
        );
        for impurity_case in [false, true] {
            let name = if impurity_case { "siam" } else { "hubbard" };
            let data = entry(&reference, name);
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
            let theirs: Vec<(f64, f64)> = list(entry(table(data), "lines"))
                .iter()
                .map(|line| {
                    let pair = list(line);
                    (
                        crate::testing::number(&pair[0]),
                        crate::testing::number(&pair[1]),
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
            let beta = number(entry(&reference(), name), "beta");
            let (initial, last, cores) = case(impurity_case, beta);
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
                    .map(|&(position, weight)| weight * profile(opts.broadening, omega - position))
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

    /// The transient photoemission of the density matrix built from the
    /// eigenstates of the initial spectrum with their Boltzmann weights,
    /// a diagonal density matrix, is the photoemission `xps` of the
    /// thermal state without any state cut off, for the ring and the
    /// impurity and under the three line shapes.
    #[test]
    fn a_diagonal_density_matrix_is_the_thermal_spectrum() {
        for impurity_case in [false, true] {
            let (initial, last, cores) = case(impurity_case, 3.0);
            let z = initial.shifted_partition_function();
            let mut states = Vec::new();
            for (b, block) in initial.diagonalized().blocks().iter().enumerate() {
                for (m, &weight) in initial.weights(b).iter().enumerate() {
                    // the eigenstate `m` in the basis of the block
                    let psi: Vec<Complex> = (0..block.evecs.nrows())
                        .map(|r| block.evecs.get(r, m))
                        .collect();
                    states.push((weight / z, b, psi));
                }
            }
            let rho = TransientState::from_states(initial.diagonalized().clone(), states)
                .expect("the transient state");
            let all = lines(&initial, &last, &cores, 0.0);
            let grid = wide(
                all.first().expect("a line").0 - 1.0,
                all.last().expect("a line").0 + 1.0,
            );
            for broadening in [
                Broadening::Lorentzian(0.3),
                Broadening::Gaussian(0.2),
                Broadening::Voigt {
                    sigma: 0.15,
                    gamma: 0.1,
                },
            ] {
                let opts = XpsOpts {
                    omega: grid.clone(),
                    edge: 0.0,
                    cutoff: 0.0,
                    broadening,
                };
                let found = xps_transient(&rho, &last, &cores, &opts).expect("the transient");
                let expected = xps(&initial, &last, &cores, &opts).expect("xps");
                let gap = max_abs_diff_real(&found.intensity, &expected.intensity);
                assert!(
                    gap <= 1e-12,
                    "the impurity {impurity_case}, {broadening:?}: {gap:e}"
                );
            }
        }
    }

    /// The transient photoemission of a coherent superposition of two
    /// eigenstates of the initial block of the ring is the sum over the
    /// final states of the squared amplitude of the removed state, the
    /// paths of the two components interfering.
    #[test]
    fn a_coherent_state_interferes() {
        let (initial, last, cores) = case(false, 3.0);
        let spectrum = initial.diagonalized();
        let block = &spectrum.blocks()[0];
        // `( |0> + i |1> ) / sqrt 2` in the basis of the block
        let amplitudes = [
            Complex::from(FRAC_1_SQRT_2),
            Complex::I * Complex::from(FRAC_1_SQRT_2),
        ];
        let mut psi = vec![Complex::ZERO; block.evecs.nrows()];
        for (r, x) in psi.iter_mut().enumerate() {
            for (m, &a) in amplitudes.iter().enumerate() {
                *x += block.evecs.get(r, m) * a;
            }
        }
        let rho = TransientState::from_states(spectrum.clone(), vec![(1.0, 0, psi)])
            .expect("the transient state");
        let grid: Vec<f64> = (-300..=300).map(|i| 0.01 * i as f64).collect();
        let opts = XpsOpts {
            omega: grid.clone(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.4),
        };
        let found = xps_transient(&rho, &last, &cores, &opts).expect("the transient");
        for (i, &omega) in grid.iter().enumerate() {
            let mut expected = 0.0;
            for core in &cores {
                for (q, matrix) in spectrum.cross(&last, core, 0, 0.0).expect("cross") {
                    let target = &last.blocks()[q];
                    for (f, &energy) in target.evals.iter().enumerate() {
                        let mut amplitude = Complex::ZERO;
                        for (n, &a) in amplitudes.iter().enumerate() {
                            let position = energy - block.evals[n];
                            amplitude += matrix.get(f, n)
                                * a
                                * Complex::from(profile(opts.broadening, omega - position).sqrt());
                        }
                        expected += amplitude.abs_sqr();
                    }
                }
            }
            let gap = (found.intensity[i] - expected).abs();
            assert!(gap <= 1e-12, "Omega = {omega}: {gap:e}");
        }
    }

    /// A state is refused that lies on a block the spectrum does not
    /// have, that has not one amplitude per state of its block, that is
    /// not finite and that carries a negative weight, and a state with a
    /// part outside the eigenvectors its block keeps: the block of the
    /// ring with its two highest eigenvectors replaced by the lowest one
    /// here, a spectrum `diagonalize` never gives, every eigenstate of a
    /// block being kept. A state of the eigenvectors kept passes, on the
    /// full spectrum, and the weights are the trace of the density
    /// matrices.
    #[test]
    fn bad_states_are_refused() {
        let (initial, _, _) = case(false, 3.0);
        let full = initial.diagonalized();
        let block = &full.blocks()[0];
        let n = block.evals.len();
        assert_eq!(n, 6);
        let state = |m: usize| -> Vec<Complex> {
            (0..block.evecs.nrows())
                .map(|r| block.evecs.get(r, m))
                .collect()
        };
        // the block with its two highest eigenvectors replaced by the
        // lowest one
        let mut data = Vec::with_capacity(n * n);
        for r in 0..n {
            for k in 0..n {
                data.push(block.evecs.get(r, if k < n - 2 { k } else { 0 }));
            }
        }
        let spanned = Diagonalized::from_blocks(
            full.space.clone(),
            vec![BlockSpectrum {
                basis: block.basis.clone(),
                evals: block.evals.clone(),
                evecs: DenseMat::from_vec(n, n, data),
            }],
        );
        let refused = |states: Vec<(f64, usize, Vec<Complex>)>, what: String| {
            match TransientState::from_states(spanned.clone(), states) {
                Err(Error::InvalidInput(message)) => {
                    assert!(
                        message.starts_with("TransientState::from_states: the state")
                            && message.contains(&what),
                        "{message}"
                    );
                }
                other => panic!("refused, got {other:?}"),
            }
        };
        refused(
            vec![(1.0, 1, state(0))],
            "lies on the block 1 of 1 blocks".to_owned(),
        );
        refused(
            vec![(1.0, 0, vec![Complex::ONE; n + 1])],
            format!("has {} amplitudes for the {n} states", n + 1),
        );
        refused(
            vec![(1.0, 0, vec![Complex::new(f64::NAN, 0.0); n])],
            "holds an entry that is not finite".to_owned(),
        );
        refused(
            vec![(-1.0, 0, state(0))],
            "a weight that is not finite or negative".to_owned(),
        );
        refused(
            vec![(1.0, 0, state(n - 1))],
            "lies partly outside the eigenvectors".to_owned(),
        );
        // a state of the eigenvectors kept passes, and the weights are the
        // trace of the density matrices
        let rho = TransientState::from_states(
            full.clone(),
            vec![(0.25, 0, state(0)), (0.5, 0, state(1))],
        )
        .expect("the transient state");
        let density = rho.rho(0).expect("a block");
        assert_eq!(density.ncols(), n);
        assert!((density.get(0, 0).re - 0.25).abs() <= 1e-14);
        assert!((density.get(1, 1).re - 0.5).abs() <= 1e-14);
        let trace: f64 = (0..n).map(|k| density.get(k, k).re).sum();
        assert!((trace - 0.75).abs() <= 1e-14, "{trace:e}");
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
