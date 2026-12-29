//
// Project : RustED (风荷)
// File    : src/xray/xas.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the X-ray absorption spectrum
//

use std::f64::consts::PI;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::blocks::BlockBasis;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::ResolventOpts;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::thermal::ThermalState;
use crate::xray::LineWidth;
use crate::xray::core_hole::CoreHolePath;
use crate::xray::curves::SpectralCurve;
use crate::xray::transient::TransientState;

use crate::blocks::check_blocks;
use crate::lineshape::profile;
use crate::spectral::{broaden, collect};
use crate::xray::transient::coherence;
use crate::xray::validation::{check_common, check_grid};

/// The options of an X-ray absorption spectrum.
#[derive(Clone, Debug)]
pub struct XasOpts {
    /// The incident photon energies, at least one.
    pub omega: Vec<f64>,

    /// The energy added to the excitation energies `E_n - E_m`: it
    /// places the spectrum when the Hamiltonians do not carry the
    /// binding energy of the core level.
    pub edge: f64,

    /// The initial states of a population below it are left out.
    pub cutoff: f64,

    /// The line shape of the lifetime of the core hole, of unit
    /// integral.
    pub broadening: Broadening,

    /// `Constant` works on all paths. A Lorentzian table must be
    /// `AtLinePosition` for `xas` and `xas_vibronic`, or
    /// `AtObservationFrequency` for `xas_lanczos`.
    pub width: LineWidth,
}

impl XasOpts {
    /// The options with the given width model.
    pub fn width(mut self, width: LineWidth) -> Self {
        self.width = width;
        self
    }
}

/// The options of an absorption spectrum built from lines are usable.
pub(super) fn check(opts: &XasOpts) -> Result<(), Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    opts.width.check_lines(opts.broadening)
}

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d`, per polarization channel:
/// `I(omega) = sum_m p_m sum_n |<n| D |m>|^2 L(omega - edge - E_n +
/// E_m)` over the initial eigenstates `m` of the population `p_m` and
/// the eigenstates `n` of the one-core-hole spectrum `hole`, `L` the
/// unit line shape of the broadening, or of the half width given by
/// `LineWidth::AtLinePosition` at `edge + E_n - E_m`. The populations are those
/// of the `ThermalState`: a masked state weighs nothing, a state of a
/// population below `opts.cutoff` is left out. The spectra of the
/// channels of a light are averaged by the caller. The energies are the
/// absolute eigenvalues of the two spectra.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty or non-finite grid, a
/// non-finite edge, a `cutoff` outside `[0, 1)`, a width of the
/// broadening that is not finite and positive, a table of widths that
/// is not usable at line positions, and for spectra that do not come
/// from the same space, and the errors of
/// `Diagonalized::cross` for an operator that maps an initial state
/// outside the blocks of `hole`.
pub fn xas(
    initial: &ThermalState,
    hole: &Diagonalized,
    d: &Expr,
    opts: &XasOpts,
) -> Result<SpectralCurve, Error> {
    check(opts)?;
    let first = initial.diagonalized();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "xas: the initial and the intermediate states do not come from the same space"
                .to_owned(),
        ));
    }
    // the lines: their position on the photon energy axis, their
    // integrated intensity and their line shape
    let mut lines = Vec::new();
    for &(position, intensity) in &collect(initial, hole, d, opts.edge, opts.cutoff)? {
        let shape = opts.width.at(opts.broadening, position);
        lines.push((position, intensity, shape));
    }
    let intensity = broaden(&opts.omega, &lines);
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d`, the one-core-hole Hamiltonian `h_hole`
/// resolved by the Lanczos tridiagonalization instead of the
/// diagonalization: the resolvent of every initial state `m` is taken at
/// the complex energies `omega - edge + E_m + i gamma`, the Lorentzian
/// of the broadening being the line of the core hole,
/// `I(omega) = sum_m p_m -(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>`,
/// with `gamma` the constant Lorentzian half width or the shift given by
/// `LineWidth::AtObservationFrequency` at `omega`, not at a line position.
/// A Gaussian or a Voigt profile takes the lines of the Ritz states of
/// the Krylov bases the resolvent certifies at the energies,
/// `I(omega) = sum_m p_m sum_j w_j L(omega - edge - theta_j + E_m)`.
/// The hole blocks are Fock blocks, the blocks of the `initial` spectrum
/// may be projected. The populations, the `cutoff` and the `edge` are
/// those of `xas`; `lanczos` certifies the solutions of the resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for a hole block without a state, for
/// an invalid grid, edge, cutoff, broadening or shift table, a table
/// of line widths at line positions, the errors of the Lanczos path
/// about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `lanczos.krylov`
/// vectors, and the errors of `Expr::transitions`.
pub fn xas_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d: &Expr,
    opts: &XasOpts,
    lanczos: &ResolventOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    opts.width.check_shifts(opts.broadening)?;
    check_blocks(space, hole_blocks, "xas_lanczos")?;
    let path = CoreHolePath::new(initial, h_hole, space, hole_blocks, opts.edge, *lanczos)?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![0.0; opts.omega.len()];
    // a Lorentzian is taken at the complex energies, its half width the
    // imaginary part of the shifts; a Gaussian or a Voigt profile from
    // the lines of the Ritz states of the bases certified at the scale
    // of the line, the narrower of its two widths
    let (scale, by_lines) = match opts.broadening {
        Broadening::Lorentzian(gamma) => (gamma, false),
        Broadening::Gaussian(sigma) => (sigma, true),
        Broadening::Voigt { sigma, gamma } => (sigma.min(gamma), true),
    };
    for (p, block) in first.blocks().iter().enumerate() {
        let absorption = path.absorption(d, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            if by_lines {
                let shifts = path.shifts(&opts.omega, energy, scale);
                let measures =
                    path.measures(&absorption, &block.basis, &block.evecs, m, &shifts)?;
                for (theta, mass) in measures {
                    for (x, &omega) in intensity.iter_mut().zip(&opts.omega) {
                        *x += population
                            * mass
                            * profile(opts.broadening, omega - (theta - energy + opts.edge));
                    }
                }
            } else {
                // the half width at every energy of the grid: the one of
                // the broadening, or the one a table gives there
                let half_widths: Vec<f64> = opts
                    .omega
                    .iter()
                    .map(|&omega| match opts.width.at(opts.broadening, omega) {
                        Broadening::Lorentzian(gamma) => gamma,
                        _ => scale,
                    })
                    .collect();
                let shifts = path.shifts_at(&opts.omega, energy, &half_widths);
                let (lifted, solutions) =
                    path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
                for (i, x) in solutions.iter().enumerate() {
                    intensity[i] -= population * slice_dotc(&lifted, x).im / PI;
                }
            }
        }
    }
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The transient X-ray absorption spectrum of the density matrix `rho`
/// under the absorption operator `d`, per polarization channel: the
/// populations of `xas` give way to the whole density matrix,
/// `I(omega) = (gamma / pi) sum_n sum_{m m'} <n| D |m> rho_{m m'}
/// conj(<n| D |m'>) / [(omega - edge - E_n + E_m + i gamma) (omega -
/// edge - E_n + E_m' - i gamma)]`: the amplitude of every intermediate
/// state `n` is the resolvent at the complex energy `omega + i gamma`,
/// and the amplitudes towards the eigenstates `m` of one block
/// interfere through their coherences. The line is the Lorentzian of the
/// broadening; for a diagonal `rho` this is `xas` without any cutoff.
/// The `cutoff` is not applied: a coherence carries the weight of both
/// of its states.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options, for a broadening that is not Lorentzian or a table of
/// widths, for a `hole` of
/// another space than the spectrum of `rho`, and the errors of
/// `Diagonalized::cross` for an operator that maps a state outside the
/// blocks of `hole`.
pub fn xas_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d: &Expr,
    opts: &XasOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    let Broadening::Lorentzian(gamma) = opts.broadening else {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum broadens Lorentzian, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    };
    if !matches!(opts.width, LineWidth::Constant) {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum takes the width of the broadening, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    }
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "xas_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    let mut intensity = vec![0.0; opts.omega.len()];
    // the amplitude of one intermediate state towards every initial
    // eigenstate, at one energy
    let mut row = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = rho.rho(p).expect("a block of the spectrum");
        for (q, matrix) in first.cross(hole, d, p, 0.0)? {
            let target = &hole.blocks()[q];
            for (n, &energy) in target.evals.iter().enumerate() {
                for (i, &omega) in opts.omega.iter().enumerate() {
                    row.clear();
                    for (m, &initial) in block.evals.iter().enumerate() {
                        // `1 / (omega - edge - (E_n - E_m) + i gamma)`
                        let denominator = Complex::new(omega - opts.edge - energy + initial, gamma);
                        row.push(
                            matrix.get(n, m) * denominator.conj() * (1.0 / denominator.abs_sqr()),
                        );
                    }
                    intensity[i] += gamma / PI * coherence(density, &row);
                }
            }
        }
    }
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;
    use fir::rng::Xorshift64;

    use fir::math::{lorentzian, max_abs_diff_rel, stepped_grid, trapezoid};
    use fir::testing::is_close_slices;

    use crate::atomic::{CoulombTensor, SlaterShell, SlaterShells};
    use crate::blocks::Projection;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, FactorId, Sector, Space, State};
    use crate::krylov::ResolventOpts;
    use crate::operators::{Elem, Term};
    use crate::realtime::SpectralQuench;
    use crate::xray::{
        IncidentLight, LineWidth, RixsOpts, TransientState, Transition, TransitionKind,
        ValenceShell,
    };

    use crate::atomic::spin_orbit;
    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::lineshape::profile;
    use crate::operators::coulomb_expr;
    use crate::testing::{
        absorption, blocks, coherent_levels, diagonal, excitation, fermions, number_operator, pair,
        random,
    };
    use crate::xray::{incoming_operators, rixs, rixs_transient, spectroscopy_sectors};

    /// The Gaussian of the standard deviation `sigma` at `x`.
    fn gaussian(x: f64, sigma: f64) -> f64 {
        (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
    }

    /// The free ion with one electron in a `p` shell over a full `s`
    /// core shell: the Coulomb repulsion and the spin-orbit coupling
    /// `zeta` of the valence shell, the dipole transition from the core
    /// shell to the valence one. The space holds the six valence spin
    /// orbitals, then the two core ones.
    fn ion(zeta: f64) -> (Space, Expr, Transition) {
        let space = fermions(8);
        let ids: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let (valence, core) = (ids[..6].to_vec(), ids[6..].to_vec());
        let shells = SlaterShells {
            shells: vec![SlaterShell {
                l: 1,
                f: vec![4.0, 2.0],
            }],
            pairs: vec![],
        };
        let coulomb = coulomb_expr(
            &space,
            &CoulombTensor::from_slater(&shells).expect("tensor"),
            &valence,
        )
        .expect("coulomb");
        let h = coulomb
            + Expr::from_one_body(&space, &valence, &spin_orbit(1, zeta)).expect("spin orbit")
            + number_operator(-5.0, 6)
            + number_operator(-5.0, 7);
        let transition = Transition {
            core,
            valence,
            kind: TransitionKind::Dipole { radial: 1.0 },
            valence_shell: ValenceShell::Complete,
        };
        (space, h, transition)
    }

    /// Whether every `found` is its `expected` within `tolerance`,
    /// absolute and relative to the expected value.
    fn agree(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        is_close_slices(found, expected, tolerance, tolerance)
    }

    /// A lone valence level and a lone core level give one line at
    /// `edge + epsilon_v - epsilon_c` of unit integrated intensity: the
    /// spectrum is the Gaussian or the Lorentzian itself, and the
    /// trapezoid integral of the Gaussian over a grid of ten points per
    /// standard deviation is one.
    #[test]
    fn a_lone_level_gives_one_line() {
        let space = fermions(2);
        // the valence level at `-1`, the core level at `-5`
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b10]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let second = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b01]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let d = excitation(0, 1);

        // `2001` points by `0.01` from `-6` to `14`, the line at `4`
        let omega = stepped_grid(-6.0, 0.01, 2001);
        let opts = XasOpts {
            omega: omega.clone(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.1),
            width: LineWidth::Constant,
        };
        let found = xas(&initial, &second, &d, &opts).expect("xas");
        assert_eq!(found.omega, omega);
        let expected: Vec<f64> = omega.iter().map(|&w| gaussian(w - 4.0, 0.1)).collect();
        assert!(agree(&found.intensity, &expected, 1e-14), "the Gaussian");
        assert!((trapezoid(&found.intensity, 0.01) - 1.0).abs() <= 1e-12);

        let opts = XasOpts {
            broadening: Broadening::Lorentzian(0.2),
            ..opts
        };
        let found = xas(&initial, &second, &d, &opts).expect("xas");
        let expected: Vec<f64> = omega
            .iter()
            .map(|&w| lorentzian(w - 4.0, 0.0, 0.2))
            .collect();
        assert!(agree(&found.intensity, &expected, 1e-14), "the Lorentzian");

        // the edge moves the line
        let opts = XasOpts {
            edge: 1.5,
            broadening: Broadening::Gaussian(0.1),
            ..opts
        };
        let found = xas(&initial, &second, &d, &opts).expect("xas");
        let expected: Vec<f64> = omega.iter().map(|&w| gaussian(w - 5.5, 0.1)).collect();
        assert!(agree(&found.intensity, &expected, 1e-14), "the edge");
    }

    /// One line at `4` is observed at `5`. The line and the imaginary
    /// shift sample different half widths unless the table is flat.
    #[test]
    fn line_width_and_frequency_shift_are_distinct_models() {
        let space = fermions(2);
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&h, &space, &blocks(&[sector(&space, vec![0b10])]), &opts)
            .expect("initial");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let holes = blocks(&[sector(&space, vec![0b01])]);
        let hole = diagonalize(&h, &space, &holes, &opts).expect("hole");
        let d = excitation(0, 1);
        let opts = XasOpts {
            omega: vec![5.0],
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
        };
        let diagonal = |opts: &XasOpts| xas(&initial, &hole, &d, opts);
        let solver = ResolventOpts {
            tolerance: 1e-11,
            krylov: 1,
            ..ResolventOpts::default()
        };
        let lanczos = |opts: &XasOpts| xas_lanczos(&initial, &h, &space, &holes, &d, opts, &solver);
        let plain = diagonal(&opts).expect("constant width");
        let shifted = lanczos(&opts).expect("constant shift");
        assert!(agree(&plain.intensity, &shifted.intensity, 1e-14));

        let table = vec![(4.0, 0.1), (5.0, 0.5)];
        let lines = opts.clone().width(LineWidth::AtLinePosition(table.clone()));
        let shifts = opts.width(LineWidth::AtObservationFrequency(table));
        let line = diagonal(&lines).expect("width at the line");
        let shift = lanczos(&shifts).expect("shift at the observation frequency");
        assert!((line.intensity[0] - 0.1 / (PI * 1.01)).abs() < 1e-14);
        assert!((shift.intensity[0] - 0.5 / (PI * 1.25)).abs() < 1e-14);
        assert!(matches!(diagonal(&shifts), Err(Error::InvalidInput(_))));
        assert!(matches!(lanczos(&lines), Err(Error::InvalidInput(_))));
        assert!(matches!(
            xas_transient(&thermal(&initial), &hole, &d, &lines),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The Hubbard atom over a core shell has two lines: the empty
    /// valence orbital absorbs at `edge - epsilon_c - mu` with the two
    /// core spins, the singly occupied one at `edge - epsilon_c - mu +
    /// U`; their intensities are in the ratio of the populations, and
    /// their sum is the thermal expectation of `D^dag D`.
    #[test]
    fn the_hubbard_atom_has_two_lines() {
        let space = fermions(4);
        let (u, mu, beta, edge) = (4.0, 0.7, 5.0, 1.3);
        let h = pair(u, 0, 1)
            + number_operator(-mu, 0)
            + number_operator(-mu, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
        let opts = DiagonalizationOpts::default();
        // the initial states: no valence electron, or one, over the full
        // core shell
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[
                Sector::from_states(&space, vec![0b1100]).expect("sector"),
                Sector::from_states(&space, vec![0b1101, 0b1110]).expect("sector"),
            ]),
            &opts,
        )
        .expect("initial");
        // the intermediate states: one valence electron, or two, over
        // one core hole
        let second = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(
                &space,
                vec![0b0101, 0b1001, 0b0110, 0b1010, 0b0111, 0b1011],
            )
            .expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, beta).expect("state");
        // the core electron keeps its spin
        let d = excitation(0, 2) + excitation(1, 3);

        // the populations: `Z = 1 + 2 exp(beta mu)`
        let single = (beta * mu).exp();
        let z = 1.0 + 2.0 * single;
        let (empty, occupied) = (1.0 / z, single / z);
        let (low, high) = (edge + 5.0 - mu, edge + 5.0 - mu + u);

        // `1861` points by `0.005` from `3` to `12.3`: the lines at
        // `5.6` and `9.6`, ten points per standard deviation
        let omega = stepped_grid(3.0, 0.005, 1861);
        let opts = XasOpts {
            omega: omega.clone(),
            edge,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.05),
            width: LineWidth::Constant,
        };
        let found = xas(&initial, &second, &d, &opts).expect("xas");
        let expected: Vec<f64> = omega
            .iter()
            .map(|&w| {
                2.0 * empty * gaussian(w - low, 0.05) + 2.0 * occupied * gaussian(w - high, 0.05)
            })
            .collect();
        assert!(agree(&found.intensity, &expected, 1e-13));
        // the integrated intensities: below `7.6` the low line, above
        // the high one, the point `920` being `7.6`
        let (below, above) = found.intensity.split_at(920);
        assert!((trapezoid(below, 0.005) - 2.0 * empty).abs() <= 1e-12);
        assert!((trapezoid(above, 0.005) - 2.0 * occupied).abs() <= 1e-12);
        // the sum is `<D^dag D> = 2 - n_v`
        let d_squared = Expr::from_terms(
            (0..2)
                .flat_map(|s| {
                    let (v, c) = (FactorId::new(s), FactorId::new(2 + s));
                    [
                        Term::new(Complex::ONE, vec![Elem::Number(c)]),
                        Term::new(Complex::from(-1.0), vec![Elem::Number(c), Elem::Number(v)]),
                    ]
                })
                .collect(),
        );
        let total = initial.expectation(&d_squared).expect("expectation").re;
        assert!((trapezoid(&found.intensity, 0.005) - total).abs() <= 1e-10);
        // the ratio of the high line to the low one is `exp(beta mu)`
        let ratio = trapezoid(above, 0.005) / trapezoid(below, 0.005);
        assert!((ratio - single).abs() <= 1e-10 * single);

        // a cutoff between the two populations leaves the empty orbital
        // out
        let opts = XasOpts {
            cutoff: 0.5 * (empty + occupied),
            ..opts
        };
        let found = xas(&initial, &second, &d, &opts).expect("xas");
        let expected: Vec<f64> = omega
            .iter()
            .map(|&w| 2.0 * occupied * gaussian(w - high, 0.05))
            .collect();
        assert!(agree(&found.intensity, &expected, 1e-13));
    }

    /// The collector gives the lines of the absorption: the core-hole
    /// atom of the two lines has two of them at `edge - epsilon_c - mu`
    /// and two at `edge - epsilon_c - mu + U`, one per core spin, of the
    /// populations as weights; a cutoff between the populations leaves
    /// the first pair out; `xas` is the sum of the collected lines under
    /// the line shape, to the bit.
    #[test]
    fn the_collector_gives_the_lines_of_the_absorption() {
        let space = fermions(4);
        let (u, mu, beta) = (4.0, 0.7, 5.0);
        let h = pair(u, 0, 1)
            + number_operator(-mu, 0)
            + number_operator(-mu, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[
                Sector::from_states(&space, vec![0b1100]).expect("sector"),
                Sector::from_states(&space, vec![0b1101, 0b1110]).expect("sector"),
            ]),
            &opts,
        )
        .expect("initial");
        let second = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(
                &space,
                vec![0b0101, 0b1001, 0b0110, 0b1010, 0b0111, 0b1011],
            )
            .expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, beta).expect("state");
        // the core electron keeps its spin
        let d = excitation(0, 2) + excitation(1, 3);
        // the populations: `Z = 1 + 2 exp(beta mu)`
        let single = (beta * mu).exp();
        let (empty, occupied) = (1.0 / (1.0 + 2.0 * single), single / (1.0 + 2.0 * single));

        for (edge, cutoff, pairs) in [(1.3, 0.0, 2usize), (-0.6, 0.5 * (empty + occupied), 1)] {
            // the lines in the order of the collector
            let found = collect(&initial, &second, &d, edge, cutoff).expect("collect");
            let mut sorted = found.clone();
            sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(sorted.len(), 2 * pairs, "edge {edge}, cutoff {cutoff}");
            // the lines of the singly occupied valence orbital, the
            // higher ones; the cutoff leaves out the pair of the empty one
            let (low, high) = (edge + 5.0 - mu, edge + 5.0 - mu + u);
            for (position, weight) in &sorted[2 * (pairs - 1)..] {
                assert!(
                    (position - high).abs() <= 1e-14,
                    "{position} against {high}"
                );
                assert!(
                    (weight - occupied).abs() <= 1e-12,
                    "{weight} against {occupied}"
                );
            }
            for (position, weight) in &sorted[..2 * (pairs - 1)] {
                assert!((position - low).abs() <= 1e-14, "{position} against {low}");
                assert!((weight - empty).abs() <= 1e-12, "{weight} against {empty}");
            }
            // the spectrum is the sum of the lines under the line shape
            let opts = XasOpts {
                omega: stepped_grid(3.0, 0.005, 1861),
                edge,
                cutoff,
                broadening: Broadening::Lorentzian(0.2),
                width: LineWidth::Constant,
            };
            let spectrum = xas(&initial, &second, &d, &opts).expect("xas");
            let expected: Vec<f64> = opts
                .omega
                .iter()
                .map(|&w| {
                    found
                        .iter()
                        .map(|&(position, weight)| {
                            weight * profile(Broadening::Lorentzian(0.2), w - position)
                        })
                        .sum()
                })
                .collect();
            assert_eq!(spectrum.intensity, expected, "edge {edge}, cutoff {cutoff}");
        }
    }

    /// For a free ion the absorption does not depend on the light:
    /// isotropic light is the average of the three linear channels, and
    /// equals each linear channel, unpolarized light along any direction
    /// and circular light.
    #[test]
    fn isotropic_light_is_any_light_for_a_free_ion() {
        let (space, h, transition) = ion(0.3);
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagonalizationOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let hole = diagonalize(&h, &space, &blocks(&holes), &opts).expect("hole");
        let opts = XasOpts {
            omega: stepped_grid(-1.0, 0.05, 201),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
        };
        // the spectrum averaged over the channels of the light
        let spectrum = |light: &IncidentLight, direction: Option<[f64; 3]>| -> Vec<f64> {
            let operators =
                incoming_operators(&space, &transition, light, direction).expect("operators");
            let mut sum = vec![0.0; opts.omega.len()];
            for d in &operators {
                let found = xas(&initial, &hole, d, &opts).expect("xas");
                for (s, &i) in sum.iter_mut().zip(&found.intensity) {
                    *s += i;
                }
            }
            sum.iter().map(|s| s / operators.len() as f64).collect()
        };
        let isotropic = spectrum(&IncidentLight::Isotropic, None);
        // not a trivial spectrum
        assert!(isotropic.iter().all(|i| i.is_finite()) && isotropic.iter().sum::<f64>() > 0.0);
        let linear = [
            IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            IncidentLight::Linear {
                epsilon: [0.0, 1.0, 0.0],
            },
            IncidentLight::Linear {
                epsilon: [0.0, 0.0, 1.0],
            },
        ];
        let mut average = vec![0.0; isotropic.len()];
        for light in &linear {
            let found = spectrum(light, None);
            // each linear channel is the isotropic spectrum
            assert!(agree(&found, &isotropic, 1e-12), "{light:?}");
            for (a, &f) in average.iter_mut().zip(&found) {
                *a += f / 3.0;
            }
        }
        assert!(agree(&average, &isotropic, 1e-14));
        let axis = [0.0, 0.0, 1.0];
        let found = spectrum(&IncidentLight::Unpolarized, Some(axis));
        assert!(agree(&found, &isotropic, 1e-12));
        let diagonal = 1.0 / 3.0_f64.sqrt();
        let found = spectrum(
            &IncidentLight::Unpolarized,
            Some([diagonal, diagonal, diagonal]),
        );
        assert!(agree(&found, &isotropic, 1e-12));
        let found = spectrum(
            &IncidentLight::Circular {
                handedness: 1,
                axis,
            },
            None,
        );
        assert!(agree(&found, &isotropic, 1e-12));
    }

    /// An empty or non-finite grid, a width that is not finite and
    /// positive, a cutoff outside `[0, 1)`, a non-finite edge and
    /// spectra of different spaces are refused.
    #[test]
    fn bad_options_are_refused() {
        let space = fermions(2);
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b10]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let second = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b01]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let d = excitation(0, 1);
        let refused = |opts: XasOpts| {
            matches!(
                xas(&initial, &second, &d, &opts),
                Err(Error::InvalidInput(_))
            )
        };
        let good = XasOpts {
            omega: vec![0.0, 1.0],
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
        };
        assert!(xas(&initial, &second, &d, &good).is_ok());
        assert!(refused(XasOpts {
            omega: vec![],
            ..good.clone()
        }));
        assert!(refused(XasOpts {
            omega: vec![0.0, f64::NAN],
            ..good.clone()
        }));
        for broadening in [
            Broadening::Lorentzian(0.0),
            Broadening::Lorentzian(-0.1),
            Broadening::Lorentzian(f64::INFINITY),
            Broadening::Gaussian(0.0),
            Broadening::Gaussian(f64::NAN),
        ] {
            assert!(
                refused(XasOpts {
                    broadening,
                    ..good.clone()
                }),
                "{broadening:?}"
            );
        }
        for cutoff in [-0.1, 1.0, f64::NAN] {
            assert!(refused(XasOpts {
                cutoff,
                ..good.clone()
            }));
        }
        assert!(refused(XasOpts {
            edge: f64::NAN,
            ..good.clone()
        }));
        // another space
        let other = fermions(3);
        let foreign = diagonalize(
            &(number_operator(-1.0, 0) + number_operator(-5.0, 1) + number_operator(-5.0, 2)),
            &other,
            &blocks(&[Sector::from_states(&other, vec![0b001, 0b010, 0b100]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        assert!(matches!(
            xas(&initial, &foreign, &d, &good),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Two valence levels give two lines, at `1` and `3`: the table of
    /// the widths makes them Lorentzians of the half widths interpolated
    /// at their positions. The Lanczos path takes a table of shifts;
    /// the transient spectrum takes only a constant width.
    #[test]
    fn the_table_of_the_widths_takes_the_position_of_the_line() {
        let space = fermions(3);
        // the valence levels at `-1` and `1`, the core level at `-5`
        let h = number_operator(-1.0, 0) + number_operator(1.0, 1) + number_operator(-5.0, 2);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b100]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let excited = Sector::from_states(&space, vec![0b001, 0b010]).expect("sector");
        let hole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let d = excitation(0, 2) + excitation(1, 2);
        // the lines at `edge - 1 + 5 = 1` and `edge + 1 + 5 = 3`
        let opts = XasOpts {
            omega: stepped_grid(-4.0, 0.01, 1201),
            edge: -3.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
        };
        let plain = xas(&initial, &hole, &d, &opts).expect("xas");
        let expected: Vec<f64> = opts
            .omega
            .iter()
            .map(|&w| lorentzian(w - 1.0, 0.0, 0.3) + lorentzian(w - 3.0, 0.0, 0.3))
            .collect();
        assert!(
            agree(&plain.intensity, &expected, 1e-13),
            "the width of the broadening"
        );

        let table = opts
            .clone()
            .width(LineWidth::AtLinePosition(vec![(0.0, 0.1), (4.0, 0.5)]));
        let found = xas(&initial, &hole, &d, &table).expect("xas");
        let expected: Vec<f64> = opts
            .omega
            .iter()
            .map(|&w| lorentzian(w - 1.0, 0.0, 0.2) + lorentzian(w - 3.0, 0.0, 0.4))
            .collect();
        assert!(
            agree(&found.intensity, &expected, 1e-13),
            "the table of the widths"
        );
        // `omega = 2` is the `600`-th point
        let at = lorentzian(1.0, 0.0, 0.2) + lorentzian(-1.0, 0.0, 0.4);
        assert!(
            (found.intensity[600] - at).abs() <= 1e-12,
            "{} against {at}",
            found.intensity[600]
        );

        // bad tables, and a table with another profile than the Lorentzian
        for width in [
            LineWidth::AtLinePosition(vec![]),
            LineWidth::AtLinePosition(vec![(1.0, 0.1), (0.0, 0.2)]),
            LineWidth::AtLinePosition(vec![(0.0, 0.1), (0.0, 0.2)]),
            LineWidth::AtLinePosition(vec![(0.0, 0.0)]),
        ] {
            let bad = opts.clone().width(width.clone());
            assert!(
                matches!(xas(&initial, &hole, &d, &bad), Err(Error::InvalidInput(_))),
                "{width:?}"
            );
        }
        let voigt = XasOpts {
            broadening: Broadening::Voigt {
                sigma: 0.1,
                gamma: 0.1,
            },
            ..opts.clone()
        };
        assert!(xas(&initial, &hole, &d, &voigt).is_ok());
        let bad = voigt.width(LineWidth::AtLinePosition(vec![(0.0, 0.1)]));
        assert!(matches!(
            xas(&initial, &hole, &d, &bad),
            Err(Error::InvalidInput(_))
        ));
        for broadening in [
            Broadening::Voigt {
                sigma: 0.0,
                gamma: 0.1,
            },
            Broadening::Voigt {
                sigma: 0.1,
                gamma: 0.0,
            },
            Broadening::Voigt {
                sigma: 0.1,
                gamma: f64::NAN,
            },
        ] {
            let bad = XasOpts {
                broadening,
                ..opts.clone()
            };
            assert!(
                matches!(xas(&initial, &hole, &d, &bad), Err(Error::InvalidInput(_))),
                "{broadening:?}"
            );
        }

        // the Lanczos path takes a table, the half width at the energy of
        // every point of the grid; the transient spectrum takes none
        let table = opts
            .clone()
            .width(LineWidth::AtObservationFrequency(vec![(0.0, 0.1)]));
        let blocks = blocks(std::slice::from_ref(&excited));
        assert!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks,
                &d,
                &opts,
                &ResolventOpts {
                    tolerance: 1e-10,
                    krylov: 300,
                    ..ResolventOpts::default()
                }
            )
            .is_ok()
        );
        assert!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks,
                &d,
                &table,
                &ResolventOpts {
                    tolerance: 1e-10,
                    krylov: 300,
                    ..ResolventOpts::default()
                }
            )
            .is_ok()
        );
        let rho = thermal(&initial);
        assert!(xas_transient(&rho, &hole, &d, &opts).is_ok());
        assert!(matches!(
            xas_transient(&rho, &hole, &d, &table),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The sector of the `states`.
    fn sector(space: &Space, states: Vec<State>) -> Sector {
        Sector::from_states(space, states).expect("sector")
    }

    /// The density matrix of the thermal state at the instant: per block
    /// the populations on the diagonal of the eigenbasis.
    fn thermal(state: &ThermalState) -> TransientState {
        let z = state.shifted_partition_function();
        let first = state.diagonalized();
        let rho = (0..first.blocks().len())
            .map(|b| diagonal(&state.weights(b).iter().map(|w| w / z).collect::<Vec<f64>>()))
            .collect();
        TransientState::new(first.clone(), rho).expect("transient")
    }

    /// The Hubbard atom over a core shell: the valence orbital `(0, 1)`
    /// and the core orbital `(2, 3)`, the spins up and down, the core
    /// level at `-5`; the states without a core hole and the ones with
    /// one core hole.
    fn atom(u: f64, mu: f64) -> (Space, Expr, Sector, Sector) {
        let space = fermions(4);
        let h = pair(u, 0, 1)
            + number_operator(-mu, 0)
            + number_operator(-mu, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
        let ground = sector(&space, vec![0b1100, 0b1101, 0b1110, 0b1111]);
        let excited = sector(&space, vec![0b0101, 0b1001, 0b0110, 0b1010, 0b0111, 0b1011]);
        (space, h, ground, excited)
    }

    /// The principal logarithm.
    fn log(z: Complex) -> Complex {
        Complex::new(z.abs().ln(), z.im.atan2(z.re))
    }

    /// A thermal density matrix gives the thermal spectra; without a
    /// quench the phase changes nothing, so the spectra do not depend on
    /// the time; a Gaussian line is refused.
    #[test]
    fn a_thermal_density_matrix_is_the_thermal_spectrum() {
        let (space, h, ground, excited) = atom(4.0, 0.7);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&h, &space, &blocks(std::slice::from_ref(&ground)), &opts)
            .expect("initial");
        let state = ThermalState::new(first, 5.0).expect("state");
        let hole = diagonalize(&h, &space, &blocks(&[excited]), &opts).expect("hole");
        let d = absorption();
        let xas_opts = XasOpts {
            omega: stepped_grid(2.0, 0.1, 80),
            edge: 1.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
        };
        let rixs_opts = RixsOpts {
            omega_in: stepped_grid(2.0, 0.25, 40),
            loss: stepped_grid(-1.0, 0.05, 201),
            edge: 1.3,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.15),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let expected_xas = xas(&state, &hole, &d, &xas_opts).expect("xas");
        let expected_rixs = rixs(&state, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs");
        assert!(
            expected_xas
                .intensity
                .iter()
                .fold(0.0_f64, |p, &x| p.max(x))
                > 0.1
        );
        let quench =
            SpectralQuench::quench_constant(&h, &h, &space, &blocks(&[ground]), 5.0, &opts)
                .expect("quench");
        // the thermal matrix itself, and the quench without a quench at
        // three instants
        let matrices = [
            thermal(&state),
            TransientState::from_real_time(&quench, 0.0).expect("transient"),
            TransientState::from_real_time(&quench, 0.3).expect("transient"),
            TransientState::from_real_time(&quench, 1.7).expect("transient"),
        ];
        for rho in &matrices {
            let found = xas_transient(rho, &hole, &d, &xas_opts).expect("xas_transient");
            assert!(agree(&found.intensity, &expected_xas.intensity, 1e-12));
            let found =
                rixs_transient(rho, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
            for (a, b) in found.intensity.iter().zip(&expected_rixs.intensity) {
                assert!(agree(a, b, 1e-12));
            }
        }
        assert!(matches!(
            xas_transient(
                &matrices[0],
                &hole,
                &d,
                &XasOpts {
                    broadening: Broadening::Gaussian(0.2),
                    ..xas_opts.clone()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A pure ground state gives the zero-temperature spectrum: every
    /// intermediate state takes the line of its amplitude off the ground
    /// state, by dense matrices.
    #[test]
    fn a_pure_ground_state_is_the_zero_temperature_spectrum() {
        let (space, h, ground, excited) = atom(4.0, 0.7);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&h, &space, &blocks(std::slice::from_ref(&ground)), &opts)
            .expect("initial");
        let hole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        let rho =
            TransientState::new(first, vec![diagonal(&[1.0, 0.0, 0.0, 0.0])]).expect("transient");
        let d = absorption();
        let (edge, gamma) = (1.3, 0.2);
        let xas_opts = XasOpts {
            omega: stepped_grid(2.0, 0.1, 80),
            edge,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(gamma),
            width: LineWidth::Constant,
        };
        let found = xas_transient(&rho, &hole, &d, &xas_opts).expect("xas_transient");
        // the dense reference: the lowest eigenstate of the ground sector
        let (eg, vg) =
            eigh(&h.assemble(&space, &ground, &ground, 0.0).expect("assemble")).expect("eigh");
        let (eh, vh) = eigh(
            &h.assemble(&space, &excited, &excited, 0.0)
                .expect("assemble"),
        )
        .expect("eigh");
        let absorb = d
            .assemble(&space, &ground, &excited, 0.0)
            .expect("assemble");
        let lifted: Vec<Complex> = (0..excited.len())
            .map(|r| {
                (0..ground.len())
                    .map(|c| absorb.get(r, c) * vg.get(c, 0))
                    .sum()
            })
            .collect();
        let expected: Vec<f64> = xas_opts
            .omega
            .iter()
            .map(|&w| {
                (0..excited.len())
                    .map(|k| {
                        let overlap: Complex = (0..excited.len())
                            .map(|r| vh.get(r, k).conj() * lifted[r])
                            .sum();
                        overlap.abs_sqr() * lorentzian(w - edge - eh[k] + eg[0], 0.0, gamma)
                    })
                    .sum()
            })
            .collect();
        assert!(expected.iter().fold(0.0_f64, |p, &x| p.max(x)) > 0.1);
        assert!(agree(&found.intensity, &expected, 1e-12));
    }

    /// Two coherent levels: after the quench the state without a core
    /// hole is the superposition `sum_k c_k |k>`, and the absorption is
    /// the interference of the two paths through the one state with a
    /// core hole,
    /// `gamma / pi |sum_k c_k <n| D |k> e^{-i E_k t} / (omega - edge - E_n + E_k + i gamma)|^2`,
    /// which the populations alone do not give.
    #[test]
    fn two_coherent_levels_interfere() {
        let model = coherent_levels();
        let (edge, gamma) = (0.0, 0.2);
        let xas_opts = XasOpts {
            omega: stepped_grid(2.0, 0.05, 101),
            edge,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(gamma),
            width: LineWidth::Constant,
        };
        for t in [0.0, 0.37, 1.3] {
            let rho = TransientState::from_real_time(&model.quench, t).expect("transient");
            let found =
                xas_transient(&rho, &model.hole, &model.d, &xas_opts).expect("xas_transient");
            let mut incoherent = vec![0.0; xas_opts.omega.len()];
            for (i, &omega) in xas_opts.omega.iter().enumerate() {
                let total: Complex = (0..2)
                    .map(|k| {
                        model.c[k]
                            * model.absorption[k]
                            * Complex::from_polar(1.0, -model.energies[k] * t)
                            / Complex::new(
                                omega - edge - model.energies[2] + model.energies[k],
                                gamma,
                            )
                    })
                    .sum();
                let expected = gamma / PI * total.abs_sqr();
                assert!(
                    (found.intensity[i] - expected).abs() <= 1e-12 * (1.0 + expected),
                    "t = {t}: {} vs {expected}",
                    found.intensity[i]
                );
                incoherent[i] = (0..2)
                    .map(|k| {
                        model.c[k].abs_sqr()
                            * model.absorption[k].abs_sqr()
                            * lorentzian(
                                omega - edge - model.energies[2] + model.energies[k],
                                0.0,
                                gamma,
                            )
                    })
                    .sum();
            }
            // the coherences count
            assert!(!agree(&found.intensity, &incoherent, 1e-3), "t = {t}");
        }
    }

    /// The integral of the absorption over the energy is the analytic sum
    /// `sum_{m m'} D_m rho_{m m'} conj(D_{m'}) 2 i gamma / (Delta_{m'} -
    /// Delta_m + 2 i gamma)`: the trapezoid rule on the grid, without
    /// its endpoint error, and with the tails of the lines beyond the
    /// grid; for a diagonal `rho` it is `sum_n <n| D rho D^dag |n>`.
    #[test]
    fn the_energy_integral_is_the_analytic_sum() {
        let model = coherent_levels();
        let (edge, gamma, t) = (0.0, 0.2, 0.37);
        let coherent = TransientState::from_real_time(&model.quench, t).expect("transient");
        let bare = TransientState::new(
            model.quench.post().clone(),
            vec![diagonal(&[model.c[0].abs_sqr(), model.c[1].abs_sqr()])],
        )
        .expect("transient");
        // `2501` energies by `0.004` from `-3` to `7`, fifty points per
        // half width
        let xas_opts = XasOpts {
            omega: stepped_grid(-3.0, 0.004, 2501),
            edge,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(gamma),
            width: LineWidth::Constant,
        };
        let (absorption, energies) = (model.absorption, model.energies);
        // the matrix of the coherences `rho_{m m'}(t)`, with or without
        // the off-diagonal ones
        let coherences = |diagonal_only: bool| -> [[Complex; 2]; 2] {
            std::array::from_fn(|m| {
                std::array::from_fn(|n| {
                    if diagonal_only && m != n {
                        Complex::ZERO
                    } else {
                        model.c[m]
                            * model.c[n].conj()
                            * Complex::from_polar(1.0, -(energies[m] - energies[n]) * t)
                    }
                })
            })
        };
        // the terms `coef (gamma / pi) / ((omega - a + i gamma) (omega - b - i gamma))` of the closed form
        let terms = |matrix: &[[Complex; 2]; 2]| -> Vec<(Complex, f64, f64)> {
            (0..2)
                .flat_map(|m| {
                    (0..2).map(move |n| {
                        (
                            absorption[m] * matrix[m][n] * absorption[n].conj(),
                            edge + energies[2] - energies[m],
                            edge + energies[2] - energies[n],
                        )
                    })
                })
                .collect()
        };
        // the integral of the closed form over the whole axis
        let analytic = |matrix: &[[Complex; 2]; 2]| -> f64 {
            terms(matrix)
                .iter()
                .map(|&(coef, a, b)| {
                    (coef * Complex::new(0.0, 2.0 * gamma) / Complex::new(b - a, 2.0 * gamma)).re
                })
                .sum()
        };
        // the primitive of a term, vanishing at the positive infinity
        let primitive = |coef: Complex, a: f64, b: f64, omega: f64| -> Complex {
            coef * Complex::from(gamma / PI)
                * (log(Complex::new(omega - a, gamma)) - log(Complex::new(omega - b, -gamma)))
                / Complex::new(a - b, -2.0 * gamma)
        };
        // the derivative of a term
        let derivative = |coef: Complex, a: f64, b: f64, omega: f64| -> Complex {
            let left = Complex::new(omega - a, gamma);
            let right = Complex::new(omega - b, -gamma);
            -Complex::from(gamma / PI) * coef * (left + right) / (left * left * right * right)
        };
        // the slope of the closed form at `omega`
        let slope = |matrix: &[[Complex; 2]; 2], omega: f64| -> Complex {
            terms(matrix)
                .iter()
                .map(|&(coef, a, b)| derivative(coef, a, b, omega))
                .sum()
        };
        // the integral of the terms beyond `omega`: the primitive drops
        // from its value to zero towards the positive infinity, and rises
        // from `coef 2 i gamma / (a - b - 2 i gamma)` to its value
        // towards the negative infinity
        let tail = |matrix: &[[Complex; 2]; 2], omega: f64| -> f64 {
            terms(matrix)
                .iter()
                .map(|&(coef, a, b)| {
                    let value = primitive(coef, a, b, omega);
                    if omega > 0.0 {
                        -value.re
                    } else {
                        let limit = coef * Complex::new(0.0, 2.0 * gamma)
                            / Complex::new(a - b, -2.0 * gamma);
                        (value - limit).re
                    }
                })
                .sum()
        };
        // for the diagonal matrix the sum is `<D rho D^dag>` over the one
        // state with a core hole
        let norm: f64 = (0..2)
            .map(|m| (absorption[m] * coherences(true)[m][m] * absorption[m].conj()).re)
            .sum();
        assert!((analytic(&coherences(true)) - norm).abs() <= 1e-12);
        for (rho, matrix) in [(&coherent, coherences(false)), (&bare, coherences(true))] {
            let found =
                xas_transient(rho, &model.hole, &model.d, &xas_opts).expect("xas_transient");
            // the trapezoid rule without its endpoint error of order
            // `h^2`, and with the tails of the lines beyond the grid
            let integral = trapezoid(&found.intensity, 0.004)
                - (0.004_f64.powi(2) / 12.0) * (slope(&matrix, 7.0) - slope(&matrix, -3.0)).re
                + tail(&matrix, 7.0)
                + tail(&matrix, -3.0);
            let analytic = analytic(&matrix);
            assert!(
                (integral - analytic).abs() <= 1e-12 * (1.0 + analytic.abs()),
                "{integral} vs {analytic}"
            );
        }
    }

    /// A density matrix that is not Hermitian or not positive
    /// semidefinite, a matrix of another order than its block, a wrong
    /// number of matrices and a non-finite entry are refused, so are a
    /// time that is not finite and a hole of another space.
    #[test]
    fn a_density_matrix_must_be_hermitian_and_positive() {
        let (space, h, ground, _) = atom(4.0, 0.7);
        let opts = DiagonalizationOpts::default();
        let first = diagonalize(&h, &space, &blocks(std::slice::from_ref(&ground)), &opts)
            .expect("initial");
        let refused = |rho: Vec<DenseMat>| {
            matches!(
                TransientState::new(first.clone(), rho),
                Err(Error::InvalidInput(_))
            )
        };
        let mut skewed = DenseMat::zeros(4);
        skewed.set(0, 0, Complex::ONE);
        skewed.set(0, 1, Complex::from(0.2));
        assert!(refused(vec![skewed]));
        assert!(refused(vec![diagonal(&[1.5, 0.0, 0.0, -0.5])]));
        assert!(refused(vec![DenseMat::zeros(3)]));
        assert!(refused(vec![]));
        let mut infinite = DenseMat::zeros(4);
        infinite.set(0, 0, Complex::new(f64::NAN, 0.0));
        assert!(refused(vec![infinite]));
        // the thermal density matrix of a level passes
        let rho = TransientState::new(
            first,
            vec![DenseMat::identity(4).scaled(Complex::from(0.25))],
        )
        .expect("transient");
        assert!(matches!(
            TransientState::from_real_time(
                &SpectralQuench::quench_constant(&h, &h, &space, &blocks(&[ground]), 5.0, &opts)
                    .expect("quench"),
                f64::NAN
            ),
            Err(Error::InvalidInput(_))
        ));
        // a hole of another space
        let other = fermions(2);
        let foreign = diagonalize(
            &number_operator(-1.0, 0),
            &other,
            &blocks(&[sector(&other, vec![0b01])]),
            &opts,
        )
        .expect("hole");
        assert!(matches!(
            xas_transient(
                &rho,
                &foreign,
                &absorption(),
                &XasOpts {
                    omega: vec![0.0],
                    edge: 0.0,
                    cutoff: 0.0,
                    broadening: Broadening::Lorentzian(0.2),
                    width: LineWidth::Constant,
                }
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The sparse product of a Hamiltonian on a Fock block is the dense
    /// matrix product.
    #[test]
    fn the_sparse_product_is_the_dense_product() {
        let space = fermions(4);
        let h = excitation(0, 1)
            + excitation(1, 0)
            + number_operator(-0.7, 0)
            + number_operator(0.3, 2)
            + Expr::from_terms(vec![Term::new(
                Complex::from(4.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            )]);
        let sector = Sector::new(&space, &[]).expect("sector");
        let n = sector.len();
        let mut rng = Xorshift64::new(3);
        let x = random(n, &mut rng);
        let sparse = h
            .transitions(&space, &sector, &sector, 0.0)
            .expect("transitions")
            .to_csr(n, n)
            .mat_vec(&x);
        let a = h.assemble(&space, &sector, &sector, 0.0).expect("assemble");
        let mut dense = vec![Complex::ZERO; n];
        for (r, y) in dense.iter_mut().enumerate() {
            for (c, &x_c) in x.iter().enumerate() {
                *y += a.get(r, c) * x_c;
            }
        }
        assert!(max_abs_diff_rel(&sparse, &dense) < 1e-13);
    }

    /// What cannot serve is refused: a non-Hermitian Hamiltonian, a
    /// projected hole block, a hole block without a state, hole blocks
    /// sharing a state, a spectrum of another space and a tolerance no
    /// rounding reaches.
    #[test]
    fn bad_requests_are_refused() {
        let (space, h, transition) = crate::testing::ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagonalizationOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let d_in = incoming_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let xas_opts = XasOpts {
            omega: stepped_grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
        };
        // a projected hole block: the first state of the sector alone
        let n = holes[0].len();
        let mut column = DenseMat::zeros_shape(n, 1);
        column.set(0, 0, Complex::ONE);
        let projected = vec![BlockBasis::Projected(
            Projection::new(holes[0].clone(), column).expect("projection"),
        )];
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &projected,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a hole block without a state
        let void = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(void.is_empty());
        let err = xas_lanczos(
            &initial,
            &h,
            &space,
            std::slice::from_ref(&void),
            &d_in,
            &xas_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect_err("an empty hole block");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "xas_lanczos: the block 0 holds no state"),
            "{err:?}"
        );
        // hole blocks sharing a state
        let twice = blocks(&[holes[0].clone(), holes[0].clone()]);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &twice,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a Hamiltonian that is not Hermitian
        let tilted = h.clone() + excitation(0, 2);
        assert!(
            xas_lanczos(
                &initial,
                &tilted,
                &space,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            )
            .is_err()
        );
        // a spectrum of another space
        let other = fermions(4);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &other,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a tolerance no rounding reaches
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &XasOpts { ..xas_opts.clone() },
                &ResolventOpts {
                    tolerance: 1e-20,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::NotConverged { .. })
        ));
    }

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// expected value.
    fn agree_within_peak(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        is_close_slices(found, expected, tolerance * peak, 0.0)
    }

    /// A Gaussian and a Voigt profile on the Lanczos path are those of
    /// the diagonalization, the lines of the Ritz states of the certified
    /// bases; a table of half widths constant is the Lorentzian of its
    /// half width, and one that varies broadens the lines of the higher
    /// energies: the curve differs from the constant one and loses height
    /// there, the weight spreading beyond the grid.
    #[test]
    fn the_gaussian_the_voigt_and_the_table_are_the_diagonalized_ones() {
        let (space, h, transition) = crate::testing::ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagonalizationOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let hole = diagonalize(&h, &space, &blocks(&holes), &opts).expect("hole");
        let d_in = incoming_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let lanczos = ResolventOpts {
            tolerance: 1e-11,
            krylov: 270,
            ..ResolventOpts::default()
        };
        let flat = vec![(7.5, 0.3), (9.5, 0.3)];
        let rising = LineWidth::AtObservationFrequency(vec![(7.5, 0.1), (9.5, 0.6)]);
        let cases = [
            (
                Broadening::Gaussian(0.3),
                LineWidth::Constant,
                LineWidth::Constant,
            ),
            (
                Broadening::Voigt {
                    sigma: 0.2,
                    gamma: 0.15,
                },
                LineWidth::Constant,
                LineWidth::Constant,
            ),
            (
                Broadening::Lorentzian(0.3),
                LineWidth::AtLinePosition(flat.clone()),
                LineWidth::AtObservationFrequency(flat),
            ),
        ];
        let mut curves = Vec::new();
        for (broadening, width, shift) in cases {
            let xas_opts = XasOpts {
                omega: stepped_grid(8.5, 0.1, 60),
                edge: 0.0,
                cutoff: 0.0,
                broadening,
                width,
            };
            let expected = xas(&initial, &hole, &d_in, &xas_opts).expect("xas");
            let xas_opts = xas_opts.width(shift);
            let found = xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &lanczos,
            )
            .expect("xas_lanczos");
            assert!(expected.intensity.iter().all(|i| i.is_finite()));
            assert!(
                agree_within_peak(&found.intensity, &expected.intensity, 1e-8),
                "{broadening:?}"
            );
            curves.push(found);
        }

        let rising = xas_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &XasOpts {
                omega: stepped_grid(8.5, 0.1, 60),
                edge: 0.0,
                cutoff: 0.0,
                broadening: Broadening::Lorentzian(0.3),
                width: rising,
            },
            &lanczos,
        )
        .expect("xas_lanczos");
        let flat = &curves[2];
        assert!(!agree_within_peak(&rising.intensity, &flat.intensity, 1e-3));
        // the higher energies are the broader ones: lower there
        let high = |curve: &SpectralCurve| -> f64 {
            curve
                .intensity
                .iter()
                .zip(&curve.omega)
                .filter(|&(_, omega)| *omega > 9.3)
                .map(|(x, _)| *x)
                .sum()
        };
        assert!(high(&rising) < high(flat));
    }
}
