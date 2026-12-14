//
// Project : RustED (风荷)
// File    : src/realtime/hhg.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the current and its harmonics under a Peierls pulse
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::PropagatorOpts;
use crate::models::{Hopping, Lattice};
use crate::ops::Action;

use crate::iterative::exp_iht;
use crate::models::{current_at, hubbard_peierls};
use crate::realtime::state::{check, expectation, observable};

/// The pulse of Murakami, PRB 103, 035110 (2021): the field
/// `E(t) = E0 g(u) [cos(Omega u) - (u / (Omega sigma^2)) sin(Omega u)]`
/// and the vector potential
/// `A(t) = -(E0 / Omega) g(u) sin(Omega u)`, `E = -dA/dt`, around `t0`
/// with the envelope `g(u) = exp[-u^2 / (2 sigma^2)]`, `u = t - t0`. A
/// bond of the displacement `d` along the axis carries the Peierls
/// phase `A(t) d` (`e = hbar = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    /// The amplitude `E0` of the field.
    pub e0: f64,

    /// The carrier frequency `Omega`.
    pub omega: f64,

    /// The centre `t0` of the envelope.
    pub t0: f64,

    /// The width `sigma` of the envelope.
    pub sigma: f64,
}

impl Pulse {
    /// The envelope `g(t) = exp[-u^2 / (2 sigma^2)]`, `u = t - t0`.
    fn envelope(&self, t: f64) -> f64 {
        let u = t - self.t0;
        (-u * u / (2.0 * self.sigma * self.sigma)).exp()
    }

    /// The vector potential
    /// `A(t) = -(E0 / Omega) g(u) sin(Omega u)`, vanishing with the
    /// envelope.
    pub fn vector_potential(&self, t: f64) -> f64 {
        let u = t - self.t0;
        -(self.e0 / self.omega) * (self.omega * u).sin() * self.envelope(t)
    }

    /// The field `E(t) = -dA/dt`.
    pub fn field(&self, t: f64) -> f64 {
        let u = t - self.t0;
        self.e0
            * self.envelope(t)
            * ((self.omega * u).cos()
                - u / (self.omega * self.sigma * self.sigma) * (self.omega * u).sin())
    }
}

/// The current under a pulse and its spectrum.
#[derive(Clone, Debug, PartialEq)]
pub struct Hhg {
    /// The instants `t_k = k dt` of the record, `k = 0 ..= nt`.
    pub time: Vec<f64>,

    /// `<psi(t_k)|J_axis(t_k)|psi(t_k)>`: the state and the current
    /// operator at the same instant.
    pub current: Vec<f64>,

    /// The frequencies `omegas`, as given.
    pub omega: Vec<f64>,

    /// The intensity `I(omega)`, a value per frequency.
    pub intensity: Vec<f64>,
}

/// The drive of `hhg` and the spectrum asked of it.
#[derive(Clone, Debug)]
pub struct HhgOpts {
    /// The pulse driving the lattice.
    pub pulse: Pulse,

    /// The axis `axis` of the lattice the vector potential is along.
    pub axis: usize,

    /// The width `dt` of a step.
    pub dt: f64,

    /// The number `nt` of the steps: the record holds `nt + 1` values.
    pub nt: usize,

    /// The frequencies `omega` of the spectrum, at least one.
    pub omegas: Vec<f64>,

    /// The width `window` of the Gaussian window of the spectrum.
    pub window: f64,

    /// The largest number `krylov` of the vectors of a step, as the one
    /// of `PropagatorOpts`.
    pub krylov: usize,
}

/// The current of the state `psi` on the block `basis` of `space` under
/// the pulse `opts.pulse` along the axis `opts.axis` of the lattice, and
/// its spectrum: the Hubbard model of the `lattice`, the `hopping` and
/// the `u`, at the chemical potential `mu`, driven through the Peierls
/// phases `A(t) d` of its bonds.
///
/// The step `k` of the width `opts.dt` is driven by the Peierls
/// Hamiltonian of the vector potential at the midpoint of the step,
/// `(k + 1/2) dt`, the state going from one end of a step to the other by
/// `exp_iht` with at most `opts.krylov` vectors. At the end `t_k = k dt`
/// of a step, the first record being the instant `0`, the current
/// operator `J_axis = dH / dA` is taken at `A(t_k)` and its expectation
/// value on the state of that instant is recorded, `opts.nt + 1` values.
/// The spectrum is
/// `I(omega) = omega^2 |sum_k (J_k - J_bar) w(t_k) e^{i omega t_k} dt|^2`,
/// `J_bar` the mean of the record and `w(t) = exp[-(t - t0)^2 / (2 window^2)]`
/// the window of the width `opts.window`, at every `omega` of
/// `opts.omegas`, whatever the frequency.
/// The state `psi` is the one before the pulse; the current keeps
/// oscillating after the pulse, so the record should outlast it by
/// several windows.
///
/// # Errors
/// Returns `Error::InvalidInput`, the message starting with `hhg:`, for
/// an `omega` of the pulse, a `sigma` or a `window` that is not finite
/// and positive, an `e0` or a `t0` that is not finite, `omegas` empty
/// or holding a frequency that is not finite, a flux in `hopping` (the
/// state is taken without one), a `dt` that is not finite and positive,
/// no step, a state that does not fit the block and a `space` other
/// than the one of the lattice; the errors of `hubbard_peierls` and
/// `current_at` for the lattice, the `u` and the `axis`; the errors of
/// `Action::on_block` for the Hamiltonians and the currents, and those
/// of `exp_iht`, among them `Error::NotConverged` when a step is not
/// certified.
#[allow(clippy::too_many_arguments)]
pub fn hhg(
    space: &Space,
    basis: &BlockBasis,
    psi: &[Complex],
    lattice: &Lattice,
    hopping: &Hopping,
    u: &[f64],
    mu: f64,
    opts: &HhgOpts,
) -> Result<Hhg, Error> {
    check("hhg", basis, psi, opts.dt, 1)?;
    if opts.nt == 0 {
        return Err(Error::InvalidInput(
            "hhg: at least one step is needed".to_owned(),
        ));
    }
    positive("frequency of the pulse", opts.pulse.omega)?;
    positive("width of the envelope", opts.pulse.sigma)?;
    positive("window", opts.window)?;
    if !opts.pulse.e0.is_finite() || !opts.pulse.t0.is_finite() {
        return Err(Error::InvalidInput(format!(
            "hhg: e0 and t0 must be finite, got {} and {}",
            opts.pulse.e0, opts.pulse.t0
        )));
    }
    if opts.omegas.is_empty() {
        return Err(Error::InvalidInput(
            "hhg: at least one frequency is needed".to_owned(),
        ));
    }
    if let Some(bad) = opts.omegas.iter().find(|omega| !omega.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "hhg: every frequency must be finite, got {bad}"
        )));
    }
    if hopping.flux != 0.0 {
        return Err(Error::InvalidInput(format!(
            "hhg: the hopping carries the flux {}, the state is taken without one",
            hopping.flux
        )));
    }
    // the model of the lattice: its space must be the one of the block
    let still = hubbard_peierls(lattice, hopping, u, mu, opts.axis, 0.0)?;
    if still.space != *space {
        return Err(Error::InvalidInput(
            "hhg: the space is not the one of the lattice".to_owned(),
        ));
    }
    let propagator = PropagatorOpts {
        krylov: opts.krylov,
        ..PropagatorOpts::default()
    };
    let mut state = psi.to_vec();
    let mut time = Vec::with_capacity(opts.nt + 1);
    let mut current = Vec::with_capacity(opts.nt + 1);
    for k in 0..=opts.nt {
        let t = k as f64 * opts.dt;
        // the state and the current operator at the same instant
        let operator = current_at(lattice, hopping, opts.axis, opts.pulse.vector_potential(t))?;
        let action = observable(space, &operator, basis)?;
        current.push(expectation(&action, &state)?.re);
        time.push(t);
        if k == opts.nt {
            break;
        }
        // the Hamiltonian at the midpoint of the step
        let mid = (k as f64 + 0.5) * opts.dt;
        let model = hubbard_peierls(
            lattice,
            hopping,
            u,
            mu,
            opts.axis,
            opts.pulse.vector_potential(mid),
        )?;
        let action = Action::on_block(space, &model.hamiltonian, basis, true)?;
        let step = exp_iht(
            state.len(),
            |x| action.apply(x),
            &state,
            &[opts.dt],
            &propagator,
        )?;
        state = step.vectors.into_iter().next().expect("one time");
    }
    // the spectrum: the current about its mean, under the window
    let mean = current.iter().sum::<f64>() / current.len() as f64;
    let mut intensity = Vec::with_capacity(opts.omegas.len());
    for &omega in &opts.omegas {
        let mut sum = Complex::ZERO;
        for (k, &j) in current.iter().enumerate() {
            let t = k as f64 * opts.dt;
            let weight = (-(t - opts.pulse.t0) * (t - opts.pulse.t0)
                / (2.0 * opts.window * opts.window))
                .exp();
            sum +=
                Complex::from((j - mean) * weight * opts.dt) * Complex::from_polar(1.0, omega * t);
        }
        intensity.push(omega * omega * sum.abs_sqr());
    }
    Ok(Hhg {
        time,
        current,
        omega: opts.omegas.clone(),
        intensity,
    })
}

/// `Error::InvalidInput` with the message of `hhg` unless `value` is
/// finite and positive.
///
/// # Errors
///
/// Returns `Error::InvalidInput` unless `value` is finite and positive.
fn positive(what: &str, value: f64) -> Result<(), Error> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "hhg: the {what} must be finite and positive, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use crate::basis::{Charge, Sector};
    use crate::diagonalization::DiagOpts;
    use crate::models::Model;
    use crate::ops::Expr;
    use crate::realtime::{EvolutionOpts, OperatorEvolution, TrackSpec};

    use crate::diagonalization::diagonalize;
    use crate::models::{bond_kinetic, hubbard_lattice, lattice_current};

    /// The pulse of the test of the chain of 4 sites: `E0 = 0.8`,
    /// `Omega = 1.5`, centred at `5` and of the width `1.5`.
    const CHAIN: Pulse = Pulse {
        e0: 0.8,
        omega: 1.5,
        t0: 5.0,
        sigma: 1.5,
    };

    /// The pulse of the test against the dense drive: `E0 = 1`,
    /// `Omega = 2.5`, centred at `4` and of the width `1.5`.
    const DRIVEN: Pulse = Pulse {
        e0: 1.0,
        omega: 2.5,
        t0: 4.0,
        sigma: 1.5,
    };

    /// The pulse of the test of the spectrum: weak and long, `E0 = 0.2`,
    /// `Omega = 2.5`, centred at `20` and of the width `8`.
    const SPECTRUM: Pulse = Pulse {
        e0: 0.2,
        omega: 2.5,
        t0: 20.0,
        sigma: 8.0,
    };

    /// `<J(t_k)>` of the open chain of 4 sites without the interaction,
    /// `t = 1`, started in its ground state of four electrons under the
    /// pulse `CHAIN`: every 25th step from the step `0` to the step
    /// `400` of the width `0.025`, then the largest `|J|` over the
    /// steps, by `ref_hhg.py`.
    const REFERENCE: [f64; 18] = [
        0.008649065000364635,
        0.006134442160865283,
        -0.07021989576755541,
        -0.23245266340382684,
        -0.1275856858108294,
        0.7614060867999398,
        1.684550668517741,
        0.6950840383777253,
        -2.1884964454588074,
        -3.589446349152542,
        -1.9183093526500063,
        1.0616867422344718,
        3.2495620439622868,
        3.494725104737408,
        1.8447987032028932,
        -0.42278159267108084,
        -2.2844124424175596,
        3.6638968448750093,
    ];

    /// `I(omega)` of the dimer without the interaction under the pulse
    /// `SPECTRUM`, the record of the width `0.02` outlasting the pulse
    /// by six windows of the width `4`: the first five harmonics and
    /// `3.5 Omega`, by `ref_hhg.py`.
    const HARMONICS: [(f64, f64); 6] = [
        (2.5, 26.25213472261451),
        (5.0, 2.492837147575047e-16),
        (7.5, 1.4387690697159636e-05),
        (10.0, 7.268437646577046e-17),
        (12.5, 2.1071435438354395e-13),
        (8.75, 6.151140043302518e-12),
    ];

    /// The open chain of `sites` sites with the hopping `t` and no flux.
    fn chain(sites: usize, t: f64) -> (Lattice, Hopping) {
        (
            Lattice::chain(sites, false).expect("the lattice"),
            Hopping {
                t: vec![t],
                flux: 0.0,
            },
        )
    }

    /// The Fock block of the `charges` of the model and the ground state
    /// on it, with the gap to the next level: the state must be alone at
    /// the bottom for the evolution to start from a defined one.
    fn ground(model: &Model, charges: &[Charge]) -> (BlockBasis, Vec<Complex>, f64) {
        let basis = BlockBasis::Fock(Sector::new(&model.space, charges).expect("the sector"));
        let found = diagonalize(
            &model.hamiltonian,
            &model.space,
            from_ref(&basis),
            &DiagOpts::default(),
        )
        .expect("the diagonalization");
        let block = &found.blocks()[0];
        let gap = block.evals[1] - block.evals[0];
        let psi = (0..basis.len()).map(|i| block.evecs.get(i, 0)).collect();
        (basis, psi, gap)
    }

    /// `E = -dA/dt` for the three pulses of the tests by a central
    /// difference, the closed values at the centre, the vector potential
    /// odd and the field even about it, and both vanishing with the
    /// envelope.
    #[test]
    fn the_field_is_minus_the_derivative_of_the_vector_potential() {
        for pulse in [CHAIN, DRIVEN, SPECTRUM] {
            let h = 1e-5;
            let mut worst = 0.0f64;
            for k in 0..=40 {
                let t = 2.0 * pulse.t0 * k as f64 / 40.0;
                let slope =
                    (pulse.vector_potential(t + h) - pulse.vector_potential(t - h)) / (2.0 * h);
                worst = worst.max((-slope - pulse.field(t)).abs() / pulse.e0);
            }
            assert!(worst <= 1e-9, "the pulse {pulse:?}: {worst}");
            assert!(pulse.vector_potential(pulse.t0) == 0.0);
            assert!(pulse.field(pulse.t0) == pulse.e0);
            let scale = pulse.e0 / pulse.omega;
            let (after, before) = (pulse.t0 + 0.37, pulse.t0 - 0.37);
            let odd = pulse.vector_potential(after) + pulse.vector_potential(before);
            assert!(odd.abs() <= 1e-14 * scale, "the pulse {pulse:?}: {odd}");
            let even = pulse.field(after) - pulse.field(before);
            assert!(
                even.abs() <= 1e-14 * pulse.e0,
                "the pulse {pulse:?}: {even}"
            );
            let far = pulse.vector_potential(pulse.t0 + 6.0 * pulse.sigma).abs();
            assert!(far <= 1.6e-8 * scale, "the pulse {pulse:?}: {far}");
        }
    }

    /// The Hubbard dimer, `U = 4` at half filling, started in its ground
    /// state: `<J(t_k)>` agrees with the dense piecewise drive by the
    /// same step Hamiltonians, sampled on the same instants. The dense
    /// drive tracks fixed operators; at the vector potential `a` the
    /// current of a chain is `cos(a) J(0) + sin(a) tau`, `tau` the
    /// kinetic energy of the bonds.
    #[test]
    fn the_dimer_agrees_with_the_dense_piecewise_drive() {
        let (lattice, hopping) = chain(2, 1.0);
        let (u, mu) = ([4.0; 2], 2.0);
        let model = hubbard_lattice(&lattice, &hopping, &u, mu).expect("the model");
        let (basis, psi, gap) = ground(&model, &[]);
        assert!(gap > 0.5, "the ground state is not alone: the gap {gap}");
        let (dt, nt) = (0.02, 400);
        let found = hhg(
            &model.space,
            &basis,
            &psi,
            &lattice,
            &hopping,
            &u,
            mu,
            &HhgOpts {
                pulse: DRIVEN,
                axis: 0,
                dt,
                nt,
                omegas: vec![2.5],
                window: 2.0,
                krylov: 0,
            },
        )
        .expect("the current");
        assert_eq!(found.time.len(), nt + 1);
        assert_eq!(found.current.len(), nt + 1);
        let steps: Vec<Expr> = (0..nt)
            .map(|k| {
                hubbard_peierls(
                    &lattice,
                    &hopping,
                    &u,
                    mu,
                    0,
                    DRIVEN.vector_potential((k as f64 + 0.5) * dt),
                )
                .expect("the step")
                .hamiltonian
            })
            .collect();
        let operators = [
            lattice_current(&lattice, &hopping, 0).expect("the current"),
            bond_kinetic(&lattice, &hopping, 0).expect("the kinetic energy"),
        ];
        let tracked = TrackSpec {
            modes: &[],
            observables: &operators,
        };
        // the ground state: at the inverse temperature 80 the first
        // excited state holds `e^{-66}` of the weight
        let dense = OperatorEvolution::piecewise(
            &model.hamiltonian,
            &steps,
            &model.space,
            from_ref(&basis),
            tracked,
            &EvolutionOpts::new(dt, 80.0),
        )
        .expect("the dense drive");
        let mut worst = 0.0f64;
        let mut largest = 0.0f64;
        for (k, (&t, &j)) in found.time.iter().zip(&found.current).enumerate() {
            assert_eq!(t, k as f64 * dt);
            let a = DRIVEN.vector_potential(t);
            let expected = a.cos() * dense.expectation(0, k).expect("the current").re
                + a.sin() * dense.expectation(1, k).expect("the kinetic energy").re;
            worst = worst.max((j - expected).abs());
            largest = largest.max(expected.abs());
        }
        assert!(
            largest > 0.1,
            "the current stays at {largest}: the test is empty"
        );
        assert!(
            worst <= 1e-8,
            "the current misses the dense drive by {worst}"
        );
    }

    /// The open chain of 4 sites without the interaction, started in its
    /// closed-shell ground state of four electrons: `<J(t_k)>` agrees
    /// with the single particles evolved by the Runge-Kutta scheme under
    /// the Hamiltonians of the midpoints of the steps.
    #[test]
    fn the_chain_without_interaction_agrees_with_the_script() {
        let (lattice, hopping) = chain(4, 1.0);
        let (u, mu) = ([0.0; 4], 0.0);
        let model = hubbard_lattice(&lattice, &hopping, &u, mu).expect("the model");
        let charges = [Charge::NUp(2), Charge::NDown(2)];
        let (basis, psi, gap) = ground(&model, &charges);
        assert!(gap > 0.5, "the ground state is not alone: the gap {gap}");
        let (dt, nt) = (0.025, 400);
        let found = hhg(
            &model.space,
            &basis,
            &psi,
            &lattice,
            &hopping,
            &u,
            mu,
            &HhgOpts {
                pulse: CHAIN,
                axis: 0,
                dt,
                nt,
                omegas: vec![1.5],
                window: 2.0,
                krylov: 0,
            },
        )
        .expect("the current");
        let picked = REFERENCE.len() - 1;
        assert_eq!(nt, (picked - 1) * 25);
        for (k, &expected) in REFERENCE[..picked].iter().enumerate() {
            let j = found.current[25 * k];
            assert!(
                (j - expected).abs() <= 1e-6,
                "the step {}: {j} against {expected}",
                25 * k
            );
        }
        let largest = found.current.iter().fold(0.0f64, |m, &j| m.max(j.abs()));
        let expected = REFERENCE[picked];
        assert!(
            (largest - expected).abs() <= 1e-6,
            "the largest |J|: {largest} against {expected}"
        );
    }

    /// The dimer without the interaction under the weak long pulse: the
    /// harmonics stand on the multiples of `Omega`, the first one being
    /// the largest of the first five and `3.5 Omega` between the third
    /// and the fourth; the six intensities are those of the script, the
    /// even harmonics being far below the odd ones by the symmetry of
    /// the dimer, and the spectrum is even in the frequency.
    #[test]
    fn the_harmonics_stand_on_the_multiples_of_the_frequency() {
        let (lattice, hopping) = chain(2, 1.0);
        let (u, mu) = ([0.0; 2], 0.0);
        let model = hubbard_lattice(&lattice, &hopping, &u, mu).expect("the model");
        let charges = [Charge::NUp(1), Charge::NDown(1)];
        let (basis, psi, gap) = ground(&model, &charges);
        assert!(gap > 0.5, "the ground state is not alone: the gap {gap}");
        let (dt, nt, window) = (0.02, 2200, 4.0);
        let omegas = [-2.5, 2.5, 5.0, 7.5, 10.0, 12.5, 8.75];
        let found = hhg(
            &model.space,
            &basis,
            &psi,
            &lattice,
            &hopping,
            &u,
            mu,
            &HhgOpts {
                pulse: SPECTRUM,
                axis: 0,
                dt,
                nt,
                omegas: omegas.to_vec(),
                window,
                krylov: 0,
            },
        )
        .expect("the spectrum");
        assert_eq!(found.omega, omegas);
        let intensity = |omega: f64| {
            let at = omegas.iter().position(|&w| w == omega).expect("asked for");
            found.intensity[at]
        };
        let first = [2.5, 5.0, 7.5, 10.0, 12.5].map(&intensity);
        assert!(
            first[0] == first.iter().copied().fold(0.0f64, f64::max),
            "the first harmonic {first:?}"
        );
        assert!(
            intensity(8.75) < 0.01 * intensity(7.5),
            "I(3.5 Omega) {} against I(3 Omega) {}",
            intensity(8.75),
            intensity(7.5)
        );
        for &(omega, expected) in &HARMONICS {
            let value = intensity(omega);
            // the even harmonics are compared more loosely: suppressed by
            // the symmetry of the dimer, they stand far below the odd ones
            let even = omega == 5.0 || omega == 10.0;
            let tolerance = if even { 1e-5 } else { 1e-6 };
            assert!(
                (value - expected).abs() <= tolerance * expected,
                "I({omega}): {value} against {expected}"
            );
            if even {
                assert!(
                    value <= 1e-10 * intensity(7.5),
                    "the even harmonic I({omega}): {value}"
                );
            }
        }
        let mirror = (intensity(-2.5) - intensity(2.5)).abs();
        assert!(mirror <= 1e-12 * intensity(2.5), "the mirror: {mirror}");
    }

    /// What cannot be driven is refused with `Error::InvalidInput`, the
    /// message starting with `hhg:`: a frequency of the pulse, a width of
    /// the envelope or a window that is not finite and positive, an `e0`
    /// or a `t0` that is not finite, no frequency or one that is not
    /// finite, a flux in the hopping, a step that is not positive, no
    /// step, a state that does not fit the block and a lattice of another
    /// space.
    #[test]
    fn what_cannot_be_driven_is_refused() {
        let (lattice, hopping) = chain(2, 1.0);
        let (u, mu) = ([4.0; 2], 2.0);
        let model = hubbard_lattice(&lattice, &hopping, &u, mu).expect("the model");
        let (basis, psi, _) = ground(&model, &[]);
        let taken =
            |pulse: &Pulse, hopping: &Hopping, dt: f64, nt: usize, omegas: &[f64], window: f64| {
                hhg(
                    &model.space,
                    &basis,
                    &psi,
                    &lattice,
                    hopping,
                    &u,
                    mu,
                    &HhgOpts {
                        pulse: *pulse,
                        axis: 0,
                        dt,
                        nt,
                        omegas: omegas.to_vec(),
                        window,
                        krylov: 0,
                    },
                )
            };
        let refused = |name: &str, found: Result<Hhg, Error>| match found {
            Err(Error::InvalidInput(message)) => {
                assert!(message.starts_with("hhg:"), "{name}: {message}");
            }
            Err(error) => panic!("{name}: another error: {error}"),
            Ok(_) => panic!("{name}: taken"),
        };
        let good = |pulse: &Pulse, hopping: &Hopping, omegas: &[f64], window: f64| {
            taken(pulse, hopping, 0.02, 2, omegas, window)
        };
        // the drive taken as it is: `DRIVEN` along the axis `0`
        let drive = || HhgOpts {
            pulse: DRIVEN,
            axis: 0,
            dt: 0.02,
            nt: 2,
            omegas: vec![2.5],
            window: 2.0,
            krylov: 0,
        };
        refused(
            "omega = 0",
            good(
                &Pulse {
                    omega: 0.0,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "omega < 0",
            good(
                &Pulse {
                    omega: -2.5,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "omega = NaN",
            good(
                &Pulse {
                    omega: f64::NAN,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "sigma = 0",
            good(
                &Pulse {
                    sigma: 0.0,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "sigma = inf",
            good(
                &Pulse {
                    sigma: f64::INFINITY,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "e0 = NaN",
            good(
                &Pulse {
                    e0: f64::NAN,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused(
            "t0 = inf",
            good(
                &Pulse {
                    t0: f64::INFINITY,
                    ..DRIVEN
                },
                &hopping,
                &[2.5],
                2.0,
            ),
        );
        refused("window = 0", good(&DRIVEN, &hopping, &[2.5], 0.0));
        refused("window < 0", good(&DRIVEN, &hopping, &[2.5], -2.0));
        refused("no omega", good(&DRIVEN, &hopping, &[], 2.0));
        refused(
            "omega = NaN",
            good(&DRIVEN, &hopping, &[2.5, f64::NAN], 2.0),
        );
        refused(
            "omega = -inf",
            good(&DRIVEN, &hopping, &[f64::NEG_INFINITY], 2.0),
        );
        let flux = Hopping {
            t: vec![1.0],
            flux: 0.25,
        };
        refused("a flux", good(&DRIVEN, &flux, &[2.5], 2.0));
        refused("dt = 0", taken(&DRIVEN, &hopping, 0.0, 2, &[2.5], 2.0));
        refused(
            "dt = NaN",
            taken(&DRIVEN, &hopping, f64::NAN, 2, &[2.5], 2.0),
        );
        refused("no step", taken(&DRIVEN, &hopping, 0.02, 0, &[2.5], 2.0));
        refused(
            "a short state",
            hhg(
                &model.space,
                &basis,
                &psi[..psi.len() - 1],
                &lattice,
                &hopping,
                &u,
                mu,
                &drive(),
            ),
        );
        let (other, hopping3) = chain(3, 1.0);
        refused(
            "a lattice of another space",
            hhg(
                &model.space,
                &basis,
                &psi,
                &other,
                &hopping3,
                &[4.0; 3],
                mu,
                &drive(),
            ),
        );
        // an axis that is not one of the three is that of the builders
        let error = hhg(
            &model.space,
            &basis,
            &psi,
            &lattice,
            &hopping,
            &u,
            mu,
            &HhgOpts { axis: 3, ..drive() },
        )
        .expect_err("the axis 3");
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        // and what can be driven is taken
        good(&DRIVEN, &hopping, &[2.5], 2.0).expect("taken");
    }
}
