//
// Project : RustED (风荷)
// File    : src/realtime/floquet.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Floquet states and quasi-energies of a periodically driven
//           Hamiltonian: the spectrum read from the propagator over one
//           period, and the error estimate of a halved step
//

use std::f64::consts::TAU;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, BlockLayout};
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;
use crate::realtime::steps::Step;

use crate::dense::eigh;
use crate::realtime::drive::midpoint_steps;
use crate::realtime::layout::fock_layout;
use crate::realtime::steps::{cumulative, propagator};

/// The floor of the tolerance that gathers the eigenvalues of the
/// cosine into degenerate clusters.
const CLUSTER_FLOOR: f64 = 1e-12;

/// The residual of a Floquet state may exceed the tolerance of the
/// clusters by this factor.
const RESIDUAL_FACTOR: f64 = 100.0;

/// The Floquet spectrum of a driven Hamiltonian on one period.
#[derive(Clone, Debug)]
pub struct FloquetSpectrum {
    /// The quasi-energies in `(-Omega / 2, Omega / 2]`, ascending,
    /// `Omega = 2 pi / period`.
    pub energies: Vec<f64>,

    /// The Floquet states in the columns:
    /// `U(T, 0) v = e^{-i eps T} v`.
    pub states: DenseMat,

    /// The one-period propagator `U(T, 0)`.
    pub propagator: DenseMat,

    /// The period `T`.
    pub period: f64,

    /// The step `dt` of the midpoint rule.
    pub dt: f64,

    /// The largest residual `||U(T, 0) v - e^{-i eps T} v||`.
    pub residual: f64,

    /// The largest `|U^dag U - I|`.
    pub unitarity: f64,
}

/// The Floquet spectrum of the driven Hamiltonian `h(t)` on the period
/// `period`: the one-period propagator `U(T, 0)` by the midpoint rule of
/// the steps of width `dt`, `period / dt` a whole number, the step `k`
/// the constant `h(t_k + dt / 2)` as in `drive`; the quasi-energies from
/// the Hermitian cosine and sine of `U(T, 0)` alone, folded into
/// `(-Omega / 2, Omega / 2]`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a period or a step that is not
/// finite and positive, for a period that is not a whole number of steps
/// and for a Floquet state whose residual exceeds the tolerance, and the
/// errors of `Expr::assemble` and `eigh`.
pub fn floquet(
    space: &Space,
    h: impl Fn(f64) -> Expr,
    period: f64,
    dt: f64,
    blocks: &[BlockBasis],
) -> Result<FloquetSpectrum, Error> {
    FloquetPeriod::new(space, h, period, dt, blocks)?.spectrum()
}

/// One period of a drive, with the same midpoint Hamiltonians for the
/// quasi-energies and every traversal of the micromotion.
pub(crate) struct FloquetPeriod<'a> {
    space: &'a Space,
    all: Sector,
    layout: BlockLayout,
    hamiltonians: Vec<Expr>,
    period: f64,
    dt: f64,
}

impl<'a> FloquetPeriod<'a> {
    pub(crate) fn new(
        space: &'a Space,
        h: impl Fn(f64) -> Expr,
        period: f64,
        dt: f64,
        blocks: &[BlockBasis],
    ) -> Result<Self, Error> {
        if !period.is_finite() || period <= 0.0 || !dt.is_finite() || dt <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "floquet: the period and the step must be finite and positive, got {period} and {dt}"
            )));
        }
        let ratio = period / dt;
        let steps = ratio.round();
        if steps < 1.0 || (ratio - steps).abs() > 1e-9 {
            return Err(Error::InvalidInput(format!(
                "floquet: the period must be a whole number of steps, {period} / {dt} = {ratio}"
            )));
        }
        let all = Sector::new(space, &[])?;
        let hamiltonians = midpoint_steps(steps as usize, dt, h);
        let layout = fock_layout(blocks, space)?;
        Ok(Self {
            space,
            all,
            layout,
            hamiltonians,
            period,
            dt,
        })
    }

    pub(crate) fn n_steps(&self) -> usize {
        self.hamiltonians.len()
    }

    fn matrix(&self, k: usize) -> Result<DenseMat, Error> {
        self.hamiltonians[k].assemble(self.space, &self.all, &self.all, k as f64 * self.dt)
    }

    pub(crate) fn spectrum(&self) -> Result<FloquetSpectrum, Error> {
        let u = cumulative(&self.layout, self.dt, self.n_steps(), |k| self.matrix(k))?;
        spectrum(u, self.period, self.dt)
    }

    /// The Floquet states `states` of the one-period propagator at the step
    /// times `t_k = k dt` of the period: `visit(k, x, m)` receives
    /// `x = U(t_k, 0) states`, the Floquet states at `t_k` up to their
    /// phases, and `m`, the step Hamiltonian of the midpoint rule; one
    /// propagator is held at a time.
    pub(crate) fn walk(
        &self,
        states: &DenseMat,
        mut visit: impl FnMut(usize, &DenseMat, &DenseMat),
    ) -> Result<(), Error> {
        let mut cumulative = DenseMat::identity(states.nrows());
        for k in 0..self.n_steps() {
            let m = self.matrix(k)?;
            visit(k, &cumulative.matmul(states), &m);
            if k + 1 < self.n_steps() {
                let held = propagator(&Step::of_matrix(m, &self.layout), self.dt)?;
                cumulative = held.on_layout(&self.layout).matmul(&cumulative);
            }
        }
        Ok(())
    }
}

/// The energy `eps` on the circle of the period `omega`, in
/// `(-omega / 2, omega / 2]`.
pub(crate) fn folded(eps: f64, ohm: f64) -> f64 {
    let half = 0.5 * ohm;
    // Adding half a period first can round either neighbor of +half onto the cut.
    let remainder = eps % ohm;
    if remainder <= -half {
        remainder + ohm
    } else if remainder > half {
        remainder - ohm
    } else {
        remainder
    }
}

/// The Floquet spectrum of the one-period propagator `u = U(T, 0)`: the
/// cosine `(u + u^dag) / 2` and the sine `(u - u^dag) / (2 i)` are
/// Hermitian and commute; the eigenvectors of the cosine are gathered
/// into clusters of degenerate eigenvalues, of a width of the order of
/// the unitarity error, and the sine resolves the vectors of a cluster.
/// The phase of a state is `v^dag u v`, the quasi-energy its angle over
/// the period, the other way round.
pub(super) fn spectrum(u: DenseMat, period: f64, dt: f64) -> Result<FloquetSpectrum, Error> {
    let dim = u.nrows();
    let ohm = TAU / period;
    let adjoint = u.adjoint();
    // `U^dag U - I`
    let product = adjoint.matmul(&u);
    let mut unitarity = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            let expected = if i == j { Complex::ONE } else { Complex::ZERO };
            unitarity = unitarity.max((product.get(i, j) - expected).abs());
        }
    }
    let tolerance = CLUSTER_FLOOR.max(10.0 * unitarity);
    let hermitian = |a: Complex, b: Complex| -> DenseMat {
        let data = u
            .as_slice()
            .iter()
            .zip(adjoint.as_slice())
            .map(|(x, y)| a * *x + b * *y)
            .collect();
        DenseMat::from_vec(dim, dim, data)
    };
    let cosine = hermitian(Complex::new(0.5, 0.0), Complex::new(0.5, 0.0));
    let sine = hermitian(Complex::new(0.0, -0.5), Complex::new(0.0, 0.5));
    let (levels, vectors) = eigh(&cosine)?;
    // the quasi-energy and the state of every member of the clusters
    let mut found: Vec<(f64, Vec<Complex>)> = Vec::with_capacity(dim);
    let mut residual = 0.0f64;
    let mut start = 0;
    while start < dim {
        // the cluster `[start, end)` of eigenvalues within the tolerance
        let mut end = start + 1;
        while end < dim && levels[end] - levels[end - 1] <= tolerance {
            end += 1;
        }
        let mut data = Vec::with_capacity(dim * (end - start));
        for i in 0..dim {
            for j in start..end {
                data.push(vectors.get(i, j));
            }
        }
        let cluster = DenseMat::from_vec(dim, end - start, data);
        // the sine splits the degenerate members of the cluster
        let resolved = if end - start == 1 {
            cluster
        } else {
            let (_, rotation) = eigh(&cluster.adjoint().matmul(&sine).matmul(&cluster))?;
            cluster.matmul(&rotation)
        };
        for k in 0..resolved.ncols() {
            let state: Vec<Complex> = (0..dim).map(|i| resolved.get(i, k)).collect();
            // `U v` and `v^dag U v`
            let mut propagated = vec![Complex::ZERO; dim];
            for (i, slot) in propagated.iter_mut().enumerate() {
                for (j, &x) in state.iter().enumerate() {
                    *slot += u.get(i, j) * x;
                }
            }
            let phase: Complex = state
                .iter()
                .zip(&propagated)
                .map(|(x, y)| x.conj() * *y)
                .fold(Complex::ZERO, |a, b| a + b);
            let energy = folded(phase.im.atan2(phase.re) / -period, ohm);
            // `||U v - e^{-i eps T} v||`, `e^{-i eps T}` the phase on the unit circle
            let unit = phase.scale(1.0 / phase.abs());
            let distance: f64 = state
                .iter()
                .zip(&propagated)
                .map(|(x, y)| (*y - unit * *x).abs_sqr())
                .sum::<f64>()
                .sqrt();
            residual = residual.max(distance);
            found.push((energy, state));
        }
        start = end;
    }
    let bound = RESIDUAL_FACTOR * tolerance;
    if residual > bound {
        return Err(Error::InvalidInput(format!(
            "floquet: the residual {residual} of a Floquet state exceeds {bound}"
        )));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut states = DenseMat::zeros(dim);
    for (k, (_, state)) in found.iter().enumerate() {
        for (i, &x) in state.iter().enumerate() {
            states.set(i, k, x);
        }
    }
    Ok(FloquetSpectrum {
        energies: found.iter().map(|(energy, _)| *energy).collect(),
        states,
        propagator: u,
        period,
        dt,
        residual,
        unitarity,
    })
}

/// The error estimate of a halved step: the largest, over the
/// quasi-energies of the `coarse` spectrum, of the distance on the circle
/// of the period to the nearest quasi-energy of the `fine` one, which
/// must have run with half the step over the same period. The distance is
/// of second order in the coarse step.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `fine` spectrum of another period,
/// another number of states or a step that does not halve the one of the
/// `coarse` spectrum.
pub fn floquet_error(coarse: &FloquetSpectrum, fine: &FloquetSpectrum) -> Result<f64, Error> {
    let dt = coarse.dt;
    if !coarse.period.is_finite()
        || coarse.period <= 0.0
        || (fine.period - coarse.period).abs() > 1e-9 * coarse.period
        || fine.dt <= 0.0
        || (2.0 * fine.dt - dt).abs() > 1e-9 * dt
        || fine.energies.len() != coarse.energies.len()
    {
        return Err(Error::InvalidInput(
            "floquet_error: the fine spectrum must halve the step of the coarse one over the same period"
                .to_owned(),
        ));
    }
    let ohm = TAU / coarse.period;
    Ok(coarse
        .energies
        .iter()
        .map(|eps| {
            fine.energies
                .iter()
                .map(|e| folded(eps - e, ohm).abs())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::TAU;

    use fir::complex::Complex;

    use fir::math::max_abs_diff_real;

    use crate::hilbert::{Factor, FactorId, Spin};
    use crate::operators::{Elem, Term};

    use crate::dense::eigh;
    use crate::testing::{fock_blocks, hubbard, whole_matrix};

    /// A single fermionic mode: its space.
    fn one_mode() -> Space {
        Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("Space::new")
    }

    /// The one block of the whole `space`.
    fn whole_block(space: &Space) -> Vec<BlockBasis> {
        vec![BlockBasis::Fock(Sector::new(space, &[]).expect("sector"))]
    }

    /// The circularly driven two-level system
    /// `H(t) = delta sigma_z + amplitude (cos om t sigma_x + sin om t sigma_y)`
    /// on one fermionic mode: `sigma_x = c + c^dag`,
    /// `sigma_y = -i (c - c^dag)`, `sigma_z = 1 - 2 n`.
    fn two_level(delta: f64, amplitude: f64, ohm: f64) -> impl Fn(f64) -> Expr {
        move |t| {
            let mode = FactorId::new(0);
            let (cos, sin) = ((ohm * t).cos(), (ohm * t).sin());
            let i = Complex::new(0.0, 1.0);
            Expr::from_terms(vec![
                Term::new(Complex::from(delta), vec![]),
                Term::new(Complex::from(-2.0 * delta), vec![Elem::Number(mode)]),
                Term::new(
                    Complex::from(amplitude * cos) - i * Complex::from(amplitude * sin),
                    vec![Elem::Annihilate(mode)],
                ),
                Term::new(
                    Complex::from(amplitude * cos) + i * Complex::from(amplitude * sin),
                    vec![Elem::Create(mode)],
                ),
            ])
        }
    }

    /// A Hubbard dimer: the modes `(0 up, 0 down, 1 up, 1 down)`.
    fn dimer() -> Space {
        Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new")
    }

    /// The hopping `coef c^dag_{0 s} c_{1 s}` of both spins, from site
    /// 1 to site 0.
    fn forward(coef: Complex) -> Vec<Term> {
        (0..2)
            .map(|s| {
                Term::new(
                    coef,
                    vec![
                        Elem::Create(FactorId::new(s)),
                        Elem::Annihilate(FactorId::new(s + 2)),
                    ],
                )
            })
            .collect()
    }

    /// The hopping `coef^* c^dag_{1 s} c_{0 s}` of both spins, from site
    /// 0 to site 1.
    fn backward(coef: Complex) -> Vec<Term> {
        (0..2)
            .map(|s| {
                Term::new(
                    coef.conj(),
                    vec![
                        Elem::Create(FactorId::new(s + 2)),
                        Elem::Annihilate(FactorId::new(s)),
                    ],
                )
            })
            .collect()
    }

    /// The Hermitian hopping `coef P + coef^* P^dag` of both spins,
    /// `P = sum_s c^dag_{0 s} c_{1 s}`.
    fn hopping(coef: Complex) -> Vec<Term> {
        let mut terms = forward(coef);
        terms.extend(backward(coef));
        terms
    }

    /// The `U` and `mu` terms of the Hubbard dimer.
    fn interactions(u: f64, mu: f64) -> Vec<Term> {
        let mut terms = Vec::new();
        for (a, b) in [(0usize, 1), (2, 3)] {
            terms.push(Term::new(
                Complex::from(u),
                vec![
                    Elem::Number(FactorId::new(a)),
                    Elem::Number(FactorId::new(b)),
                ],
            ));
        }
        for a in 0..4 {
            terms.push(Term::new(
                Complex::from(mu),
                vec![Elem::Number(FactorId::new(a))],
            ));
        }
        terms
    }

    /// The Hubbard dimer under the hopping `t_s + a e^{-i om t}` and its
    /// adjoint, a circular drive: `H(t) = h0 + e^{i om t} a P^dag +
    /// e^{-i om t} a P`, `P = sum_s c^dag_{0 s} c_{1 s}`.
    fn driven_dimer(t_s: f64, a: f64, u: f64, mu: f64, ohm: f64) -> impl Fn(f64) -> Expr {
        move |t| {
            let coef = Complex::from(t_s) + Complex::from_polar(a, -ohm * t);
            let mut terms = hopping(coef);
            terms.extend(interactions(u, mu));
            Expr::from_terms(terms)
        }
    }

    /// The quasi-energies of the Sambe space of the drive
    /// `h0 + e^{i om t} plus + e^{-i om t} minus`, truncated to `photons`
    /// components on either side: the eigenvalues of its Floquet
    /// Hamiltonian are `eps + n om`. The states next to the edge of the
    /// truncation are off and are left out, by the weight of their
    /// eigenvectors on the four components at each edge; the folded
    /// remaining ones are gathered within `1e-7` into their mean,
    /// ascending: a converged truncation leaves one entry per
    /// quasi-energy.
    fn sambe(
        h0: &DenseMat,
        plus: &DenseMat,
        minus: &DenseMat,
        ohm: f64,
        photons: usize,
    ) -> Vec<f64> {
        let dim = h0.nrows();
        let count = 2 * photons + 1;
        let mut hf = DenseMat::zeros(dim * count);
        for k in 0..count {
            let n = k as f64 - photons as f64;
            for a in 0..dim {
                for b in 0..dim {
                    let shift = if a == b {
                        Complex::from(n * ohm)
                    } else {
                        Complex::ZERO
                    };
                    hf.set(k * dim + a, k * dim + b, h0.get(a, b) + shift);
                    if k + 1 < count {
                        hf.set((k + 1) * dim + a, k * dim + b, plus.get(a, b));
                    }
                    if k > 0 {
                        hf.set((k - 1) * dim + a, k * dim + b, minus.get(a, b));
                    }
                }
            }
        }
        let (levels, vectors) = eigh(&hf).expect("eigh");
        // the rows of the components `4..count - 4`
        let (low, high) = (4 * dim, (count - 4) * dim);
        let central = |k: usize| -> bool {
            (low..high)
                .map(|i| vectors.get(i, k).abs_sqr())
                .sum::<f64>()
                >= 1.0 - 1e-9
        };
        let mut folded_levels: Vec<f64> = levels
            .iter()
            .enumerate()
            .filter(|(k, _)| central(*k))
            .map(|(_, e)| folded(*e, ohm))
            .collect();
        folded_levels.sort_by(f64::total_cmp);
        let mut clusters = Vec::new();
        let mut start = 0;
        while start < folded_levels.len() {
            let mut end = start + 1;
            while end < folded_levels.len() && folded_levels[end] - folded_levels[start] <= 1e-7 {
                end += 1;
            }
            clusters.push(folded_levels[start..end].iter().sum::<f64>() / (end - start) as f64);
            start = end;
        }
        clusters
    }

    /// Without a drive the quasi-energies are the levels of the
    /// Hamiltonian on the circle, and the propagator is unitary.
    #[test]
    fn without_a_drive_the_quasi_energies_are_the_levels() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (period, steps) = (3.7, 37);
        let found = floquet(
            &space,
            |_| h.clone(),
            period,
            period / steps as f64,
            &fock_blocks(&space),
        )
        .expect("floquet");
        let ohm = TAU / period;
        let (levels, _) = eigh(&whole_matrix(&h, &space)).expect("eigh");
        let mut expected: Vec<f64> = levels.iter().map(|e| folded(*e, ohm)).collect();
        expected.sort_by(f64::total_cmp);
        assert!(found.unitarity <= 1e-12, "{}", found.unitarity);
        assert!(found.residual <= 1e-12, "{}", found.residual);
        let missed = max_abs_diff_real(&found.energies, &expected);
        assert!(missed <= 1e-12, "{missed}");
    }

    /// The circularly driven two-level system has the exact
    /// quasi-energies `Omega / 2 +- sqrt((delta - Omega / 2)^2 + A^2)` on
    /// the circle: the error of the midpoint rule is of second order and
    /// its Richardson extrapolation reaches the exact value within
    /// `1e-8`.
    #[test]
    fn the_driven_two_level_system_reaches_its_exact_quasi_energies() {
        let (delta, amplitude, ohm) = (0.6, 0.9, 2.0);
        let period = TAU / ohm;
        let space = one_mode();
        let run = |steps: usize| {
            floquet(
                &space,
                two_level(delta, amplitude, ohm),
                period,
                period / steps as f64,
                &whole_block(&space),
            )
            .expect("floquet")
        };
        let (coarse, fine, finer) = (run(100), run(200), run(400));
        let exact = (delta - ohm / 2.0).hypot(amplitude);
        let mut expected = [ohm / 2.0 - exact, folded(ohm / 2.0 + exact, ohm)];
        expected.sort_by(f64::total_cmp);
        assert!(max_abs_diff_real(&fine.energies, &expected) <= 1e-3);
        // second order: the error of the coarse step against the fine one
        let (first, second) = (
            floquet_error(&coarse, &fine).expect("error"),
            floquet_error(&fine, &finer).expect("error"),
        );
        let ratio = first / second;
        assert!(
            (3.6..=4.4).contains(&ratio),
            "errors {first} and {second}, ratio {ratio}"
        );
        for (exact, (fine, coarse)) in expected
            .iter()
            .zip(fine.energies.iter().zip(&coarse.energies))
        {
            let extrapolated = (4.0 * fine - coarse) / 3.0;
            let missed = (extrapolated - exact).abs();
            assert!(missed <= 1e-8, "{missed}");
        }
    }

    /// A quasi-energy next to the boundary of the interval: the coarse
    /// and the fine spectrum are matched on the circle and their distance
    /// is of second order.
    #[test]
    fn a_quasi_energy_next_to_the_boundary_is_matched_on_the_circle() {
        let (delta, amplitude, ohm) = (1.0, 0.02, 2.0);
        let period = TAU / ohm;
        let space = one_mode();
        let run = |steps: usize| {
            floquet(
                &space,
                two_level(delta, amplitude, ohm),
                period,
                period / steps as f64,
                &whole_block(&space),
            )
            .expect("floquet")
        };
        // `Omega / 2 +- A`, the one above the boundary folded below it
        let expected = [folded(ohm / 2.0 + amplitude, ohm), ohm / 2.0 - amplitude];
        let (coarse, fine) = (run(100), run(200));
        let missed = max_abs_diff_real(&fine.energies, &expected);
        assert!(missed <= 1e-5, "{missed}");
        let error = floquet_error(&coarse, &fine).expect("error");
        assert!(error <= 1e-5, "{error}");
    }

    /// The error estimate matches the quasi-energies on the circle: a
    /// pair straddling the boundary of the interval is next to each
    /// other.
    #[test]
    fn the_error_estimate_matches_across_the_boundary() {
        let (period, dt) = (1.7, 0.085);
        let nothing = DenseMat::zeros(2);
        let coarse = FloquetSpectrum {
            energies: vec![-0.3, 1.8475],
            states: nothing.clone(),
            propagator: nothing.clone(),
            period,
            dt,
            residual: 0.0,
            unitarity: 0.0,
        };
        // `-1.8479` is `Omega - 1.8479` on the circle, next to `1.8475`
        let fine = FloquetSpectrum {
            energies: vec![-0.2996, -1.8479],
            dt: dt / 2.0,
            ..coarse.clone()
        };
        let expected = (TAU / period - 1.8479 - 1.8475).abs();
        let missed = (floquet_error(&coarse, &fine).expect("error") - expected).abs();
        assert!(missed <= 1e-12, "{missed}");
    }

    /// A modulation of the hopping keeps the spin symmetry of the
    /// Hubbard dimer: the triplet stays a degenerate multiplet, and every
    /// state of its subspace carries the common phase.
    #[test]
    fn a_degenerate_multiplet_keeps_its_phase_under_a_rotation() {
        let (t0, amplitude, u, mu, ohm) = (0.6, 0.3, 1.2, 0.2, 2.5);
        let period = TAU / ohm;
        let space = dimer();
        let blocks = fock_blocks(&space);
        let drive = |t: f64| {
            let coef = Complex::from(t0 * (1.0 + amplitude * (ohm * t).cos()));
            let mut terms = hopping(coef);
            terms.extend(interactions(u, mu));
            Expr::from_terms(terms)
        };
        let found = floquet(&space, drive, period, period / 400.0, &blocks).expect("floquet");
        assert!(found.unitarity <= 1e-12, "{}", found.unitarity);
        assert!(found.residual <= 1e-9, "{}", found.residual);
        // the runs of at least three quasi-energies within `1e-9`
        let energies = &found.energies;
        let mut multiplets: Vec<(usize, usize)> = Vec::new();
        let mut start = 0;
        while start < energies.len() {
            let mut end = start + 1;
            while end < energies.len() && energies[end] - energies[start] <= 1e-9 {
                end += 1;
            }
            if end - start >= 3 {
                multiplets.push((start, end));
            }
            start = end;
        }
        assert!(!multiplets.is_empty(), "{energies:?}");
        let (dim, t) = (found.propagator.nrows(), found.period);
        for (start, end) in multiplets {
            let width = end - start;
            // the Householder reflection of the fixed vector `(1, 2, ..)`
            let mirror: Vec<Complex> = (1..=width).map(|k| Complex::from(k as f64)).collect();
            let norm: f64 = mirror.iter().map(|z| z.abs_sqr()).sum();
            for k in 0..width {
                // the rotated state `V (I - 2 v v^dag / |v|^2) e_k`
                let mut state = vec![Complex::ZERO; dim];
                for b in 0..width {
                    let rotation = Complex::from(if b == k { 1.0 } else { 0.0 })
                        - mirror[b] * mirror[k].scale(2.0 / norm);
                    for (i, slot) in state.iter_mut().enumerate() {
                        *slot += found.states.get(i, start + b) * rotation;
                    }
                }
                let mut propagated = vec![Complex::ZERO; dim];
                for (i, slot) in propagated.iter_mut().enumerate() {
                    for (j, &x) in state.iter().enumerate() {
                        *slot += found.propagator.get(i, j) * x;
                    }
                }
                let phase: Complex = state
                    .iter()
                    .zip(&propagated)
                    .map(|(x, y)| x.conj() * *y)
                    .fold(Complex::ZERO, |a, b| a + b);
                let unit = phase.scale(1.0 / phase.abs());
                let distance: f64 = state
                    .iter()
                    .zip(&propagated)
                    .map(|(x, y)| (*y - unit * *x).abs_sqr())
                    .sum::<f64>()
                    .sqrt();
                assert!(distance <= 1e-8, "{distance}");
                let energy = folded(phase.im.atan2(phase.re) / -t, TAU / t);
                let missed = folded(energy - energies[start], TAU / t).abs();
                assert!(missed <= 1e-9, "{missed}");
            }
        }
    }

    /// The circularly driven Hubbard dimer has the quasi-energies of its
    /// Sambe space: the truncation is taken as converged once `12` and
    /// `16` components on either side leave the same clusters, and every
    /// quasi-energy of the midpoint rule lies next to its cluster, with
    /// the degeneracy of the cluster.
    ///
    /// About three seconds: two dense diagonalizations of 400 and 528
    /// states.
    #[test]
    fn the_circularly_driven_dimer_matches_the_sambe_space() {
        let (t_s, a, u, mu, ohm) = (0.5, 0.15, 1.2, 0.2, 3.5);
        let period = TAU / ohm;
        let space = dimer();
        let blocks = fock_blocks(&space);
        let found = floquet(
            &space,
            driven_dimer(t_s, a, u, mu, ohm),
            period,
            period / 2000.0,
            &blocks,
        )
        .expect("floquet");
        // the Fourier components: the static part and `P`
        let mut static_terms = hopping(Complex::from(t_s));
        static_terms.extend(interactions(u, mu));
        let (h0, p) = (
            whole_matrix(&Expr::from_terms(static_terms), &space),
            whole_matrix(&Expr::from_terms(forward(Complex::ONE)), &space),
        );
        let plus = p.adjoint().scaled(Complex::from(a));
        let minus = p.scaled(Complex::from(a));
        // the truncation converges: `12` and `16` components
        let (coarse, fine) = (
            sambe(&h0, &plus, &minus, ohm, 12),
            sambe(&h0, &plus, &minus, ohm, 16),
        );
        assert_eq!(coarse.len(), fine.len(), "one cluster per quasi-energy");
        let missed = max_abs_diff_real(&coarse, &fine);
        assert!(missed <= 1e-9, "the truncation: {missed}");
        // the quasi-energies of the midpoint rule and the clusters cover each other
        let nearest = |values: &[f64], target: f64| {
            values
                .iter()
                .map(|e| (e - target).abs())
                .fold(f64::INFINITY, f64::min)
        };
        for energy in &found.energies {
            let missed = nearest(&coarse, *energy);
            assert!(missed <= 1e-8, "the quasi-energy {energy}: {missed}");
        }
        for mean in &coarse {
            let missed = nearest(&found.energies, *mean);
            assert!(missed <= 1e-8, "the cluster {mean}: {missed}");
        }
        // two thousand steps of rounding
        assert!(found.unitarity <= 1e-11, "{}", found.unitarity);
        assert!(found.residual <= 1e-9, "{}", found.residual);
    }

    /// A period or a step that is not finite and positive, a period that
    /// is not a whole number of steps and a fine spectrum that does not
    /// halve the step are refused.
    #[test]
    fn wrong_settings_are_refused() {
        let space = one_mode();
        let blocks = whole_block(&space);
        let drive = two_level(0.6, 0.9, 2.0);
        assert!(floquet(&space, two_level(0.6, 0.9, 2.0), 0.0, 0.1, &blocks).is_err());
        assert!(floquet(&space, two_level(0.6, 0.9, 2.0), 1.0, -0.1, &blocks).is_err());
        assert!(
            floquet(&space, two_level(0.6, 0.9, 2.0), 1.0, 0.3, &blocks).is_err(),
            "1 / 0.3 steps"
        );
        let found = floquet(&space, drive, 1.0, 0.25, &blocks).expect("floquet");
        let same = FloquetSpectrum {
            dt: 0.25,
            ..found.clone()
        };
        assert!(floquet_error(&found, &same).is_err());
        let halved = FloquetSpectrum {
            dt: 0.125,
            ..found.clone()
        };
        assert!(floquet_error(&found, &halved).is_ok());
    }

    #[test]
    fn only_the_upper_endpoint_belongs_to_the_zone() {
        for eps in [-6.0, -2.0, 2.0, 6.0] {
            assert_eq!(folded(eps, 4.0), 2.0);
        }
        let edge = 2.0_f64;
        assert_eq!(folded(edge.next_down(), 4.0), edge.next_down());
        assert_eq!(folded(edge.next_up(), 4.0), edge.next_up() - 4.0);
    }
}
