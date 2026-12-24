//
// Project : RustED (风荷)
// File    : src/greens/floquet_green.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Green's function of a periodically driven Hamiltonian
//           in a stationary state over its Floquet states: the
//           micromotion resolved in photons, the spectral function and
//           the occupations
//

use std::f64::consts::TAU;

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::ops::{Elem, Expr};
use crate::realtime::kernel::Layout;
use crate::realtime::steps::Step;

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense, ensure};
use crate::dense::eigh;
use crate::lineshape::line;
use crate::realtime::floquet;
use crate::realtime::midpoint_steps;
use crate::realtime::steps::propagator;
use crate::sampling::{check_broadening, check_frequency};

#[cfg(feature = "parallel")]
use crate::parallel::par_map;

/// The Floquet states of equal quasi-energy, `|eps_A - eps_B|` below
/// `DEGENERACY Omega`, form one multiplet: they share their
/// representative `eps~`, and the state prepared before the drive keeps
/// its coherences within the multiplet, which the stroboscopic evolution
/// does not average away.
const DEGENERACY: f64 = 1e-8;

/// The stationary state the Green's function of a driven Hamiltonian is
/// taken in: the weights over the Floquet states, which the stroboscopic
/// evolution keeps.
#[derive(Clone)]
pub enum FloquetState {
    /// The state prepared before the drive, the thermal state of the
    /// undriven Hamiltonian `h0` at the inverse temperature `beta`: its
    /// diagonal in the Floquet basis,
    /// `w_A = <u_A| e^{-beta h0} |u_A> / Z`.
    Prepared {
        /// The undriven Hamiltonian, boxed: the variants would differ
        /// in size otherwise.
        h0: Box<Expr>,

        /// The inverse temperature of the state prepared.
        beta: f64,
    },

    /// The Floquet-Gibbs state at the inverse temperature `beta` over
    /// the quasi-energies in the zone
    /// `(reference - Omega / 2, reference + Omega / 2]`, the weights
    /// `e^{-beta eps~_A} / Z_F`.
    Gibbs {
        /// The center of the zone of the quasi-energies.
        reference: f64,

        /// The inverse temperature.
        beta: f64,
    },

    /// The weights over the Floquet states, in the order of the
    /// quasi-energies of `FloquetGreen::quasi`, scaled to the sum one.
    Weights(Vec<f64>),
}

/// The options of the Floquet Green's function.
#[derive(Clone, Debug)]
pub struct FloquetGreenOpts {
    /// The modes whose annihilation operators are resolved.
    pub modes: Vec<FactorId>,

    /// The largest photon index of the micromotion resolved, on either
    /// side of the dominant Fourier component of every Floquet mode.
    pub photons: usize,

    /// The budget of the matrices held, in bytes.
    pub budget: usize,
}

impl Default for FloquetGreenOpts {
    /// No mode, four photons on either side, the dense budget.
    fn default() -> Self {
        Self {
            modes: Vec::new(),
            photons: 4,
            budget: DENSE_BUDGET,
        }
    }
}

/// The Green's function of a periodically driven Hamiltonian in a
/// stationary state over its Floquet states.
#[derive(Clone, Debug)]
pub struct FloquetGreen {
    /// The quasi-energies unfolded onto their dominant Fourier
    /// component, `eps~_A`: the representative of the quasi-energy
    /// `eps_A` for which the Fourier component of the order zero of the
    /// Floquet mode `|u_A(t)> = sum_n e^{-i n Omega t} |u_A^{(n)}>` is
    /// the strongest, `eps~_A = eps_A + n Omega`; the sideband `n = 0`
    /// carries the main weight, in the order of `quasi`.
    pub energies: Vec<f64>,

    /// The quasi-energies of `floquet`, in `(-Omega / 2, Omega / 2]`,
    /// ascending.
    pub quasi: Vec<f64>,

    /// The period-averaged energy `(1 / T) int <u_A(t)| H(t) |u_A(t)> dt`
    /// of every Floquet state, the step Hamiltonians of the midpoint
    /// rule standing for `H(t)` at the step times, in the order of
    /// `quasi`.
    pub averages: Vec<f64>,

    /// The diagonal of the state over the Floquet states, `rho_{AA}`,
    /// their sum one, in the order of `quasi`: the weights of the state.
    /// The state prepared before the drive may carry coherences
    /// `rho_{AA'}` within a multiplet, which every evaluation takes
    /// into account; the Floquet-Gibbs state and the weights given are
    /// diagonal.
    pub weights: Vec<f64>,

    /// The multiplet of equal quasi-energy of every Floquet state, in
    /// the order of `quasi`: the states of one multiplet share their
    /// representative, and a state prepared before the drive keeps its
    /// coherences within it.
    pub multiplets: Vec<usize>,

    /// The modes, in the order given.
    pub modes: Vec<FactorId>,

    /// The largest photon index resolved, on either side.
    pub photons: usize,

    /// The period `T`.
    pub period: f64,

    /// The step `dt` of the midpoint rule.
    pub dt: f64,

    /// The residual of the Floquet states, as `Floquet` reports it.
    pub residual: f64,

    /// The unitarity of the one-period propagator, as `Floquet` reports
    /// it.
    pub unitarity: f64,

    /// The step times of the period, `t_k = k dt`.
    steps: usize,

    /// The micromotion `m^{(n)}_{BA} = <u_B^{(n)}| c |u_A^{(n)}>`, per
    /// mode, per photon index `n + photons`, a matrix of rows `B` and
    /// columns `A`.
    micromotion: Vec<Vec<Matrix>>,

    /// The occupation `<c^dag c>` of every mode at the step times of the
    /// period, over the state.
    instants: Vec<Vec<f64>>,

    /// The state over the Floquet states, `rho_{AA'} = <u_A| rho |u_A'>`,
    /// Hermitian and block diagonal over the multiplets, its trace one.
    density: Matrix,

    /// The pairs `(A, A')` of one multiplet of a density not zero.
    pairs: Vec<(usize, usize)>,
}

/// The Floquet states `states` of the one-period propagator at the step
/// times `t_k = k dt` of the period: `visit(k, x, m)` receives
/// `x = U(t_k, 0) states`, the Floquet states at `t_k` up to their
/// phases, and `m`, the step Hamiltonian of the midpoint rule; one
/// propagator is held at a time.
fn walk(
    space: &Space,
    layout: &Layout,
    hamiltonians: &[Expr],
    states: &Matrix,
    dt: f64,
    mut visit: impl FnMut(usize, &Matrix, &Matrix),
) -> Result<(), Error> {
    let all = Sector::new(space, &[])?;
    let mut cumulative = Matrix::identity(states.nrows());
    for (k, hamiltonian) in hamiltonians.iter().enumerate() {
        let m = hamiltonian.assemble(space, &all, &all, k as f64 * dt)?;
        visit(k, &cumulative.matmul(states), &m);
        if k + 1 < hamiltonians.len() {
            let held = propagator(&Step::of_matrix(m, layout), dt)?;
            cumulative = held.on(layout).matmul(&cumulative);
        }
    }
    Ok(())
}

/// The Green's function of the driven Hamiltonian `h(t)`, periodic of
/// the period `period` and followed by the midpoint rule of the steps of
/// width `dt` as `floquet` follows it, in the stationary state `state`
/// over the Floquet states.
///
/// The Floquet states of equal quasi-energy form a multiplet. The
/// quasi-energy of a multiplet is unfolded onto its dominant Fourier
/// component: among the representatives of the quasi-energy, the one
/// for which the sum over the multiplet of the weights of the order
/// zero of its modes is the strongest, searched `opts.photons` on either
/// side of the representative closest to the period-averaged energy. The
/// state prepared before the drive is its block-diagonal part over the
/// multiplets, the coherences within a multiplet surviving the
/// stroboscopic evolution; the Floquet-Gibbs state and the weights given
/// are diagonal. The micromotion of the Floquet states is resolved in
/// the photon index `n`, `|n| <= opts.photons`: the Fourier components
/// `m^{(n)}_{BA} = <u_B^{(n)}| c |u_A^{(n)}>`,
/// `|u_A(t)> = sum_n e^{-i n Omega t} |u_A^{(n)}>`, of the annihilation
/// operators of the modes, from the states at the step times of the
/// period. The period is run three times, for the averaged energies,
/// for the Fourier components of the modes and for the micromotion, one
/// propagator held at a time; what is kept is the micromotion,
/// `2 photons + 1` matrices of the space per mode, and the state, one.
///
/// # Errors
/// Returns `Error::InvalidInput` for a state of an inverse temperature
/// that is not finite and non-negative, a zone of a reference that is
/// not finite, weights that are not finite and non-negative or do not
/// sum to a positive number or do not number as the Floquet states, a
/// mode that is no fermion, a photon index beyond the step times of the
/// period, a dominant Fourier component of a multiplet at the edge of
/// the photons resolved and the refusals of `floquet`;
/// `Error::CapacityExceeded` when what is held exceeds the budget of
/// `opts`; and the errors of `Expr::assemble` and `eigh`.
pub fn floquet_green(
    space: &Space,
    h: impl Fn(f64) -> Expr,
    period: f64,
    dt: f64,
    blocks: &[BlockBasis],
    state: &FloquetState,
    opts: &FloquetGreenOpts,
) -> Result<FloquetGreen, Error> {
    const CALLER: &str = "floquet_green";
    let inverse_temperature = |beta: &f64| -> Result<(), Error> {
        if !beta.is_finite() || *beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the inverse temperature must be finite and non-negative, got {beta}"
            )));
        }
        Ok(())
    };
    match state {
        FloquetState::Prepared { beta, .. } => inverse_temperature(beta)?,
        FloquetState::Gibbs { reference, beta } => {
            inverse_temperature(beta)?;
            if !reference.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the reference energy must be finite, got {reference}"
                )));
            }
        }
        FloquetState::Weights(given) => {
            for weight in given {
                if !weight.is_finite() || *weight < 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: every weight must be finite and non-negative, got {weight}"
                    )));
                }
            }
            let total: f64 = given.iter().sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the weights must sum to a positive number, got {total}"
                )));
            }
        }
    }
    let mut modes: Vec<FactorId> = Vec::new();
    for &id in &opts.modes {
        if id.index() >= space.n_factors() || !matches!(space.factor(id), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the mode {} is not a fermion",
                id.index()
            )));
        }
        if !modes.contains(&id) {
            modes.push(id);
        }
    }
    let found = floquet(space, &h, period, dt, blocks)?;
    let steps = (period / dt).round() as usize;
    if 2 * opts.photons >= steps {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the photon index {} goes beyond the {steps} step times of the period",
            opts.photons
        )));
    }
    let dim = found.states.nrows();
    match state {
        FloquetState::Weights(given) if given.len() != dim => {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: {} weights for {dim} Floquet states",
                given.len()
            )));
        }
        _ => {}
    }
    let count = 2 * opts.photons + 1;
    // held: the micromotion, the state and, on the way, the Fourier
    // components of the modes; kept besides: the occupations at the
    // step times
    let bytes = dense(dim, dim, (modes.len() + 1).saturating_mul(count) + 1)
        .saturating_add(modes.len().saturating_mul(steps) * size_of::<f64>());
    ensure(bytes, opts.budget)?;
    let all = Sector::new(space, &[])?;
    let ops: Vec<Matrix> = modes
        .iter()
        .map(|id| {
            Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]).assemble(space, &all, &all, 0.0)
        })
        .collect::<Result<_, Error>>()?;
    let layout = Layout::new(blocks, space)?;
    let hamiltonians = midpoint_steps(steps, dt, h);
    let ohm = TAU / period;
    let indices: Vec<i64> = (-(opts.photons as i64)..=(opts.photons as i64)).collect();

    // the period-averaged energy of every Floquet state
    let mut averages = vec![0.0_f64; dim];
    walk(
        space,
        &layout,
        &hamiltonians,
        &found.states,
        dt,
        |_, x, m| {
            let y = m.matmul(x);
            for (a, average) in averages.iter_mut().enumerate() {
                let mut sum = Complex::ZERO;
                for i in 0..dim {
                    sum += x.get(i, a).conj() * y.get(i, a);
                }
                *average += sum.re / steps as f64;
            }
        },
    )?;

    // the representative closest to the period-averaged energy: where
    // the search for the dominant component starts; the states of one
    // multiplet, equal in quasi-energy, start from the same point
    let mut starts: Vec<f64> = found
        .energies
        .iter()
        .zip(&averages)
        .map(|(&eps, &average)| eps + ((average - eps) / ohm).round() * ohm)
        .collect();
    let mut multiplets = vec![0_usize; dim];
    for a in 1..dim {
        multiplets[a] = if found.energies[a] - found.energies[a - 1] <= DEGENERACY * ohm {
            multiplets[a - 1]
        } else {
            multiplets[a - 1] + 1
        };
    }
    // the first state of every multiplet
    let mut heads: Vec<usize> = Vec::new();
    for (a, &multiplet) in multiplets.iter().enumerate() {
        if heads.len() == multiplet {
            heads.push(a);
        }
        starts[a] = starts[heads[multiplet]];
    }
    let end = |multiplet: usize| heads.get(multiplet + 1).copied().unwrap_or(dim);

    // the Fourier components of every Floquet mode
    let mut components: Vec<Matrix> = (0..count).map(|_| Matrix::zeros(dim)).collect();
    walk(
        space,
        &layout,
        &hamiltonians,
        &found.states,
        dt,
        |k, x, _| {
            let t = k as f64 * dt;
            // `e^{i eps^_B t}` and `e^{i n Omega t}`
            let phase: Vec<Complex> = starts
                .iter()
                .map(|&e| Complex::from_polar(1.0, e * t))
                .collect();
            let factors: Vec<Complex> = indices
                .iter()
                .map(|&n| Complex::from_polar(1.0, n as f64 * ohm * t))
                .collect();
            for (b, &phase) in phase.iter().enumerate() {
                for a in 0..dim {
                    let z = phase * x.get(a, b);
                    for (slot, &factor) in factors.iter().enumerate() {
                        let held = components[slot].get(a, b);
                        components[slot].set(a, b, held + factor * z);
                    }
                }
            }
        },
    )?;
    // the strongest component of every multiplet, and the quasi-energy
    // that puts it at the order zero
    let mut norms: Vec<Vec<f64>> = vec![vec![0.0_f64; dim]; count];
    for (slot, matrix) in components.iter().enumerate() {
        for (b, norm) in norms[slot].iter_mut().enumerate() {
            *norm = (0..dim).map(|a| matrix.get(a, b).abs_sqr()).sum();
        }
    }
    let mut energies = vec![0.0_f64; dim];
    for (m, &head) in heads.iter().enumerate() {
        let mut best = (0usize, -1.0_f64);
        for (slot, norm) in norms.iter().enumerate() {
            let total: f64 = norm[head..end(m)].iter().sum();
            if total > best.1 {
                best = (slot, total);
            }
        }
        if count >= 3 && (best.0 == 0 || best.0 + 1 == count) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the dominant Fourier component of the Floquet states of the quasi-energy {} lies at the edge of the {} photons resolved: enlarge them",
                found.energies[head], opts.photons
            )));
        }
        energies[head..end(m)].fill(starts[head] + indices[best.0] as f64 * ohm);
    }

    // the state over the Floquet states, `rho_{AA'} = <u_A| rho |u_A'>`,
    // block diagonal over the multiplets
    let mut density = Matrix::zeros(dim);
    match state {
        FloquetState::Prepared { h0, beta } => {
            let (levels, vectors) = eigh(&h0.assemble(space, &all, &all, 0.0)?)?;
            let lowest = levels.iter().cloned().fold(f64::INFINITY, f64::min);
            // `[l, A]` is `<l|u_A>`
            let overlaps = vectors.adjoint().matmul(&found.states);
            for (a, &multiplet) in multiplets.iter().enumerate() {
                for b in heads[multiplet]..end(multiplet) {
                    let mut sum = Complex::ZERO;
                    for (l, &e) in levels.iter().enumerate() {
                        sum += Complex::from((-beta * (e - lowest)).exp())
                            * overlaps.get(l, a).conj()
                            * overlaps.get(l, b);
                    }
                    density.set(a, b, sum);
                }
            }
        }
        FloquetState::Gibbs { reference, beta } => {
            let zone: Vec<f64> = found
                .energies
                .iter()
                .map(|&eps| eps + ((reference - eps) / ohm).round() * ohm)
                .collect();
            let lowest = zone.iter().cloned().fold(f64::INFINITY, f64::min);
            for (a, &e) in zone.iter().enumerate() {
                density.set(a, a, Complex::from((-beta * (e - lowest)).exp()));
            }
        }
        FloquetState::Weights(given) => {
            let total: f64 = given.iter().sum();
            for (a, &weight) in given.iter().enumerate() {
                density.set(a, a, Complex::from(weight / total));
            }
        }
    }
    let total: f64 = (0..dim).map(|a| density.get(a, a).re).sum();
    density = density.scale(Complex::from(1.0 / total));
    let weights: Vec<f64> = (0..dim).map(|a| density.get(a, a).re).collect();
    // the pairs of one multiplet of a density not zero
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (a, &multiplet) in multiplets.iter().enumerate() {
        for b in heads[multiplet]..end(multiplet) {
            if density.get(a, b) != Complex::ZERO {
                pairs.push((a, b));
            }
        }
    }

    // the micromotion and the occupations at the step times
    let mut micromotion: Vec<Vec<Matrix>> = ops
        .iter()
        .map(|_| (0..count).map(|_| Matrix::zeros(dim)).collect())
        .collect();
    let mut instants: Vec<Vec<f64>> = vec![vec![0.0; steps]; ops.len()];
    if !ops.is_empty() {
        walk(
            space,
            &layout,
            &hamiltonians,
            &found.states,
            dt,
            |k, x, _| {
                let t = k as f64 * dt;
                // `e^{i eps~_A t}` and `e^{i n Omega t}`
                let phase: Vec<Complex> = energies
                    .iter()
                    .map(|&e| Complex::from_polar(1.0, e * t))
                    .collect();
                let factors: Vec<Complex> = indices
                    .iter()
                    .map(|&n| Complex::from_polar(1.0, n as f64 * ohm * t))
                    .collect();
                for (a, op) in ops.iter().enumerate() {
                    // `[B, A]` is `<u_B(t)| c |u_A(t)>`
                    let d = x.adjoint().matmul(&op.matmul(x));
                    // the occupation `<c^dag c>(t)>` over the state, the
                    // coherences of a multiplet included
                    let mut occupation = Complex::ZERO;
                    for &(alpha, alpha_prime) in &pairs {
                        let mut sum = Complex::ZERO;
                        for beta in 0..dim {
                            sum += d.get(beta, alpha_prime).conj() * d.get(beta, alpha);
                        }
                        occupation += density.get(alpha, alpha_prime) * sum;
                    }
                    instants[a][k] = occupation.re;
                    for (alpha, &phase_a) in phase.iter().enumerate() {
                        for (beta, &phase_b) in phase.iter().enumerate() {
                            let m = phase_a * phase_b.conj() * d.get(beta, alpha);
                            for (slot, &factor) in factors.iter().enumerate() {
                                let held = micromotion[a][slot].get(beta, alpha);
                                micromotion[a][slot].set(beta, alpha, held + factor * m);
                            }
                        }
                    }
                }
            },
        )?;
    }
    let scale = 1.0 / steps as f64;
    for mode in &mut micromotion {
        for matrix in mode.iter_mut() {
            *matrix = matrix.scale(Complex::from(scale));
        }
    }
    Ok(FloquetGreen {
        energies,
        quasi: found.energies,
        averages,
        weights,
        multiplets,
        modes,
        photons: opts.photons,
        period,
        dt,
        residual: found.residual,
        unitarity: found.unitarity,
        steps,
        micromotion,
        instants,
        density,
        pairs,
    })
}

impl FloquetGreen {
    /// The micromotion of a mode: `None` for a mode not resolved.
    fn resolved(&self, a: usize) -> Result<&[Matrix], Error> {
        self.micromotion
            .get(a)
            .map(|mode| mode.as_slice())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "FloquetGreen: the mode {a} is not one of the {} resolved",
                    self.modes.len()
                ))
            })
    }

    /// The photon indices resolved, `n + photons` the index of the
    /// micromotion of `n`.
    fn indices(&self) -> Vec<i64> {
        (-(self.photons as i64)..=(self.photons as i64)).collect()
    }

    /// The sum over the pairs `(A, A')` of one multiplet and the photon
    /// indices `ns` of the kernels times `shape` at their poles, over
    /// the density `rho_{AA'}`: the addition `c^dag|A>`, reaching `B`,
    /// has the kernel `m^{(n)}_{A'B}(a) conj m^{(n)}_{AB}(b)` at the pole
    /// `(eps~_B - eps~_A) + n Omega`; the removal `c|A>`, reaching `B`,
    /// the kernel `m^{(n)}_{BA}(a) conj m^{(n)}_{BA'}(b)` at the pole
    /// `(eps~_A - eps~_B) + n Omega`.
    fn poles(
        &self,
        a: usize,
        b: usize,
        ns: &[i64],
        omega: &[f64],
        shape: impl Fn(f64) -> Complex + Sync,
    ) -> Result<Vec<Complex>, Error> {
        let (one, other) = (self.resolved(a)?, self.resolved(b)?);
        let ohm = TAU / self.period;
        let dim = self.energies.len();
        let at = |w: f64| -> Complex {
            let mut sum = Complex::ZERO;
            for &n in ns {
                let photon = n as f64 * ohm;
                let (m, k) = (
                    &one[(n + self.photons as i64) as usize],
                    &other[(n + self.photons as i64) as usize],
                );
                for &(alpha, alpha_prime) in &self.pairs {
                    let weight = self.density.get(alpha, alpha_prime);
                    for beta in 0..dim {
                        let split = self.energies[beta] - self.energies[alpha];
                        // `<u_A'| c_a |u_B>` with `<u_A| c_b |u_B>`, and
                        // `<u_B| c_a |u_A>` with `<u_B| c_b |u_A'>`
                        let addition = m.get(alpha_prime, beta) * k.get(alpha, beta).conj();
                        let removal = m.get(beta, alpha) * k.get(beta, alpha_prime).conj();
                        sum += (addition * shape(w - split - photon)
                            + removal * shape(w + split - photon))
                            * weight;
                    }
                }
            }
            sum
        };
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = par_map(omega.len(), |i| at(omega[i]));
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = omega.iter().map(|&w| at(w)).collect();
        Ok(out)
    }

    /// The number of step times in the period.
    pub fn nsteps(&self) -> usize {
        self.steps
    }

    /// The occupation `<c^dag_a c_a>` of the mode `a` at the step time
    /// `t_k = k dt` of the period, `k < nsteps`: the average over the
    /// state of `<u_A(t_k)| c^dag c |u_A(t_k)>`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode not resolved or a step
    /// that is not one of the period.
    pub fn occupation_at(&self, a: usize, k: usize) -> Result<f64, Error> {
        let Some(row) = self.instants.get(a) else {
            return Err(Error::InvalidInput(format!(
                "FloquetGreen::occupation_at: the mode {a} is not one of the {} resolved",
                self.modes.len()
            )));
        };
        row.get(k).copied().ok_or_else(|| {
            Error::InvalidInput(format!(
                "FloquetGreen::occupation_at: the step {k} is not one of the {steps} of the period",
                steps = self.steps
            ))
        })
    }

    /// The period-averaged `<c^dag_b c_a>`, the density matrix of the
    /// state over the micromotion:
    /// `sum_{AA'n} rho_{AA'} conj m^{(n)}_{BA'}(b) m^{(n)}_{BA}(a)` over
    /// the pairs `A`, `A'` of one multiplet and every `B`; its average
    /// over the step times is the same as over the period.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode not resolved.
    pub fn density_matrix(&self, a: usize, b: usize) -> Result<Complex, Error> {
        let (one, other) = (self.resolved(a)?, self.resolved(b)?);
        let dim = self.energies.len();
        let mut sum = Complex::ZERO;
        for &(alpha, alpha_prime) in &self.pairs {
            let mut row = Complex::ZERO;
            for beta in 0..dim {
                for (m, k) in one.iter().zip(other) {
                    row += k.get(beta, alpha_prime).conj() * m.get(beta, alpha);
                }
            }
            sum += row * self.density.get(alpha, alpha_prime);
        }
        Ok(sum)
    }

    /// The period-averaged spectral function of the anticommutator
    /// `{c_a, c^dag_b}` over the photon sidebands `|n| <= photons`, the
    /// sum over the pairs `A`, `A'` of one multiplet, the weights given,
    /// of `Re[ rho_{AA'} ( m^{(n)}_{A'B}(a) conj m^{(n)}_{AB}(b)
    /// L(omega - (eps~_B - eps~_A) - n Omega) + m^{(n)}_{BA}(a) conj
    /// m^{(n)}_{BA'}(b) L(omega + (eps~_B - eps~_A) - n Omega) ) ]` over
    /// every `B` and `n`, `L` the line shape, the first kernel the
    /// addition `c^dag|A>` and the second the removal `c|A>`: the
    /// Wigner transform of
    /// `G^R_ab(t, t') = -i theta(t - t') <{ c_a(t), c^dag_b(t') }>`
    /// averaged over the mean time, the state over the Floquet states
    /// making it periodic. Without a drive it is the spectral function of
    /// `lehmann_single` on the levels, and its integral is `1` on the
    /// diagonal, the anticommutator of a fermionic mode being a c-number.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode not resolved, a line
    /// shape or a frequency the evaluations of the Krylov spectra refuse.
    pub fn spectral_function(
        &self,
        a: usize,
        b: usize,
        omega: &[f64],
        broadening: Broadening,
    ) -> Result<Vec<f64>, Error> {
        const CALLER: &str = "FloquetGreen::spectral_function";
        check_frequency(CALLER, omega)?;
        check_broadening(CALLER, broadening)?;
        let poles = self.poles(a, b, &self.indices(), omega, |x| {
            Complex::from(line(broadening, x))
        })?;
        Ok(poles.into_iter().map(|z| z.re).collect())
    }

    /// The spectral function of the photon sideband `n` alone,
    /// `|n| <= photons`, the sideband `n = 0` the one of the dominant
    /// Fourier component: the sum over `n` is `spectral_function`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode not resolved, a photon
    /// index beyond the micromotion resolved, a line shape or a
    /// frequency the evaluations of the Krylov spectra refuse.
    pub fn sideband(
        &self,
        a: usize,
        b: usize,
        n: i64,
        omega: &[f64],
        broadening: Broadening,
    ) -> Result<Vec<f64>, Error> {
        const CALLER: &str = "FloquetGreen::sideband";
        if n.abs() > self.photons as i64 {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the photon index {n} is beyond {} on either side",
                self.photons
            )));
        }
        check_frequency(CALLER, omega)?;
        check_broadening(CALLER, broadening)?;
        let poles = self.poles(a, b, &[n], omega, |x| Complex::from(line(broadening, x)))?;
        Ok(poles.into_iter().map(|z| z.re).collect())
    }

    /// The retarded Green's function `G^R_ab(omega + i eta)`: the poles
    /// of the spectral function, the sum over the pairs `A`, `A'` of one
    /// multiplet of `rho_{AA'} [ m^{(n)}_{A'B}(a) conj m^{(n)}_{AB}(b) /
    /// (omega + i eta - (eps~_B - eps~_A) - n Omega) + m^{(n)}_{BA}(a)
    /// conj m^{(n)}_{BA'}(b) / (omega + i eta + (eps~_B - eps~_A) - n
    /// Omega) ]` over every `B` and `n`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode not resolved, a `eta`
    /// that is not finite and positive or a frequency that is not
    /// finite.
    pub fn retarded(
        &self,
        a: usize,
        b: usize,
        omega: &[f64],
        eta: f64,
    ) -> Result<Vec<Complex>, Error> {
        const CALLER: &str = "FloquetGreen::retarded";
        check_frequency(CALLER, omega)?;
        if !eta.is_finite() || eta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: eta must be finite and positive, got {eta}"
            )));
        }
        self.poles(a, b, &self.indices(), omega, |x| {
            Complex::ONE / Complex::new(x, eta)
        })
    }

    /// The bytes of the matrices kept: the micromotion, the state and
    /// the occupations at the step times.
    pub fn memory_bytes(&self) -> usize {
        let dim = self.energies.len();
        dense(
            dim,
            dim,
            self.micromotion.len().saturating_mul(2 * self.photons + 1) + 1,
        )
        .saturating_add(self.instants.len().saturating_mul(self.steps) * size_of::<f64>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Spin;
    use crate::diagonalization::{DiagOpts, diagonalize};
    use crate::greens::LehmannOpts;
    use crate::greens::lehmann_single;
    use crate::ops::Term;

    use crate::testing::{fock_blocks, hubbard, thermal, whole};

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

    /// The two-level system `delta sigma_z` on one fermionic mode,
    /// `sigma_z = 1 - 2 n`: the occupied mode is the lower level.
    fn bare(delta: f64) -> Expr {
        let mode = FactorId::new(0);
        Expr::from_terms(vec![
            Term::new(Complex::from(delta), vec![]),
            Term::new(Complex::from(-2.0 * delta), vec![Elem::Number(mode)]),
        ])
    }

    /// The circular drive
    /// `amplitude (cos om t sigma_x + sin om t sigma_y)`, `sigma_x = c +
    /// c^dag`, `sigma_y = -i (c - c^dag)`, on one fermionic mode.
    fn circular(amplitude: f64, ohm: f64) -> impl Fn(f64) -> Expr {
        move |t| {
            let mode = FactorId::new(0);
            let (cos, sin) = ((ohm * t).cos(), (ohm * t).sin());
            let i = Complex::new(0.0, 1.0);
            Expr::from_terms(vec![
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

    /// The circularly driven two-level system
    /// `H(t) = delta sigma_z + amplitude (cos om t sigma_x + sin om t sigma_y)`.
    fn two_level(delta: f64, amplitude: f64, ohm: f64) -> impl Fn(f64) -> Expr {
        move |t| bare(delta) + circular(amplitude, ohm)(t)
    }

    /// `P = sum_s c^dag_{0 s} c_{1 s}` on the Hubbard dimer.
    fn transfer() -> Expr {
        Expr::from_terms(
            (0..2)
                .map(|s| {
                    Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(FactorId::new(s)),
                            Elem::Annihilate(FactorId::new(s + 2)),
                        ],
                    )
                })
                .collect(),
        )
    }

    /// The Hubbard dimer under the hopping `t + a e^{-i om t}` and its
    /// adjoint, a circular drive: `H(t) = h0 + e^{-i om t} a P +
    /// e^{i om t} a P^dag`.
    fn driven(t: f64, a: f64, u: f64, mu: f64, ohm: f64) -> impl Fn(f64) -> Expr {
        move |time| {
            let coef = Complex::from_polar(a, -ohm * time);
            let (_, h0) = hubbard(2, t, u, mu);
            let p = transfer();
            h0 + p.clone().scale(coef) + p.dagger().scale(coef.conj())
        }
    }

    /// The Sambe space of the drive `h0 + e^{i om t} plus + e^{-i om t}
    /// minus`, truncated to `photons` components on either side: its
    /// eigenvalues, the quasi-energies with their replicas, and its
    /// eigenvectors, the components `A_nu` of a Floquet state
    /// `|u_A(t)> = sum_nu e^{i nu om t} |A_nu>` in the rows
    /// `nu + photons`.
    fn sambe(
        h0: &Matrix,
        plus: &Matrix,
        minus: &Matrix,
        ohm: f64,
        photons: usize,
    ) -> (Vec<f64>, Matrix) {
        let dim = h0.nrows();
        let count = 2 * photons + 1;
        let mut hf = Matrix::zeros(dim * count);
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
        (levels, vectors)
    }

    /// The largest distance of two rows of values.
    fn distance(one: &[f64], other: &[f64]) -> f64 {
        one.iter()
            .zip(other)
            .map(|(p, q)| (*p - *q).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The integral of a row of values on the grid of the step `step`,
    /// by the trapezoid.
    fn integral(values: &[f64], step: f64) -> f64 {
        values
            .windows(2)
            .map(|pair| 0.5 * (pair[0] + pair[1]) * step)
            .sum()
    }

    /// The Sambe space as the reference of a Floquet Green's function:
    /// its eigenvalues and eigenvectors, and the principal replica of
    /// every Floquet state.
    struct Sambe {
        levels: Vec<f64>,
        vectors: Matrix,
        dim: usize,
        ohm: f64,
        photons: usize,

        /// The principal replica of every Floquet state: the `dim`
        /// eigenvectors of the largest weight on the component `nu = 0`,
        /// the degenerate states apart, ascending in the eigenvalue.
        origins: Vec<usize>,
    }

    impl Sambe {
        fn new(h0: &Matrix, plus: &Matrix, minus: &Matrix, ohm: f64, photons: usize) -> Self {
            let (levels, vectors) = sambe(h0, plus, minus, ohm, photons);
            let dim = h0.nrows();
            let central = |k: usize| -> f64 {
                (photons * dim..(photons + 1) * dim)
                    .map(|i| vectors.get(i, k).abs_sqr())
                    .sum()
            };
            // the principal replica of every Floquet state: the `dim`
            // eigenvectors of the largest weight on the component `nu = 0`
            let mut order: Vec<usize> = (0..levels.len()).collect();
            order.sort_by(|&p, &q| central(q).total_cmp(&central(p)));
            order.truncate(dim);
            order.sort_by(|&p, &q| levels[p].total_cmp(&levels[q]));
            let origins = order;
            Self {
                levels,
                vectors,
                dim,
                ohm,
                photons,
                origins,
            }
        }

        /// The quasi-energy of every principal replica in the zone
        /// `(reference - om / 2, reference + om / 2]`.
        fn zone(&self, reference: f64) -> Vec<f64> {
            self.origins
                .iter()
                .map(|&k| {
                    let eps =
                        (self.levels[k] + self.ohm / 2.0).rem_euclid(self.ohm) - self.ohm / 2.0;
                    eps + ((reference - eps) / self.ohm).round() * self.ohm
                })
                .collect()
        }

        /// The multiplets of the principal replicas, ascending in the
        /// eigenvalue: the ranges of the states of an eigenvalue within
        /// `1e-8 om` of the first of the multiplet.
        fn multiplets(&self) -> Vec<(usize, usize)> {
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for a in 0..self.origins.len() {
                let joined = a.checked_sub(1).is_some_and(|p| {
                    self.levels[self.origins[a]] - self.levels[self.origins[p]] <= 1e-8 * self.ohm
                });
                match ranges.last_mut() {
                    Some(last) if joined => last.1 = a + 1,
                    _ => ranges.push((a, a + 1)),
                }
            }
            ranges
        }

        /// The state `density` over the principal replicas scaled to the
        /// trace one.
        fn normalize(&self, mut density: Matrix) -> Matrix {
            let total: f64 = (0..self.dim).map(|a| density.get(a, a).re).sum();
            for a in 0..self.dim {
                for b in 0..self.dim {
                    density.set(a, b, density.get(a, b) / total);
                }
            }
            density
        }

        /// The Floquet-Gibbs state at the inverse temperature `beta` over
        /// the principal replicas, the quasi-energies in the zone of
        /// `reference`: diagonal, the weights `e^{-beta eps} / Z`.
        fn gibbs(&self, reference: f64, beta: f64) -> Matrix {
            let zone = self.zone(reference);
            let lowest = zone.iter().cloned().fold(f64::INFINITY, f64::min);
            let mut density = Matrix::zeros(self.dim);
            for (a, &e) in zone.iter().enumerate() {
                density.set(a, a, Complex::from((-beta * (e - lowest)).exp()));
            }
            self.normalize(density)
        }

        /// The state prepared before the drive, the thermal state of the
        /// bare eigenpairs `(levels, vectors)` at `beta`: its
        /// block-diagonal part over the multiplets,
        /// `rho_{AA'} = sum_l rho_l conj <l|u_A(0)> <l|u_A'(0)>`, the
        /// bare state `l`, a state of the component `nu = 0`,
        /// overlapping the sum of the components of the principal
        /// replica; zero between two multiplets.
        fn prepared(&self, levels: &[f64], vectors: &Matrix, beta: f64) -> Matrix {
            let lowest = levels.iter().cloned().fold(f64::INFINITY, f64::min);
            // `[l, A]` is `<l|u_A(0)>`
            let mut overlaps = Matrix::zeros_shape(levels.len(), self.dim);
            for l in 0..levels.len() {
                for (a, &k) in self.origins.iter().enumerate() {
                    let mut overlap = Complex::ZERO;
                    for nu in 0..2 * self.photons + 1 {
                        for i in 0..self.dim {
                            overlap +=
                                vectors.get(i, l).conj() * self.vectors.get(nu * self.dim + i, k);
                        }
                    }
                    overlaps.set(l, a, overlap);
                }
            }
            let mut density = Matrix::zeros(self.dim);
            for (start, end) in self.multiplets() {
                for a in start..end {
                    for b in start..end {
                        let mut sum = Complex::ZERO;
                        for (l, &e) in levels.iter().enumerate() {
                            sum += Complex::from((-beta * (e - lowest)).exp())
                                * overlaps.get(l, a).conj()
                                * overlaps.get(l, b);
                        }
                        density.set(a, b, sum);
                    }
                }
            }
            self.normalize(density)
        }

        /// The spectral function of the annihilation operator of `mode`
        /// over the principal replicas with the state `density`: per
        /// order `n` the kernel `sum_nu <A_nu| c |B_{nu - n}>`, a
        /// component outside the truncation being zero; over the pairs
        /// `A`, `A'` of one multiplet, the addition `c^dag|A>` the kernel
        /// `<A'_nu| c |B_{nu - n}>` with `<A_nu| c |B_{nu - n}>` at
        /// `(E_B - E_A) + n om`, the removal `c|A>` the kernel
        /// `<B_nu| c |A_nu>` with `<B_nu| c |A'_nu>` at
        /// `-(E_B - E_A) + n om`.
        fn spectrum(
            &self,
            space: &Space,
            mode: FactorId,
            density: &Matrix,
            omega: &[f64],
            shape: Broadening,
        ) -> Vec<f64> {
            let count = 2 * self.photons + 1;
            let c = whole(
                space,
                &Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]),
            );
            // the component `nu` of the principal replicas
            let parts: Vec<Matrix> = (0..count)
                .map(|k| {
                    let mut part = Matrix::zeros_shape(self.dim, self.origins.len());
                    for (column, &origin) in self.origins.iter().enumerate() {
                        for i in 0..self.dim {
                            part.set(i, column, self.vectors.get(k * self.dim + i, origin));
                        }
                    }
                    part
                })
                .collect();
            let orders = self.photons - 2;
            let mut expected = vec![0.0_f64; omega.len()];
            for n in -(orders as i64)..=(orders as i64) {
                // `[A, B]` is `sum_nu <A_nu| c |B_{nu - n}>`
                let mut data = vec![Complex::ZERO; self.dim * self.dim];
                for k in 0..count {
                    let target = k as i64 - n;
                    if target < 0 || target >= count as i64 {
                        continue;
                    }
                    let product = parts[k]
                        .adjoint()
                        .matmul(&c.matmul(&parts[target as usize]));
                    for (slot, value) in product.raw().iter().enumerate() {
                        data[slot] += *value;
                    }
                }
                let links = Matrix::from_vec(self.dim, self.dim, data);
                let photon = n as f64 * self.ohm;
                for (start, end) in self.multiplets() {
                    for a in start..end {
                        for b in start..end {
                            let weight = density.get(a, b);
                            if weight == Complex::ZERO {
                                continue;
                            }
                            for r in 0..self.dim {
                                let gap =
                                    self.levels[self.origins[r]] - self.levels[self.origins[a]];
                                // `<A'| c |B>` with `<A| c |B>`, and
                                // `<B| c |A>` with `<B| c |A'>`
                                let addition = links.get(b, r) * links.get(a, r).conj();
                                let removal = links.get(r, a) * links.get(r, b).conj();
                                for (point, &w) in omega.iter().enumerate() {
                                    expected[point] += (weight
                                        * (addition * line(shape, w - gap - photon)
                                            + removal * line(shape, w + gap - photon)))
                                    .re;
                                }
                            }
                        }
                    }
                }
            }
            expected
        }
    }

    /// `Tr[rho c_a(tau) c_b^dag]`, or `Tr[rho c_b^dag c_a(tau)]` with
    /// `removal`, from the micromotion of a Green's function at the time
    /// difference `tau`: over the pairs `A`, `A'` of one multiplet,
    /// every `B` and `n`, `rho_{AA'} m^{(n)}_{A'B}(a) conj m^{(n)}_{AB}(b)`
    /// at `e^{-i ((eps~_B - eps~_A) + n om) tau}`, the removal
    /// `rho_{AA'} m^{(n)}_{BA}(a) conj m^{(n)}_{BA'}(b)` at
    /// `e^{-i (-(eps~_B - eps~_A) + n om) tau}`.
    fn correlation(green: &FloquetGreen, a: usize, b: usize, tau: f64, removal: bool) -> Complex {
        let dim = green.energies.len();
        let ohm = TAU / green.period;
        let mut sum = Complex::ZERO;
        for &(alpha, alpha_prime) in &green.pairs {
            let weight = green.density.get(alpha, alpha_prime);
            for beta in 0..dim {
                let split = green.energies[beta] - green.energies[alpha];
                for n in -(green.photons as i64)..=(green.photons as i64) {
                    let slot = (n + green.photons as i64) as usize;
                    let (m, k) = (&green.micromotion[a][slot], &green.micromotion[b][slot]);
                    let (kernel, pole) = if removal {
                        (
                            m.get(beta, alpha) * k.get(beta, alpha_prime).conj(),
                            -split + n as f64 * ohm,
                        )
                    } else {
                        (
                            m.get(alpha_prime, beta) * k.get(alpha, beta).conj(),
                            split + n as f64 * ohm,
                        )
                    };
                    sum += weight * kernel * Complex::from_polar(1.0, -pole * tau);
                }
            }
        }
        sum
    }

    /// Without a drive the Green's function in the state `state`, whose
    /// weights must be those of the thermal state at `beta`, is the
    /// equilibrium one: the quasi-energies unfolded are the levels
    /// wherever they lie, the spectral function, the retarded function
    /// and the density matrix are those of `lehmann_single`, and the
    /// sidebands away from `n = 0` vanish and sum to the function.
    fn equilibrium(space: &Space, h0: &Expr, beta: f64, state: &FloquetState) {
        let blocks = fock_blocks(space);
        let (period, steps) = (1.7, 170);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let opts = FloquetGreenOpts {
            modes: modes.to_vec(),
            photons: 2,
            ..FloquetGreenOpts::default()
        };
        let green = floquet_green(
            space,
            |_| h0.clone(),
            period,
            period / steps as f64,
            &blocks,
            state,
            &opts,
        )
        .expect("the Green's function");
        // the levels, wherever they lie
        let diag = diagonalize(h0, space, &blocks, &DiagOpts::default()).expect("diagonalized");
        let mut levels: Vec<f64> = diag
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        levels.sort_by(f64::total_cmp);
        let mut energies = green.energies.clone();
        energies.sort_by(f64::total_cmp);
        assert_eq!(energies.len(), levels.len());
        for (found, exact) in energies.iter().zip(&levels) {
            assert!((found - exact).abs() <= 1e-9, "{found} against {exact}");
        }
        for (average, exact) in green.averages.iter().zip(&green.energies) {
            assert!((average - exact).abs() <= 1e-9, "{average} against {exact}");
        }
        assert!((green.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
        // the equilibrium representation on every channel of the modes
        let channels: Vec<(FactorId, FactorId)> = modes
            .iter()
            .flat_map(|a| modes.iter().map(move |b| (*a, *b)))
            .collect();
        let single = lehmann_single(
            &thermal(h0, space, beta),
            LehmannOpts {
                channels,
                ..LehmannOpts::default()
            },
        )
        .expect("the equilibrium representation");
        let rho = single.density_matrix();
        let omega: Vec<f64> = (-60..=60).map(|k| 0.25 * f64::from(k)).collect();
        let (eta, count) = (0.3, modes.len());
        for (a, _) in modes.iter().enumerate() {
            for (b, _) in modes.iter().enumerate() {
                let terms = single
                    .term_list(a, b, &LehmannOpts::default())
                    .expect("the terms");
                let expected = terms
                    .spectral_function(&omega, eta)
                    .expect("the spectral function");
                let found = green
                    .spectral_function(a, b, &omega, Broadening::Lorentzian(eta))
                    .expect("the spectral function");
                let worst = distance(&found, &expected);
                assert!(
                    worst <= 1e-10,
                    "({a}, {b}): the spectral function {worst:e}"
                );
                let expected = terms.retarded(&omega, eta).expect("retarded");
                let found = green.retarded(a, b, &omega, eta).expect("retarded");
                let worst = found
                    .iter()
                    .zip(&expected)
                    .map(|(p, q)| (*p - *q).abs())
                    .fold(0.0_f64, f64::max);
                assert!(worst <= 1e-10, "({a}, {b}): retarded {worst:e}");
                let found = green.density_matrix(a, b).expect("the density matrix");
                assert!(
                    (found - rho[a * count + b]).abs() <= 1e-11,
                    "({a}, {b}): {found} against {}",
                    rho[a * count + b]
                );
            }
        }
        // the sidebands away from `n = 0` vanish, and the sidebands sum
        // to the function
        let total = green
            .spectral_function(0, 0, &omega, Broadening::Lorentzian(eta))
            .expect("the spectral function");
        let mut summed = vec![0.0_f64; omega.len()];
        for n in -2..=2 {
            let found = green
                .sideband(0, 0, n, &omega, Broadening::Lorentzian(eta))
                .expect("the sideband");
            if n != 0 {
                let worst = found.iter().fold(0.0_f64, |most, value| most.max(*value));
                assert!(worst <= 1e-12, "the sideband {n}: {worst:e}");
            }
            for (sum, value) in summed.iter_mut().zip(&found) {
                *sum += value;
            }
        }
        let worst = distance(&summed, &total);
        assert!(
            worst <= 1e-12,
            "the sidebands against the function {worst:e}"
        );
    }

    /// Without a drive the Green's function is the equilibrium one, for
    /// the state prepared in the thermal state, for the weights given
    /// and, when the levels lie in the first zone, for the Floquet-Gibbs
    /// state: the quasi-energies unfold onto the levels wherever they
    /// lie, the dominant Fourier component of an undriven mode being its
    /// level, and the spectral function, the retarded function and the
    /// density matrix are those of `lehmann_single`.
    #[test]
    fn without_a_drive_the_green_is_the_equilibrium_one() {
        let (beta, mu) = (2.5, 0.3);
        let (space, h0) = hubbard(2, 0.5, 1.0, mu);
        let prepared = FloquetState::Prepared {
            h0: Box::new(h0.clone()),
            beta,
        };
        equilibrium(&space, &h0, beta, &prepared);
        let gibbs = FloquetState::Gibbs {
            reference: 0.0,
            beta,
        };
        equilibrium(&space, &h0, beta, &gibbs);
        // the weights of the thermal state in the order of the
        // quasi-energies
        let levels: Vec<f64> = {
            let diag = diagonalize(&h0, &space, &fock_blocks(&space), &DiagOpts::default())
                .expect("diagonalized");
            let mut levels: Vec<f64> = diag
                .blocks()
                .iter()
                .flat_map(|block| block.evals.iter().copied())
                .collect();
            levels.sort_by(f64::total_cmp);
            levels
        };
        let ohm = TAU / 1.7;
        let fold = |e: f64| (e + ohm / 2.0).rem_euclid(ohm) - ohm / 2.0;
        let green = floquet_green(
            &space,
            |_| h0.clone(),
            1.7,
            0.01,
            &fock_blocks(&space),
            &FloquetState::Weights(vec![1.0; levels.len()]),
            &FloquetGreenOpts::default(),
        )
        .expect("the quasi-energies");
        let given: Vec<f64> = green
            .quasi
            .iter()
            .map(|&q| {
                let exact = levels
                    .iter()
                    .find(|e| (fold(**e) - q).abs() <= 1e-7)
                    .expect("the level of the quasi-energy");
                (-beta * (exact - levels[0])).exp()
            })
            .collect();
        equilibrium(&space, &h0, beta, &FloquetState::Weights(given));
        // the levels an order of the period away from the first zone
        let (space, h0) = hubbard(2, 0.5, 1.0, -5.0);
        let prepared = FloquetState::Prepared {
            h0: Box::new(h0.clone()),
            beta,
        };
        equilibrium(&space, &h0, beta, &prepared);
    }

    /// The circularly driven two-level system prepared in the ground
    /// state of the undriven one: the spectral function integrates to
    /// one, the anticommutator of a fermionic mode being a c-number; its
    /// strongest line stands at the Rabi splitting
    /// `2 sqrt((delta - Omega / 2)^2 + A^2)` or at one of its replicas
    /// `2 m Omega` away; it is that of the Sambe space within the step
    /// error at eight hundred steps; the period average of the
    /// occupation is the density matrix, the sidebands sum to the
    /// function, and the error is of second order in the step. In the
    /// Floquet-Gibbs state of the zone `(0, Omega]` the strongest line
    /// is the Rabi line, the splitting being a period of the drive away
    /// from the ground state, at `2 exact - Omega` in the zone.
    #[test]
    fn the_driven_two_level_system_keeps_the_sum_rule() {
        let (delta, amplitude, ohm) = (0.6, 0.9, 2.0);
        let period = TAU / ohm;
        let space = one_mode();
        let blocks = whole_block(&space);
        let mode = FactorId::new(0);
        let opts = FloquetGreenOpts {
            modes: vec![mode],
            photons: 6,
            ..FloquetGreenOpts::default()
        };
        let prepared = FloquetState::Prepared {
            h0: Box::new(bare(delta)),
            beta: 40.0,
        };
        let run = |steps: usize, state: &FloquetState| {
            floquet_green(
                &space,
                two_level(delta, amplitude, ohm),
                period,
                period / steps as f64,
                &blocks,
                state,
                &opts,
            )
            .expect("the Green's function")
        };
        let (green, coarse, finer) = (
            run(800, &prepared),
            run(400, &prepared),
            run(1600, &prepared),
        );
        let eta = 0.05;
        let omega: Vec<f64> = (-1400..=1400).map(|k| 0.01 * f64::from(k)).collect();
        let shape = Broadening::Lorentzian(eta);
        let found = green
            .spectral_function(0, 0, &omega, shape)
            .expect("the spectral function");
        // the sum rule, the tails of the Lorentzians left out
        let total = integral(&found, 0.01);
        assert!(
            (total - 1.0).abs() <= 3e-3,
            "the integral of the spectral function {total}"
        );
        // the lines: the Rabi splitting and its replicas
        let exact = 2.0 * (delta - ohm / 2.0).hypot(amplitude);
        let strongest = omega
            .iter()
            .zip(&found)
            .max_by(|(_, p), (_, q)| p.total_cmp(q))
            .expect("the grid")
            .0;
        let missed = [exact, ohm - exact, exact - ohm, -exact]
            .iter()
            .map(|line| (strongest - line).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(missed <= 0.03, "the strongest line {strongest}: {missed}");
        // the Sambe space, the weights of the prepared state
        let (h0, c) = (
            whole(&space, &bare(delta)),
            whole(
                &space,
                &Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]),
            ),
        );
        let sambe = Sambe::new(
            &h0,
            &c.adjoint().scale(Complex::from(amplitude)),
            &c.scale(Complex::from(amplitude)),
            ohm,
            12,
        );
        assert_eq!(sambe.origins.len(), 2, "one principal replica per level");
        let (levels, vectors) = eigh(&h0).expect("eigh");
        let weights = sambe.prepared(&levels, &vectors, 40.0);
        let expected = sambe.spectrum(&space, mode, &weights, &omega, shape);
        let worst = distance(&found, &expected);
        // the step error of the strong drive at eight hundred steps
        assert!(worst <= 4e-4, "against the Sambe space {worst:e}");
        // the occupation, the density matrix and the sidebands
        let occupied = green.density_matrix(0, 0).expect("the density matrix").re;
        assert!((0.0..=1.0).contains(&occupied), "{occupied}");
        let averaged: f64 = (0..green.nsteps())
            .map(|k| green.occupation_at(0, k).expect("the occupation"))
            .sum::<f64>()
            / green.nsteps() as f64;
        assert!(
            (averaged - occupied).abs() <= 1e-12,
            "{averaged} against {occupied}"
        );
        let mut summed = vec![0.0_f64; omega.len()];
        for n in -6..=6 {
            let side = green
                .sideband(0, 0, n, &omega, shape)
                .expect("the sideband");
            for (sum, value) in summed.iter_mut().zip(&side) {
                *sum += value;
            }
        }
        let worst = distance(&summed, &found);
        assert!(
            worst <= 1e-12,
            "the sidebands against the function {worst:e}"
        );
        // the error is of second order in the step
        let spectrum = |run: &FloquetGreen| {
            run.spectral_function(0, 0, &omega, shape)
                .expect("the spectral function")
        };
        let (first, second) = (
            distance(&spectrum(&coarse), &found),
            distance(&found, &spectrum(&finer)),
        );
        let ratio = first / second;
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the errors {first:e} and {second:e}, the ratio {ratio}"
        );
        // the Floquet-Gibbs state of the zone `(0, Omega]`: the Rabi line,
        // a period of the drive away from the ground state, so that its
        // main weight stands at `2 exact - Omega` in the zone
        let gibbs = FloquetState::Gibbs {
            reference: ohm / 2.0,
            beta: 40.0,
        };
        let green = run(800, &gibbs);
        let found = green
            .spectral_function(0, 0, &omega, shape)
            .expect("the spectral function");
        let strongest = omega
            .iter()
            .zip(&found)
            .max_by(|(_, p), (_, q)| p.total_cmp(q))
            .expect("the grid")
            .0;
        let rabi = exact - ohm;
        assert!(
            (strongest - rabi).abs() <= 0.02,
            "the strongest line {strongest} against {rabi}"
        );
        let expected = sambe.spectrum(&space, mode, &sambe.gibbs(ohm / 2.0, 40.0), &omega, shape);
        let worst = distance(&found, &expected);
        assert!(worst <= 4e-4, "against the Sambe space {worst:e}");
    }

    /// The circularly driven Hubbard dimer, in the Floquet-Gibbs state of
    /// the first zone and in the ground state of the undriven dimer
    /// prepared before the drive: the spectral function is that of the
    /// Sambe space, the micromotion of the eigenvectors over the photon
    /// components, within `1e-6` at a thousand steps; the unfolded
    /// quasi-energies lie next to the eigenvalues of the Sambe space.
    ///
    /// About five seconds: the dense diagonalizations of 400 states.
    #[test]
    fn the_driven_dimer_matches_the_sambe_space() {
        let (t, a, u, mu, ohm) = (0.5, 0.15, 1.2, 0.2, 3.5);
        let period = TAU / ohm;
        let (space, h0) = hubbard(2, t, u, mu);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let opts = FloquetGreenOpts {
            modes: modes.to_vec(),
            photons: 4,
            ..FloquetGreenOpts::default()
        };
        let (statics, p) = (whole(&space, &h0), whole(&space, &transfer()));
        let sambe = Sambe::new(
            &statics,
            &p.adjoint().scale(Complex::from(a)),
            &p.scale(Complex::from(a)),
            ohm,
            12,
        );
        assert_eq!(sambe.origins.len(), statics.nrows());
        let (levels, vectors) = eigh(&statics).expect("eigh");
        let omega: Vec<f64> = (-80..=80).map(|k| 0.1 * f64::from(k)).collect();
        let shape = Broadening::Lorentzian(0.15);
        let states = [
            (
                FloquetState::Gibbs {
                    reference: 0.0,
                    beta: 40.0,
                },
                sambe.gibbs(0.0, 40.0),
            ),
            (
                FloquetState::Prepared {
                    h0: Box::new(h0.clone()),
                    beta: 40.0,
                },
                sambe.prepared(&levels, &vectors, 40.0),
            ),
        ];
        for (state, density) in &states {
            let green = floquet_green(
                &space,
                driven(t, a, u, mu, ohm),
                period,
                period / 1000.0,
                &blocks,
                state,
                &opts,
            )
            .expect("the Green's function");
            // every unfolded quasi-energy lies next to a Sambe eigenvalue
            for energy in &green.energies {
                let missed = sambe
                    .levels
                    .iter()
                    .map(|e| (e - energy).abs())
                    .fold(f64::INFINITY, f64::min);
                assert!(missed <= 1e-7, "the quasi-energy {energy}: {missed:e}");
            }
            // the Gibbs weights are those of the reference; the prepared
            // ones are compared through the spectral function, a state
            // within a degenerate quasi-energy depending on the basis
            if let FloquetState::Gibbs { .. } = state {
                let worst = green
                    .weights
                    .iter()
                    .enumerate()
                    .map(|(a, p)| (*p - density.get(a, a).re).abs())
                    .fold(0.0_f64, f64::max);
                assert!(worst <= 1e-9, "the weights {worst:e}");
            }
            for (index, &mode) in modes.iter().enumerate() {
                let found = green
                    .spectral_function(index, index, &omega, shape)
                    .expect("the spectral function");
                let expected = sambe.spectrum(&space, mode, density, &omega, shape);
                let worst = distance(&found, &expected);
                assert!(worst <= 1e-6, "the mode {}: {worst:e}", mode.index());
            }
        }
    }

    /// The coherences within a multiplet: over a state of coherences
    /// inside every multiplet of the driven dimer, the kernels of the
    /// Green's function recomposed at the time differences of three
    /// periods are the two-time functions evaluated straight from the
    /// dynamics on the grid of the step times, within `1e-10`:
    /// `(1 / N) sum_k Tr[rho X_1^dag c U(t_1, t_2) c^dag X_2]` over the
    /// Floquet states `X_i = U(t_i, 0) |u_A>` at `t_1 = t_k + tau` and
    /// `t_2 = t_k`, the propagators of the midpoint rule and
    /// `U(t_1, t_2) = U(t_1, 0) U(t_2, 0)^dag`, and the removal alike,
    /// for the mode itself and the cross channel; and the public
    /// spectral function keeps its sum rule.
    ///
    /// About ten seconds in a debug build: `3 N + 1` time differences
    /// against `N` step times.
    #[test]
    fn the_coherences_of_a_multiplet_match_the_two_time_functions() {
        let (t, a, u, mu, ohm) = (0.5, 0.15, 1.2, 0.2, 3.5);
        let period = TAU / ohm;
        let (space, _) = hubbard(2, t, u, mu);
        let blocks = fock_blocks(&space);
        let modes = [FactorId::new(0), FactorId::new(2)];
        let (steps, photons) = (60, 4);
        let dt = period / steps as f64;
        let opts = FloquetGreenOpts {
            modes: modes.to_vec(),
            photons,
            ..FloquetGreenOpts::default()
        };
        let mut green = floquet_green(
            &space,
            driven(t, a, u, mu, ohm),
            period,
            dt,
            &blocks,
            &FloquetState::Gibbs {
                reference: 0.0,
                beta: 40.0,
            },
            &opts,
        )
        .expect("the Green's function");
        let dim = green.quasi.len();
        // a state of coherences within every multiplet, an equal share
        // of the multiplets: on the multiplet `m`, `|phi><phi|` of
        // `phi(A) = (A + 1) e^{i (A + 1) / 3}` scaled to one
        let number = green.multiplets[dim - 1] + 1;
        let mut density = Matrix::zeros(dim);
        for m in 0..number {
            let members: Vec<usize> = (0..dim).filter(|&x| green.multiplets[x] == m).collect();
            let norm: f64 = members.iter().map(|&x| ((x + 1) * (x + 1)) as f64).sum();
            for &x in &members {
                for &y in &members {
                    density.set(
                        x,
                        y,
                        Complex::from_polar(
                            (x + 1) as f64 * (y + 1) as f64 / (norm * number as f64),
                            (x as f64 - y as f64) / 3.0,
                        ),
                    );
                }
            }
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for x in 0..dim {
            for y in 0..dim {
                if green.multiplets[x] == green.multiplets[y] {
                    pairs.push((x, y));
                }
            }
        }
        let weights: Vec<f64> = (0..dim).map(|x| density.get(x, x).re).collect();
        (green.density, green.pairs, green.weights) = (density, pairs.clone(), weights);
        assert!(pairs.len() > dim, "the multiplets carry coherences");
        // the sum rule over the coherences
        let omega: Vec<f64> = (-80..=80).map(|k| 0.1 * f64::from(k)).collect();
        let shape = Broadening::Lorentzian(0.15);
        let found = green
            .spectral_function(0, 0, &omega, shape)
            .expect("the spectral function");
        let total = integral(&found, 0.1);
        // the tails of the lines beyond the window are left out
        assert!(
            (0.97..=1.0 + 1e-12).contains(&total),
            "the integral {total}"
        );
        // the propagators `W_k = U(t_k, 0)` of the step times and the
        // Floquet states at `t = 0`
        let layout = Layout::new(&blocks, &space).expect("the layout");
        let hamiltonians = midpoint_steps(steps, dt, driven(t, a, u, mu, ohm));
        let mut propagators = vec![Matrix::identity(dim); steps];
        walk(
            &space,
            &layout,
            &hamiltonians,
            &Matrix::identity(dim),
            dt,
            |k, x, _| {
                if k > 0 {
                    propagators[k] = x.clone();
                }
            },
        )
        .expect("the walk");
        let states = floquet(&space, driven(t, a, u, mu, ohm), period, dt, &blocks)
            .expect("the Floquet states")
            .states;
        // the propagators `W(t, 0)` up to four periods: `U(T)^m W_k`
        let mut phases = Matrix::zeros(dim);
        for (a, &e) in green.energies.iter().enumerate() {
            phases.set(a, a, Complex::from_polar(1.0, -e * period));
        }
        let unit = states.matmul(&phases).matmul(&states.adjoint());
        let mut powers = vec![Matrix::identity(dim)];
        for _ in 0..4 {
            powers.push(unit.matmul(powers.last().expect("the powers")));
        }
        let operators: Vec<[Matrix; 2]> = modes
            .iter()
            .map(|&mode| {
                let c = whole(
                    &space,
                    &Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]),
                );
                [c.clone(), c.adjoint()]
            })
            .collect();
        // over three periods of the time difference: the states at
        // `t_1 = t_k + tau` and `t_2 = t_k`, `U(t_1, t_2) = W_1 W_2^dag`
        let mut worst = 0.0_f64;
        for j in 0..=(3 * steps) {
            let tau = j as f64 * dt;
            for (p, [c, _]) in operators.iter().enumerate() {
                for (q, [_, ddag]) in operators.iter().enumerate() {
                    let mut reference = [Complex::ZERO; 2];
                    for k in 0..steps {
                        let (one, two) = (k + j, k);
                        let w1 = propagators[one % steps].matmul(&powers[one / steps]);
                        let w2 = propagators[two % steps].matmul(&powers[two / steps]);
                        let (x1, x2) = (w1.matmul(&states), w2.matmul(&states));
                        // `c_p(t_1) c_q^dag(t_2)` and `c_q^dag(t_2) c_p(t_1)`
                        let hop = w1.matmul(&w2.adjoint());
                        let back = w2.matmul(&w1.adjoint());
                        let pair = [
                            x1.adjoint()
                                .matmul(&c.matmul(&hop).matmul(ddag).matmul(&x2)),
                            x2.adjoint()
                                .matmul(&ddag.matmul(&back).matmul(c).matmul(&x1)),
                        ];
                        for (slot, y) in pair.iter().enumerate() {
                            let mut trace = Complex::ZERO;
                            for &(r, s) in &green.pairs {
                                trace += green.density.get(r, s) * y.get(s, r);
                            }
                            reference[slot] += trace;
                        }
                    }
                    for (slot, removal) in [false, true].iter().enumerate() {
                        let mine = correlation(&green, p, q, tau, *removal);
                        let missed = (mine - reference[slot] / steps as f64).abs();
                        worst = worst.max(missed);
                    }
                }
            }
        }
        assert!(worst <= 1e-10, "against the two-time functions {worst:e}");
    }

    /// What cannot be taken is refused: an inverse temperature that is
    /// not finite and non-negative, a reference that is not finite,
    /// weights that are negative, sum to zero or do not number as the
    /// Floquet states, a mode that is not a fermion, a photon index
    /// beyond the step times, a period that is not a whole number of
    /// steps and a budget that holds no micromotion; a mode not
    /// resolved, a photon index beyond the micromotion, a step outside
    /// the period and a non-positive `eta` in the evaluations.
    #[test]
    fn wrong_settings_are_refused() {
        let (space, h0) = hubbard(2, 0.5, 1.0, 0.3);
        let blocks = fock_blocks(&space);
        let (period, dt) = (1.7, 0.17);
        let opts = FloquetGreenOpts {
            modes: vec![FactorId::new(0)],
            ..FloquetGreenOpts::default()
        };
        let run = |state: &FloquetState, opts: &FloquetGreenOpts, period: f64, dt: f64| {
            floquet_green(&space, |_| h0.clone(), period, dt, &blocks, state, opts)
        };
        let refused = |state: &FloquetState, opts: &FloquetGreenOpts, expected: &str| {
            let err = run(state, opts, period, dt).expect_err(expected);
            assert_eq!(
                err.to_string(),
                format!("invalid input: {expected}"),
                "{err}"
            );
        };
        refused(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: -1.0,
            },
            &opts,
            "floquet_green: the inverse temperature must be finite and non-negative, got -1",
        );
        refused(
            &FloquetState::Gibbs {
                reference: f64::NAN,
                beta: 1.0,
            },
            &opts,
            "floquet_green: the reference energy must be finite, got NaN",
        );
        refused(
            &FloquetState::Weights(vec![1.0, -1.0]),
            &opts,
            "floquet_green: every weight must be finite and non-negative, got -1",
        );
        refused(
            &FloquetState::Weights(vec![0.0; 16]),
            &opts,
            "floquet_green: the weights must sum to a positive number, got 0",
        );
        refused(
            &FloquetState::Weights(vec![1.0; 15]),
            &opts,
            "floquet_green: 15 weights for 16 Floquet states",
        );
        refused(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: 1.0,
            },
            &FloquetGreenOpts {
                modes: vec![FactorId::new(99)],
                ..opts.clone()
            },
            "floquet_green: the mode 99 is not a fermion",
        );
        refused(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: 1.0,
            },
            &FloquetGreenOpts {
                photons: 5,
                ..opts.clone()
            },
            "floquet_green: the photon index 5 goes beyond the 10 step times of the period",
        );
        let err = run(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: 1.0,
            },
            &opts,
            period,
            0.15,
        )
        .expect_err("not a whole number of steps");
        assert!(
            err.to_string()
                .starts_with("invalid input: floquet: the period must be a whole number of steps"),
            "{err}"
        );
        let err = run(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: 1.0,
            },
            &FloquetGreenOpts {
                budget: 1,
                ..opts.clone()
            },
            period,
            dt,
        )
        .expect_err("no room");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err}");
        // the evaluations
        let green = run(
            &FloquetState::Prepared {
                h0: Box::new(h0.clone()),
                beta: 1.0,
            },
            &opts,
            period,
            dt,
        )
        .expect("the Green's function");
        let omega = [0.0, 1.0];
        let err = green
            .spectral_function(1, 0, &omega, Broadening::Lorentzian(0.1))
            .expect_err("a mode not resolved");
        assert_eq!(
            err.to_string(),
            "invalid input: FloquetGreen: the mode 1 is not one of the 1 resolved"
        );
        let err = green
            .sideband(0, 0, 5, &omega, Broadening::Lorentzian(0.1))
            .expect_err("beyond the micromotion");
        assert_eq!(
            err.to_string(),
            "invalid input: FloquetGreen::sideband: the photon index 5 is beyond 4 on either side"
        );
        let err = green.retarded(0, 0, &omega, 0.0).expect_err("no eta");
        assert_eq!(
            err.to_string(),
            "invalid input: FloquetGreen::retarded: eta must be finite and positive, got 0"
        );
        let err = green.occupation_at(0, green.nsteps()).expect_err("no step");
        assert!(
            err.to_string().starts_with(
                "invalid input: FloquetGreen::occupation_at: the step 10 is not one of the 10 of the period"
            ),
            "{err}"
        );
    }
}
