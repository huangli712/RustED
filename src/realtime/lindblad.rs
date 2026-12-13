//
// Project : RustED (风荷)
// File    : src/realtime/lindblad.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lindblad master equation: the action of the generator
//           and its adaptive Dormand-Prince integration
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// The largest dimension the Lindblad evolution accepts. The bound
/// limits the storage of the stages, it does not make a stiff generator
/// tractable: the explicit pair needs steps of the scale of the
/// fastest rate.
pub const LIND_BLAD_DIM: usize = 128;

/// Relative tolerance above which a matrix is not Hermitian.
const HERMITICITY: f64 = 1e-12;

/// The monitor of the trace and of the positivity tolerates a thousand
/// times the error tolerances of the steps.
const MONITOR: f64 = 1e3;

/// The Runge-Kutta matrix `a` of the pair: the stage `i + 2` is taken
/// on `y + h sum_j a[i][j] k_{j + 1}`. The generator being autonomous,
/// the nodes of the pair do not enter.
const RUNGE_KUTTA: [[f64; 5]; 5] = [
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
    [
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
        0.0,
    ],
    [
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    ],
];

/// The weights `b` of the fifth-order solution, on `k_1` to `k_6`.
const WEIGHTS: [f64; 6] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];

/// The weights `b - b^` of the difference of the fifth and the fourth
/// order solutions, on `k_1` to `k_7`.
const DIFFERENCE: [f64; 7] = [
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];

/// The settings of the integration.
#[derive(Clone, Copy, Debug)]
pub struct LindbladOpts {
    /// The first step.
    pub first_step: f64,

    /// Relative error tolerance of a step.
    pub rtol: f64,

    /// Absolute error tolerance of a step.
    pub atol: f64,

    /// Maximal number of steps, the rejected ones included: above it
    /// the evolution is `Error::NotConverged`.
    pub max_steps: usize,
}

impl LindbladOpts {
    /// The default settings: the first step `1e-2`, the tolerances
    /// `1e-10` and `1e-12`, `200000` steps.
    pub fn new() -> LindbladOpts {
        LindbladOpts {
            first_step: 1e-2,
            rtol: 1e-10,
            atol: 1e-12,
            max_steps: 200_000,
        }
    }
}

impl Default for LindbladOpts {
    /// The default settings.
    fn default() -> LindbladOpts {
        LindbladOpts::new()
    }
}

/// The Lindblad generator of a Hamiltonian and of jump operators,
/// `L(rho) = -i [h, rho] + sum_k (l_k rho l_k^dag - {l_k^dag l_k, rho} / 2)`,
/// evaluated by its action: the `D^2 x D^2` matrix is never built.
pub struct Lindblad {
    /// The Hamiltonian.
    hamiltonian: Matrix,

    /// The jump operators with their adjoints.
    jumps: Vec<(Matrix, Matrix)>,

    /// The products `l_k^dag l_k`.
    products: Vec<Matrix>,
}

impl Lindblad {
    /// The generator of the `hamiltonian` and of the `jumps`, square
    /// matrices of one size.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for matrices that are not square
    /// and of one size, with a non-finite element or with more than
    /// `128` states, and `Error::HermiticityViolation` for a Hamiltonian
    /// that is not Hermitian.
    pub fn new(hamiltonian: &Matrix, jumps: &[Matrix]) -> Result<Lindblad, Error> {
        let dim = hamiltonian.nrows();
        if dim == 0 || hamiltonian.ncols() != dim {
            return Err(Error::InvalidInput(format!(
                "Lindblad: the Hamiltonian must be a square matrix, it is {dim} x {}",
                hamiltonian.ncols()
            )));
        }
        if dim > LIND_BLAD_DIM {
            return Err(Error::InvalidInput(format!(
                "Lindblad: at most {LIND_BLAD_DIM} states, got {dim}"
            )));
        }
        check_finite(hamiltonian, "the Hamiltonian")?;
        check_hermitian(hamiltonian)?;
        for (k, jump) in jumps.iter().enumerate() {
            if jump.nrows() != dim || jump.ncols() != dim {
                return Err(Error::InvalidInput(format!(
                    "Lindblad: the jump operator {k} must be a {dim} x {dim} matrix, it is {} x {}",
                    jump.nrows(),
                    jump.ncols()
                )));
            }
            check_finite(jump, "a jump operator")?;
        }
        let daggers: Vec<Matrix> = jumps.iter().map(Matrix::adjoint).collect();
        let products = jumps
            .iter()
            .zip(&daggers)
            .map(|(jump, dagger)| dagger.matmul(jump))
            .collect();
        Ok(Lindblad {
            hamiltonian: hamiltonian.clone(),
            jumps: jumps.iter().cloned().zip(daggers).collect(),
            products,
        })
    }

    /// The dimension of the states.
    pub fn dim(&self) -> usize {
        self.hamiltonian.nrows()
    }

    /// The action of the generator on the matrix `rho`, which need not
    /// be a state: the generator is linear.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a matrix of another shape.
    pub fn apply(&self, rho: &Matrix) -> Result<Matrix, Error> {
        let dim = self.dim();
        if rho.nrows() != dim || rho.ncols() != dim {
            return Err(Error::InvalidInput(format!(
                "Lindblad::apply: the matrix must be a {dim} x {dim} matrix, it is {} x {}",
                rho.nrows(),
                rho.ncols()
            )));
        }
        let mut out = Matrix::zeros_shape(dim, dim);
        // `- i (h rho - rho h)`
        let left = self.hamiltonian.matmul(rho);
        let right = rho.matmul(&self.hamiltonian);
        let i = Complex::new(0.0, -1.0);
        for r in 0..dim {
            for c in 0..dim {
                out.add_to(r, c, (left.get(r, c) - right.get(r, c)) * i);
            }
        }
        // `l rho l^dag - (a rho + rho a) / 2` with `a = l^dag l`
        for ((jump, dagger), product) in self.jumps.iter().zip(&self.products) {
            let gain = jump.matmul(rho).matmul(dagger);
            let mut loss = product.matmul(rho);
            let back = rho.matmul(product);
            for r in 0..dim {
                for c in 0..dim {
                    loss.add_to(r, c, back.get(r, c));
                }
            }
            for r in 0..dim {
                for c in 0..dim {
                    out.add_to(r, c, gain.get(r, c) - loss.get(r, c).scale(0.5));
                }
            }
        }
        Ok(out)
    }
}

/// The outcome of a Dormand-Prince step: the trial state, the
/// derivative on it (the `k_1` of the next step, the pair being FSAL)
/// and the difference of the fifth and the fourth order solutions.
struct Trial {
    /// The trial state.
    state: Vec<Complex>,

    /// The derivative on the trial state.
    derivative: Vec<Complex>,

    /// The error estimate.
    error: Vec<Complex>,
}

/// Whether every element of the `matrix` is finite.
fn check_finite(matrix: &Matrix, name: &str) -> Result<(), Error> {
    let finite = matrix
        .raw()
        .iter()
        .all(|z| z.re.is_finite() && z.im.is_finite());
    if finite {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "Lindblad: {name} has a non-finite element"
        )))
    }
}

/// Whether the `matrix` is Hermitian.
fn check_hermitian(matrix: &Matrix) -> Result<(), Error> {
    let mut scale = 1.0f64;
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            scale = scale.max(matrix.get(i, j).abs());
        }
    }
    let mut violation = 0.0f64;
    for i in 0..matrix.nrows() {
        for j in 0..matrix.nrows() {
            violation = violation.max((matrix.get(i, j) - matrix.get(j, i).conj()).abs());
        }
    }
    if violation <= HERMITICITY * scale {
        Ok(())
    } else {
        Err(Error::HermiticityViolation {
            violation,
            tolerance: HERMITICITY * scale,
        })
    }
}

/// `y + h sum_k weight[k] stage[k]`.
fn combine(y: &[Complex], h: f64, stages: &[Vec<Complex>], weight: &[f64]) -> Vec<Complex> {
    let mut out = y.to_vec();
    for (weight, stage) in weight.iter().zip(stages) {
        if *weight != 0.0 {
            for (slot, &z) in out.iter_mut().zip(stage) {
                *slot += z.scale(h * weight);
            }
        }
    }
    out
}

/// The Dormand-Prince step of width `h` from `y` with `k_1` known.
fn attempt(generator: &Lindblad, y: &[Complex], h: f64, k1: &[Complex]) -> Result<Trial, Error> {
    let dim = generator.dim();
    let derivative = |y: &[Complex]| -> Result<Vec<Complex>, Error> {
        generator
            .apply(&Matrix::from_vec(dim, dim, y.to_vec()))
            .map(|m| m.raw().to_vec())
    };
    let mut stages = vec![k1.to_vec()];
    for row in &RUNGE_KUTTA {
        let stage = combine(y, h, &stages, row);
        stages.push(derivative(&stage)?);
    }
    let trial = combine(y, h, &stages, &WEIGHTS);
    let k7 = derivative(&trial)?;
    stages.push(k7.clone());
    let error = combine(&vec![Complex::ZERO; y.len()], h, &stages, &DIFFERENCE);
    Ok(Trial {
        state: trial,
        derivative: k7,
        error,
    })
}

/// The root mean square of the error scaled by the tolerances.
fn error_norm(error: &[Complex], y: &[Complex], trial: &[Complex], opts: &LindbladOpts) -> f64 {
    let mut sum = 0.0;
    for ((e, a), b) in error.iter().zip(y).zip(trial) {
        let scale = opts.atol + opts.rtol * a.abs().max(b.abs());
        sum += (e.abs() / scale).powi(2);
    }
    (sum / error.len() as f64).sqrt()
}

/// The factor of the next step for the `norm` of a step.
fn step_factor(norm: f64) -> f64 {
    if norm == 0.0 {
        return 10.0;
    }
    (0.9 * norm.powf(-0.2)).clamp(0.2, 10.0)
}

/// Whether the `state` keeps the `trace` and stays positive within the
/// `tolerance`, after `steps` steps.
fn monitor(state: &Matrix, trace: f64, tolerance: f64, steps: usize) -> Result<(), Error> {
    let deviation = (state.trace().re - trace).abs();
    let limit = tolerance * trace.abs().max(1.0);
    if deviation.is_nan() || deviation > limit {
        return Err(Error::NotConverged {
            iterations: steps,
            residual: deviation,
        });
    }
    let dim = state.nrows();
    let mut hermitian = Matrix::zeros_shape(dim, dim);
    for r in 0..dim {
        for c in 0..dim {
            hermitian.set(r, c, (state.get(r, c) + state.get(c, r).conj()).scale(0.5));
        }
    }
    let (values, _) = eigh(&hermitian)?;
    let lowest = values
        .iter()
        .fold(f64::INFINITY, |low, &value| low.min(value));
    if lowest < -tolerance {
        return Err(Error::NotConverged {
            iterations: steps,
            residual: -lowest,
        });
    }
    Ok(())
}

/// The Lindblad evolution of the initial state `rho0` under the
/// `generator`: the states at the `times`, increasing and not below
/// `0`, by the Dormand-Prince 5(4) pair with steps adapted to the
/// tolerances of `opts`. The pair is explicit: a generator with rates
/// far above its Hamiltonian scale needs steps of the scale of the
/// fastest rate, and the evolution stops with `Error::NotConverged`
/// (`iterations` the steps taken, `residual` the time left or the
/// violation) instead of returning a wrong state. The trace and the
/// positivity of the states are monitored at every time within a
/// thousand times the tolerances.
///
/// # Errors
/// Returns `Error::InvalidInput` for a state of another shape, not
/// Hermitian or with a non-finite element, for times that are not
/// finite, increasing and not below `0` and for settings that are not
/// positive and finite, `Error::HermiticityViolation` for a state that
/// is not Hermitian and `Error::NotConverged` above `max_steps` or
/// when the monitor fails.
pub fn lindblad(
    generator: &Lindblad,
    rho0: &Matrix,
    times: &[f64],
    opts: &LindbladOpts,
) -> Result<Vec<Matrix>, Error> {
    let dim = generator.dim();
    if rho0.nrows() != dim || rho0.ncols() != dim {
        return Err(Error::InvalidInput(format!(
            "lindblad: the state must be a {dim} x {dim} matrix, it is {} x {}",
            rho0.nrows(),
            rho0.ncols()
        )));
    }
    check_finite(rho0, "the state")?;
    check_hermitian(rho0)?;
    if times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || times.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(Error::InvalidInput(
            "lindblad: the times must be finite, increasing and not below 0".to_owned(),
        ));
    }
    if !opts.first_step.is_finite()
        || opts.first_step <= 0.0
        || !opts.rtol.is_finite()
        || opts.rtol <= 0.0
        || !opts.atol.is_finite()
        || opts.atol <= 0.0
        || opts.max_steps == 0
    {
        return Err(Error::InvalidInput(
            "lindblad: the first step and the tolerances must be finite and positive, the maximal number of steps not zero".to_owned(),
        ));
    }
    let trace = rho0.trace().re;
    let tolerance = MONITOR * (opts.rtol + opts.atol);
    let mut y = rho0.raw().to_vec();
    let (mut t, mut h, mut steps) = (0.0, opts.first_step, 0usize);
    let mut k1 = generator
        .apply(&Matrix::from_vec(dim, dim, y.clone()))?
        .raw()
        .to_vec();
    let mut out = Vec::with_capacity(times.len());
    for &target in times {
        while t < target {
            if steps >= opts.max_steps {
                return Err(Error::NotConverged {
                    iterations: steps,
                    residual: target - t,
                });
            }
            // a step onto the target keeps the step size in store
            let clipped = h > target - t;
            let full = if clipped { target - t } else { h };
            let Trial {
                state: trial,
                derivative: k7,
                error,
            } = attempt(generator, &y, full, &k1)?;
            steps += 1;
            let norm = error_norm(&error, &y, &trial, opts);
            if norm <= 1.0 {
                (y, k1) = (trial, k7);
                t = if clipped { target } else { t + full };
            }
            if !clipped || norm > 1.0 {
                h = full * step_factor(norm);
            }
        }
        let state = Matrix::from_vec(dim, dim, y.clone());
        monitor(&state, trace, tolerance, steps)?;
        out.push(state);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Sector, Space, Spin};
    use crate::ops::{Elem, Expr};

    /// The space of a single fermionic mode and the mode.
    fn mode() -> (Space, FactorId) {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        (space, FactorId::new(0))
    }

    /// The matrix of the `expr` on the whole `space`.
    fn dense(expr: &Expr, space: &Space) -> Matrix {
        let sector = Sector::new(space, &[]).expect("sector");
        expr.assemble(space, &sector, &sector, 0.0).expect("matrix")
    }

    /// The settings with the relative tolerance `rtol`, the absolute
    /// tolerance `rtol / 100` and the default step bound.
    fn settings(rtol: f64) -> LindbladOpts {
        LindbladOpts {
            rtol,
            atol: rtol * 1e-2,
            ..LindbladOpts::default()
        }
    }

    /// A fermionic mode damped by `sqrt(gamma) c` empties
    /// exponentially: `<n(t)> = exp(-gamma t)`.
    #[test]
    fn amplitude_damping_is_exponential() {
        let (space, id) = mode();
        let (epsilon, gamma): (f64, f64) = (0.8, 0.6);
        let h = dense(
            &Expr::new(Complex::from(epsilon), vec![Elem::Number(id)]),
            &space,
        );
        let jumps = [dense(
            &Expr::new(Complex::from(gamma.sqrt()), vec![Elem::Annihilate(id)]),
            &space,
        )];
        let generator = Lindblad::new(&h, &jumps).expect("generator");
        let mut rho0 = Matrix::zeros_shape(2, 2);
        rho0.set(1, 1, Complex::ONE);
        let times = [0.0, 0.3, 1.1, 2.5, 5.0];
        let states = lindblad(&generator, &rho0, &times, &settings(1e-12)).expect("evolution");
        for (state, &t) in states.iter().zip(&times) {
            let decayed = Complex::from((-gamma * t).exp());
            assert!(
                (state.get(1, 1) - decayed).abs() < 1e-10,
                "{t}: {}",
                state.get(1, 1)
            );
            assert!((state.get(0, 0) - (Complex::ONE - decayed)).abs() < 1e-10);
            assert!(state.get(0, 1).abs() < 1e-10 && state.get(1, 0).abs() < 1e-10);
        }
    }

    /// The mode in the state `(|0> + |1>) / sqrt 2` under
    /// `epsilon n` and `sqrt(gamma) c`:
    /// `rho_11 = exp(-gamma t) / 2` and
    /// `rho_01 = exp((i epsilon - gamma / 2) t) / 2`.
    #[test]
    fn two_levels_with_decay_follow_the_closed_form() {
        let (space, id) = mode();
        let (epsilon, gamma): (f64, f64) = (1.3, 0.6);
        let h = dense(
            &Expr::new(Complex::from(epsilon), vec![Elem::Number(id)]),
            &space,
        );
        let jumps = [dense(
            &Expr::new(Complex::from(gamma.sqrt()), vec![Elem::Annihilate(id)]),
            &space,
        )];
        let generator = Lindblad::new(&h, &jumps).expect("generator");
        let mut rho0 = Matrix::zeros_shape(2, 2);
        for r in 0..2 {
            for c in 0..2 {
                rho0.set(r, c, Complex::from(0.5));
            }
        }
        let times = [0.5, 1.0, 2.0, 4.0];
        let states = lindblad(&generator, &rho0, &times, &settings(1e-12)).expect("evolution");
        for (state, &t) in states.iter().zip(&times) {
            let decayed = Complex::from((-gamma * t).exp() / 2.0);
            let coherence = Complex::from((-gamma * t / 2.0).exp() / 2.0)
                * Complex::new((epsilon * t).cos(), (epsilon * t).sin());
            assert!((state.get(1, 1) - decayed).abs() < 1e-10, "{t}");
            assert!(
                (state.get(0, 0) - (Complex::ONE - decayed)).abs() < 1e-10,
                "{t}"
            );
            assert!(
                (state.get(0, 1) - coherence).abs() < 1e-10,
                "{t}: {} vs {coherence}",
                state.get(0, 1)
            );
            assert!((state.get(1, 0) - coherence.conj()).abs() < 1e-10, "{t}");
        }
    }

    /// By hand: with `l = sqrt(gamma) c` and no Hamiltonian the action
    /// on `rho` is `gamma [[rho_11, -rho_01 / 2], [-rho_10 / 2, -rho_11]]`,
    /// and with `h = epsilon n` and no jump it is
    /// `-i epsilon [[0, -rho_01], [rho_10, 0]]`.
    #[test]
    fn the_generator_acts_as_written() {
        let (space, id) = mode();
        let (epsilon, gamma): (f64, f64) = (1.1, 0.7);
        let entries = [
            [Complex::new(0.2, 0.1), Complex::new(0.3, -0.4)],
            [Complex::new(0.5, 0.6), Complex::new(0.7, -0.8)],
        ];
        let mut rho = Matrix::zeros_shape(2, 2);
        for (r, row) in entries.iter().enumerate() {
            for (c, &z) in row.iter().enumerate() {
                rho.set(r, c, z);
            }
        }
        let jumps = [dense(
            &Expr::new(Complex::from(gamma.sqrt()), vec![Elem::Annihilate(id)]),
            &space,
        )];
        let damped = Lindblad::new(&Matrix::zeros_shape(2, 2), &jumps)
            .expect("generator")
            .apply(&rho)
            .expect("action");
        let expected = [
            [entries[1][1], entries[0][1].scale(-0.5)],
            [entries[1][0].scale(-0.5), entries[1][1].scale(-1.0)],
        ];
        for (r, row) in expected.iter().enumerate() {
            for (c, &z) in row.iter().enumerate() {
                let difference = damped.get(r, c) - z.scale(gamma);
                assert!(difference.abs() < 1e-15, "({r}, {c}): {difference}");
            }
        }
        let h = dense(
            &Expr::new(Complex::from(epsilon), vec![Elem::Number(id)]),
            &space,
        );
        let driven = Lindblad::new(&h, &[])
            .expect("generator")
            .apply(&rho)
            .expect("action");
        let i = Complex::new(0.0, 1.0);
        let expected = [
            [Complex::ZERO, entries[0][1].scale(epsilon) * i],
            [entries[1][0].scale(-epsilon) * i, Complex::ZERO],
        ];
        for (r, row) in expected.iter().enumerate() {
            for (c, &z) in row.iter().enumerate() {
                let difference = driven.get(r, c) - z;
                assert!(difference.abs() < 1e-15, "({r}, {c}): {difference}");
            }
        }
    }

    /// Two spinless fermionic modes with the hopping `t`, the repulsion
    /// `u` and a decay channel on each: the trace and the positivity of
    /// the states survive the evolution, and a short evolution agrees
    /// with the first-order expansion of the generator.
    #[test]
    fn the_trace_and_the_positivity_survive_the_decay() {
        let space = Space::new(
            (0..2)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let (m0, m1) = (FactorId::new(0), FactorId::new(1));
        let (t, u, gamma): (f64, f64, f64) = (1.0, 2.0, 0.5);
        let h = dense(
            &(Expr::new(Complex::from(u), vec![Elem::Number(m0), Elem::Number(m1)])
                + Expr::new(
                    Complex::from(t),
                    vec![Elem::Create(m0), Elem::Annihilate(m1)],
                )
                + Expr::new(
                    Complex::from(t),
                    vec![Elem::Create(m1), Elem::Annihilate(m0)],
                )),
            &space,
        );
        let jumps = [m0, m1].map(|mode| {
            dense(
                &Expr::new(Complex::from(gamma.sqrt()), vec![Elem::Annihilate(mode)]),
                &space,
            )
        });
        let generator = Lindblad::new(&h, &jumps).expect("generator");
        // the doubly occupied state `|11>`
        let mut rho0 = Matrix::zeros_shape(4, 4);
        rho0.set(3, 3, Complex::ONE);
        let times: Vec<f64> = (1..=12).map(|k| 0.25 * k as f64).collect();
        let states = lindblad(&generator, &rho0, &times, &settings(1e-11)).expect("evolution");
        for (state, &time) in states.iter().zip(&times) {
            assert!(
                (state.trace().re - 1.0).abs() < 1e-12,
                "{time}: {}",
                state.trace()
            );
            assert!(state.trace().im.abs() < 1e-12, "{time}");
            let mut hermitian = Matrix::zeros_shape(4, 4);
            for r in 0..4 {
                for c in 0..4 {
                    hermitian.set(r, c, (state.get(r, c) + state.get(c, r).conj()).scale(0.5));
                }
            }
            let (values, _) = eigh(&hermitian).expect("eigh");
            assert!(
                values.iter().all(|&value| value >= -1e-10),
                "{time}: {values:?}"
            );
        }
        // `rho(dt) = rho0 + dt L(rho0) + O(dt^2)`
        let opts = LindbladOpts {
            first_step: 1e-6,
            ..settings(1e-13)
        };
        let short = lindblad(&generator, &rho0, &[1e-6], &opts).expect("evolution");
        let first = generator.apply(&rho0).expect("action");
        for r in 0..4 {
            for c in 0..4 {
                let expected = rho0.get(r, c) + first.get(r, c).scale(1e-6);
                let difference = short[0].get(r, c) - expected;
                assert!(difference.abs() < 1e-9, "({r}, {c}): {difference}");
            }
        }
    }

    /// A decay rate far above the Hamiltonian scale makes the explicit
    /// pair take steps of the scale of `1 / gamma`: the evolution stops
    /// with `NotConverged` instead of returning a wrong state, and it
    /// stays exact on the short time the steps cover.
    #[test]
    fn a_stiff_generator_does_not_converge() {
        let (space, id) = mode();
        let h = dense(
            &Expr::new(Complex::from(1.0), vec![Elem::Number(id)]),
            &space,
        );
        let jumps = [dense(
            &Expr::new(Complex::from(1e6f64.sqrt()), vec![Elem::Annihilate(id)]),
            &space,
        )];
        let generator = Lindblad::new(&h, &jumps).expect("generator");
        let mut rho0 = Matrix::zeros_shape(2, 2);
        rho0.set(1, 1, Complex::ONE);
        let bounded = LindbladOpts {
            max_steps: 2000,
            ..LindbladOpts::default()
        };
        assert!(matches!(
            lindblad(&generator, &rho0, &[1.0], &bounded),
            Err(Error::NotConverged {
                iterations: 2000,
                ..
            })
        ));
        let opts = LindbladOpts {
            max_steps: 100_000,
            ..LindbladOpts::default()
        };
        let short = lindblad(&generator, &rho0, &[1e-4], &opts).expect("evolution");
        let decayed = Complex::from((-1e6f64 * 1e-4).exp());
        assert!((short[0].get(1, 1) - decayed).abs() < 1e-10);
        assert!((short[0].get(0, 0) - (Complex::ONE - decayed)).abs() < 1e-10);
    }

    /// Too many states, a Hamiltonian that is not Hermitian, a jump of
    /// another shape, times that do not increase and a state of another
    /// shape are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        assert!(matches!(
            Lindblad::new(&Matrix::identity(129), &[]),
            Err(Error::InvalidInput(_))
        ));
        let mut h = Matrix::zeros_shape(2, 2);
        h.set(0, 1, Complex::ONE);
        assert!(matches!(
            Lindblad::new(&h, &[]),
            Err(Error::HermiticityViolation { .. })
        ));
        let zero = Matrix::zeros_shape(2, 2);
        assert!(matches!(
            Lindblad::new(&zero, &[Matrix::identity(3)]),
            Err(Error::InvalidInput(_))
        ));
        let generator = Lindblad::new(&zero, &[]).expect("generator");
        assert!(matches!(
            lindblad(
                &generator,
                &Matrix::identity(2),
                &[1.0, 0.5],
                &LindbladOpts::default()
            ),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            lindblad(
                &generator,
                &Matrix::identity(3),
                &[1.0],
                &LindbladOpts::default()
            ),
            Err(Error::InvalidInput(_))
        ));
    }
}
