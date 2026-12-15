//
// Project : RustED (风荷)
// File    : src/lindblad/runge_kutta.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the adaptive Dormand-Prince 5(4) pair: its step, its error
//           estimate and the settings of the integration
//

use fir::complex::Complex;

use crate::error::Error;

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

/// The outcome of a Dormand-Prince step: the trial state, the
/// derivative on it (the `k_1` of the next step, the pair being FSAL)
/// and the difference of the fifth and the fourth order solutions.
pub(super) struct Trial {
    /// The trial state.
    pub(super) state: Vec<Complex>,

    /// The derivative on the trial state.
    pub(super) derivative: Vec<Complex>,

    /// The error estimate.
    pub(super) error: Vec<Complex>,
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

/// The Dormand-Prince step of width `h` from `y` with `k_1` known, the
/// `derivative` the action of the generator on a state flattened by rows.
pub(super) fn attempt(
    derivative: &impl Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
    y: &[Complex],
    h: f64,
    k1: &[Complex],
) -> Result<Trial, Error> {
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
pub(super) fn error_norm(
    error: &[Complex],
    y: &[Complex],
    trial: &[Complex],
    opts: &LindbladOpts,
) -> f64 {
    let mut sum = 0.0;
    for ((e, a), b) in error.iter().zip(y).zip(trial) {
        let scale = opts.atol + opts.rtol * a.abs().max(b.abs());
        sum += (e.abs() / scale).powi(2);
    }
    (sum / error.len() as f64).sqrt()
}

/// The factor of the next step for the `norm` of a step.
pub(super) fn step_factor(norm: f64) -> f64 {
    if norm == 0.0 {
        return 10.0;
    }
    (0.9 * norm.powf(-0.2)).clamp(0.2, 10.0)
}
