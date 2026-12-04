//
// Project : RustED (风荷)
// File    : src/dmft/bethe.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop on the Bethe lattice
//

use serde::Serialize;

use crate::complex::Complex;
use crate::dmft::{ImpurityInput, ImpurityOutput, ImpuritySolver};
use crate::error::Error;
use crate::linalg::Matrix;

/// A list of matrices as nested arrays of their real and imaginary
/// parts, for serialization.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Matrices {
    /// `real[n][a][b]`: the real part of the matrix of the Matsubara
    /// index `n`.
    pub real: Vec<Vec<Vec<f64>>>,

    /// `imag[n][a][b]`: the imaginary part.
    pub imag: Vec<Vec<Vec<f64>>>,
}

impl Matrices {
    /// The arrays of the `matrices`, one matrix per Matsubara index.
    pub fn new(matrices: &[Matrix]) -> Matrices {
        let part = |imag: bool| -> Vec<Vec<Vec<f64>>> {
            matrices
                .iter()
                .map(|matrix| {
                    (0..matrix.nrows())
                        .map(|a| {
                            (0..matrix.ncols())
                                .map(|b| {
                                    let entry = matrix.get(a, b);
                                    if imag { entry.im } else { entry.re }
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };
        Matrices {
            real: part(false),
            imag: part(true),
        }
    }

    /// Whether the arrays are those of the `matrices`, entry by entry
    /// up to `tolerance`.
    pub fn agrees(&self, matrices: &[Matrix], tolerance: f64) -> bool {
        let other = Matrices::new(matrices);
        let same = |a: &[Vec<Vec<f64>>], b: &[Vec<Vec<f64>>]| -> bool {
            let flat = |arrays: &[Vec<Vec<f64>>]| -> Vec<f64> {
                arrays
                    .iter()
                    .flat_map(|matrix| matrix.iter().flat_map(|row| row.iter().copied()))
                    .collect()
            };
            let (a, b) = (flat(a), flat(b));
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
        };
        same(&self.real, &other.real) && same(&self.imag, &other.imag)
    }
}

/// One iteration of the loop.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DmftStep {
    /// The Weiss field `Delta(i omega_n)` the impurity was solved
    /// with.
    pub delta: Matrices,

    /// The Green's function `G(i omega_n)` of the impurity.
    pub g: Matrices,

    /// The self-energy `Sigma(i omega_n)`.
    pub sigma: Matrices,

    /// The occupations of the impurity modes.
    pub occupations: Vec<f64>,

    /// The Weiss field of the Bethe lattice for the next iteration,
    /// `t^2 G`.
    pub weiss: Matrices,

    /// The relative change of the Weiss field,
    /// `max |t^2 G - Delta| / (1 + |Delta|)`.
    pub residual: f64,

    /// The largest residual of the bath discretizations of the
    /// iteration.
    pub bath: f64,
}

/// The history of a loop.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DmftHistory {
    /// The iterations, in order.
    pub steps: Vec<DmftStep>,

    /// Whether the loop ended within the tolerance.
    pub converged: bool,
}

/// The settings of the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DmftOpts {
    /// Maximal number of iterations.
    pub max_iter: usize,

    /// The loop ends once the relative change of the Weiss field per
    /// iteration is below this value.
    pub tolerance: f64,

    /// Weight of the new Weiss field `t^2 G` in the update, the old
    /// one keeping `1 - mixing`.
    pub mixing: f64,
}

impl DmftOpts {
    /// The default settings: `200` iterations, the tolerance `1e-10`,
    /// no mixing.
    pub fn new() -> DmftOpts {
        DmftOpts {
            max_iter: 200,
            tolerance: 1e-10,
            mixing: 1.0,
        }
    }
}

impl Default for DmftOpts {
    /// The default settings.
    fn default() -> DmftOpts {
        DmftOpts::new()
    }
}

/// The principal square root.
fn sqrt(z: Complex) -> Complex {
    let (modulus, half) = (z.abs().sqrt(), z.arg() / 2.0);
    Complex::new(modulus * half.cos(), modulus * half.sin())
}

/// The Green's function of the Bethe lattice of the half bandwidth
/// `2 t` without interaction: the solution of
/// `G^{-1} = z + mu - t^2 G` that decays as `1 / z`.
pub fn bethe_g(z: Complex, mu: f64, t: f64) -> Complex {
    let w = z + Complex::from(mu);
    if t == 0.0 {
        return Complex::ONE / w;
    }
    let root = sqrt(w * w - Complex::from(4.0 * t * t));
    // `Delta = t^2 G` solves `Delta^2 - w Delta + t^2 = 0`: the two
    // roots `(w -+ root) / 2` multiply to `t^2`, the physical one has
    // the smaller modulus, and `G = 1 / Delta` is the inverse of the
    // larger one without the cancellation of the difference
    let (small, large) = ((w - root).scale(0.5), (w + root).scale(0.5));
    if small.abs() <= large.abs() {
        Complex::ONE / large
    } else {
        Complex::ONE / small
    }
}

/// The Weiss field of the Bethe lattice without interaction, `t^2 G`,
/// the solution of `Delta = z + mu - G^{-1}` that decays as `1 / z`.
pub fn bethe_delta(z: Complex, mu: f64, t: f64) -> Complex {
    bethe_g(z, mu, t).scale(t * t)
}

/// The dynamical mean-field loop on the Bethe lattice of the hopping
/// `t`: the impurity is solved with the Weiss field `delta_iw` of the
/// `input`, the Weiss field is updated to `t^2 G` and so on until it
/// stops changing within the tolerance of `opts` or `opts.max_iter`
/// iterations passed. Every iteration is recorded.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `t` that is not finite and
/// non-zero and for settings that are not positive, and the errors of
/// the solver.
pub fn bethe_dmft(
    input: &ImpurityInput,
    t: f64,
    solver: &dyn ImpuritySolver,
    opts: &DmftOpts,
) -> Result<DmftHistory, Error> {
    let valid = |value: f64| value.is_finite() && value > 0.0;
    if !valid(t) {
        return Err(Error::InvalidInput(
            "bethe_dmft: t must be finite and positive".to_owned(),
        ));
    }
    if opts.max_iter == 0 || !valid(opts.tolerance) || !valid(opts.mixing) || opts.mixing > 1.0 {
        return Err(Error::InvalidInput(
            "bethe_dmft: positive iterations, tolerance and a mixing in (0, 1]".to_owned(),
        ));
    }
    let mut delta: Vec<Matrix> = input.delta_iw.to_vec();
    let mut steps: Vec<DmftStep> = Vec::new();
    let mut converged = false;
    for _ in 0..opts.max_iter {
        let trial = ImpurityInput {
            delta_iw: &delta,
            ..input.clone()
        };
        let ImpurityOutput {
            g_iw,
            sigma_iw,
            occupations,
            baths,
        } = solver.solve(&trial)?;
        let weiss = weiss(&g_iw, t);
        let residual = distance(&weiss, &delta);
        let bath = baths
            .iter()
            .flatten()
            .map(|chain| chain.residual)
            .fold(0.0, f64::max);
        steps.push(DmftStep {
            delta: Matrices::new(&delta),
            g: Matrices::new(&g_iw),
            sigma: Matrices::new(&sigma_iw),
            occupations,
            weiss: Matrices::new(&weiss),
            residual,
            bath,
        });
        if residual <= opts.tolerance {
            converged = true;
            break;
        }
        // the linear mixing of the Weiss field
        for (old, new) in delta.iter_mut().zip(&weiss) {
            for a in 0..old.nrows() {
                for b in 0..old.ncols() {
                    old.set(
                        a,
                        b,
                        old.get(a, b).scale(1.0 - opts.mixing) + new.get(a, b).scale(opts.mixing),
                    );
                }
            }
        }
    }
    Ok(DmftHistory { steps, converged })
}

/// The Weiss field `t^2 G`.
fn weiss(g: &[Matrix], t: f64) -> Vec<Matrix> {
    g.iter()
        .map(|matrix| {
            let mut out = Matrix::zeros_shape(matrix.nrows(), matrix.ncols());
            for a in 0..matrix.nrows() {
                for b in 0..matrix.ncols() {
                    out.set(a, b, matrix.get(a, b).scale(t * t));
                }
            }
            out
        })
        .collect()
}

/// `max |a - b| / (1 + |b|)` over the matrices.
fn distance(a: &[Matrix], b: &[Matrix]) -> f64 {
    let mut largest = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                let change = (x.get(i, j) - y.get(i, j)).abs() / (1.0 + y.get(i, j).abs());
                largest = largest.max(change);
            }
        }
    }
    largest
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Space, Spin};
    use crate::dmft::SolverMode;

    use crate::dmft::solver::dyson;
    use crate::greens::iomega;
    use crate::ops::constant;

    /// The solver of one mode without interaction and without bath:
    /// `G = (i omega + mu - Delta)^{-1}`, whatever the bath.
    struct NonInteracting;

    impl ImpuritySolver for NonInteracting {
        fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            let g: Vec<Matrix> = (0..input.delta_iw.len())
                .map(|n| {
                    let mut matrix = Matrix::zeros_shape(1, 1);
                    let z = Complex::new(0.0, iomega(input.beta, n as i64))
                        + Complex::from(input.mu)
                        - input.delta_iw[n].get(0, 0);
                    matrix.set(0, 0, Complex::ONE / z);
                    matrix
                })
                .collect();
            let sigma = dyson(input, &g)?;
            Ok(ImpurityOutput {
                g_iw: g,
                sigma_iw: sigma,
                occupations: vec![0.5],
                baths: vec![None],
            })
        }
    }

    /// One spinless mode and the vanishing Weiss field at `n` Matsubara
    /// indices.
    fn start(n: usize) -> (Space, Vec<FactorId>, Vec<Matrix>) {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        let ids = vec![FactorId::new(0)];
        let delta = vec![Matrix::zeros_shape(1, 1); n];
        (space, ids, delta)
    }

    /// The Bethe lattice without interaction: the loop with a solver
    /// that never sees a bath converges to the analytic solution
    /// `G^{-1} = z + mu - t^2 G`, starting from the atomic limit.
    #[test]
    fn the_loop_without_bath_reaches_the_analytic_solution() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 64);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &DmftOpts::default()).expect("loop");
        assert!(history.converged);
        let last = history.steps.last().expect("a step");
        assert!(last.residual <= 1e-10, "{}", last.residual);
        let exact: Vec<Matrix> = (0..n)
            .map(|k| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_g(Complex::new(0.0, iomega(beta, k as i64)), mu, t),
                );
                matrix
            })
            .collect();
        assert!(last.g.agrees(&exact, 1e-10));
        let weiss: Vec<Matrix> = exact
            .iter()
            .map(|matrix| {
                let mut out = Matrix::zeros_shape(1, 1);
                out.set(0, 0, matrix.get(0, 0).scale(t * t));
                out
            })
            .collect();
        assert!(last.weiss.agrees(&weiss, 1e-10));
        // the self-energy vanishes without interaction
        assert!(last.sigma.agrees(&delta, 1e-10));
        // the iteration spirals in: its last step contracts
        let steps = &history.steps;
        assert!(steps[steps.len() - 2].residual > last.residual);
    }

    /// The analytic solution satisfies `G^{-1} = z + mu - t^2 G` on the
    /// Matsubara axis and away from it, the Weiss field
    /// `Delta = z + mu - G^{-1}` equals `t^2 G`, and `G` decays as
    /// `1 / z`.
    #[test]
    fn the_analytic_solution_satisfies_its_equation() {
        let mut points: Vec<Complex> = (0..40).map(|k| Complex::new(0.0, iomega(5.0, k))).collect();
        points.extend([
            Complex::new(0.3, 0.7),
            Complex::new(-2.1, 0.05),
            Complex::new(5.0, 0.0),
            Complex::new(-1.0, 0.0),
        ]);
        for (mu, t) in [(0.0, 1.0), (0.3, 1.0), (-0.7, 2.0)] {
            for &z in &points {
                let g = bethe_g(z, mu, t);
                let inverse = Complex::ONE / g;
                let scale = 1.0 + inverse.abs();
                assert!(
                    (inverse - (z + Complex::from(mu) - g.scale(t * t))).abs() < 1e-13 * scale,
                    "{z:?}: {g}"
                );
                let delta = bethe_delta(z, mu, t);
                assert!((delta - g.scale(t * t)).abs() < 1e-13 * scale);
                assert!((delta - (z + Complex::from(mu) - inverse)).abs() < 1e-13 * scale);
            }
            // `G = 1 / (z + mu - t^2 G)`: `G z` is `1 - mu / z` up to `1 / z^2`
            let far = Complex::new(0.0, 1e6);
            let decayed = bethe_g(far, mu, t) * far;
            let leading = Complex::ONE - Complex::from(mu) / far;
            assert!((decayed - leading).abs() < 1e-10);
        }
    }

    /// With too few iterations the loop reports that it did not
    /// converge and keeps its steps.
    #[test]
    fn a_short_loop_reports_its_failure() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 16);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 3,
            ..DmftOpts::default()
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &opts).expect("loop");
        assert!(!history.converged);
        assert_eq!(history.steps.len(), 3);
        assert!(history.steps[2].residual > opts.tolerance);
    }

    /// A vanishing `t`, settings that are not positive and a mixing
    /// above one are rejected.
    #[test]
    fn invalid_settings_are_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts::default();
        assert!(matches!(
            bethe_dmft(&input, 0.0, &NonInteracting, &opts),
            Err(Error::InvalidInput(_))
        ));
        for opts in [
            DmftOpts {
                max_iter: 0,
                ..opts
            },
            DmftOpts {
                tolerance: 0.0,
                ..opts
            },
            DmftOpts {
                mixing: 1.5,
                ..opts
            },
        ] {
            assert!(matches!(
                bethe_dmft(&input, t, &NonInteracting, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
