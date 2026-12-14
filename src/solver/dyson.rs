//
// Project : RustED (风荷)
// File    : src/solver/dyson.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Dyson equation of the impurity: the hybridization, the
//           self-energy and the Green's function on the real axis
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::bath::{Bath, MatrixBath};
use crate::dense::Matrix;
use crate::error::Error;

use crate::greens::iomega;

use super::types::{BathMethod, ImpurityInput, ImpurityOutput};

/// The hybridization function `Delta_ab(i omega_n)` the impurity of the
/// `input` saw with the `baths` and the `matrix` star bath, one matrix
/// per Matsubara index. With a `Star` or `MatrixStar` bath it is the
/// hybridization function of that bath, the one the impurity was solved
/// with; with any other method the data `delta_iw` of the input, which
/// the discretized bath of the solver was fitted to and stands for the
/// field in its place.
///
/// # Errors
/// Returns the errors of `Bath::delta`.
pub(crate) fn hybridization(
    input: &ImpurityInput,
    baths: &[Option<Bath>],
    matrix: Option<&MatrixBath>,
) -> Result<Vec<Matrix>, Error> {
    if let Some(star) = matrix {
        return Ok((0..input.delta_iw.len())
            .map(|n| star.delta(Complex::new(0.0, iomega(input.beta, n as i64))))
            .collect());
    }
    if !matches!(input.bath, BathMethod::Star(_)) {
        return Ok(input.delta_iw.to_vec());
    }
    let orbitals = input.modes.len();
    (0..input.delta_iw.len())
        .map(|n| {
            let z = Complex::new(0.0, iomega(input.beta, n as i64));
            let mut matrix = Matrix::zeros_shape(orbitals, orbitals);
            for (a, bath) in baths.iter().enumerate() {
                if let Some(bath) = bath {
                    matrix.set(a, a, bath.delta(z)?);
                }
            }
            Ok(matrix)
        })
        .collect()
}

/// The hybridization function `Delta(z)` of the bath the impurity of the
/// `input` saw, at any `z`: the star bath of a hybridization with
/// off-diagonal elements, else the chains of the modes.
///
/// # Errors
/// Returns the errors of `Bath::delta`.
pub(super) fn bath_at(
    input: &ImpurityInput,
    baths: &[Option<Bath>],
    matrix: Option<&MatrixBath>,
    z: Complex,
) -> Result<Matrix, Error> {
    if let Some(star) = matrix {
        return Ok(star.delta(z));
    }
    let orbitals = input.modes.len();
    let mut out = Matrix::zeros_shape(orbitals, orbitals);
    for (a, bath) in baths.iter().enumerate() {
        if let Some(bath) = bath {
            out.set(a, a, bath.delta(z)?);
        }
    }
    Ok(out)
}

/// The self-energy `Sigma = G_0^{-1} - G^{-1}` of the Green's function
/// `green` at `z`, with `G_0^{-1} = z + mu - Delta`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Green's function.
fn self_energy(z: Complex, mu: f64, delta: &Matrix, green: &Matrix) -> Result<Matrix, Error> {
    let orbitals = green.nrows();
    let mut g0 = Matrix::zeros_shape(orbitals, orbitals);
    for a in 0..orbitals {
        for b in 0..orbitals {
            let diagonal = if a == b {
                z + Complex::from(mu)
            } else {
                Complex::ZERO
            };
            g0.set(a, b, diagonal - delta.get(a, b));
        }
    }
    let inverse = green.invert()?;
    for a in 0..orbitals {
        for b in 0..orbitals {
            g0.set(a, b, g0.get(a, b) - inverse.get(a, b));
        }
    }
    Ok(g0)
}

/// The self-energy `Sigma = G_0^{-1} - G^{-1}` of the Green's function
/// `g`, one matrix per Matsubara index of the input, with
/// `G_0^{-1} = i omega_n + mu - Delta` for the hybridization function
/// `delta` the impurity saw.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Green's function.
pub(crate) fn dyson(
    input: &ImpurityInput,
    delta: &[Matrix],
    g: &[Matrix],
) -> Result<Vec<Matrix>, Error> {
    g.iter()
        .enumerate()
        .map(|(n, green)| {
            self_energy(
                Complex::new(0.0, iomega(input.beta, n as i64)),
                input.mu,
                &delta[n],
                green,
            )
        })
        .collect()
}

/// The retarded self-energy `Sigma^R(omega + i eta)` of the retarded
/// Green's function `ret` of the real frequencies of the `input`, with
/// the hybridization function of the bath the impurity saw.
///
/// # Errors
/// Returns the errors of `bath_at` and of the self-energy.
pub(super) fn real_axis(
    input: &ImpurityInput,
    baths: &[Option<Bath>],
    matrix: Option<&MatrixBath>,
    ret: &[Matrix],
) -> Result<Vec<Matrix>, Error> {
    ret.iter()
        .enumerate()
        .map(|(k, green)| {
            let z = Complex::new(input.omega[k], input.eta);
            self_energy(z, input.mu, &bath_at(input, baths, matrix, z)?, green)
        })
        .collect()
}

/// The spectral function `-Im G^R / pi` of the retarded Green's function.
pub(super) fn spectral(ret: &[Matrix]) -> Vec<Matrix> {
    ret.iter()
        .map(|green| {
            let mut out = Matrix::zeros_shape(green.nrows(), green.ncols());
            for a in 0..green.nrows() {
                for b in 0..green.ncols() {
                    out.set(a, b, Complex::from(-green.get(a, b).im / PI));
                }
            }
            out
        })
        .collect()
}

/// The output of a normal-state solver from what it found: the Green's
/// function `g` on the Matsubara axis and `ret` on the real frequencies
/// of the `input`, the `baths` of its modes and their `matrix_bath`, and
/// its `occupations`, asked for once the self-energies are found so that
/// the errors of the real axis and of the Dyson equation come before
/// theirs; the spectral function and the self-energy on the real axis and
/// the self-energy on the Matsubara axis complete it.
///
/// # Errors
/// Returns the errors of `real_axis`, of `hybridization`, of `dyson` and
/// of `occupations`.
pub(super) fn output(
    input: &ImpurityInput,
    baths: Vec<Option<Bath>>,
    matrix_bath: Option<MatrixBath>,
    g: Vec<Matrix>,
    ret: Vec<Matrix>,
    occupations: impl FnOnce() -> Result<Vec<f64>, Error>,
) -> Result<ImpurityOutput, Error> {
    let a_omega = spectral(&ret);
    let sigma_omega = real_axis(input, &baths, matrix_bath.as_ref(), &ret)?;
    let sigma = dyson(
        input,
        &hybridization(input, &baths, matrix_bath.as_ref())?,
        &g,
    )?;
    let occupations = occupations()?;
    Ok(ImpurityOutput {
        g_iw: g,
        sigma_iw: sigma,
        occupations,
        baths,
        matrix_bath,
        g_omega: ret,
        a_omega,
        sigma_omega,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Elem, Expr, constant};

    use crate::dense::eigh;
    use crate::grid::uniform_grid;

    use crate::basis::{Charge, Factor, FactorId, Space, Spin};

    use super::super::types::SolverMode;

    use super::super::spectrum::solve_impurity;

    /// The space of `count` spinless fermionic modes and their ids.
    fn modes(count: usize) -> (Space, Vec<FactorId>) {
        let space = Space::new(
            (0..count)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let ids = (0..count).map(FactorId::new).collect();
        (space, ids)
    }

    /// The hybridization function vanishing identically: `count`
    /// matrices of `orbitals x orbitals`.
    fn none(orbitals: usize, count: usize) -> Vec<Matrix> {
        vec![Matrix::zeros_shape(orbitals, orbitals); count]
    }

    /// `- v^2 exp(-eps tau) / (1 + exp(-beta eps))`, the hybridization
    /// function of a bath level on the imaginary time, in a stable
    /// form.
    fn imtime(eps: f64, v: f64, beta: f64, tau: f64) -> f64 {
        let (x, y) = (-eps * tau, -beta * eps);
        let fermi = if y > 0.0 {
            (x - y).exp() / (1.0 + (-y).exp())
        } else {
            x.exp() / (1.0 + y.exp())
        };
        -v * v * fermi
    }

    /// Whether two lists of matrices agree entry by entry.
    fn agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                f.nrows() == e.nrows()
                    && f.ncols() == e.ncols()
                    && (0..f.nrows()).all(|i| {
                        (0..f.ncols()).all(|j| (f.get(i, j) - e.get(i, j)).abs() < tolerance)
                    })
            })
    }

    /// The Fermi function.
    fn fermi(energy: f64, beta: f64) -> f64 {
        1.0 / (1.0 + (beta * energy).exp())
    }

    /// A non-interacting impurity has the Green's function
    /// `(i omega + mu - h - Delta)^{-1}` and its one-body Hamiltonian
    /// `h` as the self-energy: a single bath level on one mode, from the
    /// Matsubara axis and from the imaginary time, then two coupled
    /// modes with a bath level each.
    #[test]
    fn a_non_interacting_impurity_keeps_its_one_body_hamiltonian() {
        let (beta, n, mu) = (10.0, 128, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        // one mode coupled to the bath level `eps` by `v`: with
        // `beta eps = 4` the level is resolved on the imaginary time too
        let (eps, v) = (0.4, 0.5f64.sqrt());
        let (space, ids) = modes(1);
        let delta: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(v * v) / (z - Complex::from(eps)));
                matrix
            })
            .collect();
        let exact: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu)
                    - delta[k].get(0, 0);
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::ONE / z);
                matrix
            })
            .collect();
        let taus: Vec<f64> = (0..64).map(|j| beta * (j as f64 + 0.5) / 64.0).collect();
        let on_tau: Vec<Matrix> = taus
            .iter()
            .map(|&tau| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(imtime(eps, v, beta, tau)));
                matrix
            })
            .collect();
        let no_time: [Matrix; 0] = [];
        let no_taus: [f64; 0] = [];
        // the same bath level from the Matsubara axis and from the
        // imaginary time
        let from_axis = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &no_time,
            taus: &no_taus,
            grid: &grid,
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let from_time = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &on_tau,
            taus: &taus,
            grid: &grid,
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let mut output = None;
        for input in [&from_axis, &from_time] {
            let solved = solve_impurity(input).expect("solution");
            assert_eq!(solved.baths[0].as_ref().expect("a bath").energies.len(), 1);
            assert!(agree(&solved.g_iw, &exact, 1e-12));
            assert!(agree(&solved.sigma_iw, &none(1, n), 1e-12));
            output = Some(solved);
        }
        let output = output.expect("a solution");
        // the occupation of the bonding and antibonding levels of the
        // single-particle Hamiltonian `[[-mu, v], [v, eps]]`: the
        // chemical potential acts on the impurity mode only
        let mut single = Matrix::zeros_shape(2, 2);
        single.set(0, 0, Complex::from(-mu));
        single.set(1, 1, Complex::from(eps));
        single.set(0, 1, Complex::from(v));
        single.set(1, 0, Complex::from(v));
        let (levels, vectors) = eigh(&single).expect("eigh");
        let occupation: f64 = (0..2)
            .map(|a| vectors.get(0, a).abs_sqr() * fermi(levels[a], beta))
            .sum();
        assert!((output.occupations[0] - occupation).abs() < 1e-12);

        // two modes hopping into each other, a bath level on each
        let (eps1, eps2, t) = (-0.2, 0.4, 0.3);
        let (v1, v2) = (0.7f64.sqrt(), 0.4f64.sqrt());
        let (space, ids) = modes(2);
        let delta: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(2, 2);
                matrix.set(0, 0, Complex::from(v1 * v1) / (z - Complex::from(-1.0)));
                matrix.set(1, 1, Complex::from(v2 * v2) / (z - Complex::from(2.0)));
                matrix
            })
            .collect();
        let hop = Complex::from(t);
        let h_int = Expr::new(Complex::from(eps1), vec![Elem::Number(ids[0])])
            + Expr::new(Complex::from(eps2), vec![Elem::Number(ids[1])])
            + Expr::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])])
            + Expr::new(hop, vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])]);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &no_time,
            taus: &no_taus,
            grid: &grid,
            beta,
            mu,
            h_int,
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let output = solve_impurity(&input).expect("solution");
        assert_eq!(
            output
                .baths
                .iter()
                .map(|bath| bath.as_ref().expect("a bath").energies.len())
                .collect::<Vec<usize>>(),
            vec![1, 1]
        );
        // `(i omega + mu - h - Delta) G = 1` with `h = [[eps1, t], [t, eps2]]`
        let (g, sigma): (Vec<Matrix>, Vec<Matrix>) = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu);
                let (a, d) = (
                    z - Complex::from(eps1) - delta[k].get(0, 0),
                    z - Complex::from(eps2) - delta[k].get(1, 1),
                );
                let determinant = a * d - hop * hop;
                let mut green = Matrix::zeros_shape(2, 2);
                green.set(0, 0, d / determinant);
                green.set(1, 1, a / determinant);
                green.set(0, 1, hop / determinant);
                green.set(1, 0, hop / determinant);
                let mut self_energy = Matrix::zeros_shape(2, 2);
                self_energy.set(0, 0, Complex::from(eps1));
                self_energy.set(1, 1, Complex::from(eps2));
                self_energy.set(0, 1, hop);
                self_energy.set(1, 0, hop);
                (green, self_energy)
            })
            .unzip();
        assert!(agree(&output.g_iw, &g, 1e-12));
        assert!(agree(&output.sigma_iw, &sigma, 1e-12));
    }

    /// An off-diagonal hybridization is a star bath of Hermitian weights,
    /// discretized on the grid by `BathMethod::Grid` or given by
    /// `BathMethod::MatrixStar`: the Green's function of a non-interacting
    /// impurity is `(z + mu - h - Delta(z))^{-1}` and its self-energy
    /// `h`, the same for the two baths, with no chain in the output. The
    /// zero-temperature solver takes the bath given directly too. A
    /// fitted bath, imaginary-time data and a weight that is not
    /// positive semidefinite are rejected with an off-diagonal
    /// hybridization.
    #[test]
    fn an_off_diagonal_hybridization_is_a_star_bath() {
        let (beta, n, mu) = (10.0, 128, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        // two channels mixed by a rotation: the weights of the levels
        // are not diagonal in the basis of the modes
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let poles = [
            (-1.0, [0.5, 0.25]),
            (0.4, [0.125, 0.5]),
            (2.0, [0.25, 0.125]),
        ];
        let levels: Vec<(f64, Matrix)> = poles
            .iter()
            .map(|&(eps, w)| {
                let mut weight = Matrix::zeros_shape(2, 2);
                weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
                weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
                weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
                weight.set(1, 0, weight.get(0, 1));
                (eps, weight)
            })
            .collect();
        let star = |z: Complex| {
            let mut out = Matrix::zeros_shape(2, 2);
            for &(eps, ref weight) in &levels {
                for a in 0..2 {
                    for b in 0..2 {
                        out.set(
                            a,
                            b,
                            out.get(a, b) + weight.get(a, b) / (z - Complex::from(eps)),
                        );
                    }
                }
            }
            out
        };
        let delta: Vec<Matrix> = (0..n)
            .map(|k| star(Complex::new(0.0, iomega(beta, k as i64))))
            .collect();
        let (space, ids) = modes(2);
        let (eps1, eps2, t) = (-0.2, 0.4, 0.3);
        let hop = Complex::from(t);
        let h_int = Expr::new(Complex::from(eps1), vec![Elem::Number(ids[0])])
            + Expr::new(Complex::from(eps2), vec![Elem::Number(ids[1])])
            + Expr::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])])
            + Expr::new(hop, vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])]);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &grid,
            beta,
            mu,
            h_int: h_int.clone(),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let fitted = solve_impurity(&input).expect("solution");
        let bath = fitted.matrix_bath.as_ref().expect("a matrix bath");
        assert!(fitted.baths.is_empty());
        assert_eq!(bath.energies.len(), 3);
        assert!(bath.residual < 1e-8, "{}", bath.residual);
        // `(i omega + mu - h - Delta) G = 1`
        let (g, sigma): (Vec<Matrix>, Vec<Matrix>) = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu);
                let delta = delta[k].clone();
                let a = z - Complex::from(eps1) - delta.get(0, 0);
                let d = z - Complex::from(eps2) - delta.get(1, 1);
                let off = hop + delta.get(0, 1);
                let determinant = a * d - off * off;
                let mut green = Matrix::zeros_shape(2, 2);
                green.set(0, 0, d / determinant);
                green.set(1, 1, a / determinant);
                green.set(0, 1, off / determinant);
                green.set(1, 0, off / determinant);
                let mut self_energy = Matrix::zeros_shape(2, 2);
                self_energy.set(0, 0, Complex::from(eps1));
                self_energy.set(1, 1, Complex::from(eps2));
                self_energy.set(0, 1, hop);
                self_energy.set(1, 0, hop);
                (green, self_energy)
            })
            .unzip();
        assert!(agree(&fitted.g_iw, &g, 1e-9));
        assert!(agree(&fitted.sigma_iw, &sigma, 1e-9));
        // the levels given directly, without any data
        let given = ImpurityInput {
            bath: BathMethod::MatrixStar(&levels),
            delta_iw: &none(2, n),
            grid: &[],
            ..input.clone()
        };
        let direct = solve_impurity(&given).expect("solution");
        assert_eq!(
            direct.matrix_bath.as_ref().expect("a matrix bath").residual,
            0.0
        );
        assert!(agree(&direct.g_iw, &g, 1e-10));
        assert!(agree(&direct.sigma_iw, &sigma, 1e-10));
        assert!(
            (direct.occupations[0] - fitted.occupations[0]).abs() < 1e-12
                && (direct.occupations[1] - fitted.occupations[1]).abs() < 1e-12
        );
        // the zero temperature of one particle takes the bath too
        let ensemble = [Charge::NFermion(1)];
        let at_zero = |bath: BathMethod| {
            let input = ImpurityInput {
                bath,
                mode: SolverMode::GroundState,
                ensemble: &ensemble,
                ..input.clone()
            };
            solve_impurity(&input).expect("solution").g_iw
        };
        let from_data = at_zero(BathMethod::Grid);
        let from_star = at_zero(BathMethod::MatrixStar(&levels));
        assert!(agree(&from_star, &from_data, 1e-7));
        assert!(
            from_star
                .iter()
                .all(|matrix| matrix.raw().iter().all(|z| z.is_finite()))
        );
        // what is rejected
        let on_tau = delta.clone();
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let no_time: [Matrix; 0] = [];
        let no_taus: [f64; 0] = [];
        for (bath, delta_tau, taus) in [
            (
                BathMethod::Fitted(3),
                &no_time as &[Matrix],
                &no_taus as &[f64],
            ),
            (BathMethod::Grid, &on_tau as &[Matrix], &taus as &[f64]),
        ] {
            let input = ImpurityInput {
                bath,
                delta_tau,
                taus,
                ..input.clone()
            };
            assert!(
                matches!(solve_impurity(&input), Err(Error::InvalidInput(_))),
                "{:?}",
                solve_impurity(&input)
            );
        }
        let not_positive = Matrix::from_real(2, 2, &[-1.0, 0.0, 0.0, 0.0]);
        let input = ImpurityInput {
            bath: BathMethod::MatrixStar(&[(0.0, not_positive)]),
            delta_iw: &none(2, n),
            grid: &[],
            ..input.clone()
        };
        assert!(matches!(
            solve_impurity(&input),
            Err(Error::InvalidInput(_))
        ));
    }
}
