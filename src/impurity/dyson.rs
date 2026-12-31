//
// Project : RustED (风荷)
// File    : src/impurity/dyson.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity self-energy on the Matsubara and real axes
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::iomega;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::impurity::bath::ImpurityBath;
use crate::impurity::input::ImpurityInput;

/// The self-energy `Sigma = G_0^{-1} - G^{-1}` of the Green's function
/// `green` at `z`, with `G_0^{-1} = z + mu - Delta`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Green's function.
fn self_energy(z: Complex, mu: f64, delta: &DenseMat, green: &DenseMat) -> Result<DenseMat, Error> {
    let orbitals = green.nrows();
    let mut g0 = DenseMat::zeros_shape(orbitals, orbitals);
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
    delta: &[DenseMat],
    g: &[DenseMat],
) -> Result<Vec<DenseMat>, Error> {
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
/// Returns the errors of the bath evaluation and of the self-energy.
pub(super) fn real_axis_self_energy(
    input: &ImpurityInput,
    bath: &ImpurityBath,
    ret: &[DenseMat],
) -> Result<Vec<DenseMat>, Error> {
    ret.iter()
        .enumerate()
        .map(|(k, green)| {
            let z = Complex::new(input.omega[k], input.eta);
            self_energy(z, input.mu, &bath.delta(z)?, green)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::linspace;

    use crate::hilbert::Charge;
    use crate::impurity::{BathMethod, SolverMode};
    use crate::operators::{Elem, Expr};

    use crate::dense::eigh;
    use crate::impurity::solve_impurity;
    use crate::operators::constant;
    use crate::testing::{matrix_lists_close, modes, zero_hybridization};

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
        let grid = linspace(-4.0, 4.0, 41);
        // one mode coupled to the bath level `eps` by `v`: with
        // `beta eps = 4` the level is resolved on the imaginary time too
        let (eps, v) = (0.4, 0.5f64.sqrt());
        let (space, ids) = modes(1);
        let delta: Vec<DenseMat> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = DenseMat::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(v * v) / (z - Complex::from(eps)));
                matrix
            })
            .collect();
        let exact: Vec<DenseMat> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu)
                    - delta[k].get(0, 0);
                let mut matrix = DenseMat::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::ONE / z);
                matrix
            })
            .collect();
        let taus: Vec<f64> = (0..64).map(|j| beta * (j as f64 + 0.5) / 64.0).collect();
        let on_tau: Vec<DenseMat> = taus
            .iter()
            .map(|&tau| {
                let mut matrix = DenseMat::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(imtime(eps, v, beta, tau)));
                matrix
            })
            .collect();
        let no_time: [DenseMat; 0] = [];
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
            ensemble: &[],
        };
        let mut output = None;
        for input in [&from_axis, &from_time] {
            let solved = solve_impurity(input, SolverMode::FullSpectrum).expect("solution");
            let ImpurityBath::Chains(chains) = &solved.bath else {
                panic!("expected chains")
            };
            assert_eq!(chains[0].as_ref().expect("a bath").energies.len(), 1);
            assert!(matrix_lists_close(&solved.g_iw, &exact, 1e-12));
            assert!(matrix_lists_close(
                &solved.sigma_iw,
                &zero_hybridization(1, n),
                1e-12
            ));
            output = Some(solved);
        }
        let output = output.expect("a solution");
        // the occupation of the bonding and antibonding levels of the
        // single-particle Hamiltonian `[[-mu, v], [v, eps]]`: the
        // chemical potential acts on the impurity mode only
        let mut single = DenseMat::zeros_shape(2, 2);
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
        let delta: Vec<DenseMat> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = DenseMat::zeros_shape(2, 2);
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
            ensemble: &[],
        };
        let output = solve_impurity(&input, SolverMode::FullSpectrum).expect("solution");
        let ImpurityBath::Chains(chains) = &output.bath else {
            panic!("expected chains")
        };
        assert_eq!(
            chains
                .iter()
                .map(|bath| bath.as_ref().expect("a bath").energies.len())
                .collect::<Vec<usize>>(),
            vec![1, 1]
        );
        // `(i omega + mu - h - Delta) G = 1` with `h = [[eps1, t], [t, eps2]]`
        let (g, sigma): (Vec<DenseMat>, Vec<DenseMat>) = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu);
                let (a, d) = (
                    z - Complex::from(eps1) - delta[k].get(0, 0),
                    z - Complex::from(eps2) - delta[k].get(1, 1),
                );
                let determinant = a * d - hop * hop;
                let mut green = DenseMat::zeros_shape(2, 2);
                green.set(0, 0, d / determinant);
                green.set(1, 1, a / determinant);
                green.set(0, 1, hop / determinant);
                green.set(1, 0, hop / determinant);
                let mut self_energy = DenseMat::zeros_shape(2, 2);
                self_energy.set(0, 0, Complex::from(eps1));
                self_energy.set(1, 1, Complex::from(eps2));
                self_energy.set(0, 1, hop);
                self_energy.set(1, 0, hop);
                (green, self_energy)
            })
            .unzip();
        assert!(matrix_lists_close(&output.g_iw, &g, 1e-12));
        assert!(matrix_lists_close(&output.sigma_iw, &sigma, 1e-12));
    }

    /// An off-diagonal hybridization is a star bath of Hermitian weights,
    /// discretized on the grid by `BathMethod::Grid` or given by
    /// `BathMethod::MatrixStar`: the Green's function of a non-interacting
    /// impurity is `(z + mu - h - Delta(z))^{-1}` and its self-energy
    /// `h`, the same for the two baths, with no chain in the output. The
    /// zero-temperature solver takes the bath given directly too.
    /// Imaginary-time data and a weight that is not positive semidefinite
    /// are refused with an off-diagonal hybridization.
    #[test]
    fn an_off_diagonal_hybridization_is_a_star_bath() {
        let (beta, n, mu) = (10.0, 128, 0.3);
        let grid = linspace(-4.0, 4.0, 41);
        // two channels mixed by a rotation: the weights of the levels
        // are not diagonal in the basis of the modes
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let poles = [
            (-1.0, [0.5, 0.25]),
            (0.4, [0.125, 0.5]),
            (2.0, [0.25, 0.125]),
        ];
        let levels: Vec<(f64, DenseMat)> = poles
            .iter()
            .map(|&(eps, w)| {
                let mut weight = DenseMat::zeros_shape(2, 2);
                weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
                weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
                weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
                weight.set(1, 0, weight.get(0, 1));
                (eps, weight)
            })
            .collect();
        let star = |z: Complex| {
            let mut out = DenseMat::zeros_shape(2, 2);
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
        let delta: Vec<DenseMat> = (0..n)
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
            ensemble: &[],
        };
        let fitted = solve_impurity(&input, SolverMode::FullSpectrum).expect("solution");
        let ImpurityBath::MatrixStar(bath) = &fitted.bath else {
            panic!("expected a matrix bath without chains")
        };
        assert_eq!(bath.energies.len(), 3);
        assert!(bath.residual < 1e-8, "{}", bath.residual);
        // `(i omega + mu - h - Delta) G = 1`
        let (g, sigma): (Vec<DenseMat>, Vec<DenseMat>) = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64)) + Complex::from(mu);
                let delta = delta[k].clone();
                let a = z - Complex::from(eps1) - delta.get(0, 0);
                let d = z - Complex::from(eps2) - delta.get(1, 1);
                let off = hop + delta.get(0, 1);
                let determinant = a * d - off * off;
                let mut green = DenseMat::zeros_shape(2, 2);
                green.set(0, 0, d / determinant);
                green.set(1, 1, a / determinant);
                green.set(0, 1, off / determinant);
                green.set(1, 0, off / determinant);
                let mut self_energy = DenseMat::zeros_shape(2, 2);
                self_energy.set(0, 0, Complex::from(eps1));
                self_energy.set(1, 1, Complex::from(eps2));
                self_energy.set(0, 1, hop);
                self_energy.set(1, 0, hop);
                (green, self_energy)
            })
            .unzip();
        assert!(matrix_lists_close(&fitted.g_iw, &g, 1e-9));
        assert!(matrix_lists_close(&fitted.sigma_iw, &sigma, 1e-9));
        // the levels given directly, without any data
        let given = ImpurityInput {
            bath: BathMethod::MatrixStar(&levels),
            delta_iw: &zero_hybridization(2, n),
            grid: &[],
            ..input.clone()
        };
        let direct = solve_impurity(&given, SolverMode::FullSpectrum).expect("solution");
        let ImpurityBath::MatrixStar(bath) = &direct.bath else {
            panic!("expected a matrix bath")
        };
        assert_eq!(bath.residual, 0.0);
        assert!(matrix_lists_close(&direct.g_iw, &g, 1e-10));
        assert!(matrix_lists_close(&direct.sigma_iw, &sigma, 1e-10));
        assert!(
            (direct.occupations[0] - fitted.occupations[0]).abs() < 1e-12
                && (direct.occupations[1] - fitted.occupations[1]).abs() < 1e-12
        );
        // the zero temperature of one particle takes the bath too
        let ensemble = [Charge::NFermion(1)];
        let at_zero = |bath: BathMethod| {
            let input = ImpurityInput {
                bath,
                ensemble: &ensemble,
                ..input.clone()
            };
            solve_impurity(&input, SolverMode::GroundState)
                .expect("solution")
                .g_iw
        };
        let from_data = at_zero(BathMethod::Grid);
        let from_star = at_zero(BathMethod::MatrixStar(&levels));
        assert!(matrix_lists_close(&from_star, &from_data, 1e-7));
        assert!(
            from_star
                .iter()
                .all(|matrix| matrix.as_slice().iter().all(|z| z.is_finite()))
        );
        // what is refused: imaginary-time data with an off-diagonal
        // hybridization
        let on_tau = delta.clone();
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let input = ImpurityInput {
            bath: BathMethod::Grid,
            delta_tau: &on_tau,
            taus: &taus,
            ..input.clone()
        };
        assert!(
            matches!(
                solve_impurity(&input, SolverMode::FullSpectrum),
                Err(Error::InvalidInput(_))
            ),
            "{:?}",
            solve_impurity(&input, SolverMode::FullSpectrum)
        );
        let not_positive = DenseMat::from_real(2, 2, &[-1.0, 0.0, 0.0, 0.0]);
        let input = ImpurityInput {
            bath: BathMethod::MatrixStar(&[(0.0, not_positive)]),
            delta_iw: &zero_hybridization(2, n),
            grid: &[],
            ..input.clone()
        };
        assert!(matches!(
            solve_impurity(&input, SolverMode::FullSpectrum),
            Err(Error::InvalidInput(_))
        ));
    }
}
