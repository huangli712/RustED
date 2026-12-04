//
// Project : RustED (风荷)
// File    : src/dmft/solver.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the finite-temperature full spectrum
//           mode, the Dyson equation and the occupations
//

use crate::basis::{BlockBasis, Charge, Factor, FactorId, Sector, Space, Spin};
use crate::complex::Complex;
use crate::dmft::Bath;
use crate::dmft::solver_t0::GroundState;
use crate::error::Error;
use crate::greens::LehmannOpts;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::{DiagOpts, ThermalState};

use crate::dmft::{fit_imtime, fit_matsubara};
use crate::greens::{iomega, lehmann_single};
use crate::ops::constant;
use crate::spectrum::diagonalize;

/// The mode of an impurity solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverMode {
    /// The finite-temperature full spectrum of the Hamiltonian of the
    /// impurity and of its bath.
    Spectrum,

    /// The zero temperature of the ensemble of the input, by Lanczos
    /// continued fractions from its ground state.
    GroundState,
}

/// An impurity solver.
pub trait ImpuritySolver {
    /// The solution of the impurity `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an input the solver cannot
    /// use, and the errors of the bath discretization and of the
    /// diagonalization.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error>;
}

/// The impurity problem: the hybridization function of the impurity
/// `modes`, the interaction and the thermodynamics.
#[derive(Clone)]
pub struct ImpurityInput<'a> {
    /// The space of the impurity: the factors of the `modes` and of the
    /// interaction.
    pub space: &'a Space,

    /// The impurity modes, the spin orbitals `a` of `Delta_ab` and of
    /// `G_ab`.
    pub modes: &'a [FactorId],

    /// `Delta_ab(i omega_n)`, one matrix per Matsubara index `n`, from
    /// `omega_0 = pi / beta` up.
    pub delta_iw: &'a [Matrix],

    /// `Delta_ab(tau_j)` on the imaginary-time points `taus`: when not
    /// empty, the bath is discretized from the imaginary time instead
    /// of the Matsubara axis. The kernel resolves bath levels within a
    /// few `1 / beta` of the chemical potential only; take the Matsubara
    /// axis for the others.
    pub delta_tau: &'a [Matrix],

    /// The imaginary-time points of `delta_tau`, strictly inside
    /// `(0, beta)`.
    pub taus: &'a [f64],

    /// The energy grid of the bath discretization.
    pub grid: &'a [f64],

    /// The inverse temperature.
    pub beta: f64,

    /// The chemical potential: `G_0^{-1} = i omega + mu - Delta`.
    pub mu: f64,

    /// The impurity Hamiltonian without the term `- mu N` and without
    /// the bath. Its one-body part ends up in the self-energy.
    pub h_int: Expr,

    /// The mode of the solver.
    pub mode: SolverMode,

    /// The charges of the ensemble whose ground state `SolverMode::GroundState`
    /// takes: empty is the whole space. The other modes ignore it.
    pub ensemble: &'a [Charge],
}

/// The solution of an impurity problem on the Matsubara axis.
#[derive(Clone, Debug)]
pub struct ImpurityOutput {
    /// `G_ab(i omega_n)`, one matrix per Matsubara index of the input.
    pub g_iw: Vec<Matrix>,

    /// The self-energy `Sigma_ab(i omega_n) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = i omega_n + mu - Delta`.
    pub sigma_iw: Vec<Matrix>,

    /// The occupations `<n_a>` of the impurity modes.
    pub occupations: Vec<f64>,

    /// The chain bath of every impurity mode, `None` where its
    /// hybridization vanishes.
    pub baths: Vec<Option<Bath>>,
}

/// The solver on the finite-temperature full spectrum: the bath of
/// every impurity mode is a chain discretized from the diagonal of the
/// hybridization function, the Hamiltonian of the impurity, of the
/// chains and of their couplings is diagonalized on its whole Fock
/// space, and the Green's function comes from the Lehmann
/// representation.
#[derive(Clone, Copy, Debug, Default)]
pub struct FullSpectrum;

impl ImpuritySolver for FullSpectrum {
    /// # Errors
    /// Returns the errors of `build`, of the diagonalization and of the
    /// Lehmann representation.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        let orbitals = input.modes.len();
        let (space, hamiltonian, baths) = build(input)?;
        let all = Sector::new(&space, &[])?;
        let diagonalized = diagonalize(
            &hamiltonian,
            &space,
            &[BlockBasis::Fock(all)],
            &DiagOpts::default(),
        )?;
        let state = ThermalState::new(diagonalized, input.beta)?;
        // `G_ab` for every pair of impurity modes, without pruning
        let channels: Vec<(FactorId, FactorId)> = input
            .modes
            .iter()
            .flat_map(|a| input.modes.iter().map(move |b| (*a, *b)))
            .collect();
        let opts = LehmannOpts {
            channels,
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts.clone())?;
        let count = input.delta_iw.len();
        let ns: Vec<i64> = (0..count).map(|n| n as i64).collect();
        let mut g = vec![Matrix::zeros_shape(orbitals, orbitals); count];
        for a in 0..orbitals {
            for b in 0..orbitals {
                for (n, &z) in lehmann
                    .term_list(a, b, &opts)?
                    .iomega(&ns)
                    .iter()
                    .enumerate()
                {
                    g[n].set(a, b, z);
                }
            }
        }
        let sigma = dyson(input, &g)?;
        let occupations = input
            .modes
            .iter()
            .map(|mode| state.n(*mode))
            .collect::<Result<Vec<f64>, Error>>()?;
        Ok(ImpurityOutput {
            g_iw: g,
            sigma_iw: sigma,
            occupations,
            baths,
        })
    }
}

/// Whether the input is complete and consistent.
fn check(input: &ImpurityInput) -> Result<(), Error> {
    let orbitals = input.modes.len();
    if !input.beta.is_finite() || input.beta <= 0.0 || !input.mu.is_finite() {
        return Err(Error::InvalidInput(
            "impurity solver: beta must be finite and positive, mu finite".to_owned(),
        ));
    }
    if orbitals == 0
        || (0..orbitals).any(|a| {
            input.modes[a].index() >= input.space.n_factors()
                || input.modes[..a].contains(&input.modes[a])
        })
    {
        return Err(Error::InvalidInput(
            "impurity solver: at least one mode, distinct and inside the space".to_owned(),
        ));
    }
    for &mode in input.modes {
        if !matches!(input.space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(
                "impurity solver: the impurity modes must be fermions".to_owned(),
            ));
        }
    }
    let shape = |matrix: &Matrix| matrix.nrows() == orbitals && matrix.ncols() == orbitals;
    if input.delta_iw.is_empty() || !input.delta_iw.iter().all(shape) {
        return Err(Error::InvalidInput(format!(
            "impurity solver: one {orbitals} x {orbitals} hybridization matrix per Matsubara index"
        )));
    }
    let finite = |matrix: &Matrix| {
        matrix
            .raw()
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    };
    if !input.delta_iw.iter().all(finite) || !input.delta_tau.iter().all(finite) {
        return Err(Error::InvalidInput(
            "impurity solver: the hybridization function must be finite".to_owned(),
        ));
    }
    // the bath of a mode is discretized from the diagonal of Delta: the
    // other entries have to vanish
    let largest = input
        .delta_iw
        .iter()
        .flat_map(|matrix| matrix.raw().iter())
        .fold(0.0f64, |high, z| high.max(z.abs()));
    let off_diagonal = input.delta_iw.iter().any(|matrix| {
        (0..orbitals).any(|a| {
            (0..orbitals)
                .filter(|b| *b != a)
                .any(|b| matrix.get(a, b).abs() > 1e-13 * (1.0 + largest))
        })
    });
    if off_diagonal {
        return Err(Error::InvalidInput(
            "impurity solver: an off-diagonal hybridization needs a block Lanczos bath, only the diagonal is discretized".to_owned(),
        ));
    }
    if (!input.delta_tau.is_empty() || !input.taus.is_empty())
        && (input.delta_tau.len() != input.taus.len()
            || !input.delta_tau.iter().all(shape)
            || input
                .taus
                .iter()
                .any(|&tau| !tau.is_finite() || !(tau > 0.0 && tau < input.beta)))
    {
        return Err(Error::InvalidInput(
            "impurity solver: one hybridization matrix per imaginary time, the times strictly inside (0, beta)".to_owned(),
        ));
    }
    Ok(())
}

/// The impurity with its bath: the space of the chains, the Hamiltonian
/// `h_int - mu N + bath` on it, and the chain of every impurity mode,
/// `None` where its hybridization vanishes. The factors of the impurity
/// keep their indices, the chains follow.
///
/// # Errors
/// Returns the errors of the input check, of the bath discretization and
/// of `Space::new`.
pub(super) fn build(input: &ImpurityInput) -> Result<(Space, Expr, Vec<Option<Bath>>), Error> {
    check(input)?;
    let mut factors: Vec<Factor> = (0..input.space.n_factors())
        .map(|k| *input.space.factor(FactorId::new(k)))
        .collect();
    let mut baths = Vec::with_capacity(input.modes.len());
    let mut bath = constant(Complex::ZERO);
    for (a, &mode) in input.modes.iter().enumerate() {
        let diagonal: Vec<Complex> = input.delta_iw.iter().map(|d| d.get(a, a)).collect();
        if diagonal.iter().all(|z| *z == Complex::ZERO) {
            baths.push(None);
            continue;
        }
        let chain = if input.delta_tau.is_empty() {
            fit_matsubara(input.beta, &diagonal, input.grid)?
        } else {
            let values: Vec<f64> = input
                .delta_tau
                .iter()
                .map(|matrix| matrix.get(a, a).re)
                .collect();
            fit_imtime(input.beta, input.taus, &values, input.grid)?
        };
        let first = factors.len();
        // the chain carries the spin of the impurity mode it couples to,
        // so that the spin-resolved charges keep their meaning
        let spin = match *input.space.factor(mode) {
            Factor::Fermion { spin, .. } => spin,
            _ => Spin::Up,
        };
        for k in 0..chain.energies.len() {
            factors.push(Factor::Fermion {
                site: first + k,
                orbital: 0,
                spin,
            });
        }
        // the chain of the bath, its first site coupled to the impurity
        // mode by the square root of the weight
        for (k, &eps) in chain.energies.iter().enumerate() {
            let site = FactorId::new(first + k);
            bath = bath + Expr::new(Complex::from(eps), vec![Elem::Number(site)]);
            let (previous, coupling) = if k == 0 {
                (mode, chain.weight.sqrt())
            } else {
                (FactorId::new(first + k - 1), chain.hoppings[k - 1])
            };
            let coupling = Complex::from(coupling);
            bath =
                bath + Expr::new(
                    coupling,
                    vec![Elem::Create(previous), Elem::Annihilate(site)],
                ) + Expr::new(
                    coupling,
                    vec![Elem::Create(site), Elem::Annihilate(previous)],
                );
        }
        baths.push(Some(chain));
    }
    let space = Space::new(factors)?;
    let mut hamiltonian = input.h_int.clone() + bath;
    for &mode in input.modes {
        hamiltonian = hamiltonian + Expr::new(Complex::from(-input.mu), vec![Elem::Number(mode)]);
    }
    Ok((space, hamiltonian, baths))
}

/// The inverse of the square matrix `a` by the Gauss-Jordan elimination
/// with partial pivoting.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular matrix.
fn invert(a: &Matrix) -> Result<Matrix, Error> {
    let size = a.nrows();
    let mut work = a.clone();
    let mut inverse = Matrix::identity(size);
    for col in 0..size {
        let pivot = (col..size)
            .max_by(|&x, &y| work.get(x, col).abs().total_cmp(&work.get(y, col).abs()))
            .expect("a column");
        let lead = work.get(pivot, col);
        if lead.abs() <= 1e-300 {
            return Err(Error::InvalidInput(format!(
                "impurity solver: the Green's function is singular in column {col}"
            )));
        }
        for k in 0..size {
            if pivot != col {
                let (row, other) = (work.get(pivot, k), work.get(col, k));
                work.set(pivot, k, other);
                work.set(col, k, row);
                let (row, other) = (inverse.get(pivot, k), inverse.get(col, k));
                inverse.set(pivot, k, other);
                inverse.set(col, k, row);
            }
            inverse.set(col, k, inverse.get(col, k) / lead);
            work.set(col, k, work.get(col, k) / lead);
        }
        for r in 0..size {
            if r != col {
                let factor = work.get(r, col);
                if factor != Complex::ZERO {
                    for k in 0..size {
                        work.set(r, k, work.get(r, k) - factor * work.get(col, k));
                        inverse.set(r, k, inverse.get(r, k) - factor * inverse.get(col, k));
                    }
                }
            }
        }
    }
    Ok(inverse)
}

/// The self-energy `Sigma = G_0^{-1} - G^{-1}` of the Green's function
/// `g`, one matrix per Matsubara index of the input, with
/// `G_0^{-1} = i omega_n + mu - Delta`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Green's function.
pub(super) fn dyson(input: &ImpurityInput, g: &[Matrix]) -> Result<Vec<Matrix>, Error> {
    let orbitals = input.modes.len();
    let mut sigma = Vec::with_capacity(g.len());
    for (n, (delta, green)) in input.delta_iw.iter().zip(g).enumerate() {
        let mut g0 = Matrix::zeros_shape(orbitals, orbitals);
        for a in 0..orbitals {
            for b in 0..orbitals {
                let diagonal = if a == b {
                    Complex::new(0.0, iomega(input.beta, n as i64)) + Complex::from(input.mu)
                } else {
                    Complex::ZERO
                };
                g0.set(a, b, diagonal - delta.get(a, b));
            }
        }
        let inverse = invert(green)?;
        for a in 0..orbitals {
            for b in 0..orbitals {
                g0.set(a, b, g0.get(a, b) - inverse.get(a, b));
            }
        }
        sigma.push(g0);
    }
    Ok(sigma)
}

/// The solver of the `mode` of the `input`.
///
/// # Errors
/// Returns the errors of the solver.
pub fn solve_impurity(input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
    match input.mode {
        SolverMode::Spectrum => FullSpectrum.solve(input),
        SolverMode::GroundState => GroundState::default().solve(input),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dmft::uniform_grid;
    use crate::linalg::eigh;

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

    /// The space of one Hubbard site, the modes `(up, down)`, and their
    /// ids.
    fn atom() -> (Space, Vec<FactorId>) {
        let space = Space::new(vec![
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
        ])
        .expect("space");
        (space, vec![FactorId::new(0), FactorId::new(1)])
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

    /// The half-filled Hubbard atom has the atomic self-energy
    /// `Sigma(i omega) = U / 2 + U^2 / (4 i omega)`, the occupation
    /// `1 / 2` and no bath.
    #[test]
    fn the_half_filled_atom_has_the_atomic_self_energy() {
        let (u, beta, n) = (1.7, 12.0, 128);
        let (space, ids) = atom();
        let h_int = Expr::new(
            Complex::from(u),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        );
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &none(2, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: u / 2.0,
            h_int,
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let output = solve_impurity(&input).expect("solution");
        assert!(output.baths.iter().all(Option::is_none));
        for a in 0..2 {
            assert!((output.occupations[a] - 0.5).abs() < 1e-12);
        }
        let exact: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(2, 2);
                for a in 0..2 {
                    matrix.set(
                        a,
                        a,
                        Complex::from(u / 2.0) + Complex::from(u * u / 4.0) / z,
                    );
                }
                matrix
            })
            .collect();
        assert!(
            agree(&output.sigma_iw, &exact, 1e-12),
            "{:?}",
            output.sigma_iw[0]
        );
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

    /// An off-diagonal hybridization, a wrong matrix shape, no data, a
    /// duplicated mode, a non-fermionic mode and inconsistent
    /// imaginary-time data are rejected.
    #[test]
    fn invalid_inputs_are_rejected() {
        let (beta, n, mu) = (10.0, 32, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let (space, ids) = modes(2);
        let mut off_diagonal = none(2, n);
        off_diagonal[0].set(0, 1, Complex::ONE);
        let wrong_shapes = vec![Matrix::zeros_shape(1, 1); n];
        let two = none(2, n);
        let one = none(1, n);
        let empty: [Matrix; 0] = [];
        let no_taus: [f64; 0] = [];
        let mut on_tau = none(2, 4);
        on_tau[1].set(0, 0, Complex::ONE);
        let duplicated = [ids[0], ids[0]];
        let single = [FactorId::new(0)];
        let bad_taus = [0.0, beta, 1.0, 2.0];
        /// One input: the modes, the hybridization function on the
        /// Matsubara axis and on the imaginary time, and the times.
        type Case<'a> = (&'a [FactorId], &'a [Matrix], &'a [Matrix], &'a [f64]);
        let cases: [Case; 5] = [
            (&ids, &off_diagonal, &empty, &no_taus),
            (&ids, &wrong_shapes, &empty, &no_taus),
            (&ids, &empty, &empty, &no_taus),
            (&duplicated, &two, &empty, &no_taus),
            (&single, &one, &on_tau, &bad_taus),
        ];
        for (modes, delta_iw, delta_tau, taus) in cases {
            let input = ImpurityInput {
                space: &space,
                modes,
                delta_iw,
                delta_tau,
                taus,
                grid: &grid,
                beta,
                mu,
                h_int: constant(Complex::ZERO),
                mode: SolverMode::Spectrum,
                ensemble: &[],
            };
            assert!(matches!(
                solve_impurity(&input),
                Err(Error::InvalidInput(_))
            ));
        }
        let spin = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let input = ImpurityInput {
            space: &spin,
            modes: &single,
            delta_iw: &one,
            delta_tau: &empty,
            taus: &no_taus,
            grid: &grid,
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        assert!(matches!(
            solve_impurity(&input),
            Err(Error::InvalidInput(_))
        ));
    }
}
