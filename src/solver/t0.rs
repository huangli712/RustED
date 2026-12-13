//
// Project : RustED (风荷)
// File    : src/solver/t0.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the zero-temperature impurity solver: the spectral measures
//           of the ground state by Lanczos continued fractions
//

use fir::complex::Complex;

use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::dense::Matrix;
use crate::error::Error;
use crate::iterative::{Csr, LanczosOpts};
use crate::ops::{Elem, Expr};
use crate::solver::{ImpurityInput, ImpurityOutput, ImpuritySolver};

use crate::greens::iomega;
use crate::iterative::lanczos;
use crate::iterative::orthogonalize;
use crate::ops::apply_elem;
use crate::solver::dyson::{dyson, hybridization, real_axis, spectral};
use crate::solver::spectrum::build;

/// The Ritz residual asked of the ground state.
const GROUND_TOL: f64 = 1e-12;

/// The Lanczos basis and the Jacobi matrix of a continued fraction.
type Krylov = (Vec<Vec<Complex>>, Vec<f64>, Vec<f64>);

/// The zero-temperature solver by Lanczos continued fractions: the
/// ground level of the ensemble of the input, its states at an equal
/// weight when it is degenerate, and from them the
/// particle-adding and the particle-removing spectral measures of every
/// impurity mode, evaluated on the Matsubara axis of the input.
#[derive(Clone, Copy, Debug)]
pub struct GroundState {
    /// Maximal Krylov dimension of a continued fraction.
    pub steps: usize,

    /// Maximal Krylov dimension of the searches for the ground state.
    pub search: usize,

    /// Relative distance below which two levels count as one degenerate
    /// ground level.
    pub degeneracy: f64,
}

impl GroundState {
    /// The default settings: `400` steps and search iterations, a
    /// degeneracy of `1e-9`.
    pub fn new() -> GroundState {
        GroundState {
            steps: 400,
            search: 400,
            degeneracy: 1e-9,
        }
    }
}

impl Default for GroundState {
    /// The default settings.
    fn default() -> GroundState {
        GroundState::new()
    }
}

impl ImpuritySolver for GroundState {
    /// # Errors
    /// Returns `Error::InvalidInput` for settings that are not
    /// positive and an ensemble without a state or not conserved by the
    /// Hamiltonian, and the errors of `build`, of `lanczos` and of the
    /// Dyson equation.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        if self.steps == 0
            || self.search == 0
            || !self.degeneracy.is_finite()
            || self.degeneracy <= 0.0
        {
            return Err(Error::InvalidInput(
                "GroundState: positive steps, search and degeneracy".to_owned(),
            ));
        }
        let (space, hamiltonian, baths, matrix_bath) = build(input)?;
        let ensemble = Sector::new(&space, input.ensemble)?;
        if ensemble.is_empty() {
            return Err(Error::InvalidInput(
                "GroundState: the ensemble has no state".to_owned(),
            ));
        }
        let (energy, states) = ground_level(
            &csr(&space, &hamiltonian, &ensemble)?,
            self.search,
            self.degeneracy,
        )?;
        let orbitals = input.modes.len();
        let count = input.delta_iw.len();
        let mut occupations = vec![0.0; orbitals];
        let mut g = vec![Matrix::zeros_shape(orbitals, orbitals); count];
        let mut ret = vec![Matrix::zeros_shape(orbitals, orbitals); input.omega.len()];
        // the points of the two axes, `z` and the axis with the index of
        // its matrix
        let points: Vec<(Complex, usize, usize)> = (0..count)
            .map(|n| (Complex::new(0.0, iomega(input.beta, n as i64)), 0, n))
            .chain(
                input
                    .omega
                    .iter()
                    .enumerate()
                    .map(|(k, &omega)| (Complex::new(omega, input.eta), 1, k)),
            )
            .collect();
        for ground in &states {
            for (col, &state) in ensemble.states().iter().enumerate() {
                for (a, &mode) in input.modes.iter().enumerate() {
                    if let Some((_, amplitude)) = apply_elem(&space, state, Elem::Number(mode)) {
                        occupations[a] += ground[col].abs_sqr() * amplitude.re;
                    }
                }
            }
            // the sparse Hamiltonians of the neighbouring ensembles
            let mut blocks: Vec<(Vec<Charge>, Csr)> = Vec::new();
            for (b, &mode_b) in input.modes.iter().enumerate() {
                let spin_b = spin(&space, mode_b)?;
                for add in [true, false] {
                    let Some(charges) = neighbour(input.ensemble, spin_b, add) else {
                        continue;
                    };
                    let sector = Sector::new(&space, &charges)?;
                    if sector.is_empty() {
                        continue;
                    }
                    let start = seed(&space, mode_b, add, &ensemble, &sector, ground);
                    let norm = start.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
                    if norm == 0.0 {
                        continue;
                    }
                    let start: Vec<Complex> = start.iter().map(|z| z.scale(1.0 / norm)).collect();
                    if !blocks.iter().any(|(found, _)| *found == charges) {
                        blocks.push((charges.clone(), csr(&space, &hamiltonian, &sector)?));
                    }
                    let matrix = &blocks
                        .iter()
                        .find(|(found, _)| *found == charges)
                        .expect("the block")
                        .1;
                    let (basis, diagonal, off) = krylov(|x| matrix.matvec(x), &start, self.steps)?;
                    // the projections of the seeds of the modes onto the
                    // basis: a mode whose image lies outside the neighbouring
                    // ensemble, as a mode of the other spin in a spin-resolved
                    // ensemble, has no element
                    let mut projections: Vec<(usize, Vec<Complex>)> = Vec::new();
                    for (a, &mode_a) in input.modes.iter().enumerate() {
                        let seed_a = seed(&space, mode_a, add, &ensemble, &sector, ground);
                        if seed_a.iter().all(|z| *z == Complex::ZERO) {
                            continue;
                        }
                        projections.push((
                            a,
                            basis
                                .iter()
                                .map(|vector| {
                                    vector.iter().zip(&seed_a).map(|(v, s)| v.conj() * *s).sum()
                                })
                                .collect(),
                        ));
                    }
                    for &(z, axis, k) in &points {
                        // adding: `(z + E_0 - H)^{-1}`; removing:
                        // `-(E_0 - z - H)^{-1}`, a symmetric resolvent
                        let (zeta, sign) = if add {
                            (z + Complex::from(energy), 1.0)
                        } else {
                            (Complex::from(energy) - z, -1.0)
                        };
                        let y = column(&diagonal, &off, zeta);
                        for &(a, ref projection) in &projections {
                            let mut value = Complex::ZERO;
                            for (p, &y_k) in projection.iter().zip(&y) {
                                value += if add { p.conj() * y_k } else { *p * y_k };
                            }
                            let matrix = if axis == 0 { &mut g[k] } else { &mut ret[k] };
                            let updated = matrix.get(a, b) + value.scale(sign * norm);
                            matrix.set(a, b, updated);
                        }
                    }
                }
            }
        }
        if states.len() > 1 {
            // the level is taken with its states at an equal weight
            let share = Complex::from(1.0 / states.len() as f64);
            for value in occupations.iter_mut() {
                *value *= share.re;
            }
            for matrix in g.iter_mut().chain(ret.iter_mut()) {
                *matrix = matrix.scale(share);
            }
        }
        let a_omega = spectral(&ret);
        let sigma_omega = real_axis(input, &baths, matrix_bath.as_ref(), &ret)?;
        let sigma = dyson(
            input,
            &hybridization(input, &baths, matrix_bath.as_ref())?,
            &g,
        )?;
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
}

/// The charges of the ensemble next to `ensemble` for a fermion of
/// `spin` added or removed: the particle numbers move, the other
/// charges stay. `None` without a state to remove to. Without a
/// particle number the ensemble is the whole space, and so are its
/// neighbours.
fn neighbour(ensemble: &[Charge], spin: Spin, add: bool) -> Option<Vec<Charge>> {
    let counted = ensemble.iter().any(|charge| {
        matches!(
            charge,
            Charge::NFermion(_) | Charge::NUp(_) | Charge::NDown(_)
        )
    });
    if !counted {
        return Some(Vec::new());
    }
    let shift = |n: usize| -> Option<usize> {
        if add {
            n.checked_add(1)
        } else {
            n.checked_sub(1)
        }
    };
    let up = spin == Spin::Up;
    let mut out = Vec::with_capacity(ensemble.len());
    for charge in ensemble {
        out.push(match charge {
            Charge::NFermion(n) => Charge::NFermion(shift(*n)?),
            Charge::NUp(n) if up => Charge::NUp(shift(*n)?),
            Charge::NDown(n) if !up => Charge::NDown(shift(*n)?),
            Charge::Sz(s) => Charge::Sz(s + if up == add { 1 } else { -1 }),
            other => other.clone(),
        });
    }
    Some(out)
}

/// The sparse Hamiltonian on the `sector`.
///
/// # Errors
/// Returns `Error::InvalidInput` when a term leaves the sector: the
/// sector is not conserved.
fn csr(space: &Space, hamiltonian: &Expr, sector: &Sector) -> Result<Csr, Error> {
    let len = sector.len();
    hamiltonian
        .transitions(space, sector, sector, 0.0)
        .and_then(|table| table.to_csr(len, len))
        .map_err(|error| match error {
            Error::InvalidInput(message) => Error::InvalidInput(format!(
                "GroundState: the ensemble is not conserved by the Hamiltonian: {message}"
            )),
            other => other,
        })
}

/// The ground level of the Hermitian `h`: its energy and an orthonormal
/// basis of its states. The lowest Ritz pair `lanczos` finds from its
/// pseudo-random start vector is the first state; every partner of the
/// level comes from a search from a generic vector orthogonal to the
/// states found so far, as long as a search returns the same level.
///
/// # Errors
/// Returns the errors of `lanczos`.
fn ground_level(
    h: &Csr,
    search: usize,
    degeneracy: f64,
) -> Result<(f64, Vec<Vec<Complex>>), Error> {
    let dim = h.nrows();
    let matvec = |x: &[Complex]| h.matvec(x);
    let first = lanczos(
        dim,
        matvec,
        &LanczosOpts {
            max_iter: search,
            tol: GROUND_TOL,
            ..LanczosOpts::default()
        },
    )?;
    let (energy, state) = (first.eigenvalues()[0], first.eigenvector(0));
    let mut states = vec![state.to_vec()];
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut noise = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Complex::new(
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
            ((seed >> 24) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
        )
    };
    while states.len() < dim {
        // a generic start, orthogonal to the states of the level
        let mut start: Vec<Complex> = (0..dim).map(|_| noise()).collect();
        let norm = orthogonalize(&mut start, &states);
        if norm <= 1e-8 {
            return Err(Error::NotConverged {
                iterations: states.len(),
                residual: norm,
            });
        }
        for s in start.iter_mut() {
            *s = s.scale(norm.recip());
        }
        let next = lanczos(
            dim,
            matvec,
            &LanczosOpts {
                max_iter: search,
                tol: 1e-10,
                start: Some(start),
                ..LanczosOpts::default()
            },
        )?;
        if (next.eigenvalues()[0] - energy).abs() > degeneracy * (1.0 + energy.abs()) {
            break;
        }
        // the partner found, orthogonal to the states of the level: a
        // search that fell back onto one of them gives none
        let mut partner = next.eigenvector(0).to_vec();
        let shared = states
            .iter()
            .map(|state| {
                state
                    .iter()
                    .zip(&partner)
                    .map(|(v, p)| v.conj() * *p)
                    .sum::<Complex>()
            })
            .map(|overlap| overlap.abs_sqr())
            .fold(0.0, f64::max);
        if shared >= 0.5 {
            break;
        }
        let norm = orthogonalize(&mut partner, &states);
        for p in partner.iter_mut() {
            *p = p.scale(norm.recip());
        }
        states.push(partner);
    }
    Ok((energy, states))
}

/// `c^dag_a |0>` or `c_a |0>`: the image of the ground `state` on the
/// sector `from` under the impurity `mode`, on the sector `to`.
pub(super) fn seed(
    space: &Space,
    mode: FactorId,
    add: bool,
    from: &Sector,
    to: &Sector,
    state: &[Complex],
) -> Vec<Complex> {
    let elem = if add {
        Elem::Create(mode)
    } else {
        Elem::Annihilate(mode)
    };
    let mut out = vec![Complex::ZERO; to.len()];
    for (col, &source) in from.states().iter().enumerate() {
        if state[col] == Complex::ZERO {
            continue;
        }
        let image = apply_elem(space, source, elem)
            .and_then(|(target, amplitude)| to.position(target).map(|row| (row, amplitude)));
        if let Some((row, amplitude)) = image {
            out[row] += state[col] * amplitude;
        }
    }
    out
}

/// The Lanczos basis and the Jacobi matrix of the Hermitian `matvec`
/// started from the unit vector `start`: the recursion is
/// reorthogonalized against the whole basis, with the Daniel-Golub-Kahan
/// correction, and ends when the Krylov space is exhausted or holds
/// `steps` vectors.
///
/// # Errors
/// Returns the errors of `matvec`.
fn krylov<F>(matvec: F, start: &[Complex], steps: usize) -> Result<Krylov, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    let dim = start.len();
    let mut basis: Vec<Vec<Complex>> = Vec::new();
    let (mut diagonal, mut off) = (Vec::new(), Vec::new());
    let mut current = start.to_vec();
    let mut previous = vec![Complex::ZERO; dim];
    let mut scale = 0.0f64;
    loop {
        basis.push(current.clone());
        let mut next = matvec(&current)?;
        let beta = off.last().copied().unwrap_or(0.0);
        let alpha: Complex = current.iter().zip(&next).map(|(v, w)| v.conj() * *w).sum();
        diagonal.push(alpha.re);
        for k in 0..dim {
            next[k] -= alpha * current[k] + Complex::from(beta) * previous[k];
        }
        let beta = orthogonalize(&mut next, &basis);
        scale = scale.max(beta);
        if beta <= 1e-13 * scale || basis.len() == steps || basis.len() == dim {
            break;
        }
        off.push(beta);
        previous = current;
        current = next.into_iter().map(|z| z.scale(1.0 / beta)).collect();
    }
    Ok((basis, diagonal, off))
}

/// `y = (zeta I - T)^{-1} e_1` for the Jacobi matrix `(diagonal, off)`
/// and a `zeta` off the real axis.
fn column(diagonal: &[f64], off: &[f64], zeta: Complex) -> Vec<Complex> {
    let size = diagonal.len();
    let mut pivots = Vec::with_capacity(size);
    let mut values = Vec::with_capacity(size);
    for k in 0..size {
        let coupling = Complex::from(if k == 0 { 0.0 } else { off[k - 1] });
        let mut pivot = zeta - Complex::from(diagonal[k]);
        if k > 0 {
            pivot -= coupling * coupling / pivots[k - 1];
        }
        pivots.push(pivot);
        values.push(if k == 0 {
            Complex::ONE / pivot
        } else {
            coupling * values[k - 1] / pivot
        });
    }
    let mut y = vec![Complex::ZERO; size];
    y[size - 1] = values[size - 1];
    for k in (0..size - 1).rev() {
        y[k] = values[k] + Complex::from(off[k]) * y[k + 1] / pivots[k];
    }
    y
}

/// The spin projection of the fermionic `mode`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode that is not a fermion.
fn spin(space: &Space, mode: FactorId) -> Result<Spin, Error> {
    match *space.factor(mode) {
        Factor::Fermion { spin, .. } => Ok(spin),
        _ => Err(Error::InvalidInput(
            "GroundState: the impurity modes must be fermions".to_owned(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use std::fs::read_to_string;

    use crate::solver::{BathMethod, SolverMode};

    use crate::bath::uniform_grid;
    use crate::dense::eigh;
    use crate::ops::constant;
    use crate::solver::solve_impurity;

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

    /// A single level `eps_d = -1` at `mu = 0`: the ground state is the
    /// occupied level of energy `-1`, the Green's function is its removal
    /// pole `1 / (i omega + 1)`, the particle adding part vanishes and
    /// the self-energy is the level.
    #[test]
    fn a_single_level_has_its_removal_pole() {
        let (beta, n) = (8.0, 64);
        let (space, ids) = modes(1);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &none(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 0.0,
            h_int: Expr::new(Complex::from(-1.0), vec![Elem::Number(ids[0])]),
            mode: SolverMode::GroundState,
            ensemble: &[],
        };
        let output = solve_impurity(&input).expect("solution");
        assert!((output.occupations[0] - 1.0).abs() < 1e-12);
        let pole: Vec<Matrix> = (0..n)
            .map(|k| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    Complex::ONE / (Complex::new(0.0, iomega(beta, k as i64)) + Complex::ONE),
                );
                matrix
            })
            .collect();
        assert!(agree(&output.g_iw, &pole, 1e-12));
        let level: Vec<Matrix> = (0..n)
            .map(|_| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(-1.0));
                matrix
            })
            .collect();
        assert!(agree(&output.sigma_iw, &level, 1e-12));
    }

    /// The Hubbard atom at zero temperature in the spin-resolved
    /// one-particle ensemble: the ground state is `|up>`, its up Green's
    /// function is the removal pole onto the empty state, its down Green's
    /// function the addition pole onto the doubly occupied state, the
    /// self-energies are the Hartree values `0` and `U`, and the
    /// occupations `1` and `0`; without the spin resolution the doublet
    /// is taken at an equal weight.
    #[test]
    fn the_atom_in_a_spin_resolved_ensemble() {
        let (u, mu, beta, n) = (1.7, 0.6, 8.0, 64);
        let (space, ids) = atom();
        let ensemble = [Charge::NFermion(1), Charge::Sz(1)];
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &none(2, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: Expr::new(
                Complex::from(u),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            ),
            mode: SolverMode::GroundState,
            ensemble: &ensemble,
        };
        let output = solve_impurity(&input).expect("solution");
        assert!((output.occupations[0] - 1.0).abs() < 1e-12);
        assert!(output.occupations[1].abs() < 1e-12);
        let (mut green, mut self_energy) = (none(2, n), none(2, n));
        for k in 0..n {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            green[k].set(0, 0, Complex::ONE / (z + Complex::from(mu)));
            green[k].set(1, 1, Complex::ONE / (z - Complex::from(u - mu)));
            self_energy[k].set(1, 1, Complex::from(u));
        }
        assert!(agree(&output.g_iw, &green, 1e-12));
        assert!(agree(&output.sigma_iw, &self_energy, 1e-12));
        // without the spin resolution the ground level is the doublet
        // `|up>, |down>` at an equal weight: the Green's function of
        // either spin half the removal pole onto the empty state and
        // half the addition pole onto the doubly occupied state, the
        // occupations one half
        let doublet = [Charge::NFermion(1)];
        let averaged = ImpurityInput {
            ensemble: &doublet,
            ..input.clone()
        };
        let output = solve_impurity(&averaged).expect("solution");
        assert!((output.occupations[0] - 0.5).abs() < 1e-12);
        assert!((output.occupations[1] - 0.5).abs() < 1e-12);
        let mut green = none(2, n);
        for (k, matrix) in green.iter_mut().enumerate() {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            let value = (Complex::ONE / (z + Complex::from(mu))
                + Complex::ONE / (z - Complex::from(u - mu)))
            .scale(0.5);
            matrix.set(0, 0, value);
            matrix.set(1, 1, value);
        }
        assert!(agree(&output.g_iw, &green, 1e-12));
    }

    /// Two modes of different spins mixed by a hopping at zero
    /// temperature in the whole space: the ground state is the bonding
    /// single-particle state and
    /// `G_ab = (1 / 2) [1 / (i omega - v) + s_a s_b / (i omega + v)]`,
    /// `s` the sign of the spin: the off-diagonal elements do not
    /// vanish.
    #[test]
    fn spin_mixed_modes_have_off_diagonal_elements() {
        let (v, beta, n) = (0.7, 8.0, 64);
        let (space, ids) = atom();
        let hop = Expr::new(
            Complex::from(v),
            vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])],
        ) + Expr::new(
            Complex::from(v),
            vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
        );
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &none(2, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 0.0,
            h_int: hop,
            mode: SolverMode::GroundState,
            ensemble: &[],
        };
        let output = solve_impurity(&input).expect("solution");
        assert!((output.occupations[0] - 0.5).abs() < 1e-12);
        assert!((output.occupations[1] - 0.5).abs() < 1e-12);
        let mut exact = none(2, n);
        let v = Complex::from(v);
        for (k, matrix) in exact.iter_mut().enumerate() {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            for (a, s_a) in [1.0, -1.0].iter().enumerate() {
                for (b, s_b) in [1.0, -1.0].iter().enumerate() {
                    let bond = Complex::ONE / (z - v);
                    let antibond = Complex::from(s_a * s_b) / (z + v);
                    matrix.set(a, b, (bond + antibond).scale(0.5));
                }
            }
        }
        assert!(agree(&output.g_iw, &exact, 1e-12));
    }

    /// Two hopping modes with a bath level each at zero temperature, in
    /// the two-particle ensemble: the exact non-interacting Green's
    /// function and the full-spectrum solver at a low temperature agree.
    #[test]
    fn two_modes_with_baths_agree_with_the_full_spectrum() {
        let (beta, n, mu) = (400.0, 64, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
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
        let ensemble = [Charge::NFermion(2)];
        let ground = ImpurityInput {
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
            h_int,
            mode: SolverMode::GroundState,
            ensemble: &ensemble,
        };
        let spectrum = ImpurityInput {
            bath: BathMethod::Grid,
            mode: SolverMode::Spectrum,
            ensemble: &[],
            ..ground.clone()
        };
        let ground = solve_impurity(&ground).expect("ground state");
        let spectrum = solve_impurity(&spectrum).expect("spectrum");
        assert!(agree(&ground.g_iw, &spectrum.g_iw, 1e-10));
        assert!(agree(&ground.sigma_iw, &spectrum.sigma_iw, 1e-10));
        // `(i omega + mu - h - Delta) G = 1` with `h = [[eps1, t], [t, eps2]]`
        let exact: Vec<Matrix> = (0..n)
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
                green
            })
            .collect();
        assert!(agree(&ground.g_iw, &exact, 1e-10));
        // the exact occupations from the single-particle levels
        let mut single = Matrix::zeros_shape(4, 4);
        single.set(0, 0, Complex::from(eps1 - mu));
        single.set(1, 1, Complex::from(eps2 - mu));
        single.set(0, 1, hop);
        single.set(1, 0, hop);
        single.set(2, 2, Complex::from(-1.0));
        single.set(3, 3, Complex::from(2.0));
        single.set(0, 2, Complex::from(v1));
        single.set(2, 0, Complex::from(v1));
        single.set(1, 3, Complex::from(v2));
        single.set(3, 1, Complex::from(v2));
        let (levels, vectors) = eigh(&single).expect("eigh");
        for mode in 0..2 {
            let occupation: f64 = (0..4)
                .filter(|&a| levels[a] < 0.0)
                .map(|a| vectors.get(mode, a).abs_sqr())
                .sum();
            assert!((ground.occupations[mode] - occupation).abs() < 1e-12);
        }
    }

    /// A Hubbard impurity with a bath level on each spin at zero
    /// temperature, in the whole space: the full-spectrum solver at a
    /// low temperature agrees, and the continued fractions converge
    /// with their Krylov dimension.
    #[test]
    fn a_hubbard_impurity_with_baths_agrees_with_the_full_spectrum() {
        let (u, beta, n) = (2.0, 400.0, 32);
        let (space, ids) = atom();
        // a bath of three levels per spin, away from the Fermi level
        let levels = [(-1.6, 0.3), (-0.3, 0.4), (0.9, 0.3)];
        let delta: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(2, 2);
                for a in 0..2 {
                    let sum = levels.iter().fold(Complex::ZERO, |acc, &(eps, w)| {
                        acc + Complex::from(w) / (z - Complex::from(eps))
                    });
                    matrix.set(a, a, sum);
                }
                matrix
            })
            .collect();
        let grid: Vec<f64> = levels.iter().map(|&(eps, _)| eps).collect();
        let h_int = Expr::new(
            Complex::from(u),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        );
        let ground = ImpurityInput {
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
            mu: u / 2.0,
            h_int,
            mode: SolverMode::GroundState,
            ensemble: &[],
        };
        let spectrum = ImpurityInput {
            bath: BathMethod::Grid,
            mode: SolverMode::Spectrum,
            ..ground.clone()
        };
        let solved = solve_impurity(&ground).expect("ground state");
        let reference = solve_impurity(&spectrum).expect("spectrum");
        assert!(agree(&solved.g_iw, &reference.g_iw, 1e-10));
        assert!(agree(&solved.sigma_iw, &reference.sigma_iw, 1e-10));
        for (found, exact) in solved.occupations.iter().zip(&reference.occupations) {
            assert!((found - exact).abs() < 1e-10, "{found} vs {exact}");
        }
        // twenty Krylov vectors resolve the continued fractions
        let short = GroundState {
            steps: 20,
            ..GroundState::new()
        }
        .solve(&ground)
        .expect("short solution");
        assert!(agree(&short.g_iw, &solved.g_iw, 1e-12));
    }

    /// A degenerate ground level, an ensemble that is not conserved, an
    /// ensemble without a state and settings that are not positive are
    /// rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let (beta, n) = (8.0, 32);
        let (space, ids) = modes(1);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &none(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 0.0,
            // a level at the chemical potential: empty and occupied
            // states share the ground level
            h_int: constant(Complex::ZERO),
            mode: SolverMode::GroundState,
            ensemble: &[],
        };
        // the empty and the occupied state share the ground level, taken
        // at an equal weight: the pole `1 / (i omega)`, the occupation
        // one half
        let output = solve_impurity(&input).expect("solution");
        assert!((output.occupations[0] - 0.5).abs() < 1e-12);
        let pole: Vec<Matrix> = (0..n)
            .map(|k| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    Complex::ONE / Complex::new(0.0, iomega(beta, k as i64)),
                );
                matrix
            })
            .collect();
        assert!(agree(&output.g_iw, &pole, 1e-12));
        let ensemble = [Charge::NFermion(1)];
        let not_conserved = ImpurityInput {
            // a term moving the particle number out of the ensemble
            h_int: Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]),
            ensemble: &ensemble,
            ..input.clone()
        };
        assert!(matches!(
            solve_impurity(&not_conserved),
            Err(Error::InvalidInput(_))
        ));
        let empty = [Charge::NFermion(3)];
        let no_state = ImpurityInput {
            h_int: constant(Complex::ZERO),
            ensemble: &empty,
            ..input.clone()
        };
        assert!(matches!(
            solve_impurity(&no_state),
            Err(Error::InvalidInput(_))
        ));
        let unique = ImpurityInput {
            h_int: Expr::new(Complex::from(-1.0), vec![Elem::Number(ids[0])]),
            ..input.clone()
        };
        assert!(matches!(
            GroundState::new().solve(&unique),
            Ok(ImpurityOutput { .. })
        ));
        assert!(matches!(
            GroundState {
                steps: 0,
                ..GroundState::new()
            }
            .solve(&unique),
            Err(Error::InvalidInput(_))
        ));
    }
    /// The benchmark of the plan: a single-band impurity with nine bath
    /// levels per spin, twenty spin orbitals, at half filling in the
    /// `(N_up, N_down) = (5, 5)` ensemble of `D = 63504` states. Prints
    /// the wall time and the peak resident memory; run it in release
    /// with `--ignored --nocapture`.
    #[test]
    #[ignore = "benchmark: run in release with --ignored --nocapture"]
    fn twenty_spin_orbitals_at_half_filling() {
        let (u, beta, n) = (1.0, 100.0, 64);
        // the grid holds the nine levels only: with `omega` up to `4`,
        // the data cannot tell a level at `|eps| = 4` from its neighbours
        let grid = uniform_grid(-4.0, 4.0, 9).expect("grid");
        let (space, ids) = atom();
        let delta: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(2, 2);
                for a in 0..2 {
                    let (mut sum, mut weight) = (Complex::ZERO, 0.0);
                    for level in 0..9 {
                        let eps = -4.0 + level as f64;
                        let w = 0.5 * (1.0 - (eps / 4.5).powi(2));
                        sum += Complex::from(w) / (z - Complex::from(eps));
                        weight += w;
                    }
                    matrix.set(a, a, sum);
                    assert!(weight > 0.0);
                }
                matrix
            })
            .collect();
        let ensemble = [Charge::NUp(5), Charge::NDown(5)];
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
            mu: u / 2.0,
            h_int: Expr::new(
                Complex::from(u),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            ),
            mode: SolverMode::GroundState,
            ensemble: &ensemble,
        };
        // the continued fractions are truncated: the change from `200`
        // to `400` steps measures the truncation
        let coarse = GroundState {
            steps: 200,
            ..GroundState::new()
        }
        .solve(&input)
        .expect("coarse solution");
        let started = Instant::now();
        let output = solve_impurity(&input).expect("solution");
        eprintln!(
            "twenty spin orbitals: {:?} for {n} Matsubara indices with {} Krylov steps",
            started.elapsed(),
            GroundState::new().steps
        );
        let truncation = coarse
            .g_iw
            .iter()
            .zip(&output.g_iw)
            .flat_map(|(x, y)| x.raw().iter().zip(y.raw()))
            .map(|(a, b)| (*a - *b).abs() / (1.0 + b.abs()))
            .fold(0.0f64, f64::max);
        eprintln!("relative change of G from 200 to 400 steps: {truncation:.3e}");
        let peak = read_to_string("/proc/self/status").ok().and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .map(|line| line.trim().to_owned())
        });
        if let Some(peak) = peak {
            eprintln!("peak resident memory: {peak}");
        }
        for matrix in &output.g_iw {
            assert!(matrix.raw().iter().all(|z| z.is_finite()));
        }
        for occupation in output.occupations {
            assert!((0.0..=1.0).contains(&occupation), "{occupation}");
        }
    }

    /// The real axis at zero temperature: the occupied level has the
    /// retarded Green's function `(omega + i eta + 1)^{-1}`, its spectral
    /// function the Lorentzian of the broadening and its self-energy the
    /// level; no frequency asked for gives no matrix.
    #[test]
    fn the_real_axis_of_an_occupied_level() {
        let (beta, n) = (8.0, 16);
        let (space, ids) = modes(1);
        let omega = [-2.5, -1.0, -0.4, 0.0, 1.3];
        let (eta, eps) = (0.3, -1.0);
        let input = ImpurityInput {
            omega: &omega,
            eta,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &none(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 0.0,
            h_int: Expr::new(Complex::from(eps), vec![Elem::Number(ids[0])]),
            mode: SolverMode::GroundState,
            ensemble: &[],
        };
        let output = solve_impurity(&input).expect("solution");
        assert_eq!(output.g_omega.len(), omega.len());
        let pi = std::f64::consts::PI;
        for (k, &w) in omega.iter().enumerate() {
            let green = Complex::ONE / (Complex::new(w - eps, eta));
            assert!(
                (output.g_omega[k].get(0, 0) - green).abs() < 1e-10,
                "{green}"
            );
            let spectral = Complex::from(-green.im / pi);
            assert!((output.a_omega[k].get(0, 0) - spectral).abs() < 1e-10);
            let lorentzian = Complex::from(eta / (pi * ((w - eps) * (w - eps) + eta * eta)));
            assert!((output.a_omega[k].get(0, 0) - lorentzian).abs() < 1e-10);
            assert!((output.sigma_omega[k].get(0, 0) - Complex::from(eps)).abs() < 1e-9);
        }
        let quiet = ImpurityInput {
            omega: &[],
            eta: 0.0,
            ..input.clone()
        };
        let output = solve_impurity(&quiet).expect("solution");
        assert!(output.g_omega.is_empty());
        assert!(output.a_omega.is_empty());
        assert!(output.sigma_omega.is_empty());
    }
}
