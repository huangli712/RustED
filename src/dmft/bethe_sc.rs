//
// Project : RustED (风荷)
// File    : src/dmft/bethe_sc.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the superconducting dynamical mean-field loop on the Bethe lattice
//

use fir::complex::Complex;

use crate::basis::FactorId;
use crate::dense::Matrix;
use crate::diagonalization::DiagOpts;
use crate::dmft::bethe::{DmftOpts, check_answer};
use crate::dmft::mixing::Mixer;
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::solver::{ImpurityInput, ScBath, ScImpurityInput};

use crate::bath::delta as delta_nambu;
use crate::dmft::mixing::distance;
use crate::greens::iomega;
use crate::solver::{hybridization, normal_path, solve_sc_impurity};

/// The settings of the superconducting loop on the Bethe lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct ScDmftOpts {
    /// The settings of the loop.
    pub dmft: DmftOpts,

    /// The pairing seed: an antisymmetric matrix over the impurity
    /// modes, the static pairing `1/2 sum_ij Delta_ij c_i^dag c_j^dag`
    /// and its conjugate added to the Hamiltonian of the impurity in the
    /// first iteration only, to start from a superconducting answer. The
    /// seed does not stay: whether the loop ends superconducting is
    /// decided by the Hamiltonian and the Weiss field. A seed that
    /// vanishes starts from the normal answer.
    pub pairing_seed: Matrix,
}

/// One iteration of the superconducting loop on the Bethe lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct ScDmftStep {
    /// The Nambu Weiss field `Delta_N(i omega_n)` the impurity was
    /// solved with: the hybridization function of a bath given directly;
    /// else the data of the iteration, or on the normal path what
    /// `hybridization` reports for the normal bath. One `n x 2n` matrix
    /// per Matsubara index, the normal and the anomalous part side by
    /// side.
    pub weiss: Vec<Matrix>,

    /// The Green's function `G_N(i omega_n)` of the Nambu spinor.
    pub g: Vec<Matrix>,

    /// The self-energy `Sigma_N(i omega_n)`.
    pub sigma: Vec<Matrix>,

    /// The Weiss field of the Bethe lattice for the next iteration,
    /// `t^2 tau_z G_N tau_z`.
    pub new_weiss: Vec<Matrix>,

    /// Its anomalous part `Delta_s(i omega_n) = -t^2 F(i omega_n)`, one
    /// `n x n` matrix per Matsubara index.
    pub pairing: Vec<Matrix>,

    /// The pairing order parameter: the largest modulus of the anomalous
    /// part at the first Matsubara point, `0` in the normal state.
    pub order: f64,

    /// The occupations of the impurity modes.
    pub occupations: Vec<f64>,

    /// The relative change of the Weiss field,
    /// `max |t^2 tau_z G_N tau_z - Delta_N| / (1 + |Delta_N|)`, the normal
    /// and the anomalous part together.
    pub residual: f64,

    /// The largest deviation of the hybridization function of the bath of
    /// the iteration from its data; `0` for a bath given directly.
    pub bath: f64,
}

/// The history of a superconducting loop.
#[derive(Clone, Debug, PartialEq)]
pub struct ScDmftResult {
    /// The iterations, in order.
    pub steps: Vec<ScDmftStep>,

    /// Whether the loop ended within the tolerance.
    pub converged: bool,
}

/// The superconducting dynamical mean-field loop on the Bethe lattice of
/// the hopping `t`: the impurity is solved with the Nambu Weiss field of
/// the `input` on the finite-temperature full spectrum, the field is
/// updated to `t^2 tau_z G_N tau_z` and so on until it stops changing
/// within the tolerance of `opts.dmft` or the maximal number of
/// iterations passed. Every iteration is recorded. A bath given directly
/// (`ScBath::Given`) cannot follow the Weiss field: the loop stops after
/// one step, whose residual is the distance between `t^2 tau_z G_N tau_z`
/// and the hybridization function of that bath. The pairing seed of
/// `opts` is in the Hamiltonian of the first iteration only. A fitted
/// bath starts its fit of a superconducting iteration from the levels of
/// the iteration before, so that it follows the Weiss field instead of
/// landing on another minimum; the normal path keeps the grid of the
/// input.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `t` that is not finite and
/// positive, for settings that are not positive, for a pairing seed that
/// is not a finite antisymmetric matrix over the impurity modes, for
/// hybridization data without a Matsubara index, for an answer of the
/// solver or a Weiss field that is not one finite matrix of its shape
/// per Matsubara index, and the errors of the solver.
pub fn bethe_sc_dmft(
    input: &ScImpurityInput,
    t: f64,
    opts: &ScDmftOpts,
) -> Result<ScDmftResult, Error> {
    let dmft = &opts.dmft;
    let valid = |value: f64| value.is_finite() && value > 0.0;
    if !valid(t) {
        return Err(Error::InvalidInput(
            "bethe_sc_dmft: t must be finite and positive".to_owned(),
        ));
    }
    if dmft.max_iter == 0 || !valid(dmft.tolerance) || !valid(dmft.mixing) || dmft.mixing > 1.0 {
        return Err(Error::InvalidInput(
            "bethe_sc_dmft: positive iterations, tolerance and a mixing in (0, 1]".to_owned(),
        ));
    }
    let normal = &input.normal;
    let orbitals = normal.modes.len();
    let count = normal.delta_iw.len();
    if count == 0 {
        return Err(Error::InvalidInput(
            "bethe_sc_dmft: the Weiss field has no Matsubara index".to_owned(),
        ));
    }
    check_seed(&opts.pairing_seed, orbitals)?;
    let seeded = !pairing_field(&opts.pairing_seed, normal.modes)
        .terms()
        .is_empty();
    let fixed = matches!(input.bath, ScBath::Given(_));
    let mut delta: Vec<Matrix> = normal.delta_iw.to_vec();
    let mut anomalous: Vec<Matrix> = input.anomalous.to_vec();
    let mut steps: Vec<ScDmftStep> = Vec::new();
    let mut converged = false;
    let mut mixer = Mixer::default();
    // the energies of the fitted bath of the iteration before: the
    // start of the fit of a superconducting iteration
    let mut start: Option<Vec<f64>> = None;
    for iteration in 0..dmft.max_iter {
        let (output, seen, energies) = {
            let plain = ScImpurityInput {
                normal: ImpurityInput {
                    delta_iw: &delta,
                    h_int: if iteration == 0 && seeded {
                        normal.h_int.clone() + pairing_field(&opts.pairing_seed, normal.modes)
                    } else {
                        normal.h_int.clone()
                    },
                    grid: normal.grid,
                    ..normal.clone()
                },
                anomalous: &anomalous,
                bath: input.bath.clone(),
            };
            // a superconducting iteration with a fitted bath starts its
            // fit from the levels of the iteration before
            let fitted = matches!(input.bath, ScBath::Fitted);
            let superconducting = !normal_path(&plain)?;
            let trial = if fitted
                && superconducting
                && let Some(energies) = &start
            {
                ScImpurityInput {
                    normal: ImpurityInput {
                        grid: energies,
                        ..plain.normal
                    },
                    ..plain
                }
            } else {
                plain
            };
            let output = solve_sc_impurity(&trial, &DiagOpts::default())?;
            let energies = (fitted && superconducting)
                .then(|| output.bath().iter().map(|(eps, _)| *eps).collect());
            // the Weiss field the impurity saw, the normal and the
            // anomalous part side by side: what a bath given directly
            // represents, on both paths; else the data of the input on
            // the superconducting path and what the discretization
            // represents on the normal one
            let seen: Vec<Matrix> = match &input.bath {
                ScBath::Given(levels) => (0..count)
                    .map(|n| {
                        let z = Complex::new(0.0, iomega(normal.beta, n as i64));
                        upper(&delta_nambu(levels, 2 * orbitals, z))
                    })
                    .collect(),
                ScBath::Fitted if superconducting => delta
                    .iter()
                    .zip(&anomalous)
                    .map(|(d, s)| side_by_side(d, s))
                    .collect(),
                ScBath::Fitted => {
                    let data = hybridization(
                        &trial.normal,
                        &output.normal.baths,
                        output.normal.matrix_bath.as_ref(),
                    )?;
                    let empty = Matrix::zeros_shape(orbitals, orbitals);
                    data.iter().map(|d| side_by_side(d, &empty)).collect()
                }
            };
            (output, seen, energies)
        };
        check_answer(
            "bethe_sc_dmft",
            "the Nambu Green's function of the solver",
            &output.g_nambu_iw,
            count,
            2 * orbitals,
            2 * orbitals,
        )?;
        check_answer(
            "bethe_sc_dmft",
            "the Nambu self-energy of the solver",
            &output.sigma_nambu_iw,
            count,
            2 * orbitals,
            2 * orbitals,
        )?;
        check_answer(
            "bethe_sc_dmft",
            "the Weiss field the impurity saw",
            &seen,
            count,
            orbitals,
            2 * orbitals,
        )?;
        if let Some(energies) = energies {
            start = Some(energies);
        }
        // `t^2 tau_z G_N tau_z`: the rows and the columns of the holes
        // take the opposite sign
        let new_weiss: Vec<Matrix> = output
            .g_nambu_iw
            .iter()
            .map(|g| {
                let mut out = Matrix::zeros_shape(2 * orbitals, 2 * orbitals);
                for i in 0..2 * orbitals {
                    for j in 0..2 * orbitals {
                        let sign = if (i < orbitals) == (j < orbitals) {
                            t * t
                        } else {
                            -t * t
                        };
                        out.set(i, j, g.get(i, j).scale(sign));
                    }
                }
                out
            })
            .collect();
        check_answer(
            "bethe_sc_dmft",
            "the new Weiss field",
            &new_weiss,
            count,
            2 * orbitals,
            2 * orbitals,
        )?;
        let pairing: Vec<Matrix> = new_weiss.iter().map(|m| corner(m, 0, 1)).collect();
        let order = pairing[0]
            .raw()
            .iter()
            .fold(0.0f64, |high, z| high.max(z.abs()));
        let target: Vec<Matrix> = new_weiss.iter().map(upper).collect();
        let residual = distance(&target, &seen);
        steps.push(ScDmftStep {
            weiss: seen.clone(),
            g: output.g_nambu_iw.clone(),
            sigma: output.sigma_nambu_iw.clone(),
            new_weiss,
            pairing,
            order,
            occupations: output.normal.occupations.clone(),
            residual,
            bath: output.bath_residual(),
        });
        if residual <= dmft.tolerance {
            converged = true;
        }
        // a bath given directly cannot follow the Weiss field: its one
        // step tells how far it is from self-consistency
        if converged || fixed {
            break;
        }
        // the normal and the anomalous part of the field side by side
        let current: Vec<Matrix> = delta
            .iter()
            .zip(&anomalous)
            .map(|(d, s)| side_by_side(d, s))
            .collect();
        let next = mixer.next(current, &target, dmft.mixing, dmft.memory);
        // the normal and the anomalous part of the field of the next
        // iteration
        for (n, m) in next.iter().enumerate() {
            for i in 0..orbitals {
                for j in 0..orbitals {
                    delta[n].set(i, j, m.get(i, j));
                    anomalous[n].set(i, j, m.get(i, orbitals + j));
                }
            }
        }
    }
    Ok(ScDmftResult { steps, converged })
}

/// Whether the pairing `seed` is a finite antisymmetric matrix over the
/// `orbitals` impurity modes.
///
/// # Errors
/// Returns `Error::InvalidInput` otherwise.
fn check_seed(seed: &Matrix, orbitals: usize) -> Result<(), Error> {
    if seed.nrows() != orbitals || seed.ncols() != orbitals {
        return Err(Error::InvalidInput(format!(
            "bethe_sc_dmft: the pairing seed is a {}x{} matrix, the impurity has {orbitals} modes",
            seed.nrows(),
            seed.ncols()
        )));
    }
    for i in 0..orbitals {
        for j in 0..orbitals {
            let d = seed.get(i, j);
            let skew = d + seed.get(j, i);
            if !d.re.is_finite() || !d.im.is_finite() || skew.abs() > 1e-12 * (1.0 + d.abs()) {
                return Err(Error::InvalidInput(
                    "bethe_sc_dmft: the pairing seed must be a finite antisymmetric matrix"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// The pairing `seed` as the static pairing of the impurity `modes`,
/// `1/2 sum_ij Delta_ij c_i^dag c_j^dag` with its conjugate, from the
/// entries above the diagonal.
fn pairing_field(seed: &Matrix, modes: &[FactorId]) -> Expr {
    let mut out = Expr::default();
    for i in 0..modes.len() {
        for j in i + 1..modes.len() {
            let d = seed.get(i, j);
            if d == Complex::ZERO {
                continue;
            }
            out = out + Expr::new(d, vec![Elem::Create(modes[i]), Elem::Create(modes[j])]);
            out = out
                + Expr::new(
                    d.conj(),
                    vec![Elem::Annihilate(modes[j]), Elem::Annihilate(modes[i])],
                );
        }
    }
    out
}

/// The matrix `[a | b]`, `a` and `b` of the same number of rows.
fn side_by_side(a: &Matrix, b: &Matrix) -> Matrix {
    let (rows, ca, cb) = (a.nrows(), a.ncols(), b.ncols());
    let mut out = Matrix::zeros_shape(rows, ca + cb);
    for i in 0..rows {
        for j in 0..ca {
            out.set(i, j, a.get(i, j));
        }
        for j in 0..cb {
            out.set(i, ca + j, b.get(i, j));
        }
    }
    out
}

/// The block of the `rows`, `columns` half of a matrix in the Nambu
/// spinor, `0` the particles and `1` the holes.
fn corner(m: &Matrix, rows: usize, columns: usize) -> Matrix {
    let half = m.nrows() / 2;
    let mut out = Matrix::zeros_shape(half, half);
    for i in 0..half {
        for j in 0..half {
            out.set(i, j, m.get(rows * half + i, columns * half + j));
        }
    }
    out
}

/// The two upper blocks of a matrix in the Nambu spinor, side by side.
fn upper(m: &Matrix) -> Matrix {
    side_by_side(&corner(m, 0, 0), &corner(m, 0, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, Space, Spin};
    use crate::bath::BathFitOpts;
    use crate::solver::{BathMethod, FullSpectrumSolver, ImpurityInput, SolverMode};

    use crate::bath::fit as fit_nambu;
    use crate::dmft::{bethe_delta, bethe_dmft, bethe_g};
    use crate::grid::uniform_grid;
    use crate::testing::inverse;

    /// The thermodynamics and the Hamiltonian of the impurity.
    struct Case {
        /// The inverse temperature.
        beta: f64,

        /// The chemical potential.
        mu: f64,

        /// The Hamiltonian of the impurity.
        h_int: Expr,
    }

    /// The space of one orbital with its modes `(up, down)`.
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
        .expect("the space");
        (space, vec![FactorId::new(0), FactorId::new(1)])
    }

    /// The Hubbard atom: `U n_up n_down` at `mu = U / 2`, half filling.
    fn half_filled(u: f64, beta: f64, ids: &[FactorId]) -> Case {
        Case {
            beta,
            mu: u / 2.0,
            h_int: Expr::new(
                Complex::from(u),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            ),
        }
    }

    /// A superconducting impurity problem of the `space` and its `modes`
    /// with the hybridization data `delta` and `anomalous`, the `case`
    /// and the Nambu `bath`: the Matsubara data only.
    fn problem<'a>(
        space: &'a Space,
        modes: &'a [FactorId],
        delta: &'a [Matrix],
        anomalous: &'a [Matrix],
        case: &Case,
        bath: ScBath,
    ) -> ScImpurityInput<'a> {
        ScImpurityInput {
            normal: ImpurityInput {
                space,
                modes,
                delta_iw: delta,
                delta_tau: &[],
                taus: &[],
                grid: &[],
                beta: case.beta,
                mu: case.mu,
                h_int: case.h_int.clone(),
                mode: SolverMode::Spectrum,
                ensemble: &[],
                bath: BathMethod::Grid,
                omega: &[],
                eta: 0.0,
            },
            anomalous,
            bath,
        }
    }

    /// The hybridization function vanishing identically: `count`
    /// matrices of `orbitals x orbitals`.
    fn none(orbitals: usize, count: usize) -> Vec<Matrix> {
        vec![Matrix::zeros_shape(orbitals, orbitals); count]
    }

    /// The Weiss field of the Bethe lattice without interaction on every
    /// mode: the start of the loops of the tests.
    fn lattice(beta: f64, mu: f64, t: f64, count: usize, orbitals: usize) -> Vec<Matrix> {
        (0..count)
            .map(|n| {
                let d = bethe_delta(point(beta, n), mu, t);
                Matrix::identity(orbitals).scale(d)
            })
            .collect()
    }

    /// The Matsubara point of the index `n`.
    fn point(beta: f64, n: usize) -> Complex {
        Complex::new(0.0, iomega(beta, n as i64))
    }

    /// Three coupling vectors with phases, of the spinor
    /// `(c_up, c_down, c_up^dag, c_down^dag)` of one orbital.
    fn couplings() -> Vec<Vec<Complex>> {
        vec![
            vec![
                Complex::new(0.7, -0.2),
                Complex::new(0.1, 0.5),
                Complex::new(-0.3, 0.4),
                Complex::new(0.6, 0.9),
            ],
            vec![
                Complex::new(-0.4, 0.1),
                Complex::new(0.2, -0.6),
                Complex::new(0.5, 0.3),
                Complex::new(0.1, -0.7),
            ],
            vec![
                Complex::new(0.3, 0.8),
                Complex::new(-0.6, -0.2),
                Complex::new(0.2, 0.1),
                Complex::new(-0.8, 0.4),
            ],
        ]
    }

    /// `sum t t^dag` over the coupling vectors.
    fn outer(couplings: &[Vec<Complex>]) -> Matrix {
        let size = couplings[0].len();
        let mut out = Matrix::zeros_shape(size, size);
        for t in couplings {
            for i in 0..size {
                for j in 0..size {
                    out.add_to(i, j, t[i] * t[j].conj());
                }
            }
        }
        out
    }

    /// The BdG matrix `[[h, Delta], [-Delta*, -h^T]]` of the one-body
    /// Hamiltonian `h` and the pairing `Delta`, `Delta*` its entrywise
    /// conjugate.
    fn bdg(h: &Matrix, pairing: &Matrix) -> Matrix {
        let size = h.nrows();
        let mut out = Matrix::zeros_shape(2 * size, 2 * size);
        for i in 0..size {
            for j in 0..size {
                out.set(i, j, h.get(i, j));
                out.set(i, size + j, pairing.get(i, j));
                out.set(size + i, j, -pairing.get(i, j).conj());
                out.set(size + i, size + j, -h.get(j, i));
            }
        }
        out
    }

    /// Whether two lists of matrices agree entry by entry.
    fn agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                f.nrows() == e.nrows()
                    && f.ncols() == e.ncols()
                    && f.raw()
                        .iter()
                        .zip(e.raw())
                        .all(|(a, b)| (*a - *b).abs() <= tolerance)
            })
    }

    /// A bath given directly and empty is no bath: on the normal path the
    /// Weiss field the impurity saw vanishes, whatever the hybridization
    /// data of the input hold, which the solver does not read.
    #[test]
    fn an_empty_bath_given_directly_is_no_bath() {
        let (space, ids) = atom();
        let (beta, mu, hopping, count) = (8.0, 0.3, 1.0, 9);
        let case = Case {
            beta,
            mu,
            h_int: Expr::default(),
        };
        // hybridization data the solver does not read
        let mut unused = none(2, count);
        for matrix in &mut unused {
            for i in 0..2 {
                for j in 0..2 {
                    matrix.set(i, j, Complex::new(0.7, 0.0));
                }
            }
        }
        let anomalous = none(2, count);
        let input = problem(
            &space,
            &ids,
            &unused,
            &anomalous,
            &case,
            ScBath::Given(vec![]),
        );
        let opts = ScDmftOpts {
            dmft: DmftOpts::default(),
            pairing_seed: Matrix::zeros_shape(2, 2),
        };
        let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
        assert_eq!(found.steps.len(), 1);
        let step = &found.steps[0];
        assert!(
            step.weiss
                .iter()
                .all(|m| m.raw().iter().all(|z| *z == Complex::ZERO)),
            "{:?}",
            step.weiss[0]
        );
        // the residual is the Bethe Weiss field of the impurity alone
        assert!(step.residual > 0.1, "{:e}", step.residual);
    }

    /// A hopping whose square exceeds the largest number makes the new
    /// Weiss field `t^2 tau_z G_N tau_z` infinite or not a number: the
    /// loop refuses it instead of reporting a residual that is not one.
    #[test]
    fn an_unusable_new_weiss_field_is_refused() {
        let (space, ids) = atom();
        let (beta, mu, hopping, count) = (8.0, 0.3, 1e200, 9);
        let case = Case {
            beta,
            mu,
            h_int: Expr::default(),
        };
        let delta = none(2, count);
        let anomalous = none(2, count);
        let input = problem(
            &space,
            &ids,
            &delta,
            &anomalous,
            &case,
            ScBath::Given(vec![]),
        );
        let opts = ScDmftOpts {
            dmft: DmftOpts::default(),
            pairing_seed: Matrix::zeros_shape(2, 2),
        };
        let found = bethe_sc_dmft(&input, hopping, &opts);
        let Err(Error::InvalidInput(text)) = found else {
            panic!("the loop did not refuse its new Weiss field")
        };
        assert_eq!(
            text,
            "bethe_sc_dmft: the new Weiss field holds a non-finite element"
        );
    }

    #[test]
    fn a_bath_given_directly_gives_one_step_and_its_bethe_residual() {
        // `U = 0` with a Nambu star bath of three fermions: the bath
        // does not follow the Weiss field, the loop makes one step
        let (space, ids) = atom();
        let t = couplings();
        let levels = vec![
            (0.8, outer(&[t[0].clone()])),
            (1.5, outer(&[t[1].clone(), t[2].clone()])),
        ];
        let (beta, mu, hopping, count) = (8.0, 0.3, 1.0, 9);
        let zero = none(2, count);
        let case = Case {
            beta,
            mu,
            h_int: Expr::default(),
        };
        let input = problem(
            &space,
            &ids,
            &zero,
            &zero,
            &case,
            ScBath::Given(levels.clone()),
        );
        let opts = ScDmftOpts {
            dmft: DmftOpts::default(),
            pairing_seed: Matrix::zeros_shape(2, 2),
        };
        let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
        assert_eq!(found.steps.len(), 1);
        assert!(!found.converged);
        let step = &found.steps[0];
        // the reference: the BdG matrix of the impurity and of the three
        // bath fermions `(c_up, c_down, b_1, b_2, b_3)`, inverted
        let bath: [&Vec<Complex>; 3] = [&t[0], &t[1], &t[2]];
        let mut h = Matrix::zeros_shape(5, 5);
        let mut pairing = Matrix::zeros_shape(5, 5);
        for (k, t) in bath.iter().enumerate() {
            h.set(2 + k, 2 + k, Complex::from([0.8, 1.5, 1.5][k]));
            for a in 0..2 {
                h.set(a, 2 + k, t[a]);
                h.set(2 + k, a, t[a].conj());
                pairing.set(a, 2 + k, -t[2 + a].conj());
                pairing.set(2 + k, a, t[2 + a].conj());
            }
        }
        let full = bdg(&h, &pairing);
        let mut reference = Vec::with_capacity(count);
        for n in 0..count {
            let mut a = full.scale(Complex::from(-1.0));
            for i in 0..10 {
                let mu = match i {
                    0 | 1 => 0.3,
                    5 | 6 => -0.3,
                    _ => 0.0,
                };
                a.add_to(i, i, Complex::new(mu, iomega(beta, n as i64)));
            }
            let inverse = inverse(&a);
            let places = [0, 1, 5, 6];
            let mut expected = Matrix::zeros_shape(4, 4);
            for i in 0..4 {
                for j in 0..4 {
                    expected.set(i, j, inverse.get(places[i], places[j]));
                }
            }
            reference.push(expected);
        }
        assert!(agree(&step.g, &reference, 1e-10));
        assert_eq!(step.bath, 0.0);
        // the Bethe residual by hand: `t^2 tau_z G_N tau_z` of the
        // reference against the hybridization function of the bath
        let mut high = 0.0f64;
        for (n, reference) in reference.iter().enumerate() {
            let hybrid = delta_nambu(&levels, 4, point(beta, n));
            for i in 0..2 {
                for j in 0..2 {
                    for (a, b, sign) in [(i, j, 1.0), (i, 2 + j, -1.0)] {
                        let next = reference.get(a, b).scale(sign * hopping * hopping);
                        let change =
                            (next - hybrid.get(a, b)).abs() / (1.0 + hybrid.get(a, b).abs());
                        high = high.max(change);
                    }
                }
                for j in 0..4 {
                    assert_eq!(step.weiss[n].get(i, j), hybrid.get(i, j));
                }
            }
        }
        assert!(
            (step.residual - high).abs() < 1e-12 * (1.0 + high),
            "the residual {} against {high}",
            step.residual
        );
        assert!(step.residual > opts.dmft.tolerance);
        // the pairing order parameter of the reference
        let first = &reference[0];
        let order = (0..2)
            .flat_map(|i| (0..2).map(move |j| first.get(i, 2 + j).abs()))
            .fold(0.0f64, f64::max)
            * hopping
            * hopping;
        assert!((step.order - order).abs() < 1e-12);
        assert!(step.order > 0.0);
    }

    #[test]
    fn the_normal_branch_is_bethe_dmft() {
        // the repulsive Hubbard atom at half filling with a fitted bath:
        // without an anomalous part the loop is the normal one, step by
        // step, with the linear and with the Broyden mixing
        let (space, ids) = atom();
        let (u, beta, hopping, count) = (3.0, 20.0, 1.0, 32);
        let case = half_filled(u, beta, &ids);
        let delta = lattice(beta, case.mu, hopping, count, 2);
        let anomalous = none(2, count);
        let grid = uniform_grid(-2.0 * hopping, 2.0 * hopping, 3).expect("the grid");
        for (mixing, memory) in [(0.5, 0), (0.5, 5)] {
            let dmft = DmftOpts {
                max_iter: 100,
                tolerance: 1e-8,
                mixing,
                memory,
            };
            let mut input = problem(&space, &ids, &delta, &anomalous, &case, ScBath::Fitted);
            input.normal.bath = BathMethod::Fitted(3);
            input.normal.grid = &grid;
            let opts = ScDmftOpts {
                dmft,
                pairing_seed: Matrix::zeros_shape(2, 2),
            };
            let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
            let reference = bethe_dmft(&input.normal, hopping, &FullSpectrumSolver, &dmft)
                .expect("the normal loop");
            assert_eq!(found.steps.len(), reference.steps.len());
            assert_eq!(found.converged, reference.converged);
            assert!(
                found.converged,
                "mixing {mixing}, memory {memory}: {} steps",
                found.steps.len()
            );
            let particles = |m: &Matrix| corner(m, 0, 0);
            // the normal part of a field side by side with an empty
            // anomalous one
            let leading = |m: &Matrix| {
                let mut out = Matrix::zeros_shape(2, 2);
                for i in 0..2 {
                    for j in 0..2 {
                        out.set(i, j, m.get(i, j));
                    }
                }
                out
            };
            for (step, exact) in found.steps.iter().zip(&reference.steps) {
                let g: Vec<Matrix> = step.g.iter().map(particles).collect();
                assert_eq!(g, exact.g);
                let sigma: Vec<Matrix> = step.sigma.iter().map(particles).collect();
                assert_eq!(sigma, exact.sigma);
                let weiss: Vec<Matrix> = step.weiss.iter().map(leading).collect();
                assert_eq!(weiss, exact.weiss);
                let new: Vec<Matrix> = step.new_weiss.iter().map(particles).collect();
                assert_eq!(new, exact.new_weiss);
                assert_eq!(step.occupations, exact.occupations);
                assert_eq!(step.residual, exact.residual);
                assert_eq!(step.bath, exact.bath);
                // no anomalous part: the blocks of the holes are those of
                // a hybridization without one
                assert_eq!(step.order, 0.0);
                for m in &step.g {
                    for i in 0..2 {
                        for j in 0..2 {
                            assert_eq!(m.get(i, 2 + j), Complex::ZERO);
                            assert_eq!(m.get(2 + i, j), Complex::ZERO);
                            assert_eq!(m.get(2 + i, 2 + j), -m.get(i, j).conj());
                        }
                    }
                }
            }
            // half filling: particle-hole symmetry makes the Green's
            // function imaginary and every mode half occupied
            let last = found.steps.last().expect("a step");
            assert!(last.residual <= dmft.tolerance);
            assert!(
                last.occupations.iter().all(|n| (n - 0.5).abs() < 1e-8),
                "the occupations {:?}",
                last.occupations
            );
            let real = (0..32)
                .map(|n| {
                    (0..2).fold(0.0f64, |high, i| {
                        (0..2).fold(high, |high, j| high.max(last.g[n].get(i, j).re.abs()))
                    })
                })
                .fold(0.0f64, f64::max);
            assert!(real < 1e-7, "the real part {real}");
        }
    }

    #[test]
    fn without_a_source_the_field_stays_normal() {
        // `U = 0` without a seed: the anomalous part of the field stays
        // empty and the loop ends at the Green's function of the lattice
        // within the fit of the bath
        let (space, ids) = atom();
        let (beta, mu, hopping, count) = (20.0, 0.3, 1.0, 32);
        let case = Case {
            beta,
            mu,
            h_int: Expr::default(),
        };
        let delta = lattice(beta, mu, hopping, count, 2);
        let anomalous = none(2, count);
        let grid = uniform_grid(-2.0 * hopping, 2.0 * hopping, 3).expect("the grid");
        let mut input = problem(&space, &ids, &delta, &anomalous, &case, ScBath::Fitted);
        input.normal.bath = BathMethod::Fitted(3);
        input.normal.grid = &grid;
        let opts = ScDmftOpts {
            dmft: DmftOpts {
                tolerance: 1e-8,
                ..DmftOpts::default()
            },
            pairing_seed: Matrix::zeros_shape(2, 2),
        };
        let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
        assert!(found.converged, "{} steps", found.steps.len());
        for step in &found.steps {
            assert_eq!(step.order, 0.0);
            assert!(
                step.pairing
                    .iter()
                    .all(|m| m.raw().iter().all(|z| *z == Complex::ZERO))
            );
        }
        let last = found.steps.last().expect("a step");
        assert!(last.residual <= opts.dmft.tolerance);
        // the fixed point of the discretized bath against the continuous
        // solution: they differ by the fit of the bath, recorded and
        // asserted loosely
        let mut high = 0.0f64;
        for n in 0..count {
            let g = bethe_g(point(beta, n), mu, hopping);
            for i in 0..2 {
                high = high.max((last.g[n].get(i, i) - g).abs());
            }
        }
        println!(
            "the fixed point of three fitted levels deviates from the continuous Green's function by {high}"
        );
        // the discretization error of three fitted levels, recorded
        // in `benches/log.md`
        assert!(high < 0.1, "the deviation {high}");
    }

    #[test]
    fn the_map_at_the_lattice_solution_moves_by_the_fit_of_the_bath_only() {
        // `U = 0`: the Weiss field of the lattice is the continuous
        // solution. One application of the map moves it by the error of
        // the finite bath alone, that of the normal fit the loop takes
        // and that of the Nambu fit it takes once the field is anomalous;
        // recorded, asserted loosely
        let (space, ids) = atom();
        let (beta, mu, hopping, count) = (20.0, 0.3, 1.0, 32);
        let case = Case {
            beta,
            mu,
            h_int: Expr::default(),
        };
        let delta = lattice(beta, mu, hopping, count, 2);
        let anomalous = none(2, count);
        let grid = uniform_grid(-2.0 * hopping, 2.0 * hopping, 3).expect("the grid");
        for poles in [3, 4] {
            let mut input = problem(&space, &ids, &delta, &anomalous, &case, ScBath::Fitted);
            input.normal.bath = BathMethod::Fitted(poles);
            input.normal.grid = &grid;
            let opts = ScDmftOpts {
                dmft: DmftOpts {
                    max_iter: 1,
                    ..DmftOpts::default()
                },
                pairing_seed: Matrix::zeros_shape(2, 2),
            };
            let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
            assert_eq!(found.steps.len(), 1);
            let step = &found.steps[0];
            let (levels, nambu) = fit_nambu(
                &delta,
                &anomalous,
                beta,
                poles,
                &grid,
                &BathFitOpts::default(),
            )
            .expect("the Nambu fit");
            println!(
                "{poles} levels: the map at the lattice solution moves by {}, the normal fit of the bath deviates by {}, the Nambu fit by {}",
                step.residual, step.bath, nambu
            );
            // the discretization error of the bath, recorded in
            // `benches/log.md`
            assert!(step.residual < 0.1, "the residual {}", step.residual);
            assert!(nambu < 0.01, "the Nambu fit {nambu}");
            assert!(levels.len() <= poles);
        }
    }

    #[test]
    fn an_attractive_impurity_ends_superconducting() {
        // the attractive Hubbard atom at half filling with a fitted bath
        // of one level: a pairing seed in the first iteration only, the
        // loop ends at a superconducting answer. One level: a residue of
        // full rank gives one bath fermion per eigenvalue, the space of
        // the diagonalization grows with `2^(4 * levels + 1)` states.
        let (space, ids) = atom();
        let (u, beta, hopping, count) = (-2.0, 20.0, 1.0, 24);
        let case = half_filled(u, beta, &ids);
        let delta = lattice(beta, case.mu, hopping, count, 2);
        let anomalous = none(2, count);
        // the band of the lattice at `mu = U / 2 = -1`: the positive
        // energies of the grid reach the weight of the holes
        let grid = uniform_grid(-3.0 * hopping, 3.0 * hopping, 13).expect("the grid");
        let mut input = problem(&space, &ids, &delta, &anomalous, &case, ScBath::Fitted);
        input.normal.bath = BathMethod::Fitted(1);
        input.normal.grid = &grid;
        // the two mixings: the linear one from a weak seed, the Broyden
        // one from a stronger one, the basin of the superconducting
        // answer is narrow with a bath of one level
        let mut answers = Vec::new();
        for (strength, mixing, memory) in [(0.1, 0.3, 0), (0.5, 0.5, 5)] {
            // a static singlet pairing of the first iteration
            let mut seed = Matrix::zeros_shape(2, 2);
            seed.set(0, 1, Complex::from(strength));
            seed.set(1, 0, Complex::from(-strength));
            let opts = ScDmftOpts {
                dmft: DmftOpts {
                    max_iter: 200,
                    tolerance: 1e-8,
                    mixing,
                    memory,
                },
                pairing_seed: seed,
            };
            let found = bethe_sc_dmft(&input, hopping, &opts).expect("the loop");
            let last = found.steps.last().expect("a step");
            assert!(
                found.converged,
                "mixing {mixing}, memory {memory}: {} steps, the residual {}",
                found.steps.len(),
                last.residual
            );
            assert!(last.residual <= opts.dmft.tolerance);
            println!(
                "the loop of one fitted level, mixing {mixing} and memory {memory}, took {} steps, the pairing order parameter {}",
                found.steps.len(),
                last.order
            );
            // the seed is in the first iteration only: the pairing of the
            // steps after it comes from the Weiss field
            assert!(found.steps.len() > 1);
            assert!(
                last.order > 1e-3,
                "the pairing order parameter {}",
                last.order
            );
            // half filling: particle-hole symmetry, every mode half occupied
            // and the Green's function imaginary
            assert!(
                last.occupations.iter().all(|n| (n - 0.5).abs() < 1e-7),
                "the occupations {:?}",
                last.occupations
            );
            let real = last
                .g
                .iter()
                .map(|m| {
                    (0..2).fold(0.0f64, |high, i| {
                        (0..2).fold(high, |high, j| high.max(m.get(i, j).re.abs()))
                    })
                })
                .fold(0.0f64, f64::max);
            assert!(real < 1e-6, "the real part {real}");
            answers.push((last.order, last.g.clone()));
        }
        // the fixed point is that of the loop, not of its mixing: the
        // order parameter and the Nambu Green's function of the two runs
        let [(first, g), (second, h)] = &answers[..] else {
            panic!("two answers");
        };
        assert!((first - second).abs() < 1e-6, "{first} against {second}");
        assert!(agree(g, h, 1e-6));
    }

    #[test]
    fn what_cannot_be_used_is_refused() {
        let (space, ids) = atom();
        let count = 6;
        let zero = none(2, count);
        let empty = Matrix::zeros_shape(2, 2);
        let case = Case {
            beta: 8.0,
            mu: 0.3,
            h_int: Expr::default(),
        };
        let plain = |bath: ScBath| problem(&space, &ids, &zero, &zero, &case, bath);
        let refused = |input: &ScImpurityInput, t: f64, opts: &ScDmftOpts| {
            assert!(bethe_sc_dmft(input, t, opts).is_err());
        };
        let settings = |dmft: DmftOpts, seed: Matrix| ScDmftOpts {
            dmft,
            pairing_seed: seed,
        };
        let given = || ScBath::Given(Vec::new());
        // a hopping that is not finite and positive
        refused(
            &plain(given()),
            0.0,
            &settings(DmftOpts::default(), empty.clone()),
        );
        refused(
            &plain(given()),
            f64::NAN,
            &settings(DmftOpts::default(), empty.clone()),
        );
        // settings that are not positive
        for dmft in [
            DmftOpts {
                max_iter: 0,
                ..DmftOpts::default()
            },
            DmftOpts {
                tolerance: 0.0,
                ..DmftOpts::default()
            },
            DmftOpts {
                mixing: 1.5,
                ..DmftOpts::default()
            },
        ] {
            refused(&plain(given()), 1.0, &settings(dmft, empty.clone()));
        }
        // a pairing seed that is not antisymmetric, not over the modes,
        // not finite
        let mut symmetric = Matrix::zeros_shape(2, 2);
        symmetric.set(0, 1, Complex::from(0.1));
        refused(
            &plain(given()),
            1.0,
            &settings(DmftOpts::default(), symmetric),
        );
        refused(
            &plain(given()),
            1.0,
            &settings(DmftOpts::default(), Matrix::zeros_shape(3, 3)),
        );
        let mut nan = Matrix::zeros_shape(2, 2);
        nan.set(0, 1, Complex::new(f64::NAN, 0.0));
        nan.set(1, 0, -Complex::new(f64::NAN, 0.0));
        refused(&plain(given()), 1.0, &settings(DmftOpts::default(), nan));
        // no Matsubara index
        let none = none(2, 0);
        refused(
            &problem(&space, &ids, &none, &none, &case, given()),
            1.0,
            &settings(DmftOpts::default(), empty),
        );
    }
}
