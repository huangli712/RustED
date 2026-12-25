//
// Project : RustED (风荷)
// File    : src/impurity/lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver on the lowest eigenpairs of the blocks,
//           the resolvents by the Arnoldi factorization
//

use fir::complex::Complex;

use crate::error::Error;
use crate::impurity::problem::ImpurityProblem;
use crate::impurity::{ImpurityInput, ImpurityOutput, ImpuritySolver};
use crate::krylov::EigensolverOpts;

use crate::budget::VECTOR_BUDGET;

use crate::greens::iomega;
use crate::impurity::conserved::conserved_blocks;
use crate::impurity::correlators::correlators;
use crate::impurity::dyson::output;
use crate::impurity::problem::impurity_problem;

/// The impurity solver on the lowest eigenpairs of the blocks, for an
/// impurity whose full spectrum is out of reach. The thermally relevant
/// eigenpairs of every conserved block come from a Lanczos enumeration by
/// the rule of the weight, `cutoff` and `max_states`: the blocks in the
/// order of their lowest state, in a block the states in ascending order
/// up to the first one the `cutoff` leaves out. The Matsubara and the
/// retarded Green's functions are the sums of the resolvents
/// `q(z) = <u | (z - H)^-1 | u'>` of the Hamiltonian between the starts
/// `c^dag |n>` and `c |n>` of the kept states `|n>`, on the blocks the
/// starts land in. A start gives one Arnoldi factorization, whose
/// shifted Krylov spaces solve every frequency at once, and every
/// resolvent is certified by its true residual (`arnoldi_resolvent`):
/// the solve fails when one is not. The bath of the impurity modes, the
/// Weiss field and the self-energy are those of `FullSpectrumSolver`.
///
/// The kept states are normalized by their own partition function and
/// the weight of the states left out is not corrected:
/// `LanczosReport::omitted` is a conditional estimate of it, not a
/// certificate. A start is dropped when its vector vanishes; the
/// `krylov` at least the dimension of a target block makes its
/// resolvents exact, and brings back none of the states left out.
#[derive(Clone, Debug)]
pub struct LanczosSolver {
    /// The rule of the kept states: a state of shifted weight at most
    /// `cutoff Z_0` is left out, `Z_0` the sum over the blocks of the
    /// shifted weights of their lowest states. A state of normalized
    /// weight above `cutoff / (1 - N cutoff)` is kept, `N` the number
    /// of the blocks: the rule of the normalized weight itself while
    /// `cutoff` is far below `1 / N`. Finite, in `[0, 1)`, `1e-9` by
    /// default.
    pub cutoff: f64,

    /// The largest number of kept states over all the blocks. The blocks
    /// are taken in the order of their lowest state, the one of the
    /// ground state first, so the limit leaves out the blocks of the
    /// least weight: the report tells by `capped` that the limit ended
    /// the enumeration. A positive number, `20` by default. A small
    /// limit keeps the ground state and the states about it only, and
    /// may leave whole sectors out. Raise it until `capped` is false.
    pub max_states: usize,

    /// The largest number of Krylov vectors of the Arnoldi factorization
    /// of a start, its basis at most. A positive number, `200` by
    /// default. The basis a resolvent needs grows with the width of the
    /// spectrum and shrinks with the distance of the lowest Matsubara
    /// point from the real axis, for the `tolerance` of `1e-10` at
    /// `beta = 20`: on the blocks of 1,225 states of six bath levels
    /// per spin the worst residual of a start is `8.6e-7` on 200
    /// vectors and `1.9e-11` on 400; on the blocks of 15,876 states of
    /// eight bath levels per spin it is `4.2e-8` on 200 vectors and
    /// `6.1e-10` on 400, and the start is certified on 512. The default
    /// then ends in `Error::NotConverged`, and `krylov` is to be raised.
    pub krylov: usize,

    /// The true residual a resolvent is certified to, relative to the
    /// norm of its start. Finite and positive, `1e-10` by default.
    pub tolerance: f64,

    /// The bytes the Arnoldi bases, the projected matrices and the
    /// solutions may take. `VECTOR_BUDGET` by default.
    pub budget: usize,

    /// The options of the Lanczos searches for the lowest eigenpairs.
    pub lanczos: EigensolverOpts,
}

impl LanczosSolver {
    /// The options of the solver and the real axis of the `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `cutoff` that is not finite
    /// and in `[0, 1)`, for no state and for no Krylov vector allowed,
    /// and for real frequencies without a finite and positive `eta`.
    fn check(&self, input: &ImpurityInput) -> Result<(), Error> {
        if !self.cutoff.is_finite() || !(0.0..1.0).contains(&self.cutoff) {
            return Err(Error::InvalidInput(format!(
                "LanczosSolver: the cutoff must be finite and in [0, 1), got {}",
                self.cutoff
            )));
        }
        if self.max_states == 0 {
            return Err(Error::InvalidInput(
                "LanczosSolver: at least one state is kept".to_owned(),
            ));
        }
        if self.krylov == 0 {
            return Err(Error::InvalidInput(
                "LanczosSolver: at least one Krylov vector".to_owned(),
            ));
        }
        if !input.omega.is_empty() && !(input.eta.is_finite() && input.eta > 0.0) {
            return Err(Error::InvalidInput(format!(
                "LanczosSolver: the real axis needs a finite and positive eta, got {}",
                input.eta
            )));
        }
        Ok(())
    }

    /// `ImpuritySolver::solve`, with the report of what was kept and
    /// what certifies it.
    ///
    /// # Errors
    /// Returns the errors of the options and of `build`, of the Lanczos
    /// searches for the lowest eigenpairs, and the errors of the shifted
    /// solves: `Error::NotConverged` when a resolvent is not certified
    /// within the basis the `krylov` and the `budget` allow.
    pub fn solve_with_report(
        &self,
        input: &ImpurityInput,
    ) -> Result<(ImpurityOutput, LanczosReport), Error> {
        self.check(input)?;
        let ImpurityProblem {
            space,
            hamiltonian,
            baths,
            matrix_bath,
        } = impurity_problem(input)?;
        let blocks = conserved_blocks(&space, &hamiltonian)?;
        let zs: Vec<Complex> = (0..input.delta_iw.len())
            .map(|n| Complex::new(0.0, iomega(input.beta, n as i64)))
            .collect();
        let (g, ret, occupations, report) = correlators(
            &space,
            &hamiltonian,
            &blocks,
            input.modes,
            input.beta,
            &zs,
            input.omega,
            input.eta,
            self,
        )?;
        let found = output(input, baths, matrix_bath, g, ret, || Ok(occupations))?;
        Ok((found, report))
    }
}

impl Default for LanczosSolver {
    /// A `cutoff` of `1e-9`, `20` states, `200` Krylov vectors, a
    /// `tolerance` of `1e-10`, the `VECTOR_BUDGET` and the default Lanczos
    /// options.
    fn default() -> Self {
        LanczosSolver {
            cutoff: 1e-9,
            max_states: 20,
            krylov: 200,
            tolerance: 1e-10,
            budget: VECTOR_BUDGET,
            lanczos: EigensolverOpts::default(),
        }
    }
}

impl ImpuritySolver for LanczosSolver {
    /// # Errors
    /// Returns the errors of `LanczosSolver::solve_with_report`.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        self.solve_with_report(input).map(|(output, _)| output)
    }
}

/// What the solve of `LanczosSolver` kept, and what certifies it.
#[derive(Clone, Copy, Debug)]
pub struct LanczosReport {
    /// The number of the kept eigenpairs, over all the blocks.
    pub kept: usize,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the shifted partition function `Z_K` of the kept
    /// ones: the whole weight of a block left out, and `(D_p - k_p)`
    /// times the weight of the state that ended an entered block, which
    /// counts every state left in it at that weight. A conditional
    /// estimate, not a certificate: it is about `cutoff` times the
    /// dimension of a block that ends by the rule, and the Green's
    /// functions are normalized by `Z_K` alone.
    pub omitted: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,

    /// The largest true residual of a resolvent over the norm of its
    /// start, over every start and every frequency. At most the
    /// `tolerance`: the solve fails otherwise.
    pub max_residual: f64,

    /// The largest deviation, over the frequencies and the pairs of
    /// modes, of `G_ab(z)` from `conj(G_ba(conj z))` and of `F_ab(z)`
    /// from `-F_ba(-z)`. The two sides come from the resolvents of two
    /// different starts, so the figure is a consistency check of the
    /// solves at the level of their residuals; the solve does not fail
    /// on it.
    pub asymmetry: f64,

    /// The products `H x`: the Arnoldi recursions and the certificates,
    /// every start and every round of the bases.
    pub products: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use fir::math::max_abs_diff;

    use crate::basis::{Factor, FactorId, Space, Spin};
    use crate::diagonalization::{DiagOpts, enumerate_by_weight};
    use crate::impurity::{BathMethod, FullSpectrumSolver, SolverMode};

    use crate::diagonalization::diagonalize;
    use crate::grid::uniform_grid;
    use crate::ops::{Elem, Expr};

    /// The space of one orbital, `up` then `down`, and its modes.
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
        .expect("Space::new");
        let modes = vec![FactorId::new(0), FactorId::new(1)];
        (space, modes)
    }

    /// The single impurity Anderson model with three bath levels per spin:
    /// eight modes and 256 states once the bath is built, `U = 4`, `mu = 2`,
    /// `beta = 20`. The hybridization data hold `count` empty matrices: a
    /// star bath given directly does not read their values.
    struct Model {
        space: Space,
        modes: Vec<FactorId>,
        delta: Vec<DenseMat>,
        star: Vec<Vec<(f64, f64)>>,
    }

    impl Model {
        /// The model with `count` Matsubara points.
        fn new(count: usize) -> Self {
            let levels = [(-1.0, 0.5), (0.3, 0.8), (1.2, 0.4)];
            let (space, modes) = atom();
            Model {
                space,
                modes,
                delta: vec![DenseMat::zeros_shape(2, 2); count],
                star: vec![levels.to_vec(), levels.to_vec()],
            }
        }

        /// The problem on the real frequencies `omega` with the `eta`.
        fn input<'a>(&'a self, omega: &'a [f64], eta: f64) -> ImpurityInput<'a> {
            ImpurityInput {
                omega,
                eta,
                bath: BathMethod::Star(&self.star),
                space: &self.space,
                modes: &self.modes,
                delta_iw: &self.delta,
                delta_tau: &[],
                taus: &[],
                grid: &[],
                beta: 20.0,
                mu: 2.0,
                h_int: Expr::new(
                    Complex::from(4.0),
                    vec![Elem::Number(self.modes[0]), Elem::Number(self.modes[1])],
                ),
                mode: SolverMode::Lanczos,
                ensemble: &[],
            }
        }
    }

    /// `max |a - b|` over the matrices of the two lists.
    fn away(a: &[DenseMat], b: &[DenseMat]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| max_abs_diff(x.as_slice(), y.as_slice()))
            .fold(0.0f64, f64::max)
    }

    /// Outside the full spectrum the output carries neither a Lehmann
    /// representation nor a thermal state.
    #[test]
    fn the_lanczos_output_carries_neither_the_lehmann_nor_the_thermal() {
        let model = Model::new(8);
        let output = LanczosSolver::default()
            .solve(&model.input(&[], 0.0))
            .expect("solution");
        assert!(output.lehmann.is_none());
        assert!(output.thermal.is_none());
    }

    /// Three states kept out of 256, those of the largest weight, in two
    /// blocks: the solve sums the origins the enumeration kept and no
    /// other. The
    /// reference is the dense Lehmann sum over the states the enumeration
    /// lists, with both weights at the origin; the full spectrum differs
    /// by the weight left out, and an exact resolvent brings none of it
    /// back.
    #[test]
    fn only_the_kept_states_are_summed() {
        let (beta, count) = (20.0, 12);
        let model = Model::new(count);
        let input = model.input(&[], 0.0);
        let solver = LanczosSolver {
            max_states: 3,
            ..Default::default()
        };
        let (found, report) = solver.solve_with_report(&input).expect("the solution");

        // the states the enumeration kept, read from its result
        let ImpurityProblem {
            space, hamiltonian, ..
        } = impurity_problem(&input).expect("the problem");
        let blocks = conserved_blocks(&space, &hamiltonian).expect("the blocks");
        let kept = enumerate_by_weight(
            &hamiltonian,
            &space,
            &blocks,
            beta,
            solver.cutoff,
            solver.max_states,
            &solver.lanczos,
        )
        .expect("the kept states");
        // the block, the number of its states and their energies
        let listed: Vec<(usize, Vec<f64>)> = kept
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| !block.evals.is_empty())
            .map(|(j, block)| (j, block.evals.clone()))
            .collect();
        assert_eq!(
            report.kept,
            listed.iter().map(|(_, e)| e.len()).sum::<usize>()
        );
        assert_eq!(report.omitted, kept.bound);
        assert_eq!(report.capped, kept.capped);
        assert!(report.capped);
        assert!(report.omitted > 0.0);
        assert!(report.max_residual <= solver.tolerance);

        // the dense spectrum and the weights of the kept states
        let dense = diagonalize(&hamiltonian, &space, &blocks, &DiagOpts::default())
            .expect("the dense spectrum");
        let weight = |energy: f64| (-beta * (energy - kept.emin)).exp();
        let mut partition = 0.0;
        for (_, energies) in &listed {
            partition += energies.iter().map(|&e| weight(e)).sum::<f64>();
        }
        assert!((partition - kept.z_kept).abs() <= 1e-12 * partition);

        // the list is the head of the dense spectrum of its block, and
        // the ground state is in it
        for (j, energies) in &listed {
            let source = dense.index_of(&kept.blocks[*j].basis).expect("the block");
            let spectrum = &dense.blocks()[source].evals;
            for (k, &energy) in energies.iter().enumerate() {
                let gap = (energy - spectrum[k]).abs();
                assert!(gap <= 1e-9, "{energy} against {}", spectrum[k]);
            }
        }
        let ground = dense
            .blocks()
            .iter()
            .filter_map(|block| block.evals.first())
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!((kept.emin - ground).abs() <= 1e-9);

        // the dense Lehmann sum over the listed origins `n`, both weights
        // at the origin: on the annihilation side the states `m` of the
        // blocks `c` sends the block of `n` to, the poles at `E_n - E_m`;
        // on the creation side the states `m` of the block `c^dag` sends
        // it to, the poles at `E_m - E_n`. The two sides merge into the
        // weights `w_m + w_n` of the Lehmann representation only when
        // every state is an origin.
        let annihilate = |mode: FactorId| Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]);
        let z_of = |k: usize| Complex::new(0.0, iomega(beta, k as i64));
        let mut expected = vec![DenseMat::zeros_shape(2, 2); count];
        for (j, energies) in &listed {
            let source = dense.index_of(&kept.blocks[*j].basis).expect("the block");
            // `<m | c_a | n>` per block reached, and `<n | c_a | m>` per
            // block that reaches the block of `n`
            let mut less: Vec<Vec<(usize, DenseMat)>> = Vec::new();
            let mut more: Vec<Vec<(usize, DenseMat)>> = Vec::new();
            for &mode in &model.modes {
                let op = annihilate(mode);
                less.push(dense.connect(&op, source, 0.0).expect("connect"));
                let mut found = Vec::new();
                for from in 0..dense.blocks().len() {
                    let reached = dense.connect(&op, from, 0.0).expect("connect");
                    if let Some((_, matrix)) = reached.into_iter().find(|(to, _)| *to == source) {
                        found.push((from, matrix));
                    }
                }
                more.push(found);
            }
            for &energy in energies {
                let n = dense.blocks()[source]
                    .evals
                    .iter()
                    .position(|e| (e - energy).abs() <= 1e-9)
                    .expect("a kept state");
                let w = weight(energy);
                for a in 0..2 {
                    for (target, first) in &less[a] {
                        for (b, by_b) in less.iter().enumerate() {
                            let Some((_, second)) = by_b.iter().find(|(to, _)| to == target) else {
                                continue;
                            };
                            for (m, &e_m) in dense.blocks()[*target].evals.iter().enumerate() {
                                let kernel = second.get(m, n).conj() * first.get(m, n);
                                let pole = Complex::from(energy - e_m);
                                for (k, matrix) in expected.iter_mut().enumerate() {
                                    let term =
                                        kernel * Complex::from(w / partition) / (z_of(k) - pole);
                                    matrix.add_to(a, b, term);
                                }
                            }
                        }
                    }
                    for (target, first) in &more[a] {
                        for (b, by_b) in more.iter().enumerate() {
                            let Some((_, second)) = by_b.iter().find(|(to, _)| to == target) else {
                                continue;
                            };
                            for (m, &e_m) in dense.blocks()[*target].evals.iter().enumerate() {
                                let kernel = first.get(n, m) * second.get(n, m).conj();
                                let pole = Complex::from(e_m - energy);
                                for (k, matrix) in expected.iter_mut().enumerate() {
                                    let term =
                                        kernel * Complex::from(w / partition) / (z_of(k) - pole);
                                    matrix.add_to(a, b, term);
                                }
                            }
                        }
                    }
                }
            }
        }
        let full = FullSpectrumSolver.solve(&input).expect("the full spectrum");
        let summed = away(&found.g_iw, &expected);
        let left_out = away(&full.g_iw, &expected);
        eprintln!(
            "the solve against the sum over the kept origins {summed:.3e}, \
the full spectrum against it {left_out:.3e}"
        );
        assert!(summed <= 1e-10, "{summed:.3e}");
        assert!(left_out > 1e-6, "{left_out:.3e}");
    }

    /// What the solver cannot use is refused: no state, no Krylov vector, a
    /// cutoff outside `[0, 1)`, the real axis without an `eta`, and a
    /// basis of two vectors that certifies no resolvent.
    #[test]
    fn what_cannot_be_solved_is_refused() {
        let omega = uniform_grid(-4.0, 4.0, 21).expect("the grid");
        let none: Vec<f64> = Vec::new();
        let model = Model::new(4);
        let cases: [(LanczosSolver, &[f64], f64); 7] = [
            (
                LanczosSolver {
                    max_states: 0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LanczosSolver {
                    krylov: 0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LanczosSolver {
                    cutoff: 1.0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LanczosSolver {
                    cutoff: -0.1,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LanczosSolver {
                    cutoff: f64::NAN,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (LanczosSolver::default(), &omega, 0.0),
            (LanczosSolver::default(), &omega, f64::INFINITY),
        ];
        for (solver, omega, eta) in cases {
            let input = model.input(omega, eta);
            let found = solver.solve_with_report(&input).expect_err("refused");
            // by the checks of the solver, not by a layer behind them
            let Error::InvalidInput(message) = &found else {
                panic!("{found}");
            };
            assert!(message.starts_with("LanczosSolver: "), "{found}");
        }
        // a basis of two vectors: the resolvents are not certified
        let input = model.input(&[], 0.0);
        let found = LanczosSolver {
            krylov: 2,
            ..Default::default()
        }
        .solve_with_report(&input)
        .expect_err("not converged");
        assert!(matches!(found, Error::NotConverged { .. }), "{found}");
    }
}
