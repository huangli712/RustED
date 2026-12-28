//
// Project : RustED (风荷)
// File    : src/impurity/low_energy.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver on the lowest eigenpairs of the blocks,
//           the resolvents by the Arnoldi factorization
//

use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;
use crate::hilbert::FactorId;
use crate::impurity::input::ImpurityInput;
use crate::impurity::output::{ImpurityOutput, LowEnergyReport};
use crate::impurity::problem::ImpurityProblem;
use crate::impurity::solver::ImpuritySolver;
use crate::krylov::{ArnoldiOpts, EigensolverOpts};
use crate::operators::Elem;

use crate::budget::VECTOR_BUDGET;

use crate::assembly::apply_elem;
use crate::diagonalization::diagonalize_thermal;
use crate::impurity::output::output;
use crate::impurity::problem::impurity_problem;
use crate::impurity::resolvent_green::resolvent_green;
use crate::symmetry::conserved_blocks;

/// The impurity solver on the lowest eigenpairs of the blocks, for an
/// impurity whose full spectrum is out of reach. The thermally relevant
/// eigenpairs are enumerated globally in ascending energy until the
/// total omitted bound meets `cutoff` or the cap `max_states` is reached.
/// The Matsubara and the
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
/// `LowEnergyReport::omitted` is a conditional estimate of it, not a
/// certificate. A start is dropped when its vector vanishes; the
/// `krylov` at least the dimension of a target block makes its
/// resolvents exact, and brings back none of the states left out.
#[derive(Clone, Debug)]
pub struct LowEnergySolver {
    /// Target ratio of the omitted weight to the retained weight over
    /// all blocks. Finite, in `[0, 1)`, `1e-9` by default.
    pub cutoff: f64,

    /// Maximum number of retained states across all sectors. A positive
    /// number, `20` by default. A hard cap can cut a degenerate level;
    /// increase the limit if the reported `capped` flag is set.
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

    /// The options of the eigensolver for the lowest eigenpairs.
    pub eigensolver: EigensolverOpts,
}

impl LowEnergySolver {
    /// The options of the solver and the real axis of the `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `cutoff` that is not finite
    /// and in `[0, 1)`, for no state and for no Krylov vector allowed,
    /// and for real frequencies without a finite and positive `eta`.
    fn check(&self, input: &ImpurityInput) -> Result<(), Error> {
        if !self.cutoff.is_finite() || !(0.0..1.0).contains(&self.cutoff) {
            return Err(Error::InvalidInput(format!(
                "LowEnergySolver: the cutoff must be finite and in [0, 1), got {}",
                self.cutoff
            )));
        }
        if self.max_states == 0 {
            return Err(Error::InvalidInput(
                "LowEnergySolver: at least one state is kept".to_owned(),
            ));
        }
        if self.krylov == 0 {
            return Err(Error::InvalidInput(
                "LowEnergySolver: at least one Krylov vector".to_owned(),
            ));
        }
        input.check_real_axis("LowEnergySolver")
    }

    /// `ImpuritySolver::solve`, with the report of what was kept and
    /// what certifies it.
    ///
    /// # Errors
    /// Returns the errors of the options and of `impurity_problem`, of the
    /// searches for the lowest eigenpairs, and the errors of the shifted
    /// solves: `Error::NotConverged` when a resolvent is not certified
    /// within the basis the `krylov` and the `budget` allow.
    pub fn solve_with_report(
        &self,
        input: &ImpurityInput,
    ) -> Result<(ImpurityOutput, LowEnergyReport), Error> {
        self.check(input)?;
        let ImpurityProblem {
            space,
            hamiltonian,
            bath,
        } = impurity_problem(input)?;
        let blocks = conserved_blocks(&space, &hamiltonian)?;
        let kept = diagonalize_thermal(
            &hamiltonian,
            &space,
            &blocks,
            input.beta,
            self.cutoff,
            self.max_states,
            &self.eigensolver,
        )?;
        let opts = ArnoldiOpts {
            krylov: self.krylov,
            tolerance: self.tolerance,
            budget: self.budget,
        };
        let (g, ret, report) = resolvent_green(&kept, &hamiltonian, input, opts)?;
        let found = output(input, bath, g, ret, Some(report), || {
            Ok(occupations(&kept, input.modes))
        })?;
        Ok((found, report))
    }
}

impl Default for LowEnergySolver {
    /// A `cutoff` of `1e-9`, `20` states, `200` Krylov vectors, a
    /// `tolerance` of `1e-10`, the `VECTOR_BUDGET` and the default eigensolver
    /// options.
    fn default() -> Self {
        LowEnergySolver {
            cutoff: 1e-9,
            max_states: 20,
            krylov: 200,
            tolerance: 1e-10,
            budget: VECTOR_BUDGET,
            eigensolver: EigensolverOpts::default(),
        }
    }
}

impl ImpuritySolver for LowEnergySolver {
    /// # Errors
    /// Returns the errors of `LowEnergySolver::solve_with_report`.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        self.solve_with_report(input).map(|(output, _)| output)
    }
}

/// The thermal average of each mode's number operator over the kept states.
fn occupations(kept: &ThermalSpectrum, modes: &[FactorId]) -> Vec<f64> {
    let mut occupations = vec![0.0; modes.len()];
    for block in &kept.blocks {
        for (&energy, state) in block.evals.iter().zip(&block.evecs) {
            let weight = (-kept.beta * (energy - kept.emin)).exp();
            for (a, &mode) in modes.iter().enumerate() {
                let found: f64 = block
                    .basis
                    .sector()
                    .states()
                    .iter()
                    .zip(state)
                    .filter(|(basis, _)| {
                        apply_elem(&kept.space, **basis, Elem::Annihilate(mode)).is_some()
                    })
                    .map(|(_, amplitude)| amplitude.abs_sqr())
                    .sum();
                occupations[a] += weight * found;
            }
        }
    }
    for occupation in &mut occupations {
        *occupation /= kept.z_kept;
    }
    occupations
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;

    use fir::math::{iomega, linspace, max_abs_diff};

    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Factor, Space, Spin};
    use crate::impurity::{BathMethod, FullSpectrumSolver};
    use crate::operators::Expr;

    use crate::diagonalization::diagonalize;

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
    fn the_low_energy_output_carries_neither_the_lehmann_nor_the_thermal() {
        let model = Model::new(8);
        let output = LowEnergySolver::default()
            .solve(&model.input(&[], 0.0))
            .expect("solution");
        assert!(output.lehmann.is_none());
        assert!(output.thermal.is_none());
        assert!(output.low_energy_report.is_some());
    }

    /// Complex hopping distinguishes the particle and hole transposes and
    /// the two conjugate shifts on the retarded axis.
    #[test]
    fn complex_hopping_keeps_the_phase_of_the_retarded_spectrum() {
        let (space, modes) = atom();
        let hop = Complex::new(0.0, 0.5);
        let input = ImpurityInput {
            space: &space,
            modes: &modes,
            delta_iw: &[DenseMat::zeros(2)],
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta: std::f64::consts::PI,
            mu: 0.0,
            h_int: Expr::new(
                hop,
                vec![Elem::Create(modes[0]), Elem::Annihilate(modes[1])],
            ) + Expr::new(
                hop.conj(),
                vec![Elem::Create(modes[1]), Elem::Annihilate(modes[0])],
            ),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[-0.4, 0.4],
            eta: 0.25,
        };
        let exact = FullSpectrumSolver.solve(&input).expect("full spectrum");
        let found = LowEnergySolver::default()
            .solve(&input)
            .expect("low energies");
        assert!(away(&found.g_iw, &exact.g_iw) < 1e-12);
        assert!(away(&found.g_omega, &exact.g_omega) < 1e-12);
        assert!(away(&found.a_omega, &exact.a_omega) < 1e-12);
        assert!(found.low_energy_report.expect("report").asymmetry < 1e-12);
        for (&omega, a) in input.omega.iter().zip(&found.a_omega) {
            let pole = |eps: f64| input.eta / ((omega - eps).powi(2) + input.eta.powi(2));
            let expected = (pole(0.5) - pole(-0.5)) / (2.0 * std::f64::consts::PI);
            assert!((a.get(0, 1) - Complex::new(0.0, expected)).abs() < 1e-12);
            assert_eq!(a.get(1, 0), a.get(0, 1).conj());
        }
    }

    /// Keep the lowest three states out of 256, across blocks. The
    /// solve sums the origins the enumeration kept and no
    /// other. The
    /// reference is the dense Lehmann sum over the states the enumeration
    /// lists, with both weights at the origin; the full spectrum differs
    /// by the weight left out, and an exact resolvent brings none of it
    /// back.
    #[test]
    fn only_the_kept_states_are_summed() {
        let model = Model::new(12);
        for beta in [20.0, 10.0] {
            check_kept(&model, beta);
        }
    }

    fn check_kept(model: &Model, beta: f64) {
        let mut input = model.input(&[], 0.0);
        input.beta = beta;
        let count = input.delta_iw.len();
        let solver = LowEnergySolver {
            max_states: 3,
            ..Default::default()
        };
        let (found, report) = solver.solve_with_report(&input).expect("the solution");
        assert_eq!(found.low_energy_report, Some(report));

        // the states the enumeration kept, read from its result
        let ImpurityProblem {
            space, hamiltonian, ..
        } = impurity_problem(&input).expect("the problem");
        let blocks = conserved_blocks(&space, &hamiltonian).expect("the blocks");
        let kept = diagonalize_thermal(
            &hamiltonian,
            &space,
            &blocks,
            beta,
            solver.cutoff,
            solver.max_states,
            &solver.eigensolver,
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
        let dense = diagonalize(
            &hamiltonian,
            &space,
            &blocks,
            &DiagonalizationOpts::default(),
        )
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
        // A global energy cap omits less weight at beta=20 than the old
        // block-by-block cap. At beta=10 the omitted signal is still large.
        if beta == 10.0 {
            assert!(left_out > 1e-6, "{left_out:.3e}");
        } else {
            assert!(
                left_out > 100.0 * summed && left_out < 1e-6,
                "{left_out:.3e}"
            );
        }
    }

    /// What the solver cannot use is refused: no state, no Krylov vector, a
    /// cutoff outside `[0, 1)`, the real axis without an `eta`, and a
    /// basis of two vectors that certifies no resolvent.
    #[test]
    fn what_cannot_be_solved_is_refused() {
        let omega = linspace(-4.0, 4.0, 21);
        let none: Vec<f64> = Vec::new();
        let model = Model::new(4);
        let cases: [(LowEnergySolver, &[f64], f64); 7] = [
            (
                LowEnergySolver {
                    max_states: 0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LowEnergySolver {
                    krylov: 0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LowEnergySolver {
                    cutoff: 1.0,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LowEnergySolver {
                    cutoff: -0.1,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (
                LowEnergySolver {
                    cutoff: f64::NAN,
                    ..Default::default()
                },
                &none,
                0.0,
            ),
            (LowEnergySolver::default(), &omega, 0.0),
            (LowEnergySolver::default(), &omega, f64::INFINITY),
        ];
        for (solver, omega, eta) in cases {
            let input = model.input(omega, eta);
            let found = solver.solve_with_report(&input).expect_err("refused");
            // by the checks of the solver, not by a layer behind them
            let Error::InvalidInput(message) = &found else {
                panic!("{found}");
            };
            assert!(message.starts_with("LowEnergySolver: "), "{found}");
        }
        // a basis of two vectors: the resolvents are not certified
        let input = model.input(&[], 0.0);
        let found = LowEnergySolver {
            krylov: 2,
            ..Default::default()
        }
        .solve_with_report(&input)
        .expect_err("not converged");
        assert!(matches!(found, Error::NotConverged { .. }), "{found}");
    }
}
