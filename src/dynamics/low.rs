//
// Project : RustED (风荷)
// File    : src/dynamics/low.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical correlations of the enumerated low-energy states
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::budget::MemoryLimits;
use crate::dynamics::operator_pair::OperatorPair;
use crate::dynamics::state_spectrum::StateSpectrumRequest;
use crate::dynamics::{DynamicalSpectrum, DynamicsTerminator};
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::sampling::SampleEstimate;

use crate::budget::VECTOR_BUDGET;

use crate::blocks::check_blocks;
use crate::diagonalization::diagonalize_thermal;
use crate::dynamics::state_spectrum::start_spectra;
use crate::krylov::check_krylov;
use crate::lineshape::check_broadening;
use crate::spectral::{check_betas, check_frequency};

/// The options of `dynamics_low`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsLowOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// The options of the eigenpair searches of the ground level and of the
    /// low states.
    pub eigensolver: EigensolverOpts,
}

impl Default for DynamicsLowOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// no terminator, the budget of the vectors, the cutoff `1e-9`,
    /// twenty low states and the default options of the eigenpair searches.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            terminator: DynamicsTerminator::Open,
            budget: VECTOR_BUDGET,
            cutoff: 1e-9,
            max_states: 20,
            eigensolver: EigensolverOpts::default(),
        }
    }
}

/// The dynamical correlation function of the operators `a` and `b` over
/// the low states of the Hamiltonian `h` on the `blocks` of `space`, at
/// every inverse temperature of `betas` and every frequency of `omega`,
/// in their order: the function of `dynamics_zero` with the states `|n>`
/// the low states `diagonalize_thermal` keeps, at the smallest inverse
/// temperature, and the weights
/// `p_n = e^{-beta e_n} / Z_kept`, `e_n` the energy above the lowest
/// one kept. Only the kept subspace is traced. `truncation` gives the
/// conditional bound on the omitted weight at each inverse temperature.
///
/// The blocks `a` and `b^dag` map a block of the low states into must be
/// among the `blocks`. `integrated_weight` is the real part of
/// `sum_n p_n <w_n|v_n>`. The sampling errors are zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for what
/// `dynamics_zero` refuses, for no inverse temperature or one that is
/// not finite and non-negative, and the errors of `diagonalize_thermal`;
/// `Error::CapacityExceeded` when a Krylov basis does not fit
/// `opts.budget`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsLowOpts,
) -> Result<DynamicalSpectrum, Error> {
    const CALLER: &str = "dynamics_low";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(space, blocks, CALLER)?;
    let limits = MemoryLimits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    // the low states with their energies above the lowest one kept
    let smallest = betas.iter().copied().fold(f64::INFINITY, f64::min);
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        smallest,
        opts.cutoff,
        opts.max_states,
        &opts.eigensolver,
    )?;
    let truncation: Vec<_> = betas
        .iter()
        .map(|&beta| found.truncation_at(beta))
        .collect();
    let states: Vec<(usize, Vec<Complex>, f64)> = found
        .blocks
        .into_iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .evals
                .into_iter()
                .zip(block.evecs)
                .map(move |(energy, state)| (b, state, energy))
        })
        .collect();
    let operators = OperatorPair::new(a, b);
    let call = StateSpectrumRequest {
        caller: CALLER,
        h,
        space,
        omega,
        krylov: opts.krylov,
        broadening: opts.broadening,
        terminator: opts.terminator,
        budget: opts.budget,
        limits,
    };
    let spectra = start_spectra(&call, blocks, &operators, &states)?;
    // the weights of the low states at every inverse temperature, their
    // energies above the lowest one kept
    let mut value = Vec::with_capacity(betas.len());
    let mut integrated_weight = Vec::with_capacity(betas.len());
    for retained in &truncation {
        let beta = retained.beta;
        let mut at = vec![Complex::ZERO; omega.len()];
        let mut trace = Complex::ZERO;
        for (spectrum, (_, _, energy)) in spectra.iter().zip(&states) {
            let weight = (-beta * (energy - retained.emin)).exp() / retained.z_kept;
            for (x, &y) in at.iter_mut().zip(&spectrum.value) {
                *x += y.scale(weight);
            }
            trace += spectrum.weight.scale(weight);
        }
        value.push(at);
        integrated_weight.push(SampleEstimate {
            mean: trace.re,
            error: 0.0,
        });
    }
    DynamicalSpectrum {
        omega: omega.to_vec(),
        value,
        sampling_error: vec![vec![0.0; omega.len()]; betas.len()],
        integrated_weight,
        truncation,
    }
    .checked_means(CALLER)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::linalg::DenseMat;

    use fir::linalg::slice_dotc;
    use fir::math::{grid, lorentzian};

    use crate::dense::MatrixExt;
    use crate::dynamics::DynamicsZeroOpts;
    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::operators::{Elem, SpinComponent};

    use crate::dense::eigh;
    use crate::dynamics::dynamics_zero;
    use crate::operators::spin_scattering;
    use crate::testing::{
        agree_complex, agree_real, applied, chain, eta, fock_blocks, hopping, hubbard, lehmann_sum,
        spinless, strong, sz, thermal_states,
    };

    /// The options of `dynamics_low` with the settings `opts` gives
    /// `dynamics_zero`: the same Krylov vectors, broadening, terminator,
    /// budget and eigensolver options.
    fn low_of(opts: &DynamicsZeroOpts) -> DynamicsLowOpts {
        DynamicsLowOpts {
            krylov: opts.krylov,
            broadening: opts.broadening,
            terminator: opts.terminator,
            budget: opts.budget,
            eigensolver: opts.eigensolver.clone(),
            ..DynamicsLowOpts::default()
        }
    }

    #[test]
    fn the_hottest_temperature_sets_the_enumeration() {
        let (space, ..) = spinless(1, 0.0);
        let blocks = fock_blocks(&space);
        let n = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let betas = [0.0, 30.0];
        let opts = DynamicsLowOpts::default();
        let found = dynamics_low(&n, &space, &blocks, &betas, &n, None, &[0.0], &opts)
            .expect("dynamics_low");
        assert_eq!(found.truncation.len(), betas.len());
        for (k, beta) in betas.into_iter().enumerate() {
            assert_eq!(found.truncation[k].beta, beta);
            assert_eq!(found.truncation[k].kept_states, 2);
            let expected = 1.0 / (1.0 + beta.exp());
            assert!(
                (found.integrated_weight[k].mean - expected).abs() < 1e-12 * expected,
                "{found:?}"
            );
        }
    }

    /// The low states: on the chain of ten sites, where three states
    /// carry the weight at `beta = 50`, `dynamics_low` is
    /// `dynamics_zero` within `1e-8`. On the Hubbard dimer, whose first
    /// excitation lies `1.53` above the ground state, at `beta = 2` with
    /// the cutoff `0` every one of the sixteen states is kept and the
    /// function is the thermal average over them to `1e-10`.
    #[test]
    fn the_low_states() {
        // the chain of ten sites: 252 states, more than the limit of the
        // states kept, so the rule of the weight decides
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let omega = grid(-1.0, 2.0, 0.05);
        let opts = DynamicsZeroOpts {
            krylov: sector.len(),
            broadening: Broadening::Lorentzian(0.2),
            ..DynamicsZeroOpts::default()
        };
        let zero =
            dynamics_zero(h, space, &blocks, &sz(0), None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(
            h,
            space,
            &blocks,
            &[50.0],
            &sz(0),
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the chain at beta = 50",
        );
        assert!((low.integrated_weight[0].mean - zero.integrated_weight[0].mean).abs() <= 1e-8);

        // the Hubbard dimer: sixteen states
        let (space, h) = hubbard(2, 2.0, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let a = hopping(0, 1);
        let omega = grid(-2.0, 2.0, 0.05);
        let opts = DynamicsZeroOpts {
            krylov: 16,
            broadening: Broadening::Lorentzian(0.1),
            ..DynamicsZeroOpts::default()
        };
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(
            &h,
            &space,
            &blocks,
            &[50.0],
            &a,
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the dimer at beta = 50",
        );
        assert!((low.integrated_weight[0].mean - zero.integrated_weight[0].mean).abs() <= 1e-8);

        let whole = Sector::new(&space, &[]).expect("sector");
        assert_eq!(whole.len(), 16);
        let expected = lehmann_sum(
            &h,
            &a,
            None,
            &space,
            &thermal_states(&h, &space, &whole, 2.0),
            (&whole, &whole),
            (&omega, eta(opts.broadening)),
        );
        let opts = DynamicsLowOpts {
            cutoff: 0.0,
            ..low_of(&opts)
        };
        let low = dynamics_low(&h, &space, &blocks, &[2.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &expected,
            1e-10,
            "the thermal average at beta = 2",
        );
        let dense = a.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let squared = dense.matmul(&dense);
        let norm: f64 = thermal_states(&h, &space, &whole, 2.0)
            .iter()
            .map(|(_, state, weight)| weight * slice_dotc(state, &applied(&squared, state)).re)
            .sum();
        assert!(
            (low.integrated_weight[0].mean - norm).abs() <= 1e-10,
            "{} against {norm}",
            low.integrated_weight[0].mean
        );
    }

    /// The Hubbard atom at half filling has a twofold degenerate ground
    /// level: `a = n_up` maps one of its states onto itself and the
    /// other to nothing, so the trace over the level, each state with
    /// the weight `1 / 2`, is a line of weight `1 / 2` at zero
    /// frequency: by `dynamics_zero`, and by `dynamics_low` at `beta =
    /// 50`, where the other blocks are skipped.
    #[test]
    fn the_ground_level_is_traced_over_its_states() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let a = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let omega = grid(-1.0, 1.0, 0.05);
        let opts = DynamicsZeroOpts::default();
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let expected: Vec<Complex> = omega
            .iter()
            .map(|&omega| Complex::from(0.5 * lorentzian(omega, 0.0, eta(opts.broadening))))
            .collect();
        agree_complex(&zero.value[0], &expected, 1e-12, "the line of weight 1 / 2");
        assert_eq!(zero.integrated_weight[0].mean, 0.5);
        let low = dynamics_low(
            &h,
            &space,
            &blocks,
            &[50.0],
            &a,
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-10,
            "the low states at beta = 50",
        );
        assert!((low.integrated_weight[0].mean - 0.5).abs() <= 1e-10);
    }

    /// Detailed balance on the lines of the open Heisenberg chain of
    /// eight sites at `beta = 2`, every state of its nine sectors of
    /// `S^z` kept, `q = pi / 2`:
    /// `S_a(-omega) = e^{-beta omega} S_{a^dag}(omega)` with
    /// `a = S^+_q`, so `a^dag = S^-_{-q}`. The spectra of `dynamics_low`
    /// at the positions of the lines, with the half width `1e-7`, are
    /// the Lehmann sums of the dense lines within `1e-10` of the largest
    /// value of a spectrum, which pins the weight of every line: the
    /// weight of a weak line is rounded as the square of the components
    /// of its eigenvector is, so the tolerance is not relative to each
    /// value. The dense lines balance.
    #[test]
    fn detailed_balance_holds_on_the_lines() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        // the nine sectors of the spin projection, from `- 4` to `4`
        let sectors: Vec<Sector> = (-4..=4)
            .map(|z| Sector::new(space, &[Charge::Sz2(2 * z)]).expect("sector"))
            .collect();
        let blocks: Vec<BlockBasis> = sectors.iter().cloned().map(BlockBasis::Fock).collect();
        let sites: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..8).map(|site| site as f64).collect();
        let a = spin_scattering(space, &sites, &positions, PI / 2.0, SpinComponent::Plus)
            .expect("operator");
        let raised = a.dagger();
        let beta = 2.0;

        // the dense eigenstates of every sector and the canonical weights
        let dense: Vec<(Vec<f64>, DenseMat)> = sectors
            .iter()
            .map(|sector| {
                let block = h.assemble(space, sector, sector, 0.0).expect("assemble");
                eigh(&block).expect("eigh")
            })
            .collect();
        let emin = dense
            .iter()
            .flat_map(|(e, _)| e.iter().copied())
            .fold(f64::INFINITY, f64::min);
        let weights: Vec<Vec<f64>> = dense
            .iter()
            .map(|(e, _)| {
                e.iter()
                    .map(|energy| (-beta * (energy - emin)).exp())
                    .collect()
            })
            .collect();
        let z: f64 = weights.iter().flatten().sum();
        // the lines of `sum_n p_n sum_m |<m|op|n>|^2 delta(omega - (E_m
        // - E_n))`, `op` taking every sector into the one above it or
        // into the one below it: a pair of states enters by its strength
        // alone, the same pair giving a line of each spectrum
        let lines = |op: &Expr, raising: bool| -> Vec<(f64, f64)> {
            let mut all = Vec::new();
            let pairs: Vec<(usize, usize)> = if raising {
                (0..sectors.len() - 1).map(|s| (s, s + 1)).collect()
            } else {
                (1..sectors.len()).map(|s| (s, s - 1)).collect()
            };
            for (s, t) in pairs {
                let link = op
                    .assemble(space, &sectors[s], &sectors[t], 0.0)
                    .expect("assemble");
                let on = dense[t].1.adjoint().matmul(&link).matmul(&dense[s].1);
                for (n, &energy_n) in dense[s].0.iter().enumerate() {
                    for (m, &energy_m) in dense[t].0.iter().enumerate() {
                        let strength = on.get(m, n).abs_sqr();
                        if strength > 1e-22 {
                            all.push((energy_m - energy_n, strength * weights[s][n] / z));
                        }
                    }
                }
            }
            strong(&all, 0.0)
        };
        // `a` raises the spin projection, `a^dag` lowers it
        let (of_a, of_raised) = (lines(&a, true), lines(&raised, false));
        assert!(!of_a.is_empty() && !of_raised.is_empty());

        // detailed balance on the dense lines: every line at `omega > 0`
        // of the one has its twin at `-omega` in the other
        let balance = |positive: &[(f64, f64)], negative: &[(f64, f64)], what: &str| {
            for &(omega, weight) in positive {
                if omega <= 0.0 {
                    continue;
                }
                let twin = negative
                    .iter()
                    .find(|&&(at, _)| (at + omega).abs() <= 1e-9)
                    .map(|line| line.1)
                    .expect("the twin line");
                assert!(
                    (twin - (-beta * omega).exp() * weight).abs() <= 1e-10 * weight,
                    "{what}: at {omega}: {twin} against {}",
                    (-beta * omega).exp() * weight
                );
            }
        };
        balance(
            &of_a,
            &of_raised,
            "S_a(-omega) against e^{-beta omega} S_{a^dag}(omega)",
        );
        balance(
            &of_raised,
            &of_a,
            "S_{a^dag}(-omega) against e^{-beta omega} S_a(omega)",
        );

        // the spectra of the library at the positions of the lines: each
        // is the Lehmann sum of the dense lines
        let mut at: Vec<f64> = of_a.iter().chain(&of_raised).map(|line| line.0).collect();
        at.sort_by(f64::total_cmp);
        at.dedup_by(|x, y| (*x - *y).abs() <= 1e-9);
        let opts = DynamicsLowOpts {
            krylov: 70,
            broadening: Broadening::Lorentzian(1e-7),
            cutoff: 0.0,
            max_states: 256,
            ..DynamicsLowOpts::default()
        };
        for (op, told_lines, what) in [(&a, &of_a, "S_a"), (&raised, &of_raised, "S_{a^dag}")] {
            let found = dynamics_low(h, space, &blocks, &[beta], op, None, &at, &opts)
                .expect("dynamics_low");
            let expected: Vec<f64> = at
                .iter()
                .map(|&omega| {
                    told_lines
                        .iter()
                        .map(|&(position, weight)| weight * lorentzian(omega, position, 1e-7))
                        .sum()
                })
                .collect();
            let tolerance = 1e-10 * expected.iter().copied().fold(1.0, f64::max);
            let spectrum: Vec<f64> = found.value[0].iter().map(|x| x.re).collect();
            agree_real(&spectrum, &expected, tolerance, what);
        }
    }
}
