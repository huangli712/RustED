//
// Project : RustED (风荷)
// File    : src/stochastic/ftlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options, the result and the entries of the finite-
//           temperature Lanczos method
//

use std::mem::size_of;

#[cfg(test)]
use std::cell::RefCell;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::Expr;
use crate::shard::Shard;

use crate::budget::DENSE_BUDGET;

use super::ftlm_reduce::Data;
use super::{Held, Limits, Path, SampleEstimate, StartKind};

use super::ftlm_block::take_block_ftlm;
use super::ftlm_reduce::assemble;
use super::{samples_of, uncountable};

#[cfg(test)]
use super::at_once;

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    pub(super) static DISPATCHED: RefCell<Vec<(Path, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The options of the finite-temperature Lanczos method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FtlmOpts {
    /// Start vectors per block, ignored for `StartKind::Basis`: at least two
    /// for `StartKind::Random`, whose standard errors need them.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the exponentials of the Hamiltonian are exact for
    /// the dimension on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// The start vectors.
    pub start: StartKind,

    /// Seed of the pseudo-random generator of `StartKind::Random`.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time: the Krylov bases are kept when
    /// they fit, otherwise the three-term recurrence without them is used.
    pub budget: usize,
}

impl Default for FtlmOpts {
    fn default() -> Self {
        Self {
            samples: 100,
            krylov: 200,
            start: StartKind::Random,
            seed: 0x2545_F491_4F6C_DD1D,
            budget: DENSE_BUDGET,
        }
    }
}

/// The thermodynamic sums and the expectation values at one inverse
/// temperature, by `ftlm`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ftlm {
    /// The inverse temperature.
    pub beta: f64,

    /// The lowest Ritz value met, `E_min`, the reference of the shifted
    /// sums.
    pub emin: f64,

    /// `Z e^{beta E_min}`: the partition function on the scale of the
    /// reference.
    pub partition: SampleEstimate,

    /// The internal energy `E = -d ln Z / d beta`.
    pub energy: SampleEstimate,

    /// The free energy `F = -ln Z / beta`; `None` at `beta = 0`.
    pub free: Option<SampleEstimate>,

    /// The entropy `S = ln Z + beta E`, in units of `k_B`.
    pub entropy: SampleEstimate,

    /// The heat capacity `C = beta^2 (<E^2> - <E>^2)`, in units of
    /// `k_B`.
    pub heat: SampleEstimate,

    /// `<O>` of every observable, in the order they are given.
    pub observables: Vec<SampleEstimate>,
}

/// What one start vector `r` adds to the traces, per inverse
/// temperature: `<r| e^{-beta (H - shift)} |r>`, the first two moments of
/// the shifted energy and `<r| O e^{-beta (H - shift)} |r>` per
/// observable, `shift` the lowest Ritz value of the vector.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Contribution {
    /// The lowest Ritz value of the start vector.
    pub(super) shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    pub(super) rows: Vec<Vec<f64>>,
}

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct FtlmCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a FtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Progression {
    /// The smallest number taken.
    first: usize,

    /// The step from one number taken to the next.
    step: usize,

    /// The number of the start vectors taken.
    pub(super) count: usize,
}

impl Progression {
    /// The `k`-th number taken.
    pub(super) fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The numbers of the start vectors the `shard` takes among the
    /// `count` of the block at the position `b` of the complete list:
    /// those with `(b + i) % shard.count == shard.index`, judged by a
    /// modular addition that cannot overflow.
    pub(super) fn of(b: usize, count: usize, shard: Shard) -> Progression {
        let step = shard.count();
        let first = (shard.index() + step - b % step) % step;
        Progression {
            first,
            step,
            count: if first < count {
                (count - first).div_ceil(step)
            } else {
                0
            },
        }
    }
}

/// The bytes one start vector adds to the contributions kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `3 + observables` numbers.
///
/// Returns `None` when it does not fit a `usize`.
pub(super) fn contribution_bytes(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(3)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Contribution>())
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
pub(super) fn note(path: Path, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(not(test))]
pub(super) fn note(_: Path, _: usize) {}

/// Reject unusable options and inverse temperatures.
pub(super) fn check_ftlm(opts: &FtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ftlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples < 2 {
        return Err(Error::InvalidInput(format!(
            "ftlm: at least two samples for the standard errors of StartKind::Random, got {}",
            opts.samples
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ftlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    Ok(())
}

/// The thermodynamic sums and the expectation values of the Hermitian
/// `observables` of the Hamiltonian `h` on the Fock `blocks` of `space`
/// at every inverse temperature of `betas`, in their order, by the
/// finite-temperature Lanczos method. The traces are estimated over the
/// start vectors of every block: `Tr[O e^{-beta H}]` is `D_p / R_p` times
/// the sum of `<r| O e^{-beta H} |r>` over the `R_p` vectors of the
/// block. The exponentials of the Hamiltonian come from the Krylov space
/// of every vector: exact for a Krylov dimension equal to the dimension
/// of the block when the Krylov bases fit `opts.budget`; a block whose
/// bases do not fit is handled by the three-term recurrence without
/// them, an approximation (see `Tridiagonal`). The sampling error remains
/// and is reported as the standard error, propagated from the full
/// covariance of the sums.
///
/// The sums are shifted by the lowest Ritz value met, `E_min`: the
/// partition function is reported on that scale. At `beta = 0` the free
/// energy is `None`, the entropy `ln D` and the heat capacity zero.
/// Observables must not leave a block. A block is applied through its
/// transition table when it fits the budget, on the fly otherwise. The
/// start vectors are handled in parallel when the feature `parallel` is
/// on, as many at the same time as `opts.budget` holds the vectors of;
/// a large block, whose product is itself shared among the threads,
/// handles one start vector at a time. The memory of the whole call
/// is accounted: the operators, the contributions and the samples together
/// never exceed `opts.budget` and the dense budget added.
///
/// A call cut into shards is `ftlm_part` and `ftlm_merge`: the parts of
/// the shards of one call give this estimate, bit for bit.
///
/// # Errors
/// Returns `Error::InvalidInput` for no Krylov vector, fewer than two
/// samples for `StartKind::Random`, an inverse
/// temperature that is not finite and non-negative and blocks without a
/// state; `Error::HermiticityViolation` when `h` or an observable is not
/// Hermitian on a block or leaves it; `Error::CapacityExceeded` when
/// neither the Krylov bases nor the vectors of the free recurrence of a
/// block fit `opts.budget`, when the small dense problem of a Krylov
/// space exceeds the dense budget, or when the operators, the
/// contributions and one sample do not fit the budget of the call; and
/// the errors of `tridiagonalize`, of `tridiagonalize_free` and of
/// `eigh`.
pub fn ftlm(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
) -> Result<Vec<Ftlm>, Error> {
    ftlm_as(h, space, blocks, betas, observables, opts, true)
}

/// `ftlm` with the transition-table representation refused when
/// `table` is false.
///
/// # Errors
/// Returns the errors of `ftlm`.
pub(super) fn ftlm_as(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    table: bool,
) -> Result<Vec<Ftlm>, Error> {
    ftlm_within(
        h,
        space,
        blocks,
        betas,
        observables,
        opts,
        Run {
            limits: Limits::new(opts.budget)?,
            table,
        },
    )
}

/// `ftlm_as` within the `limits` of the whole call: the operators of a
/// block built one at a time, each within what the call holds already,
/// their bytes charged while the block lasts; the samples of a block
/// started once its contributions, the rows of the reduction and one
/// sample fit beside the operators and the contributions kept.
///
/// # Errors
/// Returns the errors of `ftlm`.
pub(super) fn ftlm_within(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
    run: Run,
) -> Result<Vec<Ftlm>, Error> {
    let Run { limits, table } = run;
    check_ftlm(opts, betas)?;
    let call = FtlmCall {
        h,
        space,
        betas,
        observables,
        opts,
        limits,
        table,
    };
    // the contributions of every start vector of every block, and the
    // records of the blocks
    let mut data: Vec<(usize, bool, Vec<Contribution>)> = Vec::with_capacity(blocks.len());
    let mut held = Held {
        resident: 0,
        kept: size_of::<(usize, bool, Vec<Contribution>)>()
            .checked_mul(blocks.len())
            .ok_or(uncountable(limits.total))?,
    };
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let (dim, contributions) = take_block_ftlm(
            &call,
            basis,
            b,
            Progression {
                first: 0,
                step: 1,
                count: samples_of(basis.len(), opts.start, opts.samples),
            },
            &mut held,
            None,
        )?;
        data.push((dim, opts.start == StartKind::Random, contributions));
    }
    assemble(
        betas,
        observables.len(),
        held.kept,
        0,
        limits.total,
        &mut Data(&data),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use fir::complex::Complex;

    use crate::basis::{Charge, Factor, FactorId, Sector, Spin};
    use crate::blocks::{BlockBasis, Kind, Projection};
    use crate::diagonalization::{DiagOpts, ThermalState};
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Action, Allocations, Elem, Term};
    use crate::symmetry::SymmetryMethod;
    use crate::symmetry::Translation;

    use crate::budget::EIGH_COPIES;
    use crate::ops::PARALLEL_ROWS;

    use crate::budget::dense;
    use crate::dense::{Matrix, eigh};
    use crate::diagonalization::diagonalize;
    use crate::models::{heisenberg_model, hubbard_chain};
    use crate::ops::{allocations, forget_allocations};
    use crate::symmetry::build_blocks;

    use super::super::{path, sample_peak};

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{fock_blocks, ring_symmetries, ring_translation, structured};

    use super::super::ftlm_tail::Tail;

    use super::super::ftlm_tail::{ftlm_tail, tail_within};

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites, open bonds of the
    /// exchange `1`, in the field `field` along `S^z`.
    fn chain(sites: usize, field: f64) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..sites - 1).map(|i| (i, i + 1, 1.0, 1.0)).collect(),
            field,
        })
        .expect("model")
    }

    /// The exact `<H>` and `<O>` of the Fock `sector` at the inverse
    /// temperature `beta`.
    fn exact(h: &Expr, op: &Expr, space: &Space, sector: &Sector, beta: f64) -> (f64, f64) {
        let (e, v) =
            eigh(&h.assemble(space, sector, sector, 0.0).expect("assemble")).expect("eigh");
        let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
        let rotated = v.adjoint().matmul(&dense).matmul(&v);
        let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for (n, &energy) in e.iter().enumerate() {
            let w = (-beta * (energy - e[0])).exp();
            z += w;
            a += energy * w;
            b += rotated.get(n, n).re * w;
        }
        (a / z, b / z)
    }

    /// The given `value` is within `1e-11` relative of `expected`.
    fn close(value: f64, expected: f64, what: &str) {
        let missed = (value - expected).abs();
        assert!(
            missed <= 1e-11 * (1.0 + expected.abs()),
            "{what}: {value} against {expected}"
        );
    }

    /// With the unit basis vectors and a complete Krylov space the method
    /// is exact and carries no error: the thermodynamics and the
    /// expectation values are those of the thermal state, at infinite
    /// temperature `<O> = Tr[O] / D` and `S = ln D`.
    #[test]
    fn basis_starts_with_a_complete_krylov_space_are_the_thermal_state() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        let opts = FtlmOpts {
            start: StartKind::Basis,
            ..FtlmOpts::default()
        };
        let betas = [0.0, 0.7, 5.0];
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&op),
            &opts,
        )
        .expect("ftlm");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let dimension: f64 = blocks.iter().map(|basis| basis.sector().len() as f64).sum();
        for (found, &beta) in found.iter().zip(&betas) {
            let state = ThermalState::new(dense.clone(), beta).expect("thermal state");
            let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (k, block) in dense.blocks().iter().enumerate() {
                for (&e, &w) in block.evals.iter().zip(state.weights(k)) {
                    z += w;
                    a += e * w;
                    b += e * e * w;
                }
            }
            let (u, u2) = (a / z, b / z);
            close(found.partition.mean, z, "Z");
            close(found.energy.mean, u, "E");
            close(found.heat.mean, beta * beta * (u2 - u * u), "C");
            // `S = ln Z + beta (U - E_min)`, `Z` on the scale of `E_min`
            close(
                found.entropy.mean,
                z.ln() + beta * (u - state.energy_min()),
                "S",
            );
            close(
                found.observables[0].mean,
                state.expectation(&op).expect("expectation").re,
                "<O>",
            );
            let errors = [
                found.partition.error,
                found.energy.error,
                found.entropy.error,
                found.heat.error,
                found.observables[0].error,
            ];
            assert!(errors.iter().all(|&e| e == 0.0), "{errors:?}");
            match &found.free {
                None => {
                    assert_eq!(beta, 0.0);
                    // at infinite temperature the traces over the states
                    assert!((found.entropy.mean - dimension.ln()).abs() <= 1e-12);
                    assert_eq!(found.observables[0].mean, space.n_factors() as f64 / 2.0);
                    assert_eq!(found.heat.mean, 0.0);
                }
                Some(free) => {
                    close(free.mean, state.energy_min() - z.ln() / beta, "F");
                    assert_eq!(free.error, 0.0);
                }
            }
        }
    }

    /// `<H>` and `<O>` of five seeds on the chain sector come within four
    /// standard errors of the exact values, their mean within two
    /// standard errors of that mean.
    fn within_the_error_bars(sites: usize, samples: usize, krylov: usize, seeds: &[u64]) {
        let model = chain(sites, 0.3);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [BlockBasis::Fock(
            Sector::new(space, &[Charge::Sz2((sites % 2) as isize)]).expect("sector"),
        )];
        let bond = Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(0)), Elem::Sz(FactorId::new(1))],
        );
        let beta = 4.0;
        let (energy, correlation) = exact(h, &bond, space, blocks[0].sector(), beta);
        let mut energies = Vec::new();
        let mut correlations = Vec::new();
        for &seed in seeds {
            let opts = FtlmOpts {
                samples,
                krylov,
                seed,
                ..FtlmOpts::default()
            };
            let found = ftlm(
                h,
                space,
                &blocks,
                &[beta],
                std::slice::from_ref(&bond),
                &opts,
            )
            .expect("ftlm")[0]
                .clone();
            let missed = (found.energy.mean - energy).abs();
            assert!(
                missed <= 4.0 * found.energy.error,
                "seed {seed}: E {missed} against the bar {}",
                found.energy.error
            );
            let missed = (found.observables[0].mean - correlation).abs();
            assert!(
                missed <= 4.0 * found.observables[0].error,
                "seed {seed}: the bond {missed} against the bar {}",
                found.observables[0].error
            );
            energies.push(found.energy);
            correlations.push(found.observables[0].clone());
        }
        // the mean of the seeds, its error that of a mean
        for (values, target) in [
            (energies.as_slice(), energy),
            (correlations.as_slice(), correlation),
        ] {
            let mean: f64 = values.iter().map(|v| v.mean).sum::<f64>() / values.len() as f64;
            let error =
                values.iter().map(|v| v.error * v.error).sum::<f64>().sqrt() / values.len() as f64;
            let missed = (mean - target).abs();
            assert!(missed <= 2.0 * error, "{missed} against the bar {error}");
        }
    }

    /// Random starts of a complete Krylov space land within their error
    /// bars: the `Sz = 0` sector of the chain of nine sites, 126 states,
    /// `R = 40`, three seeds.
    #[test]
    fn random_starts_land_within_the_error_bars() {
        within_the_error_bars(9, 40, 126, &[11, 22, 33]);
    }

    /// Ten independent seeds of forty start vectors of a complete Krylov
    /// space on the `Sz = 0` sector of the chain of nine sites: the
    /// standard error of the entropy that each seed reports against the
    /// scatter of the ten estimates, within a factor of two. The gradient
    /// `1 / Z` alone, the defect of the first version, reported more than
    /// ten times the scatter here; two hundred seeds give the ratio 0.98.
    #[test]
    fn the_error_of_the_entropy_is_that_of_the_scatter_of_the_seeds() {
        let model = chain(9, 0.3);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [BlockBasis::Fock(
            Sector::new(space, &[Charge::Sz2(1)]).expect("sector"),
        )];
        let beta = 2.0;
        let seeds: Vec<u64> = (0..10).map(|k| 7 * k + 11).collect();
        let (mut estimates, mut errors) = (Vec::new(), Vec::new());
        for &seed in &seeds {
            let opts = FtlmOpts {
                samples: 40,
                krylov: 126,
                seed,
                ..FtlmOpts::default()
            };
            let found = ftlm(h, space, &blocks, &[beta], &[], &opts).expect("ftlm")[0].clone();
            estimates.push(found.entropy.mean);
            errors.push(found.entropy.error);
        }
        let count = estimates.len() as f64;
        let mean = estimates.iter().sum::<f64>() / count;
        let scatter =
            (estimates.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
        let reported = errors.iter().sum::<f64>() / count;
        let ratio = reported / scatter;
        println!("the entropy: reported {reported}, scatter {scatter}, ratio {ratio}");
        assert!(
            (0.5..=2.0).contains(&ratio),
            "the error {reported} against the scatter {scatter}"
        );
    }

    /// The statistical acceptance of the plan: the `Sz = 0` sector of
    /// the spin-1/2 chain of ten sites, 252 states, with `R = 200`
    /// random starts of a complete Krylov space, five fixed seeds. Heavy:
    /// one thousand tridiagonalizations of 252 states, minutes in debug.
    /// `cargo test --lib five_seeds -- --ignored --nocapture`.
    #[test]
    #[ignore = "heavy: one thousand tridiagonalizations of 252 states"]
    fn five_seeds_of_the_heisenberg_sector_land_within_the_error_bars() {
        within_the_error_bars(10, 200, 252, &[11, 22, 33, 44, 55]);
    }

    /// The error bars shrink as the square root of the number of the
    /// samples; a fixed seed gives the same result again, in parallel or
    /// one start vector at a time.
    #[test]
    fn the_error_bars_shrink_as_the_square_root_of_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        // the Krylov basis of one vector of the largest block, twenty
        // states, is 6400 bytes: the budget of one vector at a time
        let one_at_a_time = 6400;
        let run = |samples: usize, budget: usize| {
            ftlm(
                &h,
                &space,
                &blocks,
                &[2.0],
                std::slice::from_ref(&op),
                &FtlmOpts {
                    samples,
                    krylov: 64,
                    seed: 5,
                    budget,
                    ..FtlmOpts::default()
                },
            )
            .expect("ftlm")[0]
                .clone()
        };
        let (few, many) = (run(100, DENSE_BUDGET), run(400, DENSE_BUDGET));
        for (a, b) in [
            (few.partition.error, many.partition.error),
            (few.energy.error, many.energy.error),
            (few.heat.error, many.heat.error),
            (few.observables[0].error, many.observables[0].error),
        ] {
            // four times the samples, half the error bar
            let ratio = a / b;
            assert!(
                (1.75..=2.3).contains(&ratio),
                "the error bars {a} and {b}, ratio {ratio}"
            );
        }
        assert_eq!(run(100, DENSE_BUDGET), few);
        assert_eq!(run(100, one_at_a_time), few);

        // every block keeps its Krylov basis, with the default budget and
        // with the 6400 bytes: the largest block, twenty states, one
        // start vector at a time, the other blocks never more at a time
        // than their own basis allows
        forget();
        let _ = run(100, one_at_a_time);
        let handled = dispatched();
        assert_eq!(handled.len(), 7);
        for (dim, &(path, together)) in [1, 6, 15, 20, 15, 6, 1].iter().zip(&handled) {
            assert_eq!(path, Path::Basis, "the block of {dim} states");
            // never more at a time than the basis alone allowed
            assert!(together <= at_once(dim * dim * size_of::<Complex>(), one_at_a_time));
        }
        assert_eq!(handled[3].1, 1, "the block of twenty states");
    }

    /// `- d ln Z / d beta` by a numerical derivative is the energy, within
    /// the error bars: the three inverse temperatures share their start
    /// vectors.
    #[test]
    fn the_numerical_derivative_of_the_logarithm_is_the_energy() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let opts = FtlmOpts {
            samples: 64,
            krylov: 64,
            seed: 9,
            ..FtlmOpts::default()
        };
        let (beta, step) = (1.0, 0.05);
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &[beta - step, beta, beta + step],
            &[],
            &opts,
        )
        .expect("ftlm");
        let logarithm = |f: &Ftlm| f.partition.mean.ln() - f.beta * f.emin;
        let derivative = -(logarithm(&found[2]) - logarithm(&found[0])) / (2.0 * step);
        // a conservative bar: the errors of the two ends, uncorrelated
        let error = (found[2].partition.error / found[2].partition.mean
            + found[0].partition.error / found[0].partition.mean)
            / (2.0 * step);
        let missed = (derivative - found[1].energy.mean).abs();
        assert!(
            missed <= 4.0 * (found[1].energy.error + error),
            "{missed} against the bar {}",
            found[1].energy.error + error
        );
    }

    /// Fewer than two samples, no Krylov vector, a negative inverse
    /// temperature, a Krylov basis above the budget, no state and an
    /// operator that leaves a block are refused; the tail also refuses
    /// another number of thresholds than blocks and a reference without
    /// a positive denominator; a block of a dense transform is taken, the
    /// identity giving the sums of the Fock sector.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let one = [0.5];
        for opts in [
            FtlmOpts {
                samples: 1,
                ..FtlmOpts::default()
            },
            FtlmOpts {
                krylov: 0,
                ..FtlmOpts::default()
            },
        ] {
            assert!(ftlm(&h, &space, &blocks, &one, &[], &opts).is_err());
            assert!(ftlm_tail(&h, &space, &blocks, &[0.0; 5], (0.0, 1.0), 0.5, &opts).is_err());
        }
        assert!(ftlm(&h, &space, &blocks, &[-1.0], &[], &FtlmOpts::default()).is_err());
        assert!(matches!(
            ftlm(
                &h,
                &space,
                &blocks,
                &one,
                &[],
                &FtlmOpts {
                    budget: 8,
                    ..FtlmOpts::default()
                }
            ),
            Err(Error::CapacityExceeded { .. })
        ));
        // the identity projection is a block of a dense transform: the
        // sums of the Fock sector, by another path
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projected = [BlockBasis::Projected(
            Projection::new(sector.clone(), Matrix::identity(6)).expect("projection"),
        )];
        let fock = [BlockBasis::Fock(sector)];
        let opts = FtlmOpts::default();
        let through = ftlm(&h, &space, &projected, &one, &[], &opts).expect("ftlm");
        let reference = ftlm(&h, &space, &fock, &one, &[], &opts).expect("ftlm");
        relatively(&through[0], &reference[0], 1e-10);
        // the threshold half way between the triplet and the odd singlet
        let through =
            ftlm_tail(&h, &space, &projected, &[0.5], (0.0, 1.0), 0.5, &opts).expect("tail");
        let reference = ftlm_tail(&h, &space, &fock, &[0.5], (0.0, 1.0), 0.5, &opts).expect("tail");
        assert!(
            (through.mean - reference.mean).abs() <= 1e-9 * reference.mean.abs(),
            "{} against {}",
            through.mean,
            reference.mean
        );
        assert!(
            (through.error - reference.error).abs() <= 1e-9 * reference.error.abs(),
            "{} against {}",
            through.error,
            reference.error
        );
        assert!(ftlm(&h, &space, &[], &one, &[], &FtlmOpts::default()).is_err());
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))]);
        assert!(
            ftlm(
                &h,
                &space,
                &blocks,
                &one,
                std::slice::from_ref(&leaving),
                &FtlmOpts::default()
            )
            .is_err()
        );
        assert!(
            ftlm_tail(
                &h,
                &space,
                &blocks,
                &[0.0],
                (0.0, 1.0),
                0.5,
                &FtlmOpts::default()
            )
            .is_err()
        );
        assert!(
            ftlm_tail(
                &h,
                &space,
                &blocks,
                &[0.0; 5],
                (0.0, 0.0),
                0.5,
                &FtlmOpts::default()
            )
            .is_err()
        );
    }

    /// The half-filled sector of the eight-site Hubbard chain, 12870
    /// states: twenty random starts of a Krylov dimension of 100, in
    /// release, a timing for `benches/log.md`. Heavy: `cargo test
    /// --release ftlm -- --ignored --nocapture`.
    #[test]
    #[ignore = "heavy: 12870 states, a timing for benches/log.md"]
    fn the_half_filled_chain_of_eight_sites_in_release() {
        let (space, h) = hubbard(8, 1.0, 4.0, 2.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(8)]).expect("sector"),
        )];
        assert_eq!(blocks[0].sector().len(), 12870);
        let opts = FtlmOpts {
            samples: 20,
            krylov: 100,
            seed: 2026,
            ..FtlmOpts::default()
        };
        let start = Instant::now();
        let found = ftlm(&h, &space, &blocks, &[2.0, 5.0], &[], &opts).expect("ftlm");
        println!(
            "ftlm: 20 starts of 100 vectors on 12870 states in {:?}",
            start.elapsed()
        );
        for f in &found {
            println!(
                "beta {}: E = {} +- {}, C = {} +- {}, S = {} +- {}",
                f.beta,
                f.energy.mean,
                f.energy.error,
                f.heat.mean,
                f.heat.error,
                f.entropy.mean,
                f.entropy.error
            );
        }
    }

    /// The path and the number of samples at a time of every block whose
    /// samples were started since the last `forget`.
    fn dispatched() -> Vec<(Path, usize)> {
        DISPATCHED.with(|dispatched| dispatched.borrow().clone())
    }

    /// Forget the blocks dispatched and the allocations started so far.
    fn forget() {
        DISPATCHED.with(|dispatched| dispatched.borrow_mut().clear());
        forget_allocations();
    }

    /// The bytes of the sparse matrix of `expr` on the `sector`, built
    /// with ample allowances.
    fn table_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
        Action::within(space, expr, sector, true, usize::MAX, usize::MAX, true)
            .expect("table")
            .bytes()
    }

    /// The bytes of the compiled adjoint of `expr` on the `sector`: the
    /// rows path with the table refused, the smallest representation.
    fn rows_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
        Action::within(space, expr, sector, false, usize::MAX, usize::MAX, false)
            .expect("rows")
            .bytes()
    }

    /// The bytes of the records of the blocks and of the contributions
    /// of `count` start vectors per block for every block of `blocks`.
    fn kept_bytes(blocks: usize, count: usize, betas: usize, observables: usize) -> usize {
        size_of::<(usize, bool, Vec<Contribution>)>() * blocks
            + count * contribution_bytes(betas, observables).expect("bytes")
    }

    /// The small dense problem of a Krylov space is refused before any
    /// recurrence starts, on the stored path and on the free one: 4900
    /// states with the dimension as Krylov dimension need
    /// `6 * 4900^2 * 16` bytes, beyond the dense budget.
    #[test]
    fn the_small_problem_is_refused_before_the_recurrence() {
        let model = hubbard_chain(8, 1.0, 4.0, 2.0).expect("chain");
        let blocks = [BlockBasis::Fock(
            Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector"),
        )];
        assert_eq!(blocks[0].sector().len(), 4900);
        let small = dense(4900, 4900, EIGH_COPIES + 1);
        assert!(small > DENSE_BUDGET);
        for budget in [DENSE_BUDGET, 5 * 4900 * size_of::<Complex>()] {
            forget();
            let err = ftlm_as(
                &model.hamiltonian,
                &model.space,
                &blocks,
                &[1.0],
                &[],
                &FtlmOpts {
                    samples: 2,
                    krylov: usize::MAX,
                    budget,
                    ..FtlmOpts::default()
                },
                true,
            )
            .expect_err("refused");
            assert_eq!(
                err,
                Error::CapacityExceeded {
                    requested: small,
                    limit: DENSE_BUDGET
                }
            );
            assert!(dispatched().is_empty());
        }
    }

    /// The peak of one sample is refused before the samples start, by
    /// both entries, with the peak against the total limit: `ftlm` with
    /// three inverse temperatures and two observables, `ftlm_tail` with
    /// one inverse temperature and the workspace of the spectral measure.
    #[test]
    fn the_peak_of_one_sample_is_refused_before_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let sector = blocks[0].sector();
        assert_eq!(sector.len(), 20);
        let action = Action::hermitian(&space, &h, sector).expect("action");
        let krylov = 20;
        let opts = FtlmOpts {
            samples: 4,
            krylov,
            ..FtlmOpts::default()
        };
        let peak = sample_peak(&action, krylov, Path::Basis, 3, 2).expect("peak");
        let limits = Limits {
            total: peak - 1,
            resident: DENSE_BUDGET,
        };
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[0.5, 1.0, 2.0],
            &[number(&space), number(&space)],
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: peak,
                limit: limits.total
            }
        );
        assert!(dispatched().is_empty());

        let peak = sample_peak(&action, krylov, Path::Basis, 1, 0).expect("peak");
        let limits = Limits {
            total: peak - 1,
            resident: DENSE_BUDGET,
        };
        forget();
        let err = tail_within(
            &h,
            &space,
            &blocks,
            Tail {
                above: &[f64::INFINITY],
                reference: (0.0, 1.0),
                beta: 1.0,
            },
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: peak,
                limit: limits.total
            }
        );
        assert!(dispatched().is_empty());
    }

    /// The peak of one sample counts the vectors alive on each path, the
    /// exponentials and the images on the stored basis included, and the
    /// small dense problem; the path is the stored basis when it fits
    /// the budget, the free recurrence below it, a refusal below that;
    /// the samples at a time are one when the budget holds one sample,
    /// more with room.
    #[test]
    fn the_peak_the_path_and_the_samples_at_a_time() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let (dim, krylov) = (20, 20);
        let small = dense(krylov, krylov, EIGH_COPIES + 1);
        let vector = dim * size_of::<Complex>();
        assert_eq!(
            sample_peak(&action, krylov, Path::Basis, 54, 2),
            Some((krylov + 58) * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Basis, 1, 0),
            Some((krylov + 6) * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Free, 54, 0),
            Some(5 * vector + small)
        );
        assert_eq!(
            sample_peak(&action, krylov, Path::Free, 54, 2),
            Some(61 * vector + small)
        );

        let (basis, free) = (krylov * vector, 5 * vector);
        assert_eq!(path(dim, krylov, 54, 0, basis), Ok(Path::Basis));
        assert_eq!(path(dim, krylov, 54, 0, basis - 1), Ok(Path::Free));
        assert_eq!(path(dim, krylov, 54, 0, free), Ok(Path::Free));
        assert_eq!(
            path(dim, krylov, 54, 0, free - 1),
            Err(Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            })
        );
        let threads = at_once(1, usize::MAX);
        assert_eq!(at_once(basis, basis), 1);
        assert_eq!(at_once(basis, 10 * basis), threads.min(10));

        // through the entry: the free path handles one start vector at a
        // time when the budget holds its vectors only
        let opts = FtlmOpts {
            samples: 2,
            krylov,
            budget: free,
            ..FtlmOpts::default()
        };
        forget();
        ftlm_as(&h, &space, &blocks, &[1.0], &[], &opts, true).expect("free");
        assert_eq!(dispatched(), vec![(Path::Free, 1)]);
        let opts = FtlmOpts {
            budget: free - 1,
            ..opts
        };
        let err = ftlm_as(&h, &space, &blocks, &[1.0], &[], &opts, true).expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: basis,
                limit: free - 1
            }
        );
    }

    /// The operators of a block are admitted one at a time against what
    /// the call holds: with a short resident limit the Hamiltonian takes
    /// the rows path, and the observable is refused before its adjoint
    /// is built.
    #[test]
    fn the_second_operator_is_refused_by_the_resident_limit() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let sector = blocks[0].sector();
        let op = number(&space);
        let (h_rows, op_rows) = (
            rows_bytes(&space, &h, sector),
            rows_bytes(&space, &op, sector),
        );
        // the sparse matrices are the larger representations here
        assert!(table_bytes(&space, &h, sector) > h_rows + op_rows - 1);
        assert!(table_bytes(&space, &op, sector) > op_rows - 1);
        let limits = Limits {
            total: DENSE_BUDGET,
            resident: h_rows + op_rows - 1,
        };
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            std::slice::from_ref(&op),
            &FtlmOpts {
                samples: 2,
                krylov: 4,
                ..FtlmOpts::default()
            },
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: op_rows,
                limit: op_rows - 1
            }
        );
        let allocated = allocations();
        assert_eq!(
            (
                allocated.compilations,
                allocated.conversions,
                allocated.adjoints
            ),
            (2, 0, 1)
        );
    }

    /// The contributions kept from the blocks passed lower what the next
    /// operator may allocate: the second block is refused before its
    /// compilation, with the bytes of its compiled terms and workspace
    /// against what is left.
    #[test]
    fn the_kept_contributions_lower_the_next_construction() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let all = fock_blocks(&space);
        let (small, large): (Vec<BlockBasis>, Vec<BlockBasis>) =
            (all[1..2].to_vec(), all[3..4].to_vec());
        let opts = FtlmOpts {
            samples: 2,
            krylov: 4,
            ..FtlmOpts::default()
        };
        // what the large block needs at least: its compiled terms and a
        // workspace, asked with a limit that holds its record alone
        let record = size_of::<(usize, bool, Vec<Contribution>)>();
        let need = match ftlm_within(
            &h,
            &space,
            &large,
            &[1.0],
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: record,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        ) {
            Err(Error::CapacityExceeded {
                requested,
                limit: 0,
            }) => requested,
            other => panic!("{other:?}"),
        };
        let kept = kept_bytes(2, opts.samples, 1, 0);
        let limits = Limits {
            total: kept + need - 1,
            resident: DENSE_BUDGET,
        };
        let blocks: Vec<BlockBasis> = small.into_iter().chain(large).collect();
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            &[],
            &opts,
            Run {
                limits,
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: need,
                limit: limits.total - kept
            }
        );
        assert_eq!(allocations().compilations, 1);
    }

    /// The operator already resident lowers what the next one may
    /// allocate at its peak: beside the Hamiltonian of a block of twenty
    /// states an observable of three hundred terms is refused before its
    /// compilation, with the bytes of its compiled terms and a workspace
    /// against what is left of the total limit.
    #[test]
    fn the_resident_operator_lowers_the_next_construction() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let mut many = Expr::new(Complex::from(1e-30), vec![Elem::Number(FactorId::new(0))]);
        for k in 1..300 {
            let term = Elem::Number(FactorId::new(k % space.n_factors()));
            many = many + Expr::new(Complex::from(1e-30 * (k + 1) as f64), vec![term]);
        }
        let opts = FtlmOpts {
            samples: 2,
            krylov: 4,
            ..FtlmOpts::default()
        };
        let record = size_of::<(usize, bool, Vec<Contribution>)>();
        let need = match ftlm_within(
            &many,
            &space,
            &blocks,
            &[1.0],
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: record,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        ) {
            Err(Error::CapacityExceeded {
                requested,
                limit: 0,
            }) => requested,
            other => panic!("{other:?}"),
        };
        // the total limit admits the Hamiltonian through its counted
        // bounds, and leaves less than the observable needs
        let kept = kept_bytes(blocks.len(), 0, 1, 0) + size_of::<Action>();
        let limit = 60_000 - table_bytes(&space, &h, blocks[0].sector()) - kept;
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &[1.0],
            std::slice::from_ref(&many),
            &opts,
            Run {
                limits: Limits {
                    total: 60_000,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: need,
                limit
            }
        );
        // the table of the Hamiltonian comes from the bounds before any
        // scan: nothing is compiled, and the observable is refused before
        // its compilation
        assert_eq!(
            allocations(),
            Allocations {
                conversions: 1,
                ..Allocations::default()
            }
        );
    }

    /// The contributions of a block are reserved before its samples
    /// start: when they do not fit beside the rows of the reduction and
    /// one sample, the call is refused before a sample, with the bytes
    /// needed against the total limit; one byte more and the call runs.
    #[test]
    fn the_contributions_are_admitted_before_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[3..4].to_vec();
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let betas: Vec<f64> = (0..54).map(|k| k as f64 / 10.0).collect();
        let peak = sample_peak(&action, 20, Path::Basis, 54, 0).expect("peak");
        let kept = kept_bytes(blocks.len(), opts.samples, betas.len(), 0);
        let needed = table_bytes(&space, &h, blocks[0].sector()) + 2 * kept + peak;
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: needed - 1,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: needed,
                limit: needed - 1
            }
        );
        assert!(dispatched().is_empty());
        ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: needed,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect("exactly enough");
        assert_eq!(dispatched(), vec![(Path::Basis, 1)]);
    }

    /// The reduction checks its own allocations: the kept contributions,
    /// the rows, the covariance and the outputs. With a thousand inverse
    /// temperatures on a block of one state the outputs do not fit a
    /// limit that held the samples: refused after them, before the
    /// reduction.
    #[test]
    fn the_reduction_is_admitted_too() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[0..1].to_vec();
        assert_eq!(blocks[0].sector().len(), 1);
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let opts = FtlmOpts {
            samples: 2,
            krylov: 1,
            ..FtlmOpts::default()
        };
        let betas: Vec<f64> = (0..1000).map(|k| k as f64).collect();
        let peak = sample_peak(&action, 1, Path::Basis, 1000, 0).expect("peak");
        let kept = kept_bytes(blocks.len(), opts.samples, betas.len(), 0);
        let resident = table_bytes(&space, &h, blocks[0].sector());
        let samples = resident + 2 * kept + peak;
        let width = 3;
        let rows = opts.samples * (size_of::<Vec<f64>>() + 8 * width);
        let reduction = kept + rows + width * width * 8 + betas.len() * size_of::<Ftlm>();
        assert!(reduction > samples);
        forget();
        let err = ftlm_within(
            &h,
            &space,
            &blocks,
            &betas,
            &[],
            &opts,
            Run {
                limits: Limits {
                    total: reduction - 1,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: reduction,
                limit: reduction - 1
            }
        );
        assert_eq!(dispatched().len(), 1);
    }

    /// The given `value` is within `1e-9` relative of `expected`.
    fn within_relative(value: f64, expected: f64, what: &str) {
        assert!(
            (value - expected).abs() <= 1e-9 * value.abs(),
            "{what}: {value} against {expected}"
        );
    }

    /// Above `PARALLEL_ROWS` the rows path takes the threads, and the
    /// start vectors are handled one at a time, outside the pools of
    /// `over`: the chain of 19 modes at nine fermions, 92,378 states, two
    /// random start vectors of a Krylov space of 20, within `1e-9`
    /// relative of the transition table.
    #[test]
    fn a_large_block_on_the_rows_path_handles_one_start_at_a_time() {
        let sites = 19;
        let space = Space::new(
            (0..sites)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let ids: Vec<FactorId> = (0..sites).map(FactorId::new).collect();
        let hop = |a: usize, b: usize| {
            Expr::new(
                Complex::ONE,
                vec![Elem::Create(ids[a]), Elem::Annihilate(ids[b])],
            )
        };
        let mut h = hop(1, 0) + hop(0, 1);
        for (i, &id) in ids.iter().enumerate().skip(1) {
            let level = Expr::new(Complex::from(0.1 * i as f64), vec![Elem::Number(id)]);
            h = h + level;
        }
        for i in 2..sites {
            h = h + hop(i, i - 1) + hop(i - 1, i);
        }
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(9)]).expect("sector"),
        )];
        let dim = blocks[0].sector().len();
        assert_eq!(dim, 92_378);
        assert!(dim >= PARALLEL_ROWS);
        let rows = Action::within(
            &space,
            &h,
            blocks[0].sector(),
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(rows.rows_parallel());
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        let table = ftlm_as(&h, &space, &blocks, &[2.0], &[], &opts, true).expect("table");
        forget();
        let found = ftlm_as(&h, &space, &blocks, &[2.0], &[], &opts, false).expect("rows");
        // one start vector at a time
        assert_eq!(dispatched(), vec![(Path::Basis, 1)]);
        let (x, y) = (&table[0], &found[0]);
        within_relative(x.partition.mean, y.partition.mean, "Z");
        within_relative(x.energy.mean, y.energy.mean, "E");
        within_relative(x.entropy.mean, y.entropy.mean, "S");
        within_relative(x.heat.mean, y.heat.mean, "C");
    }

    /// `ftlm` with `StartKind::Basis` and a Krylov space of the dimension of
    /// the structured `block` is the thermal state of its dense
    /// spectrum: the energy, the entropy and the heat at the `beta`
    /// within `1e-10`, without an error of the start vectors; the dense
    /// form of the block is never generated.
    fn full_trace(space: &Space, h: &Expr, block: &BlockBasis, beta: f64) {
        let dim = block.len();
        let reference = block.clone();
        let dense = diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense");
        let evals = &dense.blocks()[0].evals;
        let e0 = evals[0];
        let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for &e in evals {
            let w = (-beta * (e - e0)).exp();
            z += w;
            a += w * e;
            b += w * e * e;
        }
        let energy = a / z;
        let expected = [
            energy,
            z.ln() + beta * (energy - e0),
            beta * beta * (b / z - energy * energy),
        ];
        let found = ftlm(
            h,
            space,
            std::slice::from_ref(block),
            &[beta],
            &[],
            &FtlmOpts {
                start: StartKind::Basis,
                krylov: dim,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm");
        let found = &found[0];
        let got = [found.energy.mean, found.entropy.mean, found.heat.mean];
        for (what, (x, y)) in ["the energy", "the entropy", "the heat"]
            .iter()
            .zip(got.iter().zip(&expected))
        {
            assert!(
                (x - y).abs() <= 1e-10 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
        assert_eq!(
            (found.energy.error, found.entropy.error, found.heat.error),
            (0.0, 0.0, 0.0)
        );
        if let BlockBasis::Projected(projection) = block
            && !matches!(projection.kind(), Kind::Dense(_))
        {
            assert!(
                projection.dense.get().is_none(),
                "the dense form was generated"
            );
        }
    }

    /// The full trace on the structured blocks: the momentum blocks `0`
    /// and `1` of the half-filled sector of the 6-site Hubbard ring and
    /// the small parity blocks of the 5-site ring, with `StartKind::Basis`
    /// and a Krylov space of the dimension of the block, against the
    /// dense spectrum.
    #[test]
    fn the_full_trace_on_the_structured_blocks() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let translation =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        for k in [0usize, 1] {
            let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
            full_trace(space, h, &block, 5.0);
        }
        let five = hubbard_ring(5, 1.0, 4.0, 2.0);
        for block in structured(
            build_blocks(
                &five.space,
                &five.hamiltonian,
                &ring_symmetries(&five, 5),
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
            )
            .expect("blocks"),
        ) {
            if block.len() <= 20 {
                full_trace(&five.space, &five.hamiltonian, &block, 5.0);
            }
        }
    }

    /// Whether every estimate of `a` is within `tolerance` of that of
    /// `b`, relatively: the means and the errors of the partition
    /// function, the energy, the entropy and the heat.
    fn relatively(a: &Ftlm, b: &Ftlm, tolerance: f64) {
        let pairs = [
            ("the partition function", &a.partition, &b.partition),
            ("the energy", &a.energy, &b.energy),
            ("the entropy", &a.entropy, &b.entropy),
            ("the heat", &a.heat, &b.heat),
        ];
        for (what, x, y) in pairs {
            assert!(
                (x.mean - y.mean).abs() <= tolerance * y.mean.abs(),
                "{what}: {} against {}",
                x.mean,
                y.mean
            );
            assert!(
                (x.error - y.error).abs() <= tolerance * y.error.abs(),
                "the error of {what}: {} against {}",
                x.error,
                y.error
            );
        }
    }

    /// `ftlm` with `StartKind::Basis` and a Krylov space of the dimension of
    /// the block on the singlets of `(2, 2)` on the ring of 5 sites, a
    /// block of 50 states that keeps a dense transform: the partition
    /// function, the energy, the entropy and the heat are those of the
    /// dense `ThermalState` within `1e-10`, the errors zero.
    #[test]
    fn the_full_trace_on_a_dense_block() {
        let sites = 5;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        // `C(5, 2)^2 - C(5, 3) C(5, 1) = 50` singlets in the 100 states of `(2, 2)`
        let block = build_blocks(
            space,
            h,
            &ring_symmetries(&model, sites),
            &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
        )
        .expect("blocks")
        .into_iter()
        .find(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if matches!(projection.kind(), Kind::Dense(_))
                        && projection.from().len() == 100
                        && block.len() == 50
            )
        })
        .expect("the singlets of (2, 2)");
        let beta = 5.0;
        let dim = block.len();
        let reference = block.clone();
        let dense = diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense");
        let state = ThermalState::new(dense, beta).expect("state");
        let z = state.shifted_partition_function();
        let energy = state.expectation(h).expect("<H>").re;
        let second: f64 = state
            .weights(0)
            .iter()
            .zip(&state.diagonalized().blocks()[0].evals)
            .map(|(w, e)| w * e * e)
            .sum::<f64>()
            / z;
        let expected = [
            z,
            energy,
            z.ln() + beta * (energy - state.energy_min()),
            beta * beta * (second - energy * energy),
        ];
        let found = ftlm(
            h,
            space,
            std::slice::from_ref(&block),
            &[beta],
            &[],
            &FtlmOpts {
                start: StartKind::Basis,
                krylov: dim,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm");
        let found = &found[0];
        let got = [
            found.partition.mean,
            found.energy.mean,
            found.entropy.mean,
            found.heat.mean,
        ];
        for (what, (x, y)) in [
            "the partition function",
            "the energy",
            "the entropy",
            "the heat",
        ]
        .iter()
        .zip(got.iter().zip(&expected))
        {
            assert!(
                (x - y).abs() <= 1e-10 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
        assert_eq!(
            (
                found.partition.error,
                found.energy.error,
                found.entropy.error,
                found.heat.error,
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }
}
