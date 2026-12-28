//
// Project : RustED (风荷)
// File    : src/greens/lehmann_low.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation over low states,
//           with the higher states reached through Krylov spaces
//

use crate::blocks::BlockBasis;
use crate::budget::MemoryLimits;
use crate::error::Error;
use crate::greens::lehmann::SingleParticleGreen;
use crate::hilbert::{FactorId, Space};
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::budget::VECTOR_BUDGET;
use crate::greens::low_transitions::CALLER;

use crate::blocks::check_blocks;
use crate::diagonalization::diagonalize_thermal;
use crate::greens::lehmann::index_channels;
use crate::greens::low_transitions::low_pairs;
use crate::krylov::check_krylov;

/// The options of the single-particle Lehmann representation over the
/// low states.
#[derive(Clone, Debug)]
pub struct LehmannLowOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// Largest Krylov dimension of the image of a kept state beside the
    /// kept states of the block it lands in, the dimension of that
    /// block at most.
    pub krylov: usize,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`; the
    /// kernels of the channels count against it too.
    pub budget: usize,

    /// The options of the eigenpair searches of the low states.
    pub eigensolver: EigensolverOpts,
}

impl Default for LehmannLowOpts {
    /// No channel, the cutoff `1e-9`, twenty low states, three hundred
    /// Krylov vectors, the budget of the vectors and the default options
    /// of the eigenpair searches.
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            cutoff: 1e-9,
            max_states: 20,
            krylov: 300,
            budget: VECTOR_BUDGET,
            eigensolver: EigensolverOpts::default(),
        }
    }
}

/// The Lehmann representation over the low states and what the
/// enumeration left out.
#[derive(Clone, Debug)]
pub struct LowEnergyGreen {
    /// The representation over the kept states, with masked Krylov
    /// states for the addition and removal images outside their span.
    pub green: SingleParticleGreen,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the kept ones, from the enumeration: a conditional
    /// estimate, not a certificate, see `diagonalize_thermal`.
    pub bound: f64,

    /// The lowest energy found, the reference of the shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,
}

/// The single-particle Lehmann representation of the channels of `opts`
/// over the low states `diagonalize_thermal` keeps of the Hamiltonian
/// `h` on the `blocks` of `space` at the inverse temperature `beta`: the
/// representation of `lehmann_single` where no block can be
/// diagonalized as a whole.
///
/// The thermal weights are restricted to the kept states and normalized
/// by their shifted partition function `Z_K`. For each kept state `s`,
/// `c^dag|s>` supplies the exact kept-kept transitions and the remaining
/// Krylov columns, masked as in `ThermalState::truncate`. The complement
/// of `c|s>` supplies masked Krylov rows with `s` as the unmasked column.
/// Thus the retarded sum and density include removal even when the
/// intermediate state was omitted, without counting a kept pair twice.
///
/// Only kept rows contribute to `tau` and `imfreq`; the latter retains
/// the Boltzmann factor at a masked column's Ritz energy. `bound` estimates
/// the omitted thermal weight. If a degenerate level is split, the
/// representation is that of the states kept, not of the whole level.
///
/// # Errors
/// Returns `Error::InvalidInput` for a channel naming a mode that is
/// not a fermion, no Krylov vector or a block without a state;
/// the errors of `diagonalize_thermal`; those of `jump_of` and of
/// `BlockTransition::apply` for an image that lies in no block given or leaves the
/// one it is taken to; and `Error::CapacityExceeded` when a Krylov basis
/// or the kernels exceed the budget of `opts`.
pub fn lehmann_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    opts: &LehmannLowOpts,
) -> Result<LowEnergyGreen, Error> {
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(space, blocks, CALLER)?;
    let limits = MemoryLimits::new(opts.budget)?;
    let (modes, channels) = index_channels(CALLER, space, &opts.channels)?;
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        beta,
        opts.cutoff,
        opts.max_states,
        &opts.eigensolver,
    )?;
    let pairs = low_pairs(h, blocks, &found, &modes, &channels, opts.krylov, limits)?;
    Ok(LowEnergyGreen {
        green: SingleParticleGreen {
            beta,
            z_shift: found.z_kept,
            modes,
            channels,
            pairs,
        },
        bound: found.bound,
        emin: found.emin,
        z_kept: found.z_kept,
        capped: found.capped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::complex::Complex;

    use fir::math::iomega;

    use crate::diagonalization::{DiagonalizationOpts, Diagonalized};
    use crate::greens::LehmannOpts;
    use crate::hilbert::FactorId;
    use crate::operators::{Elem, Term};

    use crate::diagonalization::{diagonalize, diagonalize_thermal};
    use crate::greens::lehmann_single;
    use crate::operators::hermitian_pair;
    use crate::testing::{fock_blocks, hubbard, lehmann, modes, number_operator, thermal};

    /// The channels of the modes of the first site, the annihilation of
    /// the first and the second one, and the first mode of the second
    /// site with the first of the first.
    fn channels() -> Vec<(FactorId, FactorId)> {
        vec![
            (FactorId::new(0), FactorId::new(0)),
            (FactorId::new(0), FactorId::new(1)),
            (FactorId::new(2), FactorId::new(0)),
        ]
    }

    /// The grid of `tau` on `[0, beta]` and the Matsubara indices.
    fn points(beta: f64) -> (Vec<f64>, Vec<i64>) {
        (
            vec![0.0, beta / 4.0, beta / 2.0, 0.75 * beta, beta],
            vec![-99, -5, -1, 1, 3, 5, 99],
        )
    }

    /// The largest distance of `tau`, of the Matsubara function and of
    /// the spectral function of the two representations on every channel.
    fn distance(one: &SingleParticleGreen, other: &SingleParticleGreen, beta: f64) -> f64 {
        let (grid, ns) = points(beta);
        let omega: Vec<f64> = (-10..=10).map(|k| 0.2 * f64::from(k)).collect();
        let mut worst = 0.0_f64;
        for &(a, b) in &one.channels {
            let x = one.term_list(a, b, &Default::default()).expect("terms");
            let y = other.term_list(a, b, &Default::default()).expect("terms");
            for (p, q) in x
                .tau(&grid)
                .expect("tau")
                .into_iter()
                .zip(y.tau(&grid).expect("tau"))
            {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x
                .imfreq(&ns)
                .expect("imfreq")
                .into_iter()
                .zip(y.imfreq(&ns).expect("imfreq"))
            {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x
                .spectral_function(&omega, 0.3)
                .expect("spectral function")
                .into_iter()
                .zip(y.spectral_function(&omega, 0.3).expect("spectral function"))
            {
                worst = worst.max((p - q).abs());
            }
        }
        worst
    }

    /// The options of a partial enumeration: no thermal cutoff and
    /// twelve states at most, the lowest by weight, so that the kept
    /// states are few and the states left out many in every model of the
    /// tests.
    fn partial(channels: Vec<(FactorId, FactorId)>) -> LehmannLowOpts {
        LehmannLowOpts {
            channels,
            cutoff: 0.0,
            max_states: 12,
            ..LehmannLowOpts::default()
        }
    }

    /// The Hubbard ring of three sites under a potential that differs
    /// from a site to the next, `0.13`, `0.29` and `0.47`: no level of it
    /// is degenerate, so that no set of kept states splits a level.
    fn perturbed() -> (Space, Expr) {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let potential = [0.13, 0.29, 0.47]
            .iter()
            .enumerate()
            .flat_map(|(site, &v)| {
                [2 * site, 2 * site + 1].map(|mode| {
                    Term::new(Complex::from(v), vec![Elem::Number(FactorId::new(mode))])
                })
            })
            .collect();
        (space, h + Expr::from_terms(potential))
    }

    /// Whether the states kept of every block are whole levels: the
    /// enumeration and the dense spectrum may pick different vectors of a
    /// split level, and a single member of a level has no weight of
    /// transition of its own.
    fn whole_levels(diag: &Diagonalized, kept: &[usize]) {
        for (b, &k) in kept.iter().enumerate() {
            let evals = &diag.blocks()[b].evals;
            if k == 0 || k == evals.len() {
                continue;
            }
            assert!(
                evals[k] - evals[k - 1] > 1e-6,
                "the block {b}: the kept {k} states split the level at {}",
                evals[k]
            );
        }
    }

    /// The number of states the enumeration of the `opts` keeps in
    /// every block.
    fn kept(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        opts: &LehmannLowOpts,
    ) -> Vec<usize> {
        diagonalize_thermal(
            h,
            space,
            blocks,
            beta,
            opts.cutoff,
            opts.max_states,
            &opts.eigensolver,
        )
        .expect("the enumeration")
        .blocks
        .iter()
        .map(|block| block.evals.len())
        .collect()
    }

    /// The reference over the kept states of every block by dense
    /// matrices, `kept[b]` of them in the block `b`: the origin of the
    /// trace is a kept state `x` and an intermediate state `y` is reached
    /// from it by `c^dag`, `tau` weighing the origin alone and the
    /// Matsubara function both ends, an omitted intermediate keeping its
    /// weight as the terms of a masked state do; `tau`, the Matsubara
    /// function and `Z_K` on every channel.
    fn reference(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        kept: &[usize],
        channels: &[(FactorId, FactorId)],
    ) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>, f64) {
        let diag =
            diagonalize(h, space, blocks, &DiagonalizationOpts::default()).expect("diagonalized");
        let emin = diag.emin;
        let weight =
            |block: usize, state: usize| (-beta * (diag.blocks()[block].evals[state] - emin)).exp();
        let z: f64 = (0..blocks.len())
            .map(|b| (0..kept[b]).map(|x| weight(b, x)).sum::<f64>())
            .sum();
        let (grid, ns) = points(beta);
        let mut tau = vec![vec![Complex::ZERO; grid.len()]; channels.len()];
        let mut imfreq = vec![vec![Complex::ZERO; ns.len()]; channels.len()];
        for (k, &(a, b)) in channels.iter().enumerate() {
            let (left, right) = (
                Expr::new(Complex::ONE, vec![Elem::Annihilate(a)]),
                Expr::new(Complex::ONE, vec![Elem::Annihilate(b)]),
            );
            for reached in 0..blocks.len() {
                // the links of the annihilation operators lead from the
                // intermediate states to the block of the origins
                let targets = diag.connect(&left, reached, 0.0).expect("the link");
                let others = diag.connect(&right, reached, 0.0).expect("the link");
                for (to, link) in &targets {
                    let Some((_, other)) = others.iter().find(|(t, _)| t == to) else {
                        continue;
                    };
                    for x in 0..kept[*to] {
                        // the origin and its weight
                        let (wx, ex) = (weight(*to, x), diag.blocks()[*to].evals[x]);
                        for y in 0..link.ncols() {
                            // `<x|c_a|y><y|c_b^dag|x>`
                            let kernel = link.get(x, y) * other.get(x, y).conj();
                            let ey = diag.blocks()[reached].evals[y];
                            // an intermediate state keeps its weight in
                            // the Matsubara function, as the terms of a
                            // masked state do
                            let wy = weight(reached, y);
                            for (i, &t) in grid.iter().enumerate() {
                                tau[k][i] -= wx * kernel * Complex::from((-t * (ey - ex)).exp())
                                    / Complex::from(z);
                            }
                            for (i, &index) in ns.iter().enumerate() {
                                let pole =
                                    Complex::new(0.0, iomega(beta, index)) + Complex::from(ex - ey);
                                imfreq[k][i] +=
                                    kernel * Complex::from(wx + wy) / pole / Complex::from(z);
                            }
                        }
                    }
                }
            }
        }
        (tau, imfreq, z)
    }

    /// With every state kept the reference is `lehmann_single`: `tau`
    /// and the Matsubara function within `1e-12` on every channel, the
    /// same partition function.
    #[test]
    fn the_reference_is_the_dense_representation() {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let kept: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let dense = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: channels(),
                ..LehmannOpts::default()
            },
        )
        .expect("the dense representation");
        let (grid, ns) = points(beta);
        for (k, &(a, b)) in dense.channels.iter().enumerate() {
            let terms = dense.term_list(a, b, &Default::default()).expect("terms");
            let worst = gap(
                &(
                    terms.tau(&grid).expect("tau"),
                    terms.imfreq(&ns).expect("imfreq"),
                    dense.z_shift,
                ),
                &(expected.0[k].clone(), expected.1[k].clone(), expected.2),
            );
            assert!(
                worst <= 1e-12,
                "the channel {k}: the largest distance {worst:e}"
            );
        }
        assert!((dense.z_shift - expected.2).abs() <= 1e-12 * expected.2);
    }

    /// The values of a channel of the representation over the low
    /// states: `tau`, the Matsubara function and `Z_K`.
    fn found(low: &LowEnergyGreen, k: usize) -> (Vec<Complex>, Vec<Complex>, f64) {
        let (grid, ns) = points(low.green.beta);
        let (a, b) = low.green.channels[k];
        let terms = low
            .green
            .term_list(a, b, &Default::default())
            .expect("terms");
        (
            terms.tau(&grid).expect("tau"),
            terms.imfreq(&ns).expect("imfreq"),
            low.z_kept,
        )
    }

    /// The largest distance of the values of two results.
    fn gap(
        one: &(Vec<Complex>, Vec<Complex>, f64),
        other: &(Vec<Complex>, Vec<Complex>, f64),
    ) -> f64 {
        one.0
            .iter()
            .chain(&one.1)
            .zip(other.0.iter().chain(&other.1))
            .map(|(p, q)| (*p - *q).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The largest distance to the reference on every channel.
    fn worst(low: &LowEnergyGreen, expected: &(Vec<Vec<Complex>>, Vec<Vec<Complex>>, f64)) -> f64 {
        (0..low.green.channels.len())
            .map(|k| {
                gap(
                    &found(low, k),
                    &(expected.0[k].clone(), expected.1[k].clone(), expected.2),
                )
            })
            .fold(0.0_f64, f64::max)
    }

    /// The occupied level alone gives the removal pole in both orders.
    /// Keeping both ends at zero cutoff must not double the residue.
    #[test]
    fn the_negative_level_keeps_its_removal_pole_in_either_block_order() {
        let (space, ids) = modes(1);
        let h = number_operator(-1.0, 0);
        let beta = 30.0;
        let opts = LehmannLowOpts {
            channels: vec![(ids[0], ids[0])],
            ..Default::default()
        };
        let state = thermal(&h, &space, beta);
        let full = lehmann(&state, 1);
        let masked = lehmann(&state.truncate(opts.cutoff).expect("mask").state, 1);
        let mut blocks = fock_blocks(&space);
        for (expected, counts, cutoff) in [
            (&masked, [1, 0], opts.cutoff),
            (&masked, [0, 1], opts.cutoff),
            (&full, [1, 1], 0.0),
            (&full, [1, 1], 0.0),
        ] {
            blocks.swap(0, 1);
            let opts = LehmannLowOpts {
                cutoff,
                ..opts.clone()
            };
            assert_eq!(kept(&h, &space, &blocks, beta, &opts), counts);
            let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("low states");
            assert_eq!(low.green.pairs.len(), 1);
            assert_eq!(low.green.pairs[0].row_masked, [cutoff != 0.0]);
            assert_eq!(low.green.pairs[0].col_masked, [false]);
            for green in [expected, &low.green] {
                let terms = green.term_list(0, 0, &Default::default()).expect("terms");
                let anti = green.anticommutator(0, 0).expect("sum");
                let peak = green.spectral_function(0, 0, &[-1.0], 0.1).expect("peak")[0];
                assert!((anti - Complex::ONE).abs() < 1e-12, "{counts:?}: {anti}");
                assert!((terms.moment(0) - Complex::ONE).abs() < 1e-12);
                assert!((terms.moment(1) + Complex::ONE).abs() < 1e-12);
                assert!((peak - 10.0 / PI).abs() < 1e-12);
                let pole = terms.retarded(&[-1.0], 0.1).expect("retarded")[0];
                assert!((pole - Complex::new(0.0, -10.0)).abs() < 1e-12);
                assert!((green.n(ids[0]).expect("occupation") - 1.0).abs() < 1e-12);
            }
            assert!(distance(expected, &low.green, beta) < 1e-12);
        }
    }

    /// A complex link fixes the order of the conjugate factors. The
    /// doubly occupied state, when kept, reaches a partially kept block.
    #[test]
    fn complex_hopping_matches_the_masked_trace_on_both_axes() {
        let (space, ids) = modes(2);
        let (a, b) = (ids[0], ids[1]);
        let h = number_operator(-0.3, 0)
            + number_operator(-0.3, 1)
            + hermitian_pair(
                &[Elem::Create(a), Elem::Annihilate(b)],
                Complex::new(0.6, 0.8),
            );
        let beta = 2.0;
        let (grid, ns) = points(beta);
        let omega = [-1.3, -0.6, 0.0, 0.7];
        let fock = fock_blocks(&space);
        for (order, max_states, cutoff) in [
            ([1, 0, 2], 1, 0.25),
            ([1, 2, 0], 1, 0.25),
            ([2, 1, 0], 2, 0.1),
        ] {
            let blocks = order.map(|i| fock[i].clone());
            let opts = LehmannLowOpts {
                channels: vec![(a, a), (a, b), (b, a), (b, b)],
                max_states,
                cutoff: 0.0,
                ..Default::default()
            };
            let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("low states");
            let truncated = thermal(&h, &space, beta).truncate(cutoff).expect("mask");
            let masked = lehmann(&truncated.state, 2);
            // Truncation retains the full partition function; the low
            // representation normalizes by the kept weight instead.
            let scale = 1.0 / (1.0 - truncated.omitted);
            assert!((low.z_kept * scale - masked.z_shift).abs() < 1e-12);
            let compare = |x: Complex, y: Complex| {
                assert!(
                    (x - y.scale(scale)).abs() < 1e-12,
                    "{order:?}: {x} vs {y} * {scale}"
                );
            };
            let rho = masked.density_matrix();
            assert!(rho[1].im.abs() > 0.1);
            for (x, y) in low.green.density_matrix().into_iter().zip(rho) {
                compare(x, y);
            }
            for &(i, j) in &masked.channels {
                let x = low
                    .green
                    .term_list(i, j, &Default::default())
                    .expect("terms");
                let y = masked.term_list(i, j, &Default::default()).expect("terms");
                compare(low.green.anticommutator(i, j).expect("sum"), y.moment(0));
                for k in 0..=2 {
                    compare(x.moment(k), y.moment(k));
                }
                for (actual, expected) in [
                    (
                        low.green.tau(i, j, &grid).expect("tau"),
                        masked.tau(i, j, &grid).expect("tau"),
                    ),
                    (x.tau(&grid).expect("tau"), y.tau(&grid).expect("tau")),
                    (
                        x.imfreq(&ns).expect("imfreq"),
                        y.imfreq(&ns).expect("imfreq"),
                    ),
                    (
                        x.retarded(&omega, 0.2).expect("retarded"),
                        y.retarded(&omega, 0.2).expect("retarded"),
                    ),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (p, q) in actual.into_iter().zip(expected) {
                        compare(p, q);
                    }
                }
            }
        }
    }

    /// With the higher particle sectors first, several kept columns
    /// reach different Krylov rows. Even a short basis preserves the
    /// integrated weight and the density of the retained trace.
    #[test]
    fn removal_rows_preserve_the_sum_rules_for_multiple_origins() {
        let (space, h) = perturbed();
        let mut blocks = fock_blocks(&space);
        blocks.reverse();
        let beta = 2.5;
        let opts = LehmannLowOpts {
            krylov: 2,
            ..partial(channels())
        };
        let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("low states");
        let trace = diagonalize_thermal(
            &h,
            &space,
            &blocks,
            beta,
            opts.cutoff,
            opts.max_states,
            &opts.eigensolver,
        )
        .expect("retained trace");
        assert!(low.green.pairs.iter().any(|pair| {
            pair.cols.len() > 1
                && pair.rows.len() > 2
                && pair.row_masked.iter().all(|&masked| masked)
                && pair.col_masked.iter().all(|&masked| !masked)
        }));
        let rho = low.green.density_matrix();
        for (&(i, j), &(a, b)) in low.green.channels.iter().zip(&opts.channels) {
            let anti = if a == b { Complex::ONE } else { Complex::ZERO };
            assert!((low.green.anticommutator(i, j).expect("sum") - anti).abs() < 1e-12);
            let op = Expr::new(Complex::ONE, vec![Elem::Create(b), Elem::Annihilate(a)]);
            let expected = trace.expectation(&op).expect("density");
            assert!((rho[i * low.green.modes().len() + j] - expected).abs() < 1e-12);
        }
    }

    /// Even without a Krylov remainder the retained kernel must fit.
    #[test]
    fn a_kept_pair_is_billed_once_before_allocation() {
        let (space, ids) = modes(1);
        let blocks = fock_blocks(&space);
        let h = number_operator(-1.0, 0);
        let build = |budget| {
            let opts = LehmannLowOpts {
                channels: vec![(ids[0], ids[0])],
                budget,
                cutoff: 0.0,
                ..Default::default()
            };
            lehmann_low(&h, &space, &blocks, 1.0, &opts)
        };
        let bytes = size_of::<Complex>();
        assert!(
            matches!(build(bytes - 1), Err(Error::CapacityExceeded { requested, limit })
            if requested == bytes && limit == bytes - 1)
        );
        assert!(build(bytes).is_ok());
    }

    /// A second three-component removal basis shares the budget with
    /// two addition kernels, the first removal row and then its own.
    #[test]
    fn the_removal_basis_counts_the_rows_under_construction() {
        let (space, ids) = modes(3);
        let (a, b) = (ids[0], ids[1]);
        let h = number_operator(-2.0, 2)
            + hermitian_pair(&[Elem::Create(a), Elem::Annihilate(b)], Complex::ONE);
        let mut blocks = fock_blocks(&space);
        blocks.swap(0, 2);
        let build = |entries| {
            let opts = LehmannLowOpts {
                channels: vec![(a, a), (b, b)],
                max_states: 1,
                krylov: 1,
                budget: entries * size_of::<Complex>(),
                ..Default::default()
            };
            lehmann_low(&h, &space, &blocks, 2.0, &opts)
        };
        assert!(matches!(build(5), Err(Error::CapacityExceeded { .. })));
        assert!(matches!(build(6), Err(Error::CapacityExceeded { .. })));
        assert!(build(7).is_ok());
    }

    /// Every state kept, the representation over the low states is
    /// `lehmann_single`: the kernels of the kept states alone, no Krylov
    /// row, `tau`, the Matsubara function and the spectral function
    /// within `1e-12` on every channel, the same partition function and
    /// no omitted weight.
    #[test]
    fn every_state_kept_is_the_dense_representation() {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let opts = LehmannLowOpts {
            channels: channels(),
            cutoff: 0.0,
            max_states: usize::MAX,
            ..LehmannLowOpts::default()
        };
        let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
        assert_eq!(low.bound, 0.0);
        assert!(!low.capped);
        // no Krylov row: every row is a kept state
        for pair in &low.green.pairs {
            assert!(pair.row_masked.iter().all(|masked| !masked));
        }
        let dense = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: channels(),
                ..LehmannOpts::default()
            },
        )
        .expect("the dense representation");
        let worst = distance(&dense, &low.green, beta);
        assert!(worst <= 1e-12, "the largest distance {worst:e}");
        assert!((low.z_kept - dense.z_shift).abs() <= 1e-12 * dense.z_shift);
    }

    /// With states left out by the limit of the enumeration and a
    /// complete Krylov space, the Krylov states are the intermediate
    /// states left out: `tau`, the Matsubara function and `Z_K` are those
    /// of the dense reference within `1e-9` on every channel.
    #[test]
    fn the_krylov_states_are_the_states_left_out() {
        let (space, h) = perturbed();
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let krylov = blocks.iter().map(BlockBasis::len).max().unwrap_or(0);
        let opts = LehmannLowOpts {
            krylov,
            ..partial(channels())
        };
        let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
        // the limit leaves states out, the Krylov columns stand for those
        // met on the way, masked, and the origin of a trace is kept
        let kept = kept(&h, &space, &blocks, beta, &opts);
        let total: usize = blocks.iter().map(BlockBasis::len).sum();
        assert!(low.capped && kept.iter().sum::<usize>() < total, "{kept:?}");
        let diag = diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default())
            .expect("diagonalized");
        whole_levels(&diag, &kept);
        // Addition starts in an unmasked row. Removal starts in an
        // unmasked column and contributes only the omitted rows.
        let mut removals = 0;
        for pair in &low.green.pairs {
            if pair.row_masked.iter().any(|masked| *masked) {
                assert!(pair.row_masked.iter().all(|masked| *masked));
                assert!(pair.col_masked.iter().all(|masked| !*masked));
                removals += 1;
            } else {
                assert!(pair.row_masked.iter().all(|masked| !*masked));
            }
        }
        assert!(removals > 0);
        assert!(
            low.green.pairs.iter().any(|pair| pair
                .col_masked
                .iter()
                .filter(|masked| **masked)
                .count()
                >= 3)
        );
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let worst = worst(&low, &expected);
        assert!(worst <= 1e-9, "the largest distance {worst:e}");
        assert!((low.z_kept - expected.2).abs() <= 1e-12 * expected.2);
    }

    /// A shorter Krylov space reaches the intermediate states left out
    /// the less: the distance to the reference falls as the dimension
    /// grows, below `1e-9` once the space is complete.
    #[test]
    fn the_krylov_space_converges() {
        let (space, h) = perturbed();
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let krylov = blocks.iter().map(BlockBasis::len).max().unwrap_or(0);
        let opts = partial(channels());
        let kept = kept(&h, &space, &blocks, beta, &opts);
        let diag = diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default())
            .expect("diagonalized");
        whole_levels(&diag, &kept);
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let mut distances = Vec::new();
        for krylov in [2, 4, 6, krylov] {
            let opts = LehmannLowOpts {
                krylov,
                ..partial(channels())
            };
            let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
            distances.push(worst(&low, &expected));
        }
        assert!(
            distances[0] > distances[1]
                && distances[1] > distances[2]
                && distances[2] > distances[3],
            "{distances:?}"
        );
        assert!(distances[3] <= 1e-9, "{distances:?}");
    }

    /// What cannot be taken is refused: a mode that is not a fermion, no
    /// Krylov vector, a budget that holds no Krylov basis.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            1.0,
            &LehmannLowOpts {
                channels: vec![(FactorId::new(99), FactorId::new(0))],
                ..LehmannLowOpts::default()
            },
        )
        .expect_err("not a fermion");
        assert_eq!(
            err.to_string(),
            "invalid input: lehmann_low: the mode 99 is not a fermion"
        );
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            1.0,
            &LehmannLowOpts {
                channels: channels(),
                krylov: 0,
                ..LehmannLowOpts::default()
            },
        )
        .expect_err("no Krylov vector");
        assert_eq!(
            err.to_string(),
            "invalid input: lehmann_low: at least one Krylov vector is needed"
        );
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            5.0,
            &LehmannLowOpts {
                budget: 1,
                ..partial(channels())
            },
        )
        .expect_err("no room");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err}");
    }
}
