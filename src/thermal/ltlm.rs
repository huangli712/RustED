//
// Project : RustED (风荷)
// File    : src/thermal/ltlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the low-temperature Lanczos correction: the thermally
//           relevant states enumerated, the rest of every block
//           estimated over Gaussian start vectors
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::thermal::draw_plan::Temperatures;
use crate::thermal::ltlm_block::{LtlmBlock, LtlmCall};
use crate::thermal::ltlm_types::{LtlmOpts, LtlmResult};

use crate::blocks::check_blocks;
use crate::budget::uncountable;
use crate::diagonalization::{check_whole, diagonalize_thermal};
use crate::krylov::check_krylov;
use crate::thermal::ltlm_block::take_block_ltlm;
use crate::thermal::ltlm_reduce::reduce_ltlm;

/// Reject unusable options and inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or an inverse temperature that
/// is not usable.
fn check_ltlm(opts: &LtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(
            "ltlm: at least one inverse temperature is needed".to_owned(),
        ));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ltlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    if opts.samples == 0 {
        return Err(Error::InvalidInput(
            "ltlm: at least one sample is needed".to_owned(),
        ));
    }
    check_krylov("ltlm", opts.krylov)?;
    if opts.max_states > 0 {
        check_whole("ltlm", &opts.eigensolver)?;
    }
    Ok(())
}

/// The bytes of the eigenvectors of the low states of the enumeration,
/// by the capacity of their allocations, saturated.
fn vectors_of(low: &ThermalSpectrum) -> usize {
    let mut bytes = 0usize;
    for block in &low.blocks {
        bytes = bytes
            .saturating_add(
                block
                    .evecs
                    .capacity()
                    .saturating_mul(size_of::<Vec<Complex>>()),
            )
            .saturating_add(block.evecs.iter().fold(0usize, |held, v| {
                held.saturating_add(v.capacity().saturating_mul(size_of::<Complex>()))
            }));
    }
    bytes
}

/// The thermodynamic sums and the expectation values of the Hermitian
/// `observables` of the Hamiltonian `h` on the `blocks` of `space` at
/// every inverse temperature of `betas`, in their order, by the
/// low-temperature Lanczos correction of the finite-temperature Lanczos
/// method, in its symmetric form.
///
/// The states of a block `b` of `D_b` states are split in two. The `M_b`
/// low states `|b k>`, of the energies `E_b k`, are enumerated once, at
/// the largest inverse temperature, by `diagonalize_thermal` with
/// `opts.cutoff`, `opts.max_states` and `opts.eigensolver`: their part of
/// every sum is exact. The other states are estimated over `opts.samples`
/// start vectors `|b r>`, Gaussian and projected onto the orthogonal
/// complement of the low states, where they are isotropic: `E |r><r|` is
/// `P_b / (D_b - M_b)`, `P_b` the projector onto that complement. With
/// `E_ref` the lowest energy found, `|psi_b r>` the vector
/// `e^{-beta (H - E_ref) / 2} |b r>` and `w_b k` the weight
/// `e^{-beta (E_b k - E_ref)}`,
///
/// `Z = sum_b [ sum_k w_b k + ((D_b - M_b) / R_b) sum_r <psi_b r|psi_b r> ]`
///
/// `N[O] = sum_b [ sum_k w_b k <b k|O|b k> + ((D_b - M_b) / R_b) sum_r <psi_b r|O|psi_b r> ]`
///
/// and `<O> = N[O] / Z`. Every numerator is a diagonal form, the
/// Hamiltonian among the observables: the estimate is exact for any `O`,
/// commuting with `H` or not, once every state is a low state. The vector
/// `|psi>` and the partition function of a start vector come from the
/// Krylov space of that vector in the complement of the low states,
/// through one eigendecomposition for all the inverse temperatures; every
/// start vector shifts its own sums by its lowest Ritz value, rescaled to
/// `E_ref` at the end.
///
/// The rows are those of `ftlm`, with `E_min` the reference energy
/// `E_ref`: the lowest energy the enumeration found over every block, or
/// the lowest Ritz value met without an enumeration (`max_states = 0`).
/// `kept` is the share of the low states in the partition function. The
/// standard errors are a stratified Jackknife over the start vectors of
/// every block; a block of fewer than two start vectors gives none, and
/// `SampleEstimate.error` is the sampling error alone: the ratio `N / Z` of two
/// estimates is biased by `O(1 / R)`, and a block whose Krylov bases do
/// not fit `opts.budget` is handled by the three-term recurrence without
/// them, on `P H P`, an approximation (see `Tridiagonal`) of the same
/// kind as in `ftlm`.
///
/// The path of a block, the memory of its samples, the admission of the
/// whole call and the samples handled at the same time are those of
/// `ftlm`; the eigenvectors of the low states are kept for the whole call
/// and counted in it. Observables must not leave a block.
///
/// # Errors
/// Returns `Error::InvalidInput` for no inverse temperature or one that
/// is not finite and non-negative, no sample, no Krylov vector, a shard
/// in `opts.eigensolver`, an observable that is not Hermitian on a block or
/// leaves it, and a block without a state; the errors of
/// `diagonalize_thermal` for the enumeration; `Error::HermiticityViolation`
/// when `h` is not Hermitian on a block; `Error::CapacityExceeded` as
/// `ftlm` returns it, and when the eigenvectors of the low states, the
/// rows of the reduction or the outputs do not fit the budget of the
/// call; and the errors of `tridiagonalize_deflated`, of
/// `tridiagonalize_free` and of `eigh`.
pub fn ltlm(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &LtlmOpts,
) -> Result<LtlmResult, Error> {
    check_ltlm(opts, betas)?;
    check_blocks(space, blocks, "ltlm")?;
    let limits = MemoryLimits::new(opts.budget)?;
    // the low states, enumerated once at the largest inverse temperature
    let low = if opts.max_states == 0 {
        None
    } else {
        let largest = betas.iter().copied().fold(0.0, f64::max);
        Some(diagonalize_thermal(
            h,
            space,
            blocks,
            largest,
            opts.cutoff,
            opts.max_states,
            &opts.eigensolver,
        )?)
    };
    let halves: Vec<f64> = betas.iter().map(|beta| beta / 2.0).collect();
    let temperatures = Temperatures {
        betas,
        halves: &halves,
    };
    let call = LtlmCall {
        h,
        space,
        observables,
        opts,
        limits,
    };
    // the records of the blocks and the eigenvectors of the low states
    // are kept for the whole call
    let mut held = MemoryUsage {
        kept: size_of::<LtlmBlock>()
            .checked_mul(blocks.len())
            .and_then(|n| n.checked_add(low.as_ref().map_or(0, vectors_of)))
            .ok_or(uncountable(limits.total))?,
        ..MemoryUsage::default()
    };
    let mut data: Vec<LtlmBlock> = Vec::with_capacity(blocks.len());
    for (b, basis) in blocks.iter().enumerate() {
        // the enumeration keeps one entry per block, in the order of the
        // list
        let kept = low.as_ref().and_then(|low| low.blocks.get(b));
        data.push(take_block_ltlm(
            &call,
            basis,
            kept,
            b,
            &temperatures,
            &mut held,
        )?);
    }
    let (results, kept) = reduce_ltlm(
        betas,
        observables.len(),
        held.kept,
        limits.total,
        low.as_ref(),
        &data,
    )?;
    Ok(LtlmResult { low, results, kept })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::parallel::Shard;

    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::krylov::EigensolverOpts;
    use crate::operators::{Elem, Term};
    use crate::thermal::FtlmOpts;

    use crate::dense::eigh;
    use crate::sampling::gaussian_start;
    use crate::testing::{
        applied, atom, chain, close, dense, fock_blocks, hopping, hubbard, overlap, thermal,
    };
    use crate::thermal::ftlm;

    /// `S^z_0 S^z_1` between the first two sites of a chain of spins.
    fn bond() -> Expr {
        Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(0)), Elem::Sz(FactorId::new(1))],
        )
    }

    /// With every state a low state (`cutoff = 0`, `max_states` the
    /// number of the states) the correction is the thermal state: on the
    /// Hubbard atom and on the dimer, block by block, the partition
    /// function, the energy, the entropy, the heat capacity and the free
    /// energy are those of `ThermalState` to `1e-12`, every standard
    /// error is zero and the share of the low states is one.
    #[test]
    fn with_every_state_kept_the_correction_is_the_thermal_state() {
        let (atom_space, atom_h, _, _) = atom(4.0, 2.0);
        let (dimer_space, dimer_h) = hubbard(2, 0.5, 1.0, 0.0);
        for (space, h, states) in [
            (&atom_space, &atom_h, 4usize),
            (&dimer_space, &dimer_h, 16usize),
        ] {
            let blocks = fock_blocks(space);
            let opts = LtlmOpts {
                cutoff: 0.0,
                max_states: states,
                ..LtlmOpts::default()
            };
            let betas = [0.0, 0.7, 3.0, 20.0];
            let found = ltlm(h, space, &blocks, &betas, &[], &opts).expect("ltlm");
            let low = found.low.as_ref().expect("enumerated");
            assert!(!low.capped);
            assert_eq!(low.bound, 0.0);
            let kept: usize = low.blocks.iter().map(|block| block.evals.len()).sum();
            assert_eq!(kept, states);
            for (j, &beta) in betas.iter().enumerate() {
                let exact = thermal(h, space, beta);
                let row = &found.results[j];
                let partition = (exact.ln_partition_function() + beta * exact.energy_min()).exp();
                close(row.partition.mean, partition, "the partition function");
                close(row.energy.mean, exact.energy(), "the energy");
                close(row.entropy.mean, exact.entropy(), "the entropy");
                close(row.heat.mean, exact.heat_capacity(), "the heat capacity");
                assert_eq!(
                    (
                        row.partition.error,
                        row.energy.error,
                        row.entropy.error,
                        row.heat.error
                    ),
                    (0.0, 0.0, 0.0, 0.0)
                );
                assert_eq!((found.kept[j].mean, found.kept[j].error), (1.0, 0.0));
                if beta == 0.0 {
                    assert!(row.free.is_none());
                } else {
                    let free = row.free.as_ref().expect("the free energy");
                    close(
                        free.mean,
                        exact.free_energy().expect("free energy"),
                        "the free energy",
                    );
                    assert_eq!(free.error, 0.0);
                }
            }
        }
    }

    /// On the dimer, every state a low state, an observable that does not
    /// commute with the Hamiltonian beside the total number that does: the
    /// symmetric form gives both expectation values exactly, to `1e-12`,
    /// with a zero error.
    #[test]
    fn an_observable_that_does_not_commute_is_taken_exactly() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let number = Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        );
        let observables = [hopping(0, 1), number];
        let whole = Sector::new(&space, &[]).expect("sector");
        for beta in [0.5, 6.0] {
            let opts = LtlmOpts {
                cutoff: 0.0,
                max_states: 16,
                ..LtlmOpts::default()
            };
            let found = ltlm(&h, &space, &blocks, &[beta], &observables, &opts).expect("ltlm");
            let (_, _, _, values) = dense(&h, &observables, &space, &whole, beta);
            for (o, &value) in values.iter().enumerate() {
                close(
                    found.results[0].observables[o].mean,
                    value,
                    "the observable {o}",
                );
                assert_eq!(found.results[0].observables[o].error, 0.0);
            }
        }
    }

    /// The dimer as one block of sixteen states, one low state, a
    /// complete Krylov space and two start vectors: the estimate is, to
    /// `1e-12`, what the same Gaussian start vectors give when they are
    /// propagated by the dense eigendecomposition of the block,
    /// `e^{-beta (H - E_ref) / 2} r` computed here with `eigh`. The search
    /// of the low state is held to `1e-14`: the residual of that state is
    /// what separates `H` from `P H P` on the start vectors. With two
    /// start vectors the standard error of the partition function is the
    /// Jackknife by hand, `(D - M) |z_1 - z_0| / 2`.
    #[test]
    fn the_start_vectors_propagated_by_the_dense_decomposition_give_the_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let whole = Sector::new(&space, &[]).expect("sector");
        let dim = whole.len();
        assert_eq!(dim, 16);
        let blocks = [BlockBasis::Fock(whole.clone())];
        let observable = hopping(0, 1);
        let betas = [0.0, 1.0, 7.0];
        let opts = LtlmOpts {
            cutoff: 0.0,
            max_states: 1,
            samples: 2,
            krylov: dim,
            seed: 7,
            eigensolver: EigensolverOpts {
                tolerance: 1e-14,
                ..EigensolverOpts::default()
            },
            ..LtlmOpts::default()
        };
        let found = ltlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("ltlm");
        let low = found.low.as_ref().expect("enumerated");
        assert_eq!(low.blocks[0].evals.len(), 1);
        let (energy, state) = (low.blocks[0].evals[0], low.blocks[0].evecs[0].clone());
        let e_ref = low.emin;
        // the dense matrices and the eigendecomposition
        let matrix = h.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let matrix_o = observable
            .assemble(&space, &whole, &whole, 0.0)
            .expect("assemble");
        let (e, v) = eigh(&matrix).expect("eigh");
        // the same start vectors as the call took
        let starts: Vec<Vec<Complex>> = (0..opts.samples)
            .map(|r| gaussian_start(opts.seed, 0, r, dim, std::slice::from_ref(&state)))
            .collect();
        // what every start vector adds at every inverse temperature: the
        // partition function, `<psi|H|psi>`, `<psi|H^2|psi>` and
        // `<psi|O|psi>`
        let mut rows: Vec<Vec<[f64; 4]>> = Vec::new();
        for &beta in &betas {
            let mut at = Vec::new();
            for r in &starts {
                // `e^{-beta (H - E_ref) / 2} r` through the dense
                // eigendecomposition
                let mut psi = vec![Complex::ZERO; dim];
                for (n, &en) in e.iter().enumerate() {
                    let component: Complex = (0..dim).map(|i| v.get(i, n).conj() * r[i]).sum();
                    let factor = component * Complex::from((-beta * (en - e_ref) / 2.0).exp());
                    for (x, i) in psi.iter_mut().zip(0..dim) {
                        *x += factor * v.get(i, n);
                    }
                }
                let acted = applied(&matrix, &psi);
                at.push([
                    overlap(&psi, &psi).re,
                    overlap(&psi, &acted).re,
                    overlap(&acted, &acted).re,
                    overlap(&psi, &applied(&matrix_o, &psi)).re,
                ]);
            }
            rows.push(at);
        }
        // the low state, through the dense matrices
        let acted = applied(&matrix, &state);
        let low_row = [
            overlap(&state, &acted).re,
            overlap(&acted, &acted).re,
            overlap(&state, &applied(&matrix_o, &state)).re,
        ];
        let gain = (dim - 1) as f64 / opts.samples as f64;
        for (j, &beta) in betas.iter().enumerate() {
            let weight = (-beta * (energy - e_ref)).exp();
            let mut totals = [
                weight,
                weight * low_row[0],
                weight * low_row[1],
                weight * low_row[2],
                weight,
            ];
            for row in &rows[j] {
                for (total, &value) in totals.iter_mut().zip(row.iter()) {
                    *total += gain * value;
                }
            }
            let [z, a, b, o, low_z] = totals;
            let u = a / z;
            let row = &found.results[j];
            close(row.partition.mean, z, "the partition function");
            close(row.energy.mean, u, "the energy");
            close(
                row.heat.mean,
                beta * beta * (b / z - u * u),
                "the heat capacity",
            );
            close(row.entropy.mean, z.ln() + beta * (u - e_ref), "the entropy");
            close(row.observables[0].mean, o / z, "the observable");
            close(found.kept[j].mean, low_z / z, "the share of the low states");
            let missed = (rows[j][0][0] - rows[j][1][0]).abs();
            close(
                row.partition.error,
                (dim - 1) as f64 * missed / 2.0,
                "the error of the partition function",
            );
        }
    }

    /// The sector of twice the spin projection `0` of the spin-1/2 chain
    /// of ten sites, 252 states, against the dense spectrum: four low
    /// states, eight start vectors of a complete Krylov space, at
    /// `beta = 5` and at `beta = 20`. The energy comes within three
    /// standard errors of the dense value and `1e-12`, the entropy within
    /// three, and the share of the low states within three of the dense
    /// share of the four lowest states.
    #[test]
    fn the_heisenberg_sector_comes_within_the_error_bars() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 252);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let opts = LtlmOpts {
            max_states: 4,
            samples: 8,
            krylov: 252,
            ..LtlmOpts::default()
        };
        let betas = [5.0, 20.0];
        let found = ltlm(h, space, &blocks, &betas, &[], &opts).expect("ltlm");
        let low = found.low.as_ref().expect("enumerated");
        assert_eq!(low.blocks[0].evals.len(), 4);
        assert!(low.capped);
        let matrix = h.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let (e, _) = eigh(&matrix).expect("eigh");
        for (j, &beta) in betas.iter().enumerate() {
            let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
            let z: f64 = weights.iter().sum();
            let energy = weights.iter().zip(&e).map(|(w, x)| w * x).sum::<f64>() / z;
            let row = &found.results[j];
            let missed = (row.energy.mean - energy).abs();
            assert!(
                missed <= 3.0 * row.energy.error + 1e-12,
                "beta {beta}: the energy {missed:e} against the bar {}",
                row.energy.error
            );
            let entropy = z.ln() + beta * (energy - e[0]);
            let missed = (row.entropy.mean - entropy).abs();
            assert!(
                missed <= 3.0 * row.entropy.error,
                "beta {beta}: the entropy {missed:e} against the bar {}",
                row.entropy.error
            );
            let share = weights[..4].iter().sum::<f64>() / z;
            let missed = (found.kept[j].mean - share).abs();
            assert!(
                missed <= 3.0 * found.kept[j].error,
                "beta {beta}: the share {missed:e} against the bar {}",
                found.kept[j].error
            );
        }
    }

    /// Without the enumeration (`max_states = 0`) and with a complete
    /// Krylov space the estimate is the one of `ftlm` over its random
    /// start vectors, to the statistical accuracy of both: the sector of
    /// twice the spin projection `1` of the chain of nine sites, 126
    /// states, forty start vectors, one seed. The two estimates are
    /// unbiased, their start vectors of another distribution: the energy,
    /// the entropy, the heat capacity and the bond correlation come within
    /// four standard errors of the dense values and within four of their
    /// combined ones of each other.
    #[test]
    fn without_the_enumeration_the_estimate_is_that_of_ftlm() {
        let model = chain(9, 0.3, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(1)]).expect("sector");
        assert_eq!(sector.len(), 126);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let observables = [bond()];
        let beta = 4.0;
        let corrected = ltlm(
            h,
            space,
            &blocks,
            &[beta],
            &observables,
            &LtlmOpts {
                max_states: 0,
                samples: 40,
                krylov: 126,
                seed: 11,
                ..LtlmOpts::default()
            },
        )
        .expect("ltlm");
        assert!(corrected.low.is_none());
        assert_eq!(
            (corrected.kept[0].mean, corrected.kept[0].error),
            (0.0, 0.0)
        );
        let plain = ftlm(
            h,
            space,
            &blocks,
            &[beta],
            &observables,
            &FtlmOpts {
                samples: 40,
                krylov: 126,
                seed: 11,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm")[0]
            .clone();
        let row = &corrected.results[0];
        let (energy, entropy, heat, values) = dense(h, &observables, space, &sector, beta);
        for (a, b, exact, what) in [
            (
                row.energy.clone(),
                plain.energy.clone(),
                energy,
                "the energy",
            ),
            (
                row.entropy.clone(),
                plain.entropy.clone(),
                entropy,
                "the entropy",
            ),
            (
                row.heat.clone(),
                plain.heat.clone(),
                heat,
                "the heat capacity",
            ),
            (
                row.observables[0].clone(),
                plain.observables[0].clone(),
                values[0],
                "the bond",
            ),
        ] {
            let missed = (a.mean - exact).abs();
            assert!(
                missed <= 4.0 * a.error,
                "{what} against the dense value: {missed:e} against the bar {}",
                a.error
            );
            let combined = (a.error * a.error + b.error * b.error).sqrt();
            let missed = (a.mean - b.mean).abs();
            assert!(
                missed <= 4.0 * combined,
                "{what} against ftlm: {} against {}, the bars {} and {}",
                a.mean,
                b.mean,
                a.error,
                b.error
            );
        }
    }

    /// What cannot be taken is refused: no inverse temperature, a negative
    /// or a non-finite one, no sample, no Krylov vector, a shard in the
    /// options of the searches when the low states are enumerated, no
    /// state, an observable that is not Hermitian on a block or leaves
    /// it. The budget of eight bytes is refused as `ftlm` refuses it, the
    /// same two numbers; with a low state kept too, the Krylov basis of
    /// the fifteen other states against the budget. One start vector gives
    /// an estimate without error bars.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let one = [0.5];
        let refused =
            |betas: &[f64], observables: &[Expr], opts: &LtlmOpts, fragment: &str| match ltlm(
                &h,
                &space,
                &blocks,
                betas,
                observables,
                opts,
            ) {
                Err(Error::InvalidInput(message)) => {
                    message.starts_with("ltlm:") && message.contains(fragment)
                }
                _ => false,
            };
        let none: &[f64] = &[];
        for (betas, fragment) in [
            (none, "at least one inverse temperature"),
            (&[-1.0][..], "finite and non-negative"),
            (&[f64::NAN][..], "finite and non-negative"),
            (&[f64::INFINITY][..], "finite and non-negative"),
        ] {
            assert!(
                refused(betas, &[], &LtlmOpts::default(), fragment),
                "{fragment}"
            );
        }
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                samples: 0,
                ..LtlmOpts::default()
            },
            "at least one sample"
        ));
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                krylov: 0,
                ..LtlmOpts::default()
            },
            "at least one Krylov vector"
        ));
        let shard = || EigensolverOpts {
            shard: Some(Shard::new(0, 2)),
            ..EigensolverOpts::default()
        };
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                eigensolver: shard(),
                ..LtlmOpts::default()
            },
            "the shard 0 of 2"
        ));
        // without an enumeration the options of the searches are not read
        let unsharded = LtlmOpts {
            max_states: 0,
            eigensolver: shard(),
            ..LtlmOpts::default()
        };
        assert!(ltlm(&h, &space, &blocks, &one, &[], &unsharded).is_ok());

        // no state
        let empty = LtlmOpts {
            max_states: 0,
            ..LtlmOpts::default()
        };
        match ltlm(&h, &space, &[], &one, &[], &empty) {
            Err(Error::InvalidInput(message)) => {
                assert_eq!(message, "ltlm: the blocks hold no state");
            }
            other => panic!("{other:?}"),
        }

        // an observable that is not Hermitian on a block, and one that
        // leaves it
        let not_hermitian = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))])
            + Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(0)),
                    Elem::Annihilate(FactorId::new(2)),
                ],
            );
        match ltlm(
            &h,
            &space,
            &blocks,
            &one,
            std::slice::from_ref(&not_hermitian),
            &LtlmOpts::default(),
        ) {
            Err(Error::InvalidInput(message)) => {
                assert!(
                    message.starts_with("ltlm: the observable 0 cannot be taken on the block 1"),
                    "{message}"
                );
                assert!(message.contains("hermiticity violation"), "{message}");
            }
            other => panic!("{other:?}"),
        }
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))]);
        assert!(refused(
            &one,
            std::slice::from_ref(&leaving),
            &LtlmOpts::default(),
            "ltlm: the observable 0 cannot be taken"
        ));

        // the budget of eight bytes: as `ftlm` refuses it
        let tight = LtlmOpts {
            max_states: 0,
            budget: 8,
            ..LtlmOpts::default()
        };
        let corrected = ltlm(&h, &space, &blocks, &one, &[], &tight).expect_err("refused");
        let plain = ftlm(
            &h,
            &space,
            &blocks,
            &one,
            &[],
            &FtlmOpts {
                budget: 8,
                ..FtlmOpts::default()
            },
        )
        .expect_err("refused");
        assert_eq!(corrected, plain);
        assert!(matches!(
            corrected,
            Error::CapacityExceeded {
                requested: 16,
                limit: 8
            }
        ));

        // with a low state kept: the basis of the fifteen other states
        let whole = [BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let tight = LtlmOpts {
            max_states: 1,
            budget: 8,
            ..LtlmOpts::default()
        };
        let found = ltlm(&h, &space, &whole, &one, &[], &tight).expect_err("refused");
        assert!(matches!(
            found,
            Error::CapacityExceeded {
                requested: 3840,
                limit: 8
            }
        ));

        // one start vector: an estimate without error bars
        let single = LtlmOpts {
            max_states: 0,
            samples: 1,
            ..LtlmOpts::default()
        };
        let found = ltlm(&h, &space, &whole, &one, &[], &single).expect("ltlm");
        let row = &found.results[0];
        assert_eq!(
            (
                row.partition.error,
                row.energy.error,
                row.entropy.error,
                row.heat.error
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }

    /// A block whose Krylov bases do not fit the budget goes through the
    /// recurrence without them, on `P H P`: the sector of twice the spin
    /// projection `0` of the chain of eight sites, 70 states, two low
    /// states, four start vectors of thirty Krylov vectors. Thirty vectors
    /// of seventy states are 33,600 bytes, above a budget of ten kilobytes;
    /// the eight vectors of the free recurrence 8,960. The free path is an
    /// approximation: its sums are those of the stored bases within
    /// `1e-8`.
    #[test]
    fn the_free_recurrence_of_the_deflated_operator_agrees_with_the_stored_bases() {
        let model = chain(8, 0.2, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector)];
        let observable = bond();
        let opts = LtlmOpts {
            max_states: 2,
            samples: 4,
            krylov: 30,
            ..LtlmOpts::default()
        };
        let stored = ltlm(
            h,
            space,
            &blocks,
            &[6.0],
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("ltlm");
        let free = ltlm(
            h,
            space,
            &blocks,
            &[6.0],
            std::slice::from_ref(&observable),
            &LtlmOpts {
                budget: 10_000,
                ..opts.clone()
            },
        )
        .expect("ltlm");
        // the enumeration does not depend on the budget of the samples
        assert_eq!(
            free.low.as_ref().expect("enumerated").blocks[0].evals,
            stored.low.as_ref().expect("enumerated").blocks[0].evals
        );
        let (a, b) = (&free.results[0], &stored.results[0]);
        for (x, y, what) in [
            (a.partition.mean, b.partition.mean, "the partition function"),
            (a.energy.mean, b.energy.mean, "the energy"),
            (a.entropy.mean, b.entropy.mean, "the entropy"),
            (a.heat.mean, b.heat.mean, "the heat capacity"),
            (
                a.observables[0].mean,
                b.observables[0].mean,
                "the observable",
            ),
        ] {
            assert!(
                (x - y).abs() <= 1e-8 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
    }
}
