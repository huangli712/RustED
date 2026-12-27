//
// Project : RustED (风荷)
// File    : src/thermal/tpq.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : canonical thermal pure quantum states: the thermodynamics
//           of a Hamiltonian from start vectors propagated by the
//           exponential of the Hamiltonian
//

use std::mem::size_of;

use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::StartKind;
use crate::thermal::draw_plan::ThermalGrid;
use crate::thermal::tpq_block::{TpqBlock, TpqCall};
use crate::thermal::tpq_types::{TpqOpts, TpqResult};

use crate::budget::uncountable;
use crate::sampling::samples_of;
use crate::thermal::tpq_block::take_block_tpq;
use crate::thermal::tpq_reduce::reduce_tpq;

/// Reject unusable options and inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or an inverse temperature that
/// is not usable.
fn check_tpq(opts: &TpqOpts, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one inverse temperature is needed".to_owned(),
        ));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta <= 0.0) {
        return Err(Error::InvalidInput(
            "canonical_tpq: the inverse temperatures must be finite and positive".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples == 0 {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one sample is needed".to_owned(),
        ));
    }
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one Krylov vector is needed".to_owned(),
        ));
    }
    Ok(())
}

/// The start vector `opts.keep` names, checked against the `blocks`.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a block or a state of `keep` that the
/// `blocks` do not hold.
fn kept_of(opts: &TpqOpts, blocks: &[BlockBasis]) -> Result<Option<(usize, usize)>, Error> {
    let Some((b, r)) = opts.keep else {
        return Ok(None);
    };
    let basis = blocks.get(b).ok_or_else(|| {
        Error::InvalidInput(format!(
            "canonical_tpq: the kept block {b} is not among the {} blocks",
            blocks.len()
        ))
    })?;
    if basis.is_empty() {
        return Err(Error::InvalidInput(format!(
            "canonical_tpq: the kept block {b} holds no state"
        )));
    }
    let count = samples_of(basis.len(), opts.start, opts.samples);
    if r >= count {
        return Err(Error::InvalidInput(format!(
            "canonical_tpq: the kept start vector {r} is not among the {count} of the block {b}"
        )));
    }
    Ok(Some((b, r)))
}

/// The thermodynamics and the expectation values of the Hermitian
/// `observables` of the Hamiltonian `h` on the `blocks` of `space` at
/// every inverse temperature of `betas`, in their order, by the canonical
/// thermal pure quantum states: the trace over the states of a block `b`
/// of `D_b` states is estimated over `R_b` start vectors `|b r>`, as
/// `D_b / R_b` times their sum.
///
/// A start vector is a Gaussian one for `StartKind::Random`, or one of the
/// `D_b` unit vectors of the block for `StartKind::Basis`, whose sums are the
/// exact traces. With `s_br` the lowest Ritz value of the Krylov space of
/// a start vector and `(theta_j, w_j)` its spectral measure,
/// `Z_br = sum_j w_j e^{-beta (theta_j - s_br)}`, and with `E_0` the
/// lowest `s_br` met,
///
/// `Z = sum_b (D_b / R_b) sum_r e^{-beta (s_br - E_0)} Z_br`,
///
/// `U = [sum_b (D_b / R_b) sum_r sum_j w_j theta_j e^{-beta (theta_j - E_0)}] / Z`,
///
/// `<H^2> = [sum_b (D_b / R_b) sum_r sum_j w_j theta_j^2 e^{-beta (theta_j - E_0)}] / Z`,
///
/// `<O> = [sum_b (D_b / R_b) sum_r e^{-beta (s_br - E_0)} <v_br|O|v_br>] / Z`
///
/// for `|v_br> = e^{-beta (H - s_br) / 2} |b r>`, the energies `theta_j`
/// those of `H` itself; then `F = E_0 - ln Z / beta`,
/// `S = ln Z + beta (U - E_0)` and `C = beta^2 (<H^2> - U^2)`. For one
/// block and one start vector these are the quantities of that single
/// state, `F_r = s_r - ln(D_b Z_r) / beta` and `S_r = beta (U_r - F_r)`
/// among them.
///
/// Every start vector is tridiagonalized once, at most `opts.krylov`
/// vectors: its spectral measure serves every inverse temperature, and
/// the vectors `|v_br>` come from one eigendecomposition. The partition
/// function is reported on the scale of `E_0`. `opts.keep` names the
/// start vector whose states are kept, of unit norm, at every inverse
/// temperature (`TpqResult::states`).
///
/// With `StartKind::Random` the standard errors are a stratified Jackknife
/// over the start vectors of every block, as in `ltlm`; a block of fewer
/// than two start vectors gives none. `SampleEstimate.error` is the sampling
/// error alone: the ratio `N / Z` of two estimates is biased by
/// `O(1 / R)`, and a block whose Krylov bases do not fit `opts.budget`
/// is handled by the three-term recurrence without them, an
/// approximation (see `Tridiagonal`) of the same kind as in `ftlm`. With
/// `StartKind::Basis` the errors are zero: nothing is sampled, and a Krylov
/// dimension below the dimension of a block is not covered.
///
/// The path of a block, the memory of its samples, the admission of the
/// whole call and the samples handled at the same time are those of
/// `ftlm`. Observables must not leave a block.
///
/// # Errors
/// Returns `Error::InvalidInput` for no inverse temperature or one that
/// is not finite and positive, no sample for `StartKind::Random`, no Krylov
/// vector, a kept block or start vector that is not there, an observable
/// that is not Hermitian on a block or leaves it, a block without a
/// state or undefined thermal or Jackknife estimates;
/// `Error::HermiticityViolation` when `h` is not Hermitian on a
/// block; `Error::CapacityExceeded` as `ftlm` returns it, and when the
/// rows of the reduction or the outputs do not fit the budget of the
/// call; and the errors of `tridiagonalize`, of `tridiagonalize_free`
/// and of `eigh`.
pub fn canonical_tpq(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &TpqOpts,
) -> Result<TpqResult, Error> {
    check_tpq(opts, betas)?;
    let kept = kept_of(opts, blocks)?;
    BlockDecomposition::check(space, blocks, "canonical_tpq")?;
    let limits = MemoryLimits::new(opts.budget)?;
    let halves: Vec<f64> = betas.iter().map(|beta| beta / 2.0).collect();
    let temperatures = ThermalGrid {
        betas,
        halves: &halves,
    };
    let call = TpqCall {
        h,
        space,
        observables,
        opts,
        limits,
    };
    // the records of the blocks are kept for the whole call
    let mut held = MemoryUsage {
        kept: size_of::<TpqBlock>()
            .checked_mul(blocks.len())
            .ok_or(uncountable(limits.total))?,
        ..MemoryUsage::default()
    };
    let mut data: Vec<TpqBlock> = Vec::with_capacity(blocks.len());
    for (b, basis) in blocks.iter().enumerate() {
        let kept = kept.filter(|&(k, _)| k == b).map(|(_, r)| r);
        data.push(take_block_tpq(
            &call,
            basis,
            b,
            kept,
            &temperatures,
            &mut held,
        )?);
    }
    let rows = reduce_tpq(
        betas,
        observables.len(),
        held.kept,
        limits.total,
        opts.start == StartKind::Random,
        &data,
    )?;
    let states = kept
        .and_then(|(b, _)| data.iter().find(|block| block.b == b))
        .and_then(|block| block.states.clone())
        .unwrap_or_default();
    let mut found = TpqResult {
        beta: betas.to_vec(),
        partition: Vec::with_capacity(betas.len()),
        energy: Vec::with_capacity(betas.len()),
        free: Vec::with_capacity(betas.len()),
        entropy: Vec::with_capacity(betas.len()),
        heat: Vec::with_capacity(betas.len()),
        observables: Vec::with_capacity(betas.len()),
        states,
    };
    for row in rows {
        found.partition.push(row.partition);
        found.energy.push(row.energy);
        found.free.push(row.free);
        found.entropy.push(row.entropy);
        found.heat.push(row.heat);
        found.observables.push(row.observables);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;

    use fir::linalg::slice_normalize;

    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::operators::{Elem, Term};
    use crate::thermal::FtlmOpts;

    use crate::dense::eigh;
    use crate::sampling::gaussian_start;
    use crate::testing::{
        applied, chain, close, dense, fock_blocks, hopping, hubbard, overlap, thermal,
    };
    use crate::thermal::ftlm;

    /// The mean of `values` and the spread around it.
    fn statistics(values: &[f64]) -> (f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        (mean, var.sqrt())
    }

    /// The Hubbard dimer of two sites as one block: its space, its
    /// Hamiltonian and the sector of its sixteen states.
    fn dimer() -> (Space, Expr, Sector) {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let whole = Sector::new(&space, &[]).expect("sector");
        assert_eq!(whole.len(), 16);
        (space, h, whole)
    }

    /// `e^{-beta (H - E_0) / 2} r` through the eigendecomposition `(e, v)`
    /// of the dense Hamiltonian.
    fn propagated(e: &[f64], v: &DenseMat, beta: f64, e_0: f64, r: &[Complex]) -> Vec<Complex> {
        let dim = r.len();
        let mut psi = vec![Complex::ZERO; dim];
        for (n, &en) in e.iter().enumerate() {
            let component: Complex = (0..dim).map(|i| v.get(i, n).conj() * r[i]).sum();
            let factor = component * Complex::from((-beta * (en - e_0) / 2.0).exp());
            for (x, i) in psi.iter_mut().zip(0..dim) {
                *x += factor * v.get(i, n);
            }
        }
        psi
    }

    /// At an inverse temperature close to zero the unit vectors of the
    /// basis give the traces: on the dimer as one block of sixteen states
    /// at `beta = 1e-8` the entropy is `ln 16` to `1e-9` relative, the
    /// heat capacity zero to `1e-6`, the energy `Tr H / D` up to the first
    /// order in `beta`, `Tr H / D - beta var H` to `1e-12`, and the dense
    /// canonical energy at that inverse temperature to `1e-12`. Nothing
    /// is sampled: every error is zero.
    #[test]
    fn at_zero_inverse_temperature_the_basis_starts_are_the_trace() {
        let (space, h, whole) = dimer();
        let dim = whole.len();
        let blocks = [BlockBasis::Fock(whole.clone())];
        let beta = 1e-8;
        let opts = TpqOpts {
            start: StartKind::Basis,
            ..TpqOpts::default()
        };
        let found = canonical_tpq(&h, &space, &blocks, &[beta], &[], &opts).expect("canonical_tpq");
        let dense = h.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let trace = dense.trace().re / dim as f64;
        let variance = dense.matmul(&dense).trace().re / dim as f64 - trace * trace;
        let logarithm = (dim as f64).ln();
        let missed = (found.entropy[0].mean - logarithm).abs();
        assert!(
            missed <= 1e-9 * logarithm,
            "the entropy: {} against {logarithm}, missed {missed:e}",
            found.entropy[0].mean
        );
        assert!(
            found.heat[0].mean.abs() <= 1e-6,
            "the heat capacity: {}",
            found.heat[0].mean
        );
        close(
            found.energy[0].mean,
            trace - beta * variance,
            "the energy at zero inverse temperature",
        );
        // the dense canonical energy at that inverse temperature
        let (e, _) = eigh(&dense).expect("eigh");
        let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
        let z: f64 = weights.iter().sum();
        let energy = weights.iter().zip(&e).map(|(w, x)| w * x).sum::<f64>() / z;
        close(
            found.energy[0].mean,
            energy,
            "the energy against the dense one",
        );
        close(found.partition[0].mean, z, "the partition function");
        for error in [
            found.partition[0].error,
            found.energy[0].error,
            found.free[0].error,
            found.entropy[0].error,
            found.heat[0].error,
        ] {
            assert_eq!(error, 0.0);
        }
    }

    /// The sector of twice the spin projection `0` of the spin-1/2 chain
    /// of ten sites, 252 states, at `beta = 2` from forty Gaussian start
    /// vectors of eighty Krylov vectors: the energy, the entropy and the
    /// free energy are within four standard errors of the dense values. No
    /// fixed tolerance would do: by the typicality of a random state the
    /// error of the energy of `R` start vectors is about
    /// `sqrt(Tr((H - U)^2 A^2) / (R Z^2))`, `A = e^{-beta (H - E_0)}`,
    /// which the dense spectrum puts at `0.14` for `R = 4` here, the
    /// thermal state spanning an effective dimension of `6.8`. The same
    /// formula is what the standard errors report, within a factor of two.
    #[test]
    fn the_chain_comes_within_the_error_bars_of_the_dense_thermodynamics() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 252);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let beta = 2.0;
        let opts = TpqOpts {
            samples: 40,
            krylov: 80,
            ..TpqOpts::default()
        };
        let found = canonical_tpq(h, space, &blocks, &[beta], &[], &opts).expect("canonical_tpq");
        let (energy, entropy, _, _) = dense(h, &[], space, &sector, beta);
        let matrix = h.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let (e, _) = eigh(&matrix).expect("eigh");
        let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
        let z: f64 = weights.iter().sum();
        let free = e[0] - z.ln() / beta;
        for (estimate, exact, what) in [
            (found.energy[0].clone(), energy, "the energy"),
            (found.entropy[0].clone(), entropy, "the entropy"),
            (found.free[0].clone(), free, "the free energy"),
        ] {
            let missed = (estimate.mean - exact).abs();
            assert!(
                missed <= 4.0 * estimate.error,
                "{what}: {} against {exact}, missed {missed:e}, the bar {}",
                estimate.mean,
                estimate.error
            );
        }
        // the typicality error from the dense spectrum
        let count = opts.samples as f64;
        let spread = e
            .iter()
            .map(|x| (x - energy).powi(2) * (-2.0 * beta * (x - e[0])).exp())
            .sum::<f64>()
            / (count * z * z);
        let second = weights.iter().map(|w| w * w).sum::<f64>() / (count * z * z);
        for (reported, typical, what) in [
            (found.energy[0].error, spread.sqrt(), "the energy"),
            (found.free[0].error, second.sqrt() / beta, "the free energy"),
        ] {
            assert!(
                (0.5..=2.0).contains(&(reported / typical)),
                "{what}: the reported error {reported:e} against the typicality error {typical:e}"
            );
        }
    }

    /// With the unit vectors of the basis and a complete Krylov space
    /// nothing is left to chance: on the dimer, block by block, the
    /// partition function, the energy, the free energy, the entropy, the
    /// heat capacity and two observables are those of `ThermalState` and
    /// of the dense spectrum to `1e-12`, with every error zero.
    #[test]
    fn with_the_basis_starts_and_a_complete_krylov_space_the_states_are_the_thermal_state() {
        let (space, h, _) = dimer();
        let blocks = fock_blocks(&space);
        let number = Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        );
        let observables = [hopping(0, 1), number];
        let whole = Sector::new(&space, &[]).expect("sector");
        for beta in [0.5, 3.0, 40.0] {
            let opts = TpqOpts {
                start: StartKind::Basis,
                krylov: 16,
                ..TpqOpts::default()
            };
            let found = canonical_tpq(&h, &space, &blocks, &[beta], &observables, &opts)
                .expect("canonical_tpq");
            let exact = thermal(&h, &space, beta);
            let partition = (exact.ln_partition_function() + beta * exact.energy_min()).exp();
            close(found.partition[0].mean, partition, "the partition function");
            close(found.energy[0].mean, exact.energy(), "the energy");
            close(
                found.free[0].mean,
                exact.free_energy().expect("free"),
                "the free energy",
            );
            close(found.entropy[0].mean, exact.entropy(), "the entropy");
            close(
                found.heat[0].mean,
                exact.heat_capacity(),
                "the heat capacity",
            );
            let (_, _, _, values) = dense(&h, &observables, &space, &whole, beta);
            for (o, &value) in values.iter().enumerate() {
                close(found.observables[0][o].mean, value, "the observable {o}");
            }
            let errors = [
                found.partition[0].error,
                found.energy[0].error,
                found.free[0].error,
                found.entropy[0].error,
                found.heat[0].error,
                found.observables[0][0].error,
                found.observables[0][1].error,
            ];
            assert!(errors.iter().all(|&error| error == 0.0), "{errors:?}");
            assert!(found.states.is_empty());
        }
    }

    /// The kept state of one start vector of the dimer, at two inverse
    /// temperatures: of unit norm, its shift the lowest eigenvalue, its
    /// components those of the same Gaussian start vector propagated by
    /// the dense eigendecomposition, its `<H>` and `<O>` the estimates of
    /// the call, all to `1e-12` and the expectation values to `1e-10`.
    /// One start vector gives no error bar; without `keep` no state.
    #[test]
    fn the_kept_state_is_the_start_vector_propagated() {
        let (space, h, whole) = dimer();
        let dim = whole.len();
        let blocks = [BlockBasis::Fock(whole.clone())];
        let observable = hopping(0, 1);
        let betas = [0.5, 4.0];
        let opts = TpqOpts {
            samples: 1,
            krylov: dim,
            seed: 5,
            keep: Some((0, 0)),
            ..TpqOpts::default()
        };
        let found = canonical_tpq(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("canonical_tpq");
        assert_eq!(found.states.len(), betas.len());
        let dense = h.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let dense_o = observable
            .assemble(&space, &whole, &whole, 0.0)
            .expect("assemble");
        let (e, v) = eigh(&dense).expect("eigh");
        let start = gaussian_start(opts.seed, 0, 0, dim, &[]);
        for (k, &beta) in betas.iter().enumerate() {
            let state = &found.states[k];
            let norm = overlap(&state.vector, &state.vector).re.sqrt();
            close(norm, 1.0, "the norm of the kept state");
            close(state.shift, e[0], "the shift of the kept state");
            let mut psi = propagated(&e, &v, beta, e[0], &start);
            slice_normalize(&mut psi);
            for (a, &b) in state.vector.iter().zip(&psi) {
                close(
                    (*a - b).abs_sqr().sqrt(),
                    0.0,
                    "a component of the kept state",
                );
            }
            let missed = (overlap(&state.vector, &applied(&dense, &state.vector)).re
                - found.energy[k].mean)
                .abs();
            assert!(missed <= 1e-10, "the energy of the kept state: {missed:e}");
            let missed = (overlap(&state.vector, &applied(&dense_o, &state.vector)).re
                - found.observables[k][0].mean)
                .abs();
            assert!(
                missed <= 1e-10,
                "the observable of the kept state: {missed:e}"
            );
        }
        let errors = [
            found.partition[0].error,
            found.energy[0].error,
            found.free[1].error,
            found.entropy[1].error,
            found.heat[0].error,
            found.observables[1][0].error,
        ];
        assert!(errors.iter().all(|&error| error == 0.0), "{errors:?}");
        let plain = canonical_tpq(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&observable),
            &TpqOpts {
                keep: None,
                ..opts.clone()
            },
        )
        .expect("canonical_tpq");
        assert!(plain.states.is_empty());
        close(
            plain.energy[0].mean,
            found.energy[0].mean,
            "the energy without a kept state",
        );
    }

    /// Two Gaussian start vectors of the dimer, a complete Krylov space:
    /// every estimate is what the same start vectors give when they are
    /// propagated by the dense eigendecomposition, to `1e-12`, and the
    /// error of two start vectors is the Jackknife by hand, half the
    /// distance of the estimates from either alone.
    #[test]
    fn two_start_vectors_are_the_dense_propagation() {
        let (space, h, whole) = dimer();
        let dim = whole.len();
        let blocks = [BlockBasis::Fock(whole.clone())];
        let observable = hopping(0, 1);
        let betas = [1.0, 7.0];
        let opts = TpqOpts {
            samples: 2,
            krylov: dim,
            seed: 7,
            ..TpqOpts::default()
        };
        let found = canonical_tpq(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("canonical_tpq");
        let dense = h.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let dense_o = observable
            .assemble(&space, &whole, &whole, 0.0)
            .expect("assemble");
        let (e, v) = eigh(&dense).expect("eigh");
        let e_0 = e[0];
        let starts: Vec<Vec<Complex>> = (0..opts.samples)
            .map(|r| gaussian_start(opts.seed, 0, r, dim, &[]))
            .collect();
        for (k, &beta) in betas.iter().enumerate() {
            // what every start vector adds: the partition function and
            // the first two moments of the energy, then the observable
            let rows: Vec<[f64; 4]> = starts
                .iter()
                .map(|r| {
                    let psi = propagated(&e, &v, beta, e_0, r);
                    let acted = applied(&dense, &psi);
                    [
                        overlap(&psi, &psi).re,
                        overlap(&psi, &acted).re,
                        overlap(&acted, &acted).re,
                        overlap(&psi, &applied(&dense_o, &psi)).re,
                    ]
                })
                .collect();
            let z = dim as f64 * (rows[0][0] + rows[1][0]) / 2.0;
            let u = (rows[0][1] + rows[1][1]) / (rows[0][0] + rows[1][0]);
            let second = (rows[0][2] + rows[1][2]) / (rows[0][0] + rows[1][0]);
            let value = (rows[0][3] + rows[1][3]) / (rows[0][0] + rows[1][0]);
            close(found.partition[k].mean, z, "the partition function");
            close(found.energy[k].mean, u, "the energy");
            close(
                found.heat[k].mean,
                beta * beta * (second - u * u),
                "the heat capacity",
            );
            close(found.free[k].mean, e_0 - z.ln() / beta, "the free energy");
            close(
                found.entropy[k].mean,
                z.ln() + beta * (u - e_0),
                "the entropy",
            );
            close(found.observables[k][0].mean, value, "the observable");
            // the estimates from either start vector alone
            let alone = |row: &[f64; 4]| {
                let z = dim as f64 * row[0];
                let u = row[1] / row[0];
                (z, u, z.ln() + beta * (u - e_0))
            };
            let (first, second) = (alone(&rows[0]), alone(&rows[1]));
            let half = |x: f64, y: f64| (x - y).abs() / 2.0;
            close(
                found.partition[k].error,
                half(first.0, second.0),
                "the error of the partition function",
            );
            close(
                found.energy[k].error,
                half(first.1, second.1),
                "the error of the energy",
            );
            close(
                found.entropy[k].error,
                half(first.2, second.2),
                "the error of the entropy",
            );
        }
    }

    /// The error bars against the spread of the means over the seeds: the
    /// sector of twice the spin projection `0` of the chain of eight
    /// sites, 70 states, at `beta = 2`, eight start vectors of a complete
    /// Krylov space, twenty-four seeds. The root of the mean squared error
    /// is the spread within a factor between `0.6` and `1.6`.
    #[test]
    fn the_error_bars_are_the_spread_over_the_seeds() {
        let model = chain(8, 0.2, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector)];
        let beta = 2.0;
        let mut runs: Vec<[f64; 6]> = Vec::new();
        for seed in 0..24u64 {
            let opts = TpqOpts {
                samples: 8,
                krylov: 70,
                seed,
                ..TpqOpts::default()
            };
            let found =
                canonical_tpq(h, space, &blocks, &[beta], &[], &opts).expect("canonical_tpq");
            runs.push([
                found.energy[0].mean,
                found.entropy[0].mean,
                found.heat[0].mean,
                found.energy[0].error,
                found.entropy[0].error,
                found.heat[0].error,
            ]);
        }
        for (k, what) in [(0, "energy"), (1, "entropy"), (2, "heat capacity")] {
            let (_, spread) = statistics(&runs.iter().map(|r| r[k]).collect::<Vec<f64>>());
            let reported =
                runs.iter().map(|r| r[k + 3] * r[k + 3]).sum::<f64>().sqrt() / 24.0_f64.sqrt();
            let ratio = reported / spread;
            assert!(
                (0.6..=1.6).contains(&ratio),
                "{what}: the reported error {reported:.3e} against the spread {spread:.3e}"
            );
        }
    }

    /// What cannot be taken is refused: no inverse temperature, one that
    /// is zero, negative or not finite, no sample for `StartKind::Random`, no
    /// Krylov vector, a kept block or start vector that is not there, no
    /// state, an observable that is not Hermitian on a block or leaves
    /// it. The number of samples is not read for `StartKind::Basis`. The
    /// budget of eight bytes is refused as `ftlm` refuses it, the same two
    /// numbers.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h, _) = dimer();
        let blocks = fock_blocks(&space);
        let one = [0.5];
        let refused = |betas: &[f64], observables: &[Expr], opts: &TpqOpts, fragment: &str| {
            match canonical_tpq(&h, &space, &blocks, betas, observables, opts) {
                Err(Error::InvalidInput(message)) => {
                    message.starts_with("canonical_tpq:") && message.contains(fragment)
                }
                _ => false,
            }
        };
        let none: &[f64] = &[];
        for (betas, fragment) in [
            (none, "at least one inverse temperature"),
            (&[0.0][..], "finite and positive"),
            (&[-1.0][..], "finite and positive"),
            (&[f64::NAN][..], "finite and positive"),
            (&[f64::INFINITY][..], "finite and positive"),
        ] {
            assert!(
                refused(betas, &[], &TpqOpts::default(), fragment),
                "{fragment}"
            );
        }
        assert!(refused(
            &one,
            &[],
            &TpqOpts {
                samples: 0,
                ..TpqOpts::default()
            },
            "at least one sample"
        ));
        assert!(refused(
            &one,
            &[],
            &TpqOpts {
                krylov: 0,
                ..TpqOpts::default()
            },
            "at least one Krylov vector"
        ));

        // the kept block and the kept start vector
        let kept = |keep: Option<(usize, usize)>, start: StartKind| TpqOpts {
            keep,
            start,
            samples: 2,
            ..TpqOpts::default()
        };
        assert!(refused(
            &one,
            &[],
            &kept(Some((blocks.len(), 0)), StartKind::Random),
            "is not among the 5 blocks"
        ));

        // a kept block without a state
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        assert_eq!(empty.len(), 0);
        let with_empty = [BlockBasis::Fock(empty)];
        match canonical_tpq(
            &h,
            &space,
            &with_empty,
            &one,
            &[],
            &kept(Some((0, 0)), StartKind::Random),
        ) {
            Err(Error::InvalidInput(message)) => {
                assert_eq!(message, "canonical_tpq: the kept block 0 holds no state");
            }
            other => panic!("{other:?}"),
        }
        assert!(refused(
            &one,
            &[],
            &kept(Some((0, 2)), StartKind::Random),
            "the kept start vector 2 is not among the 2 of the block 0"
        ));
        assert!(refused(
            &one,
            &[],
            &kept(Some((0, 1)), StartKind::Basis),
            "the kept start vector 1 is not among the 1 of the block 0"
        ));

        // no state
        match canonical_tpq(&h, &space, &[], &one, &[], &TpqOpts::default()) {
            Err(Error::InvalidInput(message)) => {
                assert_eq!(message, "canonical_tpq: the blocks hold no state");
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
        match canonical_tpq(
            &h,
            &space,
            &blocks,
            &one,
            std::slice::from_ref(&not_hermitian),
            &TpqOpts::default(),
        ) {
            Err(Error::InvalidInput(message)) => {
                assert!(
                    message.starts_with("canonical_tpq: the observable 0 cannot be taken"),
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
            &TpqOpts::default(),
            "canonical_tpq: the observable 0 cannot be taken"
        ));

        // the budget of eight bytes: as `ftlm` refuses it
        let tight = TpqOpts {
            budget: 8,
            ..TpqOpts::default()
        };
        let found = canonical_tpq(&h, &space, &blocks, &one, &[], &tight).expect_err("refused");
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
        assert_eq!(found, plain);
        assert!(matches!(
            found,
            Error::CapacityExceeded {
                requested: 16,
                limit: 8
            }
        ));

        // the number of samples is not read for `StartKind::Basis`
        let unread = TpqOpts {
            start: StartKind::Basis,
            samples: 0,
            ..TpqOpts::default()
        };
        assert!(canonical_tpq(&h, &space, &blocks, &one, &[], &unread).is_ok());
    }
}
