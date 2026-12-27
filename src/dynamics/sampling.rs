//
// Project : RustED (风荷)
// File    : src/dynamics/sampling.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : sampling finite-temperature spectra using paired Krylov spaces
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::slice_dotc;

use crate::assembly::{BlockHamiltonian, BlockTransition, HamiltonianCache};
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::Space;
use crate::lineshape::Broadening;
use crate::operators::Expr;

use crate::budget::EIGH_COPIES;

use crate::assembly::jump_of;
use crate::budget::{dense, uncountable};
use crate::krylov::{admitted, tridiagonalize};
use crate::lineshape::line;
use crate::sampling::{admit_samples, gaussian_start, over};

/// The validated inputs shared by the blocks of a thermal sample.
pub(super) struct SamplingRequest<'a> {
    pub(super) caller: &'a str,
    pub(super) h: &'a Expr,
    pub(super) space: &'a Space,
    pub(super) betas: &'a [f64],
    pub(super) omega: &'a [f64],
    pub(super) krylov: usize,
    pub(super) broadening: Broadening,
    pub(super) samples: usize,
    /// The sample slots for all blocks, charged before selecting a shard.
    pub(super) headers: usize,
    pub(super) seed: u64,
    pub(super) budget: usize,
    pub(super) limits: MemoryLimits,
}

/// What one start vector adds at every inverse temperature, on the scale
/// of its `shift`: per row, the numerators of the correlation function
/// at every frequency, their sum, and the denominator they are divided
/// by; the imaginary parts of the same numbers beside.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SampleSpectrum {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(super) shift: f64,

    /// One row per inverse temperature, of `2` numbers more than there
    /// are frequencies: the real parts.
    pub(super) rows: Vec<Vec<f64>>,

    /// One row per inverse temperature of the same shape: the imaginary
    /// parts of the numerators and of their sum, and the denominator
    /// again. Zero without a second operator.
    pub(super) imaginary: Vec<Vec<f64>>,
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its rows, the real ones and the imaginary ones, and their
/// slots.
fn lines_bytes(omega: usize, betas: usize) -> Option<usize> {
    omega
        .checked_add(2)?
        .checked_mul(16)?
        .checked_add(2 * size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<SampleSpectrum>())
}

/// A number of bytes no `usize` can hold is refused as beyond the
/// `limit`.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` through `uncountable` for a number of
/// bytes no `usize` can hold.
fn counted(limit: usize, bytes: Option<usize>) -> Result<usize, Error> {
    bytes.ok_or(uncountable(limit))
}

/// One start vector of a sharded estimate, as a part keeps it: the
/// position `b` of its block in the complete list of the blocks, its
/// number `i` among the start vectors of the block, and what it adds.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct IndexedSample {
    /// The position of the block in the complete list of the blocks.
    pub(super) b: usize,

    /// The number of the start vector among those of the block.
    pub(super) i: usize,

    /// The lowest Ritz value of the start vector and what it adds.
    pub(super) lines: SampleSpectrum,
}

/// What the start vector number `i` of the block `b` adds, for the
/// operator `jump` from the block with its Hamiltonian (`source`) into
/// `target`: two Krylov spaces, that of the start vector and that of its
/// image under the operator, give the numerators and the denominators
/// of the finite-temperature Lanczos method in its spectral form. With a
/// second operator `cross` the overlap of the two spaces is taken through
/// it, the amplitude `<r|i> <i|c|j~> <j~| a r>` being complex: its
/// imaginary part fills `imaginary`; without it the amplitude is
/// `<r|i> <i|a^dag|j~> <j~| a r>`, taken real. A second operator mapping
/// the block elsewhere than the first adds the denominators alone.
///
/// # Errors
///
/// Returns the errors of the two tridiagonalizations, of their
/// eigendecompositions and of `BlockTransition::apply`.
fn sample(
    call: &SamplingRequest<'_>,
    b: usize,
    i: usize,
    source: &BlockHamiltonian<'_>,
    jump: &BlockTransition<'_>,
    cross: Option<&BlockTransition<'_>>,
    target: Option<&BlockHamiltonian<'_>>,
) -> Result<SampleSpectrum, Error> {
    let dim = source.basis.len();
    let krylov = call.krylov.min(dim);
    let start = gaussian_start(call.seed, b, i, dim, &[]);
    let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
    let first = tridiagonalize(dim, &matvec, &start, krylov)?;
    let (eps, vectors) = first.eigen()?;
    let shift = eps[0];
    // the Boltzmann factors of the Ritz states of the start vector at
    // every inverse temperature, `e^{-beta (eps_i - shift)}`, and their
    // weights `|<r|i>|^2` in the partition function of the start vector
    let weights: Vec<Vec<f64>> = call
        .betas
        .iter()
        .map(|&beta| {
            (0..eps.len())
                .map(|k| (-beta * (eps[k] - shift)).exp())
                .collect()
        })
        .collect();
    let populations: Vec<f64> = (0..eps.len())
        .map(|k| vectors.get(0, k).abs_sqr())
        .collect();
    // a second operator mapping the block elsewhere than the first: the
    // two images would lie in different blocks, and the correlation
    // function is zero there, the denominators alone remaining
    let apart = cross.is_some_and(|cross| cross.target(b) != jump.target(b));
    let spectral = if apart {
        None
    } else {
        match target {
            // the operator maps the block to nothing: the denominators alone
            None => None,
            Some(target) => {
                let v = jump.apply(call.caller, &start, source.basis, target.basis)?;
                let norm = slice_dotc(&v, &v).re.sqrt();
                if norm == 0.0 {
                    None
                } else {
                    let wide = call.krylov.min(target.basis.len());
                    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
                    let second = tridiagonalize(target.basis.len(), &matvec, &v, wide)?;
                    // the image may lie in an invariant subspace: its Krylov
                    // space ends before the `wide` vectors asked for
                    let wide = second.basis().len();
                    let (tilde, rotated) = second.eigen()?;
                    let overlap_with = cross.unwrap_or(jump);
                    // the overlap matrix `Q~^dag c Q`
                    let mut overlap = DenseMat::zeros_shape(wide, first.basis().len());
                    for (k, q) in first.basis().iter().enumerate() {
                        let y = overlap_with.apply(call.caller, q, source.basis, target.basis)?;
                        for (j, qt) in second.basis().iter().enumerate() {
                            overlap.set(j, k, slice_dotc(qt, &y));
                        }
                    }
                    // `<j~|c|i>` in the coordinates of the Ritz states
                    let link = rotated.adjoint().matmul(&overlap).matmul(vectors);
                    let mut amplitudes = vec![Complex::ZERO; first.basis().len() * wide];
                    let mut transitions = vec![0.0; first.basis().len() * wide];
                    for k in 0..first.basis().len() {
                        for j in 0..wide {
                            // `<r|i> <i|c^dag|j~> <j~| a r>`
                            amplitudes[k * wide + j] = vectors.get(0, k)
                                * link.get(j, k).conj()
                                * Complex::from(rotated.get(0, j).re * norm);
                            transitions[k * wide + j] = tilde[j] - eps[k];
                        }
                    }
                    Some((amplitudes, transitions, wide))
                }
            }
        }
    };
    let lorentz = |x: f64| line(call.broadening, x);
    let width = call.omega.len();
    let mut rows = Vec::with_capacity(weights.len());
    let mut imaginary = Vec::with_capacity(weights.len());
    for weights in &weights {
        let mut row = vec![0.0; width + 2];
        let mut row_imaginary = vec![0.0; width + 2];
        for (k, &boltzmann) in weights.iter().enumerate() {
            // the numerators: a line of the amplitude times the Boltzmann
            // factor at every transition, and their sum
            if let Some((amplitudes, transitions, wide)) = &spectral {
                for j in 0..*wide {
                    let value = amplitudes[k * wide + j].scale(boltzmann);
                    if value == Complex::ZERO {
                        continue;
                    }
                    let transition = transitions[k * wide + j];
                    for ((x, y), &omega) in row[..width]
                        .iter_mut()
                        .zip(&mut row_imaginary[..width])
                        .zip(call.omega)
                    {
                        let line = lorentz(omega - transition);
                        *x += value.re * line;
                        *y += value.im * line;
                    }
                    row[width] += value.re;
                    row_imaginary[width] += value.im;
                }
            }
            // the denominator, in both rows: the imaginary one is divided
            // by it too
            row[width + 1] += boltzmann * populations[k];
            row_imaginary[width + 1] = row[width + 1];
        }
        rows.push(row);
        imaginary.push(row_imaginary);
    }
    Ok(SampleSpectrum {
        shift,
        rows,
        imaginary,
    })
}

/// The start vectors of the block `b` at the numbers `numbers` of the
/// `blocks`, taken one sample at a time or as many at a time as the
/// budget holds. The operator choices use the full trace; admission counts
/// only the `previous` samples actually retained and those in this block.
///
/// # Errors
///
/// Returns the errors of the block Hamiltonians, of `jump_of`, of `counted`,
/// of `admitted`, of `admit_samples` and of `over`.
fn sample_block(
    call: &SamplingRequest<'_>,
    blocks: &[BlockBasis],
    b: usize,
    a: &Expr,
    cross: Option<&Expr>,
    numbers: &[usize],
    previous: usize,
) -> Result<Vec<SampleSpectrum>, Error> {
    let (caller, limits) = (call.caller, call.limits);
    let per = counted(
        limits.total,
        lines_bytes(call.omega.len(), call.betas.len()),
    )?;
    let retained = |n: usize| {
        counted(
            limits.total,
            n.checked_mul(per).and_then(|v| v.checked_add(call.headers)),
        )
    };
    // A shard must not switch rows to CSR just because it skips earlier
    // samples. All operators of a block are released together on return.
    let mut held = MemoryUsage {
        kept: retained(b * call.samples)?,
        resident: 0,
    };
    let mut hamiltonians = HamiltonianCache::new(call.h, call.space, blocks, limits);
    hamiltonians.ensure(b, &mut held)?;
    // where `a` maps the block
    let (peak, resident) = held.allowances(limits)?;
    let jump = jump_of(caller, call.space, blocks, b, a, peak, resident)?;
    held.resident += jump.bytes();
    let target = jump.target(b);
    // the second operator of a cross correlation, from the same block
    let second = match cross {
        None => None,
        Some(cross) => {
            let (peak, resident) = held.allowances(limits)?;
            let found = jump_of(caller, call.space, blocks, b, cross, peak, resident)?;
            held.resident += found.bytes();
            Some(found)
        }
    };
    // the bases of one sample: one on the source block and, unless the
    // operator maps it to nothing, one on the block it maps it into
    let dim = blocks[b].len();
    let krylov = call.krylov.min(dim);
    let mut bases = vec![(krylov, dim)];
    let mut small = dense(krylov, krylov, EIGH_COPIES + 1);
    let mut lifted = hamiltonians.at(b)?.hamiltonian.lifted_bytes().unwrap_or(0);
    if let Some(to) = target {
        hamiltonians.ensure(to, &mut held)?;
        let wide = call.krylov.min(blocks[to].len());
        bases.push((wide, blocks[to].len()));
        // the second eigendecomposition, the overlap matrix, its two
        // products and the amplitudes with the transitions
        let squared = counted(limits.total, wide.checked_mul(wide))?;
        let products = counted(limits.total, squared.checked_add(4 * wide * krylov))?
            .checked_mul(size_of::<Complex>())
            .ok_or(uncountable(limits.total))?;
        small = counted(
            limits.total,
            dense(wide, wide, EIGH_COPIES + 1).checked_add(products),
        )?;
        lifted =
            lifted.saturating_add(hamiltonians.at(to)?.hamiltonian.lifted_bytes().unwrap_or(0));
    }
    let peak = admitted(call.budget, limits.total, &bases, small, lifted)?;
    held.kept = retained(previous)?;
    let records = counted(limits.total, per.checked_mul(numbers.len()))?;
    let at_once = admit_samples(&held, records, peak, call.budget, limits)?;
    let source = hamiltonians.at(b)?;
    let place = target.map(|to| hamiltonians.at(to)).transpose()?;
    let one = |n: usize| sample(call, b, numbers[n], source, &jump, second.as_ref(), place);
    // A parallel row product leaves no workers for concurrent samples.
    if source.hamiltonian.rows_parallel()
        || place.is_some_and(|place| place.hamiltonian.rows_parallel())
    {
        (0..numbers.len()).map(one).collect()
    } else {
        over(numbers.len(), at_once, one)
    }
}

/// The start vectors of every block the `keep` names, in the order of
/// the blocks and of their numbers.
///
/// # Errors
///
/// Returns the errors of `sample_block`.
pub(super) fn take_blocks(
    call: &SamplingRequest<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    cross: Option<&Expr>,
    keep: impl Fn(usize, usize) -> bool,
) -> Result<Vec<IndexedSample>, Error> {
    let mut samples = Vec::new();
    for b in 0..blocks.len() {
        let numbers: Vec<usize> = (0..call.samples).filter(|i| keep(b, *i)).collect();
        if numbers.is_empty() {
            continue;
        }
        let lines = sample_block(call, blocks, b, a, cross, &numbers, samples.len())?;
        samples.extend(
            numbers
                .into_iter()
                .zip(lines)
                .map(|(i, lines)| IndexedSample { b, i, lines }),
        );
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::parallel::Shard;

    use fir::linalg::slice_dotc;
    use fir::math::{grid, lorentzian};

    use crate::assembly::Action;
    use crate::blocks::Projection;
    use crate::dynamics::{DynamicsThermalOpts, DynamicsZeroOpts};
    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::krylov::LanczosBasis;
    use crate::operators::Elem;

    use crate::assembly::{allocations, forget_allocations};
    use crate::dynamics::{dynamics_merge, dynamics_thermal, dynamics_thermal_part, dynamics_zero};
    use crate::testing::{
        applied, chain, column, eigen, hubbard, lehmann_sum, splus, sz, thermal_states,
    };

    /// A shard skipping the first block must not spend its missing records
    /// on a table the full trace cannot build, changing the summation order.
    #[test]
    fn a_shard_uses_the_full_trace_operator_budget() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [8, 0]
            .map(|z| BlockBasis::Fock(Sector::new(space, &[Charge::Sz2(z)]).expect("sector")));
        let opts = DynamicsThermalOpts {
            samples: 4,
            krylov: 1,
            ..Default::default()
        };
        let mut call = opts
            .request("test", h, space, &blocks, &[1.0], &[0.0])
            .expect("request");
        let (mut low, mut high) = (0, call.limits.resident);
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if Action::table_under(space, h, blocks[1].sector(), mid, call.limits.resident)
                .expect("plan")
            {
                high = mid;
            } else {
                low = mid;
            }
        }
        let headers = size_of::<IndexedSample>() * blocks.len() * opts.samples;
        call.limits.total = low + headers + opts.samples * lines_bytes(1, 1).expect("record");
        let op = sz(0);
        forget_allocations();
        let full = take_blocks(&call, &blocks, &op, None, |_, _| true).expect("full");
        assert!(allocations().adjoints > 0);
        forget_allocations();
        let shard = Shard::new(4, 5);
        let part = take_blocks(&call, &blocks, &op, None, |b, i| shard.holds(b + i)).expect("part");
        assert!(allocations().adjoints > 0);
        assert_eq!(part, full[7..]);
    }

    /// The half width of the Lorentzian `broadening` of the options of a
    /// test.
    fn eta(broadening: Broadening) -> f64 {
        let Broadening::Lorentzian(eta) = broadening else {
            panic!("the options of the test broaden Lorentzian")
        };
        eta
    }

    /// `sum_j e^{-beta (theta_j - shift)} |j><j|` over the Ritz states
    /// of the Krylov `space`, densely on the states of its block.
    fn projected(space: &LanczosBasis, beta: f64, shift: f64) -> DenseMat {
        let (theta, vectors) = space.eigen().expect("eigen");
        let dim = space.basis()[0].len();
        let mut out = DenseMat::zeros_shape(dim, dim);
        for (j, &theta) in theta.iter().enumerate() {
            let mut ritz = vec![Complex::ZERO; dim];
            for (n, q) in space.basis().iter().enumerate() {
                let c = vectors.get(n, j);
                for (x, &y) in ritz.iter_mut().zip(q) {
                    *x += c * y;
                }
            }
            let weight = Complex::from((-beta * (theta - shift)).exp());
            for (m, &up) in ritz.iter().enumerate() {
                for (n, &down) in ritz.iter().enumerate() {
                    out.add_to(m, n, weight * up * down.conj());
                }
            }
        }
        out
    }

    /// The `Sz = 0` sector of the chain of eight sites, 70 states, with
    /// `a = S^z_0` at `beta = 2` on the complete Krylov space, where what
    /// a start vector adds is exact: with 32 start vectors the spectrum
    /// is the explicit thermal Lehmann sum within three standard errors
    /// at every frequency, and `norm` is `<a^2> = 1 / 4` within three
    /// errors and `1e-12`; with eight start vectors in two shards the
    /// merge is the call itself; a
    /// start vector of thirty vectors gives the numerator and the
    /// denominator of its two Krylov spaces, computed densely, to
    /// `1e-10`; with `a` the identity `norm` is `1`.
    #[test]
    fn the_thermal_spectrum() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let opts = DynamicsThermalOpts {
            krylov: 70,
            broadening: Broadening::Lorentzian(0.2),
            samples: 32,
            ..DynamicsThermalOpts::default()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        assert_eq!(found.omega, omega);
        let expected = lehmann_sum(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, eta(opts.broadening)),
        );
        assert_eq!(found.value.len(), 1);
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            let missed = (*x - *y).abs();
            assert!(
                missed <= 3.0 * bar,
                "at {n}: {x} against {y}, missed {missed:e}, the bar {bar}"
            );
        }
        assert!(found.error[0].iter().all(|&error| error > 0.0));
        assert!(
            (found.norm[0].mean - 0.25).abs() <= 3.0 * found.norm[0].error,
            "{} +- {}",
            found.norm[0].mean,
            found.norm[0].error
        );
        assert!((found.norm[0].mean - 0.25).abs() <= 1e-12);

        // eight start vectors in two shards: the merge is the call itself
        let opts = DynamicsThermalOpts {
            samples: 8,
            ..opts.clone()
        };
        let whole = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        let first = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            None,
            &omega,
            &opts,
            Shard::new(0, 2),
        )
        .expect("part");
        let second = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            None,
            &omega,
            &opts,
            Shard::new(1, 2),
        )
        .expect("part");
        assert_eq!(first.samples.len(), 4);
        assert_eq!(second.samples.len(), 4);
        let merged = dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        assert_eq!(merged, whole);
        // one start vector of thirty vectors: its numerator and its
        // denominator are those of the two Krylov spaces, computed
        // densely
        let opts = DynamicsThermalOpts {
            krylov: 30,
            ..opts.clone()
        };
        let betas = [beta];
        let call = opts
            .request("test", h, space, &blocks, &betas, &omega)
            .expect("request");
        let mut held = MemoryUsage::default();
        let mut hamiltonians = HamiltonianCache::new(call.h, call.space, &blocks, call.limits);
        hamiltonians.ensure(0, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jump = jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump");
        let target = jump.target(0).expect("target");
        hamiltonians.ensure(target, &mut held).expect("place");
        let source = hamiltonians.at(0).expect("place");
        let place = hamiltonians.at(target).expect("place");
        let lines = sample(&call, 0, 0, source, &jump, None, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, sector.len(), &[]);
        let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
        let first = tridiagonalize(sector.len(), &matvec, &start, 30).expect("tridiagonalize");
        let image = jump
            .apply("test", &start, source.basis, place.basis)
            .expect("apply");
        let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
        let second = tridiagonalize(sector.len(), &matvec, &image, 30).expect("tridiagonalize");
        let dense = a.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let boltzmann = projected(&first, beta, lines.shift);
        let window = projected(&second, 0.0, 0.0);
        let numerator = slice_dotc(
            &start,
            &applied(
                &boltzmann,
                &applied(
                    &dense.adjoint(),
                    &applied(&window, &applied(&dense, &start)),
                ),
            ),
        )
        .re;
        let denominator = slice_dotc(&start, &applied(&boltzmann, &start)).re;
        assert!(
            (lines.rows[0][omega.len()] - numerator).abs() <= 1e-10 * numerator.abs(),
            "{} against {numerator}",
            lines.rows[0][omega.len()]
        );
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator.abs(),
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // `a` the identity: every numerator is its denominator
        let identity = Expr::new(Complex::ONE, vec![]);
        let opts = DynamicsThermalOpts {
            krylov: 70,
            ..opts.clone()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &identity, None, &omega, &opts)
            .expect("dynamics_thermal");
        assert!(
            (found.norm[0].mean - 1.0).abs() <= 1e-12,
            "{}",
            found.norm[0].mean
        );
        // every numerator is its denominator: no standard error beyond
        // the rounding
        assert!(found.norm[0].error <= 1e-12, "{}", found.norm[0].error);
        assert!(found.error[0].iter().all(|&error| error <= 1e-12));
    }

    /// The cross correlation of `a = S^z_0` and `b = i (S^+_0 S^-_1 - S^-_0
    /// S^+_1)`, both keeping the `Sz = 0` sector, the second with purely
    /// imaginary matrix elements, on the chain of eight sites at `beta = 2`,
    /// on the complete
    /// Krylov spaces: the explicit thermal Lehmann sum within three
    /// standard errors at every frequency, the imaginary part included;
    /// with `b` the operator `a` itself, Hermitian, the call is the
    /// self-correlation of `a`; with `b` mapping the block elsewhere than
    /// `a` the function is zero, the denominators alone remaining.
    #[test]
    fn the_cross_response() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let b = Expr::new(
            Complex::new(0.0, 1.0),
            vec![
                Elem::Splus(FactorId::new(0)),
                Elem::Sminus(FactorId::new(1)),
            ],
        ) + Expr::new(
            Complex::new(0.0, -1.0),
            vec![
                Elem::Sminus(FactorId::new(0)),
                Elem::Splus(FactorId::new(1)),
            ],
        );
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let opts = DynamicsThermalOpts {
            krylov: 70,
            broadening: Broadening::Lorentzian(0.2),
            samples: 32,
            ..DynamicsThermalOpts::default()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, Some(&b), &omega, &opts)
            .expect("dynamics_thermal");
        let expected = lehmann_sum(
            h,
            &a,
            Some(&b),
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, eta(opts.broadening)),
        );
        assert!(expected.iter().any(|x| x.im.abs() > 1e-3));
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            let missed = (*x - *y).abs();
            assert!(
                missed <= 3.0 * bar,
                "at {n}: {x} against {y}, missed {missed:e}, the bar {bar}"
            );
        }
        // eight start vectors in two shards: the merge is the call itself
        let opts = DynamicsThermalOpts {
            samples: 8,
            ..opts.clone()
        };
        let whole = dynamics_thermal(h, space, &blocks, &[beta], &a, Some(&b), &omega, &opts)
            .expect("dynamics_thermal");
        let parts: Vec<_> = [0, 1]
            .into_iter()
            .map(|index| {
                dynamics_thermal_part(
                    h,
                    space,
                    &blocks,
                    &[beta],
                    &a,
                    Some(&b),
                    &omega,
                    &opts,
                    Shard::new(index, 2),
                )
                .expect("part")
            })
            .collect();
        assert_eq!(dynamics_merge(&parts).expect("merge"), whole);

        // `b` the Hermitian `a` itself: the self-correlation
        let paired = dynamics_thermal(h, space, &blocks, &[beta], &a, Some(&a), &omega, &opts)
            .expect("dynamics_thermal");
        let alone = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        assert_eq!(paired.norm, alone.norm);
        for (x, (y, &bar)) in paired.value[0]
            .iter()
            .zip(alone.value[0].iter().zip(&paired.error[0]))
        {
            // the real part is the self-correlation; the imaginary part of
            // a start vector of random phases is zero within the sampling
            assert_eq!(x.re, y.re);
            assert!(x.im.abs() <= 4.0 * bar, "{x}, the bar {bar}");
        }
        assert!(
            paired.error[0]
                .iter()
                .zip(&alone.error[0])
                .all(|(x, y)| x >= y)
        );

        // `b` mapping the block elsewhere than `a`: the function is zero
        let raised = Sector::new(space, &[Charge::Sz2(2)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone()), BlockBasis::Fock(raised)];
        let opts = DynamicsThermalOpts {
            samples: 1,
            ..opts.clone()
        };
        // the shard 0 of 2 takes the start vector of the block 0 alone
        let part = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            Some(&splus(0)),
            &omega,
            &opts,
            Shard::new(0, 2),
        )
        .expect("part");
        let lines = &part.samples[0].lines;
        assert!(lines.rows[0][..=omega.len()].iter().all(|&x| x == 0.0));
        assert!(lines.imaginary[0][..=omega.len()].iter().all(|&x| x == 0.0));
        // the denominator is kept, the same in both rows
        assert!(lines.rows[0][omega.len() + 1] > 0.0);
        assert_eq!(
            lines.imaginary[0][omega.len() + 1],
            lines.rows[0][omega.len() + 1]
        );
    }

    /// The lines of the start vectors take the requested line shape:
    /// with a Voigt profile the thermal spectrum of `S^z_0` is, on the
    /// complete Krylov spaces, the explicit thermal sum of Voigt lines
    /// within three standard errors at every frequency.
    #[test]
    fn the_thermal_lines_take_the_shape_of_the_engine() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let shape = Broadening::Voigt {
            sigma: 0.15,
            gamma: 0.1,
        };
        let opts = DynamicsThermalOpts {
            krylov: 70,
            broadening: shape,
            samples: 32,
            ..DynamicsThermalOpts::default()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        // the explicit sum `sum_n p_n sum_m |<m|a|n>|^2 V(omega - (E_m - E_n))`
        let (energies, vectors) = eigen(h, space, &sector);
        let dense_h = h.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let dense_a = a.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let mut expected = vec![0.0; omega.len()];
        for (_, state, weight) in thermal_states(h, space, &sector, beta) {
            let energy = slice_dotc(&state, &applied(&dense_h, &state)).re;
            let image = applied(&dense_a, &state);
            for (m, &e_m) in energies.iter().enumerate() {
                let strength = weight * slice_dotc(&column(&vectors, m), &image).abs_sqr();
                for (x, &w) in expected.iter_mut().zip(&omega) {
                    *x += strength * line(shape, w - (e_m - energy));
                }
            }
        }
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            let missed = (x.re - y).abs();
            assert!(
                missed <= 3.0 * bar,
                "at {n}: {x} against {y}, missed {missed:e}, the bar {bar}"
            );
        }
    }

    /// The image of a start vector may lie in an invariant subspace
    /// smaller than the Krylov space asked for: on the one-particle block
    /// of the four-site Hubbard chain, eight states, `n_1` maps every
    /// vector onto one basis state, whose Krylov space, that of the four
    /// spin-down orbitals, ends after four vectors. A start vector of six
    /// vectors asked for adds the numerator and the denominator of its two
    /// Krylov spaces, computed densely with the four vectors of the second,
    /// to `1e-10`; the thermal and the zero-temperature calls stand, and
    /// two shards merge into the call.
    #[test]
    fn the_image_of_a_start_vector_ends_its_krylov_space() {
        let (space, h) = hubbard(4, 1.0, 2.0, 0.5);
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        assert_eq!(sector.len(), 8);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(1))]);
        let omega = grid(-2.5, 2.5, 0.1);
        let beta = 2.0;
        let opts = DynamicsThermalOpts {
            krylov: 6,
            broadening: Broadening::Lorentzian(0.2),
            samples: 8,
            ..DynamicsThermalOpts::default()
        };
        let whole = dynamics_thermal(&h, &space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        assert!(whole.value[0].iter().all(|x| x.is_finite()));
        let found = dynamics_zero(
            &h,
            &space,
            &blocks,
            &a,
            None,
            &omega,
            &DynamicsZeroOpts {
                krylov: opts.krylov,
                broadening: opts.broadening,
                ..DynamicsZeroOpts::default()
            },
        )
        .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| x.is_finite()));
        let first = dynamics_thermal_part(
            &h,
            &space,
            &blocks,
            &[beta],
            &a,
            None,
            &omega,
            &opts,
            Shard::new(0, 2),
        )
        .expect("part");
        let second = dynamics_thermal_part(
            &h,
            &space,
            &blocks,
            &[beta],
            &a,
            None,
            &omega,
            &opts,
            Shard::new(1, 2),
        )
        .expect("part");
        assert_eq!(dynamics_merge(&[first, second]).expect("merge"), whole);

        // one start vector: its numerator and its denominator are those of
        // its two Krylov spaces, computed densely; the second ends after
        // four of the six vectors asked for
        let betas = [beta];
        let call = opts
            .request("test", &h, &space, &blocks, &betas, &omega)
            .expect("request");
        let mut held = MemoryUsage::default();
        let mut hamiltonians = HamiltonianCache::new(call.h, call.space, &blocks, call.limits);
        hamiltonians.ensure(0, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jump = jump_of("test", &space, &blocks, 0, &a, peak, resident).expect("jump");
        let target = jump.target(0).expect("target");
        hamiltonians.ensure(target, &mut held).expect("place");
        let source = hamiltonians.at(0).expect("place");
        let place = hamiltonians.at(target).expect("place");
        let lines = sample(&call, 0, 0, source, &jump, None, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, sector.len(), &[]);
        let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
        let first = tridiagonalize(sector.len(), &matvec, &start, 6).expect("tridiagonalize");
        let image = jump
            .apply("test", &start, source.basis, place.basis)
            .expect("apply");
        let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
        let second = tridiagonalize(sector.len(), &matvec, &image, 6).expect("tridiagonalize");
        assert_eq!(second.basis().len(), 4);
        let dense = a.assemble(&space, &sector, &sector, 0.0).expect("assemble");
        let boltzmann = projected(&first, beta, lines.shift);
        let window = projected(&second, 0.0, 0.0);
        let numerator = slice_dotc(
            &start,
            &applied(
                &boltzmann,
                &applied(
                    &dense.adjoint(),
                    &applied(&window, &applied(&dense, &start)),
                ),
            ),
        )
        .re;
        let denominator = slice_dotc(&start, &applied(&boltzmann, &start)).re;
        assert!(
            (lines.rows[0][omega.len()] - numerator).abs() <= 1e-10 * numerator.abs(),
            "{} against {numerator}",
            lines.rows[0][omega.len()]
        );
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator.abs(),
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );
    }

    /// The standard errors are the spread over independent groups: on
    /// the `Sz = 0` sector of the chain of six sites, 20 states, `a =
    /// S^z_0`, `beta = 2`, forty groups of 32 start vectors of their own
    /// seeds each give an estimate of the explicit thermal Lehmann sum;
    /// over the groups the root mean square of the deviations in units of
    /// the standard error lies between `0.5` and `1.8` at every frequency
    /// and between `0.7` and `1.4` over all of them, and no group is
    /// pulled more than four. The Jackknife error of a heavy-tailed
    /// sample is an approximation: on the sector of 70 states eight start
    /// vectors, the number the plan names, miss the spread by up to a
    /// factor of three.
    #[test]
    fn the_standard_errors_are_the_spread_over_the_groups() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 20);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let expected = lehmann_sum(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, 0.2),
        );
        let (groups, per) = (40, 32);
        let mut squares = vec![0.0; omega.len()];
        let (mut all, mut largest) = (0.0f64, 0.0f64);
        for group in 0..groups {
            let opts = DynamicsThermalOpts {
                krylov: sector.len(),
                broadening: Broadening::Lorentzian(0.2),
                samples: per,
                seed: 1 + group as u64,
                ..DynamicsThermalOpts::default()
            };
            let found = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
                .expect("dynamics_thermal");
            for (n, (square, (x, y))) in squares
                .iter_mut()
                .zip(found.value[0].iter().zip(&expected))
                .enumerate()
            {
                let pulled = (x.re - y.re) / found.error[0][n];
                *square += pulled * pulled;
                all += pulled * pulled;
                largest = largest.max(pulled.abs());
            }
        }
        for (n, square) in squares.iter().enumerate() {
            let rms = (square / groups as f64).sqrt();
            assert!((0.5..=1.8).contains(&rms), "at {n}: {rms}");
        }
        let rms = (all / (groups * omega.len()) as f64).sqrt();
        assert!(
            (0.7..=1.4).contains(&rms),
            "over all the frequencies: {rms}"
        );
        assert!(
            largest <= 4.0,
            "the largest deviation in units of the standard error: {largest}"
        );
    }

    /// The `Sz = 3` and `Sz = 4` sectors of the chain of eight sites
    /// with `a = S^+_0`: the first is mapped into the second through the
    /// transition table, the second, one state with every spin up taken
    /// as a block of an identity transform, to nothing. What a start
    /// vector of the first adds is exact at every frequency, against the
    /// dense propagation; a start vector of the second adds a numerator
    /// of zero and a denominator of one; and the thermal
    /// self-correlation of 64 start vectors is the explicit Lehmann sum
    /// over both sectors, the extinguished state carrying its weight,
    /// within four standard errors.
    #[test]
    fn a_block_the_operator_extinguishes_keeps_its_denominator() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let lower = Sector::new(space, &[Charge::Sz2(6)]).expect("sector");
        let upper = Sector::new(space, &[Charge::Sz2(8)]).expect("sector");
        assert_eq!((lower.len(), upper.len()), (8, 1));
        let blocks = [
            BlockBasis::Fock(lower.clone()),
            BlockBasis::Projected(Projection::identity(upper.clone())),
        ];
        let a = splus(0);
        let omega = grid(0.0, 2.0, 0.05);
        let beta = 3.0;
        let opts = DynamicsThermalOpts {
            krylov: 8,
            samples: 64,
            ..DynamicsThermalOpts::default()
        };
        // how `a` leaves the first block and extinguishes the second
        let betas = [beta];
        let call = opts
            .request("test", h, space, &blocks, &betas, &omega)
            .expect("request");
        let mut held = MemoryUsage::default();
        let mut hamiltonians = HamiltonianCache::new(call.h, call.space, &blocks, call.limits);
        hamiltonians.ensure(0, &mut held).expect("place");
        hamiltonians.ensure(1, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jumps = [
            jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump"),
            jump_of("test", space, &blocks, 1, &a, peak, resident).expect("jump"),
        ];
        assert_eq!(jumps[0].target(0), Some(1));
        assert_eq!(jumps[1].target(1), None);
        let source = hamiltonians.at(0).expect("place");
        let place = hamiltonians.at(1).expect("place");

        // the extinguished block: a numerator of zero and a denominator
        // of one
        let lines = sample(&call, 1, 0, place, &jumps[1], None, None).expect("sample");
        assert!(lines.rows[0][..=omega.len()].iter().all(|&x| x == 0.0));
        assert_eq!(lines.rows[0][omega.len() + 1], 1.0);

        // a start vector of the other block against the dense
        // propagation: the start vector on the eigenstates of its
        // sector, its image on the one state of the other
        let lines = sample(&call, 0, 0, source, &jumps[0], None, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, lower.len(), &[]);
        let (e, vectors) = eigen(h, space, &lower);
        let (up, up_vectors) = eigen(h, space, &upper);
        let c: Vec<Complex> = (0..e.len())
            .map(|n| slice_dotc(&column(&vectors, n), &start))
            .collect();
        let dense = a.assemble(space, &lower, &upper, 0.0).expect("assemble");
        let amplitude = slice_dotc(&column(&up_vectors, 0), &applied(&dense, &start));
        let weights: Vec<f64> = e
            .iter()
            .map(|energy| (-beta * (energy - lines.shift)).exp())
            .collect();
        for (n, &omega) in omega.iter().enumerate() {
            let expected: f64 = (0..e.len())
                .map(|k| {
                    let a_k = slice_dotc(
                        &column(&up_vectors, 0),
                        &applied(&dense, &column(&vectors, k)),
                    );
                    weights[k]
                        * (c[k].conj() * a_k.conj() * amplitude).re
                        * lorentzian(omega - (up[0] - e[k]), 0.0, eta(opts.broadening))
                })
                .sum();
            assert!(
                (lines.rows[0][n] - expected).abs() <= 1e-12,
                "at {n}: {} against {expected}",
                lines.rows[0][n]
            );
        }
        let denominator: f64 = (0..e.len()).map(|k| weights[k] * c[k].abs_sqr()).sum();
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator,
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // the thermal self-correlation: the explicit average over both
        // sectors, the extinguished state carrying its weight alone
        let origin = e[0].min(up[0]);
        let mut states: Vec<(Sector, Vec<Complex>, f64)> = e
            .iter()
            .enumerate()
            .map(|(k, &energy)| {
                (
                    lower.clone(),
                    column(&vectors, k),
                    (-beta * (energy - origin)).exp(),
                )
            })
            .collect();
        states.push((
            upper.clone(),
            column(&up_vectors, 0),
            (-beta * (up[0] - origin)).exp(),
        ));
        let kept: f64 = states.iter().map(|(_, _, weight)| weight).sum();
        let states: Vec<(Sector, Vec<Complex>, f64)> = states
            .into_iter()
            .map(|(sector, state, weight)| (sector, state, weight / kept))
            .collect();
        let expected = lehmann_sum(
            h,
            &a,
            None,
            space,
            &states,
            (&upper, &upper),
            (&omega, eta(opts.broadening)),
        );
        assert!(expected.iter().any(|y| y.abs() > 0.01));
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, None, &omega, &opts)
            .expect("dynamics_thermal");
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            assert!(
                (*x - *y).abs() <= 4.0 * bar,
                "at {n}: {x} against {y}, the bar {bar}"
            );
        }
    }
}
