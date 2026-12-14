//
// Project : RustED (风荷)
// File    : src/stochastic/ftlm_block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the sampling of one block of the finite-temperature Lanczos
//           method: its resident operator and the contributions of its starts
//
use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::rng::Noise;

use crate::iterative::{tridiagonalize, tridiagonalize_free};
use crate::rng::mixed;

use super::ftlm::{Contribution, FtlmCall, Progression};
use super::{Held, Limits, Path, StartKind};

use super::ftlm::{contribution_bytes, note};
use super::{over, path, sample_peak, small_problem, uncountable};

/// What the call without shards holds before the block under way of a
/// shard: the records of the blocks and the contributions of the blocks
/// before it, with every one of their samples, and what the operators of
/// the block hold meanwhile. It serves the choice of the representation
/// of the operators of the shard alone, so that a block is represented
/// as it is when the call is not cut.
#[derive(Debug, Default)]
pub(super) struct Whole {
    /// Bytes held by the operators.
    pub(super) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(super) kept: usize,
}

impl Whole {
    /// The allowances of the next operator of the block as the call
    /// without shards sees them: by subtractions that stop at zero,
    /// since a call that could not hold what it holds already keeps no
    /// transition table.
    fn allowances(&self, limits: Limits) -> (usize, usize) {
        (
            limits
                .total
                .saturating_sub(self.resident.saturating_add(self.kept)),
            limits.resident.saturating_sub(self.resident),
        )
    }
}

/// The contribution of the `start` vector of a block: the spectral
/// measure of its Krylov space for the traces of the Hamiltonian, the
/// exponentials of the shifted Hamiltonian for the observables. By the
/// `path` of the block: the stored basis, or the free recurrence, whose
/// second pass is made only when an observable needs the exponentials.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`,
/// of `eigh` and of the products.
fn contribute(
    action: &Action,
    observables: &[Action],
    start: &[Complex],
    krylov: usize,
    betas: &[f64],
    path: Path,
) -> Result<Contribution, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    match path {
        Path::Basis => {
            let space = tridiagonalize(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let exponentials = space.exp_minus(betas, shift)?;
            // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
                .collect::<Result<_, _>>()?;
            let rows = betas
                .iter()
                .zip(exponentials)
                .map(|(&beta, exponential)| {
                    let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (&theta, &weight) in values.iter().zip(&weights) {
                        let energy = theta - shift;
                        let boltzmann = weight * (-beta * energy).exp();
                        z += boltzmann;
                        a += energy * boltzmann;
                        b += energy * energy * boltzmann;
                    }
                    let mut row = Vec::with_capacity(3 + images.len());
                    row.extend([z, a, b]);
                    row.extend(images.iter().map(|image| {
                        image
                            .iter()
                            .zip(&exponential)
                            .map(|(x, y)| x.conj() * *y)
                            .sum::<Complex>()
                            .re
                    }));
                    row
                })
                .collect();
            Ok(Contribution { shift, rows })
        }
        Path::Free => {
            // no exponential without an observable: `z`, `a` and `b`
            // need the spectral measure alone
            let space = tridiagonalize_free(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
                .collect::<Result<_, _>>()?;
            let exponentials: Vec<Vec<Complex>> = if observables.is_empty() {
                Vec::new()
            } else {
                space.exp_minus(dim, &matvec, start, betas, shift)?
            };
            let rows = betas
                .iter()
                .enumerate()
                .map(|(k, &beta)| {
                    let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (&theta, &weight) in values.iter().zip(&weights) {
                        let energy = theta - shift;
                        let boltzmann = weight * (-beta * energy).exp();
                        z += boltzmann;
                        a += energy * boltzmann;
                        b += energy * energy * boltzmann;
                    }
                    let mut row = Vec::with_capacity(3 + images.len());
                    row.extend([z, a, b]);
                    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
                    row.extend(images.iter().map(|image| {
                        image
                            .iter()
                            .zip(&exponentials[k])
                            .map(|(x, y)| x.conj() * *y)
                            .sum::<Complex>()
                            .re
                    }));
                    row
                })
                .collect();
            Ok(Contribution { shift, rows })
        }
    }
}

/// A vector of the unit norm, uniform in the cube and normalized: the
/// pseudo-random vector of the `seed` for the sample `i` of the block
/// `b`. Of the mean zero and the covariance `1 / dim` of a vector
/// uniform on the sphere, so that the estimates stay unbiased, though
/// not isotropic.
fn random_unit(dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    let mut noise = Noise(mixed(seed, b, i));
    let mut v: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
    let norm = v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
    v.iter_mut().for_each(|z| *z = z.scale(norm.recip()));
    v
}

/// The start vector `i` of the block `b` of `dim` states.
pub(super) fn uniform_or_basis_start(
    start: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    i: usize,
) -> Vec<Complex> {
    match start {
        StartKind::Random => random_unit(dim, seed, b, i),
        StartKind::Basis => {
            let mut v = vec![Complex::ZERO; dim];
            v[i] = Complex::ONE;
            v
        }
    }
}

/// The samples of the block `basis` at the position `b` of the complete
/// list of the blocks, the `samples` of its start vectors: the operators
/// of the block built one at a time, each within what the run holds
/// already (`held`), their bytes charged while the block lasts; the
/// samples started once the contributions, the rows of the reduction and
/// one sample fit beside the operators and the contributions kept. For a
/// shard (`whole` counting what the call without shards holds) an
/// operator keeps its transition table only when that call would keep
/// it. The dimension of the block and the contributions of its samples,
/// in their order.
///
/// # Errors
/// Returns the errors of `ftlm`.
pub(super) fn take_block_ftlm(
    call: &FtlmCall<'_>,
    basis: &BlockBasis,
    b: usize,
    samples: Progression,
    held: &mut Held,
    mut whole: Option<&mut Whole>,
) -> Result<(usize, Vec<Contribution>), Error> {
    let FtlmCall {
        h,
        space: _,
        betas,
        observables,
        opts,
        limits,
        table: _,
    } = *call;
    // the Hamiltonian, then the observables, one at a time
    let (peak, resident) = held.allowances(limits)?;
    let action = operator(call, h, basis, peak, resident, whole.as_deref())?;
    let action_bytes = action.bytes();
    held.resident += action_bytes;
    if let Some(whole) = whole.as_deref_mut() {
        whole.resident += action_bytes;
    }
    let mut ops: Vec<Action> = Vec::with_capacity(observables.len());
    let ops_bytes = ops.capacity() * size_of::<Action>();
    held.kept += ops_bytes;
    if let Some(whole) = whole.as_deref_mut() {
        whole.kept += ops_bytes;
    }
    // what the observables hold, released with the block
    let mut ops_resident = 0usize;
    for op in observables {
        let (peak, resident) = held.allowances(limits)?;
        let built = operator(call, op, basis, peak, resident, whole.as_deref())?;
        let bytes = built.bytes();
        held.resident += bytes;
        ops_resident += bytes;
        if let Some(whole) = whole.as_deref_mut() {
            whole.resident += bytes;
        }
        ops.push(built);
    }

    let dim = action.dim();
    let count = samples.count;
    let krylov = opts.krylov.min(dim);
    // the small dense problem of every start vector, then the path
    // of the block and the peak of one sample: refused before any
    // large allocation
    small_problem(krylov)?;
    let path = path(dim, krylov, betas.len(), observables.len(), opts.budget)?;
    let peak = sample_peak(&action, krylov, path, betas.len(), observables.len())
        .ok_or(uncountable(limits.total))?;
    if peak > limits.total {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit: limits.total,
        });
    }
    // the contributions of the block are reserved before its samples
    // start
    let block = contribution_bytes(betas.len(), observables.len())
        .and_then(|per| per.checked_mul(count))
        .ok_or(uncountable(limits.total))?;
    let at_once = held.admit(block, peak, opts.budget, limits)?;
    let start = |k: usize| uniform_or_basis_start(opts.start, dim, opts.seed, b, samples.at(k));
    let contributions = if action.rows_parallel() {
        // the product of the rows of the block takes the threads: the
        // start vectors one at a time, outside the pools of `over`
        note(path, 1);
        (0..count)
            .map(|k| contribute(&action, &ops, &start(k), krylov, betas, path))
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        note(path, at_once);
        over(count, at_once, |k| {
            contribute(&action, &ops, &start(k), krylov, betas, path)
        })?
    };
    held.kept += block;
    // the operators of the block go with the block
    drop(ops);
    drop(action);
    held.resident -= action_bytes + ops_resident;
    held.kept -= ops_bytes;
    if let Some(whole) = whole {
        whole.resident -= action_bytes + ops_resident;
        whole.kept -= ops_bytes;
    }
    Ok((dim, contributions))
}

/// The operator `expr` on the block `basis` within the `peak` and
/// `resident` allowances: by `Action::on_block_within`, except that for
/// a shard (`whole`) a transition table is kept only when the call
/// without shards, holding what `whole` counts, would keep it too;
/// otherwise the block is built once more without the candidate.
///
/// # Errors
/// Returns the errors of `Action::on_block_within` and of
/// `Action::table_under`.
fn operator<'a>(
    call: &FtlmCall<'_>,
    expr: &Expr,
    basis: &'a BlockBasis,
    peak: usize,
    resident: usize,
    whole: Option<&Whole>,
) -> Result<Action<'a>, Error> {
    let action =
        Action::on_block_within(call.space, expr, basis, true, peak, resident, call.table)?;
    if let (Some(whole), BlockBasis::Fock(sector)) = (whole, basis)
        && matches!(action, Action::Table { .. })
    {
        let (whole_peak, whole_resident) = whole.allowances(call.limits);
        if !Action::table_under(call.space, expr, sector, whole_peak, whole_resident)? {
            drop(action);
            return Action::on_block_within(call.space, expr, basis, true, peak, resident, false);
        }
    }
    Ok(action)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{FactorId, Spin};
    use crate::blocks::{BlockBasis, Kind};
    use crate::ops::{Elem, Term};
    use crate::symmetry::SymmetryMethod;

    use crate::dense::{Matrix, eigh};
    use crate::symmetry::build_blocks;

    use crate::testing::{fock_blocks, hubbard, hubbard_ring, ring_symmetries};

    use super::super::ftlm::FtlmOpts;

    use super::super::ftlm::ftlm;

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// `f(a)` of the Hermitian `a` by its dense eigendecomposition.
    fn function(a: &Matrix, f: impl Fn(f64) -> f64) -> Matrix {
        let (e, v) = eigh(a).expect("eigh");
        let mut middle = Matrix::zeros(e.len());
        for (k, &x) in e.iter().enumerate() {
            middle.set(k, k, Complex::from(f(x)));
        }
        v.matmul(&middle).matmul(&v.adjoint())
    }
    /// `a x`.
    fn apply(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|i| {
                x.iter()
                    .enumerate()
                    .map(|(j, &xj)| a.get(i, j) * xj)
                    .sum::<Complex>()
            })
            .collect()
    }

    /// `<x| a |y>`.
    fn between(a: &Matrix, x: &[Complex], y: &[Complex]) -> Complex {
        x.iter().zip(apply(a, y)).map(|(x, ax)| x.conj() * ax).sum()
    }

    /// The given `value` is within `1e-11` relative of `expected`.
    fn close(value: f64, expected: f64, what: &str) {
        let missed = (value - expected).abs();
        assert!(
            missed <= 1e-11 * (1.0 + expected.abs()),
            "{what}: {value} against {expected}"
        );
    }

    /// Random starts with a complete Krylov space give the dense sums
    /// over the same vectors, to `1e-12`, with the standard errors of the
    /// sampling.
    #[test]
    fn random_starts_with_a_complete_krylov_space_are_the_dense_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        let opts = FtlmOpts {
            samples: 7,
            krylov: 16,
            seed: 11,
            ..FtlmOpts::default()
        };
        let betas = [0.3, 2.0];
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&op),
            &opts,
        )
        .expect("ftlm");
        // the ground energy, the reference of the dense sums
        let e_ref = blocks
            .iter()
            .filter(|basis| !basis.sector().is_empty())
            .map(|basis| {
                let sector = basis.sector();
                eigh(&h.assemble(&space, sector, sector, 0.0).expect("assemble"))
                    .expect("eigh")
                    .0[0]
            })
            .fold(f64::INFINITY, f64::min);
        for (found, &beta) in found.iter().zip(&betas) {
            let (mut z, mut a, mut b, mut o) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (k, basis) in blocks.iter().enumerate() {
                let sector = basis.sector();
                if sector.is_empty() {
                    continue;
                }
                let dim = sector.len();
                let dense = h.assemble(&space, sector, sector, 0.0).expect("assemble");
                let boltzmann = |e: f64| (-beta * (e - e_ref)).exp();
                let exponential = function(&dense, boltzmann);
                let first = function(&dense, |e| e * boltzmann(e));
                let second = function(&dense, |e| e * e * boltzmann(e));
                let observable = op.assemble(&space, sector, sector, 0.0).expect("assemble");
                for i in 0..opts.samples {
                    let r = random_unit(dim, opts.seed, k, i);
                    let gain = dim as f64 / opts.samples as f64;
                    z += gain * between(&exponential, &r, &r).re;
                    a += gain * between(&first, &r, &r).re;
                    b += gain * between(&second, &r, &r).re;
                    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>`
                    let image = apply(&observable, &r);
                    o += gain * between(&exponential, &image, &r).re;
                }
            }
            let (u, u2, average) = (a / z, b / z, o / z);
            close(found.partition.mean, z, "Z");
            close(found.energy.mean, u, "E");
            close(found.heat.mean, beta * beta * (u2 - u * u), "C");
            close(found.entropy.mean, z.ln() + beta * (u - e_ref), "S");
            close(found.observables[0].mean, average, "<O>");
            let errors = [
                found.partition.error,
                found.energy.error,
                found.heat.error,
                found.entropy.error,
                found.observables[0].error,
            ];
            assert!(errors.iter().all(|&e| e > 0.0), "{errors:?}");
        }
    }

    /// On a block that keeps a dense transform the online `T^dag O T`
    /// and the block assembled by `assemble_projected` give the same
    /// traces: `contribute` with a Krylov space of 40 vectors from the
    /// same start vectors of the block, three pseudo-random ones and
    /// three basis ones, by the stored basis and by the free recurrence;
    /// the shift and every trace within `1e-10` of each other,
    /// relatively, for the traces of the Hamiltonian and of `n_0`, a
    /// trace below `1e-12` of the largest trace of its start vector
    /// absolutely, the rounding of a trace of `1e-10`. On the
    /// singlets and the triplets of `(3, 3)` on the 6-site ring, on the
    /// largest block of `S^2` with the translation and on the largest one
    /// of the spin inversion with it: the comparison stays inside one
    /// decomposition, a block of `SU(2)` and a block of the parity or of
    /// the momentum do not share their start vectors.
    #[test]
    fn the_online_compression_is_the_assembled_block() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let dense_of = |methods: &[SymmetryMethod]| -> Vec<BlockBasis> {
            build_blocks(space, h, &symmetries, methods)
                .expect("blocks")
                .into_iter()
                .filter(|block| {
                    matches!(
                        block,
                        BlockBasis::Projected(projection)
                            if matches!(projection.kind(), Kind::Dense(_))
                                && projection.from().len() == 400
                                && !projection.is_empty()
                    )
                })
                .collect()
        };
        // `C(6, 3)^2 - C(6, 4) C(6, 2) = 175` singlets and 189 triplets
        // in the 400 states of `(3, 3)`
        let spin = dense_of(&[SymmetryMethod::Numbers, SymmetryMethod::Su2]);
        let of = |dimension: usize| -> BlockBasis {
            spin.iter()
                .find(|block| block.len() == dimension)
                .cloned()
                .unwrap_or_else(|| panic!("the block of {dimension} states"))
        };
        let largest = |methods: &[SymmetryMethod]| -> BlockBasis {
            dense_of(methods)
                .into_iter()
                .max_by_key(|block| block.len())
                .unwrap_or_else(|| panic!("a block of {methods:?}"))
        };
        let chosen: Vec<(&str, BlockBasis)> = vec![
            ("the singlets", of(175)),
            ("the triplets", of(189)),
            (
                "S^2 with the translation",
                largest(&[
                    SymmetryMethod::Numbers,
                    SymmetryMethod::Su2,
                    SymmetryMethod::Translation,
                ]),
            ),
            (
                "the inversion with the translation",
                largest(&[
                    SymmetryMethod::Numbers,
                    SymmetryMethod::Involution,
                    SymmetryMethod::Translation,
                ]),
            ),
        ];
        let (krylov, betas) = (40usize, [0.5, 5.0]);
        for (name, block) in &chosen {
            assert!(block.len() >= 20, "{name}: {} states", block.len());
            let reference = block.clone();
            let assembled = h
                .assemble_projected(space, &reference, &reference, 0.0)
                .expect("assembled");
            let assembled_n0 = n0
                .assemble_projected(space, &reference, &reference, 0.0)
                .expect("assembled");
            let online = Action::on_block(space, h, block, true).expect("online");
            assert!(matches!(online, Action::Transformed { .. }), "{name}");
            let online_n0 = Action::on_block(space, &n0, block, true).expect("online");
            let table = Action::of_matrix(&assembled).expect("table");
            let table_n0 = Action::of_matrix(&assembled_n0).expect("table");
            let dim = block.len();
            let mut starts: Vec<Vec<Complex>> = (0..3)
                .map(|i| uniform_or_basis_start(StartKind::Random, dim, 0x1234_5678, 0, i))
                .collect();
            starts.extend((0..3).map(|i| uniform_or_basis_start(StartKind::Basis, dim, 0, 0, i)));
            for path in [Path::Basis, Path::Free] {
                for (i, start) in starts.iter().enumerate() {
                    let a = contribute(
                        &online,
                        std::slice::from_ref(&online_n0),
                        start,
                        krylov.min(dim),
                        &betas,
                        path,
                    )
                    .expect("contribute");
                    let b = contribute(
                        &table,
                        std::slice::from_ref(&table_n0),
                        start,
                        krylov.min(dim),
                        &betas,
                        path,
                    )
                    .expect("contribute");
                    let what = format!("{name}, {path:?}, the start {i}");
                    assert!(
                        (a.shift - b.shift).abs() <= 1e-10 * b.shift.abs(),
                        "{what}: the shift {} against {}",
                        a.shift,
                        b.shift
                    );
                    assert_eq!(a.rows.len(), b.rows.len(), "{what}");
                    // a trace is compared relatively, and below the
                    // rounding of the recurrence absolutely: `1e-12` of
                    // the largest trace of the start vector. A basis
                    // vector with little weight on the low states gives
                    // traces of `1e-10` at `beta = 5`, sums rounded like
                    // the quantities of order one the recurrence handles
                    let largest = b.rows.iter().flatten().fold(0.0f64, |m, &x| m.max(x.abs()));
                    let floor = 1e-12 * largest;
                    for (beta, (ra, rb)) in a.rows.iter().zip(&b.rows).enumerate() {
                        assert_eq!(ra.len(), rb.len(), "{what}");
                        for (k, (xa, xb)) in ra.iter().zip(rb).enumerate() {
                            assert!(
                                (xa - xb).abs() <= 1e-10 * xb.abs() + floor,
                                "{what}, the row {beta}, the trace {k}: {xa} against {xb}"
                            );
                        }
                    }
                }
            }
        }
    }
}
