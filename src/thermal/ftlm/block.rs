//
// Project : RustED (风荷)
// File    : src/thermal/ftlm/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the sampling of one block of the finite-temperature Lanczos
//           method: its resident operator and the loop over its starts
//
use std::mem::size_of;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::MemoryUsage;
use crate::error::Error;
use crate::operators::Expr;
use crate::sampling::SampleRange;
use crate::thermal::ftlm::call::FtlmRequest;
use crate::thermal::ftlm::contribution::Contribution;

use crate::budget::uncountable;
use crate::krylov::small_problem;
use crate::sampling::{admit_samples, over, uniform_or_basis_start};
use crate::thermal::ftlm::contribution::{contribute, contribution_bytes};
use crate::thermal::storage::{path, sample_peak};

#[cfg(test)]
use super::call::note;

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
    call: &FtlmRequest<'_>,
    basis: &BlockBasis,
    b: usize,
    samples: SampleRange,
    held: &mut MemoryUsage,
    mut whole: Option<&mut MemoryUsage>,
) -> Result<(usize, Vec<Contribution>), Error> {
    let FtlmRequest {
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
    let action = build_operator(call, h, basis, peak, resident, whole.as_deref())?;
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
        let built = build_operator(call, op, basis, peak, resident, whole.as_deref())?;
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
        .ok_or(uncountable(limits.peak))?;
    if peak > limits.peak {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit: limits.peak,
        });
    }
    // the contributions of the block are reserved before its samples
    // start
    let block = contribution_bytes(betas.len(), observables.len())
        .and_then(|per| per.checked_mul(count))
        .ok_or(uncountable(limits.peak))?;
    let at_once = admit_samples(held, block, peak, opts.budget, limits)?;
    let start = |k: usize| uniform_or_basis_start(opts.start, dim, opts.seed, b, samples.at(k));
    let contributions = if action.rows_parallel() {
        // the product of the rows of the block takes the threads: the
        // start vectors one at a time, outside the pools of `over`
        #[cfg(test)]
        note(path, 1);
        (0..count)
            .map(|k| contribute(&action, &ops, &start(k), krylov, betas, path))
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        #[cfg(test)]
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

/// Build `expr` within the shard's allowances, using the representation
/// that the whole run would choose for this block.
///
/// # Errors
/// Returns `Error::CapacityExceeded` if the shard can only build rows
/// where the whole run uses a table, and the errors of
/// `Action::on_block_within` and `Action::table_within`.
fn build_operator<'a>(
    call: &FtlmRequest<'_>,
    expr: &Expr,
    basis: &'a BlockBasis,
    peak: usize,
    resident: usize,
    whole: Option<&MemoryUsage>,
) -> Result<Action<'a>, Error> {
    let build =
        |table| Action::on_block_within(call.space, expr, basis, true, peak, resident, table);
    let (true, Some(whole), BlockBasis::Fock(sector)) = (call.table, whole, basis) else {
        return build(call.table);
    };
    let (whole_peak, whole_resident) = whole.saturating_allowances(call.limits);
    let table = Action::table_within(call.space, expr, sector, whole_peak, whole_resident)?;
    let action = build(table)?;
    if table && matches!(action, Action::Rows(_)) {
        // The operators have the same resident allowance. Only the records
        // of the shard can reduce its peak below the whole run's allowance.
        return Err(Error::CapacityExceeded {
            requested: whole_peak,
            limit: peak,
        });
    }
    Ok(action)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice::from_ref;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;
    use fir::sparse::Csr;

    use crate::assembly::Action;
    use crate::blocks::{BlockBasis, ProjectionRepr, Transform};
    use crate::dense::MatrixExt;
    use crate::hilbert::Spin;
    use crate::operators::Elem;
    use crate::sampling::StartKind;
    use crate::symmetry::SymmetryMethod;
    use crate::thermal::ftlm::options::FtlmOpts;
    use crate::thermal::storage::BasisStorage;

    use crate::dense::eigh;
    use crate::sampling::uniform_or_basis_start;
    use crate::symmetry::build_blocks;
    use crate::testing::{
        assert_close_loosely, fock_blocks, hubbard, hubbard_ring, ring_symmetries, total_number,
    };
    use crate::thermal::ftlm::contribution::contribute;
    use crate::thermal::ftlm::trace::ftlm;

    /// The action through the sparse matrix of the dense `matrix`: the
    /// transition-table representation of a block assembled by
    /// `Expr::assemble_projected`, for the tests of the spectrum.
    pub(crate) fn action_of_matrix(matrix: &DenseMat) -> Action<'static> {
        let (rows, cols) = (matrix.nrows(), matrix.ncols());
        let entries: Vec<(usize, usize, Complex)> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c, matrix.get(r, c))))
            .filter(|(_, _, value)| *value != Complex::ZERO)
            .collect();
        Action::from_csr(Csr::from_entries(rows, cols, entries))
    }

    /// `f(a)` of the Hermitian `a` by its dense eigendecomposition.
    fn function(a: &DenseMat, f: impl Fn(f64) -> f64) -> DenseMat {
        let (e, v) = eigh(a).expect("eigh");
        let mut middle = DenseMat::zeros(e.len());
        for (k, &x) in e.iter().enumerate() {
            middle.set(k, k, Complex::from(f(x)));
        }
        v.matmul(&middle).matmul(&v.adjoint())
    }
    /// `a x`.
    fn apply(a: &DenseMat, x: &[Complex]) -> Vec<Complex> {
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
    fn between(a: &DenseMat, x: &[Complex], y: &[Complex]) -> Complex {
        x.iter().zip(apply(a, y)).map(|(x, ax)| x.conj() * ax).sum()
    }

    /// Random starts with a complete Krylov space give the dense sums
    /// over the same vectors, to `1e-12`, with the standard errors of the
    /// sampling.
    #[test]
    fn random_starts_with_a_complete_krylov_space_are_the_dense_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let op = total_number(&space);
        let opts = FtlmOpts {
            samples: 7,
            krylov: 16,
            seed: 11,
            ..FtlmOpts::default()
        };
        let betas = [0.3, 2.0];
        let found = ftlm(&h, &space, &blocks, &betas, from_ref(&op), &opts).expect("ftlm");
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
                    let r = uniform_or_basis_start(StartKind::Random, dim, opts.seed, k, i);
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
            assert_close_loosely(found.partition.mean, z, "Z");
            assert_close_loosely(found.energy.mean, u, "E");
            assert_close_loosely(found.heat.mean, beta * beta * (u2 - u * u), "C");
            assert_close_loosely(found.entropy.mean, z.ln() + beta * (u - e_ref), "S");
            assert_close_loosely(found.observables[0].mean, average, "<O>");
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
                            if matches!(projection.kind(), ProjectionRepr::Dense(_))
                                && projection.sector().len() == 400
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
            assert!(
                matches!(
                    online,
                    Action::Compressed {
                        transform: Transform::Dense(_),
                        ..
                    }
                ),
                "{name}"
            );
            let online_n0 = Action::on_block(space, &n0, block, true).expect("online");
            let table = action_of_matrix(&assembled);
            let table_n0 = action_of_matrix(&assembled_n0);
            let dim = block.len();
            let mut starts: Vec<Vec<Complex>> = (0..3)
                .map(|i| uniform_or_basis_start(StartKind::Random, dim, 0x1234_5678, 0, i))
                .collect();
            starts.extend((0..3).map(|i| uniform_or_basis_start(StartKind::Basis, dim, 0, 0, i)));
            for path in [BasisStorage::Basis, BasisStorage::Free] {
                for (i, start) in starts.iter().enumerate() {
                    let a = contribute(
                        &online,
                        from_ref(&online_n0),
                        start,
                        krylov.min(dim),
                        &betas,
                        path,
                    )
                    .expect("contribute");
                    let b = contribute(
                        &table,
                        from_ref(&table_n0),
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
