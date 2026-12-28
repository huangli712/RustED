//
// Project : RustED (风荷)
// File    : src/diagonalization/rotation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : projection and rotation of operator blocks between eigenbases
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices};

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::State;
use crate::operators::TransitionTable;

/// The bytes of rows of `V^dag D` one strip holds, the unit the rows of
/// a diagonal are formed by. The tests take small strips, so that the
/// blocks of a few states need several.
const STRIP_BYTES: usize = if cfg!(test) { 1 << 10 } else { 1 << 22 };

/// The diagonals of at least so many complex multiply-adds have their
/// strips shared among the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_DIAGONAL: usize = if cfg!(test) { 1 } else { 1 << 22 };

/// The position, in the ascending `states`, of the `index`-th state
/// of `of`: `None` outside them.
pub(super) fn through<'a>(
    of: &'a [State],
    states: &'a [State],
) -> impl Fn(usize) -> Option<usize> + 'a {
    move |index| states.binary_search(&of[index]).ok()
}

/// `T_to^dag D T_from` for the dense block `D` between the states
/// `start` and `goal` the block bases `from` and `to` are made of, the
/// transforms of projected blocks reduced to those states: the block
/// itself between two Fock blocks.
///
/// # Errors
/// Returns the errors of `Projection::materialize`.
pub(super) fn projected(
    block: DenseMat,
    from: &BlockBasis,
    start: &[State],
    to: &BlockBasis,
    goal: &[State],
) -> Result<DenseMat, Error> {
    let reduced = |basis: &BlockBasis, states: &[State]| -> Result<Option<DenseMat>, Error> {
        let projection = match basis {
            BlockBasis::Fock(_) => return Ok(None),
            BlockBasis::Projected(projection) => projection,
        };
        let transform = projection.materialize()?;
        let mut out = DenseMat::zeros_shape(states.len(), transform.ncols());
        for (i, &state) in states.iter().enumerate() {
            let row = basis
                .sector()
                .position(state)
                .expect("a state of the sector");
            for k in 0..transform.ncols() {
                out.set(i, k, transform.get(row, k));
            }
        }
        Ok(Some(out))
    };
    let left = match reduced(to, goal)? {
        Some(t) => t.adjoint().matmul(&block),
        None => block,
    };
    match reduced(from, start)? {
        Some(t) => Ok(left.matmul(&t)),
        None => Ok(left),
    }
}

/// The product `V^dag D` of the square `V` by the dense block `D` of
/// the transition table, a block of `cols` columns, built from the
/// entries alone: the column `c` of the product takes
/// `conj(V[r, k]) value` for every entry `(r, c, value)`, the rows in
/// ascending order, the sums of the product with `D` in the same order
/// bit for bit. A sparse table costs its entries times the order of
/// `V` instead of the cube of the order.
pub(super) fn left_factor(table: &TransitionTable, v: &DenseMat, cols: usize) -> DenseMat {
    let rows = v.nrows();
    let mut left = DenseMat::zeros_shape(rows, cols);
    for entry in table.entries() {
        for k in 0..rows {
            left.add_to(k, entry.col, v.get(entry.row, k).conj() * entry.value);
        }
    }
    left
}

/// The diagonal of `left_factor(table, target, source) * source`, the
/// values of `DenseMat::matmul` bit for bit, without the product: the
/// rows of `V^dag D` are formed one strip at a time, a strip of rows of
/// `target` serving every entry, and the strips are shared among the
/// threads when the feature `parallel` is on and the work is large.
pub(super) fn diagonal_of_left_factor(
    table: &TransitionTable,
    target: &DenseMat,
    source: &DenseMat,
) -> Vec<Complex> {
    let rows = target.nrows();
    let cols = source.nrows();
    // the diagonal of the product has the shorter of the two orders
    let order = rows.min(cols);
    let entries = table.entries();
    let strip = (STRIP_BYTES / size_of::<Complex>() / cols).clamp(1, order);
    let compute = |index: usize| {
        let first = index * strip;
        let width = strip.min(order - first);
        // the rows of `V^dag D` of the strip, as `left_factor` builds them
        let mut left = vec![Complex::ZERO; width * cols];
        let v = target.as_slice();
        for entry in entries {
            let elements = &v[entry.row * rows + first..][..width];
            for (slot, &element) in left.iter_mut().skip(entry.col).step_by(cols).zip(elements) {
                *slot += element.conj() * entry.value;
            }
        }
        let mut diagonal = vec![Complex::ZERO; width];
        let u = source.as_slice();
        for c in 0..cols {
            let elements = &u[c * cols + first..][..width];
            let column = left.iter().skip(c).step_by(cols);
            for ((sum, &value), &element) in diagonal.iter_mut().zip(column).zip(elements) {
                if value == Complex::ZERO {
                    continue;
                }
                *sum += value * element;
            }
        }
        diagonal
    };
    let strips = order.div_ceil(strip);
    #[cfg(feature = "parallel")]
    if entries.len().saturating_mul(rows) >= PARALLEL_DIAGONAL {
        let mut diagonal = Vec::with_capacity(order);
        for part in map_indices(available_threads(), strips, compute) {
            diagonal.extend_from_slice(&part);
        }
        return diagonal;
    }
    (0..strips).flat_map(compute).collect()
}
