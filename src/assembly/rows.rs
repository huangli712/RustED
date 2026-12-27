//
// Project : RustED (风荷)
// File    : src/assembly/rows.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : an operator applied row by row on the Fock states of a sector
//

use std::sync::OnceLock;

use std::mem::size_of;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of};

use crate::assembly::compile::{Compiled, Step};
use crate::error::Error;
use crate::hilbert::Sector;

use crate::assembly::storage_plan::ROWS;

use crate::assembly::compile::chain;
use crate::assembly::transitions::Carried;

/// An operator applied row by row on the Fock states of a `sector`: the
/// adjoint of the operator compiled, applied to the state of every row.
/// `(O x)_r` is the sum of `conj(a_s) x_s` over the states `|s>` the
/// adjoint maps `|r>` onto with the coefficient `a_s`, since
/// `O_rs = <r|O|s> = conj(<s|O^dag|r>)`: the conjugate is taken of the
/// coefficient times the amplitude as a whole. The expression must map
/// the sector into itself once its terms are summed.
#[derive(Debug)]
pub(crate) struct FockRows<'a> {
    /// The sector, borrowed.
    pub(super) sector: &'a Sector,

    /// The adjoint of the operator at the time `0.0`.
    pub(super) adjoint: Vec<Compiled>,

    /// The diagonal of the operator, formed on the first call.
    pub(super) diagonal: OnceLock<Vec<f64>>,
}

impl FockRows<'_> {
    /// Memory of the compiled adjoint, in bytes, by the capacity of its
    /// allocations.
    pub(super) fn bytes(&self) -> usize {
        self.adjoint.capacity() * size_of::<Compiled>()
            + self
                .adjoint
                .iter()
                .map(|term| term.steps.capacity() * size_of::<Step>())
                .sum::<usize>()
    }

    /// The diagonal of the operator: for every state the real part of the
    /// sum of the terms of the adjoint that leave it unchanged, the
    /// conjugate of the coefficient times the amplitude as in the
    /// product.
    pub(super) fn diagonal(&self) -> &[f64] {
        self.diagonal.get_or_init(|| {
            (0..self.sector.len())
                .map(|row| {
                    let state = self.sector.state(row);
                    let mut sum = Carried::default();
                    for term in &self.adjoint {
                        if let Some((target, amplitude)) = chain(&term.steps, state)
                            && target == state
                        {
                            sum.add((term.coef * Complex::from(amplitude)).conj());
                        }
                    }
                    sum.value().re
                })
                .collect()
        })
    }

    /// The product with `x`, the rows in slices of `ROWS`, the sum of
    /// every row in the order of the terms whatever the threads.
    pub(super) fn apply(&self, x: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
        let dim = self.sector.len();
        if x.len() != dim {
            return Err(Error::InvalidInput(format!(
                "Action::apply: the vector has {} elements, the block {dim} states",
                x.len()
            )));
        }
        let mut y = vec![Complex::ZERO; dim];
        #[cfg(feature = "parallel")]
        if dim >= min_rows {
            for_chunks_of(available_threads(), &mut y, ROWS, |first, rows| {
                self.product(rows, x, first)
            });
            return Ok(y);
        }
        #[cfg(not(feature = "parallel"))]
        let _ = min_rows;
        for (index, rows) in y.chunks_mut(ROWS).enumerate() {
            self.product(rows, x, index * ROWS);
        }
        Ok(y)
    }

    /// The rows `first..` of the product: every term of the adjoint
    /// applied to the state of the row, its contribution looked up when
    /// it moves the state.
    pub(super) fn product(&self, y: &mut [Complex], x: &[Complex], first: usize) {
        for (offset, out) in y.iter_mut().enumerate() {
            let row = first + offset;
            let state = self.sector.state(row);
            let mut sum = Carried::default();
            for term in &self.adjoint {
                let Some((target, amplitude)) = chain(&term.steps, state) else {
                    continue;
                };
                // a term that leaves the state unchanged needs no lookup;
                // one that moves it outside the sector, alone or against
                // others, contributes nothing
                let column = if target == state {
                    row
                } else if let Some(column) = self.sector.position(target) {
                    column
                } else {
                    continue;
                };
                sum.add((term.coef * Complex::from(amplitude)).conj() * x[column]);
            }
            *out = sum.value();
        }
    }
}
