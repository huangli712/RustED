//
// Project : RustED (风荷)
// File    : src/assembly/projection.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the diagonal of an operator compressed into a structured block
//

use fir::complex::Complex;

use crate::assembly::rows::FockRows;

use crate::assembly::compile::chain;
use crate::assembly::transitions::Carried;

/// The diagonal of the operator compressed into a block: one pass of the
/// row collection over the states held. For a row `r'` the terms of the
/// adjoint are applied to its state, and a term landing on the column
/// state `r` with the coefficient `a_r` gives `O[r', r] = conj(a_r)` as
/// in the product; the element of the diagonal of the column is
/// `Re(conj(c_r') conj(a_r) c_r)`, `c` the coefficients of the lift.
/// The conjugate goes with the coefficient of the row, not with the one
/// of the landing state: otherwise a momentum block of a complex phase
/// gets the transpose of the operator.
pub(super) fn compressed_diagonal(
    fock: &FockRows<'_>,
    count: usize,
    column: impl Fn(usize) -> u32,
    coefficient: impl Fn(usize) -> Complex,
) -> Vec<f64> {
    let sector = fock.sector;
    let mut diagonal = vec![0.0f64; count];
    for row in 0..sector.len() {
        let a = column(row);
        if a == u32::MAX {
            continue;
        }
        let lifted = coefficient(row).conj();
        let state = sector.state(row);
        let mut sum = Carried::default();
        for term in &fock.adjoint {
            let Some((target, amplitude)) = chain(&term.steps, state) else {
                continue;
            };
            let other = if target == state {
                Some(row)
            } else {
                sector.position(target)
            };
            if let Some(other) = other
                && column(other) == a
            {
                let value = term.coef * Complex::from(amplitude);
                sum.add(lifted * value.conj() * coefficient(other));
            }
        }
        diagonal[a as usize] += sum.value().re;
    }
    diagonal
}
