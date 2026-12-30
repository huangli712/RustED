//
// Project : RustED (风荷)
// File    : src/assembly/diagonal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the diagonal of an operator compressed into a projected block
//

use fir::complex::Complex;

use crate::assembly::compensated::CompensatedSum;
use crate::assembly::rows::{FockRows, ROWS};
use crate::blocks::Transform;

use crate::assembly::compile::chain;
use crate::blocks::orbit_coefficient;

/// The diagonal of the operator compressed into a block through the
/// `transform`: for a structured projection one pass of the row
/// collection over the states held, for a dense transform a collection of
/// the rows for every column, for a Fock block the diagonal of the
/// operator itself.
pub(super) fn compressed_diagonal(fock: &FockRows<'_>, transform: &Transform<'_>) -> Vec<f64> {
    match transform {
        Transform::Fock(_) => fock.diagonal().to_vec(),
        Transform::Orbits(basis, rows) => {
            let tables = basis.tables(*rows);
            structured_diagonal(
                fock,
                basis.orbits.len(),
                |s| tables.orbit_of[s],
                |s| orbit_coefficient(basis, tables, s),
            )
        }
        Transform::Orbits2(basis, rows) => {
            let tables = basis.tables(*rows);
            structured_diagonal(
                fock,
                basis.orbits.len(),
                |s| tables.orbit_of[s],
                |s| tables.coefficient[s],
            )
        }
        Transform::Images(basis) => {
            let column_of = basis.column_of();
            structured_diagonal(
                fock,
                basis.dimension(),
                |s| column_of[s],
                |s| basis.coefficient(s),
            )
        }
        Transform::Dense(transform) => {
            let rows = transform.nrows();
            let mut column = vec![Complex::ZERO; rows];
            let mut image = vec![Complex::ZERO; rows];
            (0..transform.ncols())
                .map(|a| {
                    for (r, out) in column.iter_mut().enumerate() {
                        *out = transform.get(r, a);
                    }
                    for (index, slice) in image.chunks_mut(ROWS).enumerate() {
                        fock.product(slice, &column, index * ROWS);
                    }
                    (0..rows)
                        .map(|r| transform.get(r, a).conj() * image[r])
                        .sum::<Complex>()
                        .re
                })
                .collect()
        }
    }
}

/// The diagonal of the operator compressed into a structured block: one
/// pass of the row collection over the states held. For a row `r'` the
/// terms of the adjoint are applied to its state, and a term landing on
/// the column state `r` with the coefficient `a_r` gives `O[r', r] =
/// conj(a_r)` as in the product; the element of the diagonal of the
/// column is `Re(conj(c_r') conj(a_r) c_r)`, `c` the coefficients of the
/// lift. The conjugate goes with the coefficient of the row, not with the
/// one of the landing state: otherwise a momentum block of a complex
/// phase gets the transpose of the operator.
fn structured_diagonal(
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
        let mut sum = CompensatedSum::default();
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
