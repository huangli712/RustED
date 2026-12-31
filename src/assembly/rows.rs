//
// Project : RustED (风荷)
// File    : src/assembly/rows.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : an operator applied row by row on the Fock states of a sector
//

use std::sync::OnceLock;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of};

use crate::assembly::bounds::{PreparationBytes, StorageBounds};
use crate::assembly::column::CountedTerms;
use crate::assembly::compensated::CompensatedSum;
use crate::assembly::compile::{CompiledTerm, Step};
use crate::error::Error;
use crate::hilbert::Sector;

use crate::assembly::bounds::capacity_exceeded;
use crate::assembly::compile::{adjoint_of, chain};
use crate::assembly::hermiticity::check_by_streaming;
use crate::budget::ensure;

/// Rows of one task of the product: the rows are handed to the threads
/// in slices of this many, the sum of a row is never split.
pub(super) const ROWS: usize = 4096;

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
    pub(super) adjoint: Vec<CompiledTerm>,

    /// The diagonal of the operator, formed on the first call.
    pub(super) diagonal: OnceLock<Vec<f64>>,
}

impl FockRows<'_> {
    /// Memory of the compiled adjoint, in bytes, by the capacity of its
    /// allocations.
    pub(super) fn bytes(&self) -> usize {
        self.adjoint.capacity() * size_of::<CompiledTerm>()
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
                    let mut sum = CompensatedSum::default();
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
            let mut sum = CompensatedSum::default();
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

/// The rows path of the operator on the Fock states of the `sector`, from
/// the `counted` terms of a scan of its columns: the Hermiticity of the
/// operator checked by streaming over the states the `held` marks when
/// `check`, the adjoint kept; no transition table, nothing dense. The
/// `beside` bytes are held by the caller during the construction, the
/// lookup tables and the marks of a structured projection.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the compiled terms or the
/// ranges of the check do not fit the allowances, and
/// `Error::HermiticityViolation` when `check` and the operator is not
/// Hermitian on the states held.
pub(super) fn rows_within<'a>(
    sector: &'a Sector,
    counted: CountedTerms,
    held: Option<&[bool]>,
    check: bool,
    allowances: StorageBounds,
    beside: usize,
) -> Result<FockRows<'a>, Error> {
    let CountedTerms {
        terms,
        preparation:
            PreparationBytes {
                terms: bytes,
                workspace,
                ..
            },
        ..
    } = counted;
    let within_peak = |bytes: usize| {
        ensure(
            bytes
                .checked_add(beside)
                .ok_or_else(|| capacity_exceeded(usize::MAX, allowances.peak))?,
            allowances.peak,
        )
    };
    ensure(bytes, allowances.resident)?;
    within_peak(
        bytes
            .checked_mul(2)
            .ok_or_else(|| capacity_exceeded(usize::MAX, allowances.peak))?,
    )?;
    if check {
        check_by_streaming(
            sector,
            &terms,
            held,
            bytes,
            workspace,
            allowances.peak,
            beside,
        )?;
    }
    let adjoint = adjoint_of(&terms);
    Ok(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::assembly::Action;
    use crate::hilbert::{Charge, Factor, FactorId, Space, Spin};
    use crate::operators::{Elem, Expr, Term};

    use crate::budget::DENSE_BUDGET;

    use crate::models::hubbard_chain;

    use crate::testing::{
        action_within, applied, assert_vectors_close, dense_block, fock_blocks, hubbard,
        mixed_with_boson, mixed_with_boson_operator, random,
    };

    /// On every particle-number sector of the 4-site chain the rows path
    /// and the transition table multiply a pseudo-random vector alike,
    /// and as the dense block does.
    #[test]
    fn the_rows_path_and_the_table_agree_on_every_particle_sector() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        for (seed, basis) in fock_blocks(&space).into_iter().enumerate() {
            let sector = basis.sector();
            if !sector.is_empty() {
                assert_product_close(&space, &h, sector, 0x9E37_79B9_7F4A_7C15 ^ seed as u64);
            }
        }
    }

    /// On the mixed space the rows path and the transition table agree
    /// with the dense block: the steps of every kind are applied.
    #[test]
    fn the_rows_path_and_the_table_agree_on_a_mixed_space() {
        let (space, ids) = mixed_with_boson();
        let all = Sector::new(&space, &[]).expect("sector");
        assert_product_close(
            &space,
            &mixed_with_boson_operator(&ids),
            &all,
            0x1234_5678_9ABC_DEF0,
        );
    }

    /// The rows path sums the terms of a row in the order of the
    /// expression, the sparse matrix in the order of the columns: a row
    /// that receives `+1e16`, `-1e16` and `+1` in this order from the
    /// columns `0`, `2` and `1` gives 1 by the rows path and 0 by the
    /// sparse matrix. Only the sparse matrix is the transition table bit
    /// for bit.
    #[test]
    fn the_rows_path_sums_in_the_order_of_the_terms() {
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|id| Factor::Fermion {
                    site: id.index(),
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let hop = |coef: f64, from: usize| {
            Term::new(
                Complex::from(coef),
                vec![Elem::Create(ids[3]), Elem::Annihilate(ids[from])],
            )
        };
        // the row |1000> receives from the columns |0001>, |0100> and |0010>
        let forward = [hop(1e16, 0), hop(-1e16, 2), hop(1.0, 1)];
        let mut terms = forward.to_vec();
        terms.extend(forward.iter().map(Term::dagger));
        let expr = Expr::from_terms(terms);
        let x = vec![Complex::ONE; 4];
        let rows = Action::on_sector_within(
            &space,
            &expr,
            &sector,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert_eq!(rows.apply(&x).expect("apply")[3], Complex::ONE);
        let table = Action::on_sector_within(
            &space,
            &expr,
            &sector,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            true,
        )
        .expect("table");
        assert_eq!(table.apply(&x).expect("apply")[3], Complex::ZERO);
    }

    /// A hopping with a phase and one with purely imaginary matrix
    /// elements are applied alike by both representations and as the
    /// dense block: the conjugate is taken of the coefficient times the
    /// amplitude. Without the check, a purely imaginary diagonal term and
    /// a one-way hopping too.
    #[test]
    fn the_conjugate_is_taken_of_the_coefficient_times_the_amplitude() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("chain");
        let (a, b) = (model.mode(0, Spin::Up), model.mode(1, Spin::Up));
        let hop = |coef_a: Complex, coef_b: Complex| {
            Expr::new(coef_a, vec![Elem::Create(a), Elem::Annihilate(b)])
                + Expr::new(coef_b, vec![Elem::Create(b), Elem::Annihilate(a)])
        };
        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        let phase = hop(
            Complex::from_polar(1.0, 0.7),
            Complex::from_polar(1.0, -0.7),
        );
        let imaginary = hop(Complex::I, -Complex::I);
        assert_product_close(&model.space, &phase, &sector, 0xABCD);
        assert_product_close(&model.space, &imaginary, &sector, 0x1234);

        let x = random(sector.len(), &mut Xorshift64::new(0x5678));
        for expr in [
            Expr::new(Complex::I, vec![Elem::Number(a)]),
            Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)]),
        ] {
            let expected = applied(&dense_block(&model.space, &expr, &sector), &x);
            for table in [true, false] {
                let action = Action::on_sector_within(
                    &model.space,
                    &expr,
                    &sector,
                    false,
                    DENSE_BUDGET,
                    DENSE_BUDGET,
                    table,
                )
                .expect("action");
                assert_vectors_close(&action.apply(&x).expect("apply"), &expected);
            }
        }
    }

    /// Both representations of the Hermitian `expr` on the `sector`
    /// multiply a pseudo-random vector as the dense block does.
    fn assert_product_close(space: &Space, expr: &Expr, sector: &Sector, seed: u64) {
        let x = random(sector.len(), &mut Xorshift64::new(seed));
        let expected = applied(&dense_block(space, expr, sector), &x);
        for table in [true, false] {
            let action =
                action_within(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, table)
                    .expect("action");
            assert_eq!(matches!(action, Action::Table { .. }), table);
            assert_vectors_close(&action.apply(&x).expect("apply"), &expected);
        }
    }
}
