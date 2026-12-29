//
// Project : RustED (风荷)
// File    : src/assembly/hermiticity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hermiticity of an operator on a Fock sector, from its
//           transition table or by streaming its columns
//

use std::ops::Range;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::map_items;

use crate::assembly::carried::Carried;
use crate::assembly::column::ColumnScan;
use crate::assembly::compile::CompiledTerm;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;

use crate::dense::HERMITICITY_TOLERANCE;

use crate::assembly::compile::chain;
use crate::assembly::memory::capacity_exceeded;
use crate::budget::ensure;
use crate::dense::hermiticity;

impl Expr {
    /// Check that the block of the expression on `sector` is Hermitian
    /// at time `t`, comparing the entries of its transition table with
    /// their conjugate transposes.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions` (among others for a
    /// non-finite coefficient) and `Error::HermiticityViolation` when
    /// `max |H_ij - H_ji^*|` exceeds `1e-12` times the Frobenius norm.
    pub fn check_hermitian(&self, space: &Space, sector: &Sector, t: f64) -> Result<(), Error> {
        let table = self.transitions(space, sector, sector, t)?;
        let entries = table.entries();
        let mut worst = 0.0f64;
        for entry in entries {
            let mirror = entries
                .binary_search_by_key(&(entry.row, entry.col), |e| (e.col, e.row))
                .map(|k| entries[k].value)
                .unwrap_or(Complex::ZERO);
            worst = worst.max((entry.value - mirror.conj()).abs());
        }
        let (violation, tolerance) = hermiticity(
            worst,
            HERMITICITY_TOLERANCE,
            entries.iter().map(|entry| &entry.value),
        );
        if violation > tolerance {
            return Err(Error::HermiticityViolation {
                violation,
                tolerance,
            });
        }
        Ok(())
    }
}
/// The Hermiticity test of a range of columns: the worst violation and
/// the squares of the merged entries.
struct Violation {
    /// Largest `|H_rc - conj(H_cr)|` met.
    worst: f64,

    /// The merged entries, for the Frobenius norm.
    squares: ScaledSquares,
}

/// The Frobenius norm of values met one by one: their largest magnitude
/// and the sum of the squared magnitudes over its square, scaled afresh
/// when a larger magnitude comes, as `norm_scale` scales them.
#[derive(Clone, Copy, Debug, Default)]
struct ScaledSquares {
    /// Largest magnitude met.
    scale: f64,

    /// Sum of the squared magnitudes over the square of `scale`.
    total: f64,
}

impl ScaledSquares {
    /// Take the value into the sum.
    fn add(&mut self, value: &Complex) {
        let magnitude = value.abs();
        if magnitude == 0.0 {
            return;
        }
        if !magnitude.is_finite() {
            // beyond the largest number the normalized sum stays empty
            self.scale = magnitude;
            self.total = 0.0;
        } else if self.scale.is_finite() {
            if self.scale == 0.0 {
                self.scale = magnitude;
                self.total = 1.0;
            } else if magnitude <= self.scale {
                self.total += (magnitude / self.scale).powi(2);
            } else {
                self.total = self.total * (self.scale / magnitude).powi(2) + 1.0;
                self.scale = magnitude;
            }
        }
    }

    /// Take the values of `other` into the sum.
    fn merge(&mut self, other: ScaledSquares) {
        if other.scale == 0.0 {
            return;
        }
        if self.scale == 0.0 || !other.scale.is_finite() {
            *self = other;
        } else if self.scale.is_finite() && other.scale <= self.scale {
            self.total += other.total * (other.scale / self.scale).powi(2);
        } else if self.scale.is_finite() {
            self.total = self.total * (self.scale / other.scale).powi(2) + other.total;
            self.scale = other.scale;
        }
    }

    /// The norm `scale sqrt(total)`.
    fn norm(&self) -> f64 {
        if self.total == 0.0 {
            self.scale
        } else {
            self.scale * self.total.sqrt()
        }
    }

    /// The norm over `scale`, `sqrt(total)`.
    fn normalized(&self) -> f64 {
        self.total.sqrt()
    }
}

/// The Hermiticity of the compiled `terms` on the Fock states of the
/// `sector` by streaming, as `Csr::check_hermitian` judges a block:
/// every entry `H_rc` against `conj(H_cr)` for the columns and the rows
/// the `held` marks when it is given, for every state otherwise, and the
/// tolerance over the Frobenius norm of the entries met. The columns are
/// cut in as many fixed ranges as workspaces of one column fit beside
/// the `terms_bytes` of the compiled terms and the `beside` bytes the
/// caller holds, one range at least, a workspace of `workspace` bytes
/// each.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when a workspace does not fit, and
/// `Error::HermiticityViolation` when the operator is not Hermitian.
pub(super) fn check_by_streaming(
    sector: &Sector,
    terms: &[CompiledTerm],
    held: Option<&[bool]>,
    terms_bytes: usize,
    workspace: usize,
    peak_allowance: usize,
    beside: usize,
) -> Result<(), Error> {
    let dim = sector.len();
    let together = |bytes: usize| {
        bytes
            .checked_add(beside)
            .ok_or_else(|| capacity_exceeded(usize::MAX, peak_allowance))
    };
    // as many fixed ranges of columns as workspaces fit, one at least
    let slots = peak_allowance.saturating_sub(together(terms_bytes)?) / workspace.max(1);
    ensure(
        together(
            terms_bytes
                .checked_add(workspace)
                .ok_or_else(|| capacity_exceeded(usize::MAX, peak_allowance))?,
        )?,
        peak_allowance,
    )?;
    #[cfg(feature = "parallel")]
    let threads = fir::parallel::available_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1usize;
    let parts = threads.min(slots);
    let ranges: Vec<Range<usize>> = (0..parts)
        .map(|k| k * dim / parts..(k + 1) * dim / parts)
        .collect();
    let mut columns: Vec<ColumnScan> = (0..parts).map(|_| ColumnScan::new(terms.len())).collect();
    #[cfg(feature = "parallel")]
    let found: Vec<Violation> = map_items(
        threads,
        ranges.into_iter().zip(columns.iter_mut()).collect(),
        |_, (range, column)| worst_in(sector, terms, range, column, held),
    );
    #[cfg(not(feature = "parallel"))]
    let found: Vec<Violation> = ranges
        .into_iter()
        .zip(columns.iter_mut())
        .map(|(range, column)| worst_in(sector, terms, range, column, held))
        .collect();
    drop(columns);
    let mut worst = 0.0f64;
    let mut squares = ScaledSquares::default();
    for found in found {
        worst = worst.max(found.worst);
        squares.merge(found.squares);
    }
    // the criterion of `Csr::check_hermitian`, the sums taken column
    // by column
    let norm = squares.norm();
    let (violation, tolerance) = if norm.is_finite() {
        (worst, HERMITICITY_TOLERANCE * norm)
    } else {
        (
            worst / squares.scale,
            HERMITICITY_TOLERANCE * squares.normalized(),
        )
    };
    if violation > tolerance {
        return Err(Error::HermiticityViolation {
            violation,
            tolerance,
        });
    }
    Ok(())
}

/// The Hermiticity test of the columns of `range`, scanned in
/// `workspace`: the merged entries `H_rc` of every column against
/// `conj(H_cr)`, the terms applied to the state of the row and summed on
/// the state of the column, as the transition table of the block would
/// hold both. With `held`, the columns and the rows it does not mark are
/// left out: the block of a structured projection.
fn worst_in(
    sector: &Sector,
    terms: &[CompiledTerm],
    range: Range<usize>,
    workspace: &mut ColumnScan,
    held: Option<&[bool]>,
) -> Violation {
    let mut worst = 0.0f64;
    let mut squares = ScaledSquares::default();
    for col in range {
        if held.is_some_and(|held| !held[col]) {
            continue;
        }
        let column = sector.state(col);
        for entry in workspace.scan(sector, terms, col) {
            if held.is_some_and(|held| !held[entry.row]) {
                continue;
            }
            let row = sector.state(entry.row);
            let mut mirror = Carried::default();
            for term in terms {
                if let Some((target, amplitude)) = chain(&term.steps, row)
                    && target == column
                {
                    mirror.add(term.coef * Complex::from(amplitude));
                }
            }
            worst = worst.max((entry.value - mirror.value().conj()).abs());
            squares.add(&entry.value);
        }
    }
    Violation { worst, squares }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::assembly::Action;
    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::operators::{Coef, Elem, Term};

    use crate::budget::DENSE_BUDGET;

    use crate::assembly::action::tests::{hopping, sector_of_two};
    use crate::assembly::builder::build;
    use crate::operators::hermitian_pair;

    use crate::testing::hubbard;

    /// Space of `n` spin-up fermions.
    fn fermions(n: usize) -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..n).map(FactorId::new).collect();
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
        (space, ids)
    }

    /// The sector of `k` fermions.
    fn sector(space: &Space, k: usize) -> Sector {
        Sector::new(space, &[Charge::NFermion(k)]).expect("sector")
    }

    /// The expression of a single operator.
    fn one(elem: Elem) -> Expr {
        Expr::new(Complex::ONE, vec![elem])
    }

    /// The Hermiticity check rejects unpaired operators and unrelated
    /// time-dependent coefficients, and accepts Hermitian pairs.
    #[test]
    fn hermiticity_check() {
        let (space, ids) = fermions(4);
        let n2 = sector(&space, 2);
        let bad = one(Elem::Number(ids[0])) + Expr::new(Complex::I, vec![Elem::Number(ids[1])]);
        let err = bad
            .check_hermitian(&space, &n2, 0.0)
            .expect_err("not hermitian");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        let pair = hermitian_pair(
            &[Elem::Create(ids[0]), Elem::Annihilate(ids[2])],
            Complex::new(0.3, 0.4),
        );
        pair.check_hermitian(&space, &n2, 0.0).expect("hermitian");

        let term = Term {
            coef: Coef::Time(Arc::new(|t| Complex::new(t, -2.0 * t))),
            ops: vec![Elem::Create(ids[1]), Elem::Annihilate(ids[3])],
        };
        let hop = Expr::from_terms(vec![term.clone(), term.dagger()]);
        for t in [0.0, 0.3, 0.7, 1.1, 2.0] {
            hop.check_hermitian(&space, &n2, t).expect("hermitian at t");
        }
        let wrong = Expr::from_terms(vec![
            term,
            Term {
                coef: Coef::Time(Arc::new(|t| Complex::new(t, t))),
                ops: vec![Elem::Create(ids[3]), Elem::Annihilate(ids[1])],
            },
        ]);
        assert!(wrong.check_hermitian(&space, &n2, 0.7).is_err());
        // a norm beyond the largest number leaves the check relative
        let huge = Expr::new(Complex::from(1.4e308), vec![Elem::Number(ids[0])])
            + Expr::new(
                Complex::from(1e307),
                vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])],
            );
        let err = huge
            .check_hermitian(&space, &n2, 0.0)
            .expect_err("not hermitian, huge entries");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        let nan = Expr::new(Complex::new(f64::NAN, 0.0), vec![Elem::Number(ids[0])]);
        let err = nan.check_hermitian(&space, &n2, 0.0).expect_err("nan");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// A non-Hermitian operator, the one-way hopping, is refused by
    /// `hermitian` and taken by `general`.
    #[test]
    fn hermitian_refuses_what_general_takes() {
        let (space, _) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let one_way = hopping(0, 1);
        assert!(matches!(
            Action::hermitian(&space, &one_way, &sector),
            Err(Error::HermiticityViolation { .. })
        ));
        assert!(Action::general(&space, &one_way, &sector).is_ok());
    }

    /// A single-direction hopping and a diagonal term with an imaginary
    /// part are refused by both representations, the violation and the
    /// tolerance the same up to rounding.
    #[test]
    fn a_non_hermitian_block_is_refused_by_both_representations() {
        let (space, _) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let imaginary = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))])
            + Expr::new(Complex::I, vec![Elem::Number(FactorId::new(1))]);
        for expr in [hopping(0, 1), imaginary] {
            let refusal = |table| match build(
                &space,
                &expr,
                &sector,
                true,
                DENSE_BUDGET,
                DENSE_BUDGET,
                table,
            ) {
                Err(Error::HermiticityViolation {
                    violation,
                    tolerance,
                }) => (violation, tolerance),
                other => panic!("{other:?}"),
            };
            let (first, first_tolerance) = refusal(true);
            let (second, second_tolerance) = refusal(false);
            assert!((first - second).abs() <= 1e-9 * first.abs());
            assert!((first_tolerance - second_tolerance).abs() <= 1e-9 * first_tolerance.abs());
        }
    }
}
