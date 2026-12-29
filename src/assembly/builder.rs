//
// Project : RustED (风荷)
// File    : src/assembly/builder.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the construction of the action of an operator on a block: the
//           candidate among the precomputed table, the transition table and
//           the rows path, chosen within the allowances
//

use std::sync::OnceLock;

use crate::assembly::Action;
use crate::assembly::column::{ColumnCounts, ColumnScan};
use crate::assembly::compile::{CompiledTerm, adjoint_of, compile};
use crate::assembly::hermiticity::check_by_streaming;
use crate::assembly::memory::{
    Preparation, StorageBounds, bounds_before_scan, bounds_from_counts, capacity_exceeded,
    csr_bounds, preparation_bytes,
};
use crate::assembly::rows::FockRows;
use crate::budget::ensure;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::{Expr, TransitionTable};
use crate::sparse::CsrExt;
#[cfg(test)]
use crate::testing::{Stage, note};

/// A scan is needed only when neither a cache hit nor the conservative
/// bounds decide the representation. Retain its terms and counts for the
/// rows path.
enum Candidate<'a> {
    Cached(&'a TransitionTable),
    Table { inside: usize, outside: usize },
    Rows(Counted),
}

/// The compiled terms of an expression on a sector with the counts of a
/// scan of their columns: what the candidates after the precomputed table
/// and the bounds before any scan are decided on, and the rows path built
/// from.
pub(super) struct Counted {
    /// The compiled terms.
    terms: Vec<CompiledTerm>,

    /// The bytes held before the count, the terms and one workspace.
    preparation: Preparation,

    /// The counts of the scan of the columns.
    counts: ColumnCounts,
}

/// The representation of the operator `expr` on the Fock `sector` of
/// `space` at the time `0.0`, Hermitian or not by `check`, within the
/// `peak_allowance` bytes it may allocate at its peak and the
/// `resident_allowance` bytes it may hold once built; the transition
/// table is a candidate unless `table` is false. The candidates are
/// tried in this order and the first one whose bounds fit both
/// allowances is taken: the precomputed table of the expression, the
/// transition table from the bounds before any scan, the transition
/// table from the counts of a scan of the compiled terms, the rows path.
/// The expression and the sector are borrowed, what the caller holds
/// already is not charged.
///
/// The Hermiticity check of the rows path is the one of
/// `Csr::check_hermitian`: every entry `H_rc` against `conj(H_cr)` and
/// the tolerance over the Frobenius norm of the entries. The norm is
/// summed column by column, so the tolerance differs from that of the
/// sparse matrix by rounding alone.
///
/// # Errors
/// Returns `Error::InvalidInput` for an operator that names a factor
/// outside `space`, does not act on the kind of factor it names, holds a
/// non-finite coefficient or maps a state outside the sector once its
/// terms are summed, `Error::HermiticityViolation` when `check` and the
/// block is not Hermitian, and `Error::CapacityExceeded` when no
/// candidate fits the allowances.
pub(super) fn build<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    let dim = sector.len();
    let limits = StorageBounds {
        peak: peak_allowance,
        resident: resident_allowance,
    };
    match choose(space, expr, sector, limits, table)? {
        Candidate::Cached(cached) => from_table(cached, dim, check),
        Candidate::Table { inside, outside } => {
            let table =
                expr.transitions_with_capacities(space, sector, sector, 0.0, inside, outside)?;
            from_table(&table, dim, check)
        }
        Candidate::Rows(counted) => {
            rows_within(sector, counted, None, check, limits, 0).map(Action::Rows)
        }
    }
}

/// The candidate of the Fock `sector`: its precomputed table when one is
/// held and fits, the transition table when its bounds before any scan
/// fit, otherwise the transition table or the rows path by the counts of
/// a scan of the compiled terms, whichever the bounds of the table leave.
///
/// # Errors
/// Returns the errors of `count_columns`.
fn choose<'a>(
    space: &Space,
    expr: &'a Expr,
    sector: &Sector,
    limits: StorageBounds,
    table: bool,
) -> Result<Candidate<'a>, Error> {
    sector.check_space(space, "Action::on_block")?;
    let dim = sector.len();
    let fits = |bounds| table && StorageBounds::fits(bounds, limits.peak, limits.resident);
    let cached = expr.cached_transitions(space, sector, sector, 0.0);
    if let Some(cached) = cached {
        if fits(csr_bounds(cached.len(), dim, cached.len().min(dim))) {
            return Ok(Candidate::Cached(cached));
        }
    } else if fits(bounds_before_scan(expr, dim)) {
        let applications = dim * expr.terms().len();
        return Ok(Candidate::Table {
            inside: applications,
            outside: applications,
        });
    }
    let counted = count_columns(space, expr, sector, limits.peak, 0)?;
    if cached.is_none()
        && fits(bounds_from_counts(
            counted.counts.inside,
            counted.counts.outside,
            counted.counts.entries,
            dim,
            counted.preparation.terms,
        ))
    {
        Ok(Candidate::Table {
            inside: counted.counts.inside,
            outside: counted.counts.outside,
        })
    } else {
        Ok(Candidate::Rows(counted))
    }
}

/// The terms of `expr` compiled and their columns on the Fock states of
/// the `sector` counted, which runs the rule of `Expr::transitions` that
/// the terms map no column outside the sector once they are summed. The
/// `beside` bytes are held by the caller during the construction.
///
/// # Errors
/// Returns the errors of `compile`, the refusals of `Expr::transitions`
/// for a leak, and `Error::CapacityExceeded` when the compiled terms and
/// a workspace do not fit beside the `beside` bytes within the `peak`
/// bytes.
pub(super) fn count_columns(
    space: &Space,
    expr: &Expr,
    sector: &Sector,
    peak: usize,
    beside: usize,
) -> Result<Counted, Error> {
    let preparation = preparation_bytes(expr, peak)?;
    ensure(
        preparation
            .total
            .checked_add(beside)
            .ok_or_else(|| capacity_exceeded(usize::MAX, peak))?,
        peak,
    )?;
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(terms.len());
    let counts = column.count(sector, &terms)?;
    drop(column);
    Ok(Counted {
        terms,
        preparation,
        counts,
    })
}

/// Predict the full call's choice without allocating its table or adjoint.
pub(super) fn table_within(
    space: &Space,
    expr: &Expr,
    sector: &Sector,
    peak: usize,
    resident: usize,
) -> Result<bool, Error> {
    match choose(space, expr, sector, StorageBounds { peak, resident }, true) {
        Ok(Candidate::Rows(_)) | Err(Error::CapacityExceeded { .. }) => Ok(false),
        Ok(_) => Ok(true),
        Err(error) => Err(error),
    }
}

/// Convert a square table and check its Hermiticity when requested.
fn from_table(table: &TransitionTable, dim: usize, check: bool) -> Result<Action<'static>, Error> {
    #[cfg(test)]
    note(Stage::Conversion);
    let matrix = table.to_csr(dim, dim);
    if check {
        matrix.check_hermitian()?;
    }
    Ok(Action::from_csr(matrix))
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
    counted: Counted,
    held: Option<&[bool]>,
    check: bool,
    allowances: StorageBounds,
    beside: usize,
) -> Result<FockRows<'a>, Error> {
    let Counted {
        terms,
        preparation:
            Preparation {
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
    #[cfg(test)]
    note(Stage::Adjoint);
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

    use fir::complex::Complex;
    use fir::rng::Xorshift64;

    use crate::assembly::column::ColumnScan;
    use crate::blocks::BlockBasis;
    use crate::hilbert::{FactorId, Spin};
    use crate::operators::Elem;
    use crate::testing::Allocations;

    use crate::budget::DENSE_BUDGET;

    use crate::assembly::compile::compile;
    use crate::assembly::memory::{compiled_bytes, workspace_bytes};
    use crate::models::hubbard_chain;
    use crate::testing::{
        allocations, assert_vectors_close, dense_block, fock_blocks, forget_allocations, hubbard,
        mixed_with_boson, mixed_with_boson_operator, random, ring_current, sector_of_two,
    };

    /// The bounds of the table of the Hamiltonian on the two-particle
    /// sector of the 4-site chain: before any scan, and from the counts
    /// of a scan of the compiled terms; with the bytes of the compiled
    /// terms and of one workspace.
    struct Sizing {
        /// Bounds before any scan.
        early: StorageBounds,

        /// Bounds from the counts.
        counted: StorageBounds,

        /// Bytes of the compiled terms.
        terms: usize,

        /// Bytes of one workspace.
        workspace: usize,
    }

    /// The sizing of the Hamiltonian on the two-particle sector of the
    /// 4-site chain.
    fn sizing() -> Sizing {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let dim = sector.len();
        let terms = compile(&space, &h, 0.0).expect("compiled");
        let mut column = ColumnScan::new(h.terms().len());
        let counts = column.count(&sector, &terms).expect("counted");
        Sizing {
            early: bounds_before_scan(&h, dim).expect("bounds"),
            counted: bounds_from_counts(
                counts.inside,
                counts.outside,
                counts.entries,
                dim,
                compiled_bytes(&h).expect("bytes"),
            )
            .expect("bounds"),
            terms: compiled_bytes(&h).expect("bytes"),
            workspace: workspace_bytes(h.terms().len()).expect("bytes"),
        }
    }

    /// The allocations of a table built after a scan of the compiled
    /// terms: the terms compiled for the count and once more for the
    /// scan of the table.
    fn counted_table() -> Allocations {
        Allocations {
            conversions: 1,
            compilations: 2,
            workspaces: 1,
            adjoints: 0,
        }
    }

    /// The allocations started on this thread.
    fn allocated() -> Allocations {
        allocations()
    }

    /// Forget the allocations started so far.
    fn reset() {
        forget_allocations();
    }

    /// A non-finite coefficient, an operator outside the space and one
    /// on the wrong kind of factor are refused by both representations
    /// without a panic; the rows path refuses a vector of another length.
    #[test]
    fn invalid_expressions_are_refused_by_both_representations() {
        let (space, ids) = mixed_with_boson();
        let all = Sector::new(&space, &[]).expect("sector");
        for expr in [
            Expr::new(Complex::new(f64::NAN, 0.0), vec![Elem::Number(ids[0])]),
            Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(9))]),
            Expr::new(Complex::ONE, vec![Elem::Splus(ids[2])]),
        ] {
            for table in [true, false] {
                let err = build(&space, &expr, &all, true, DENSE_BUDGET, DENSE_BUDGET, table)
                    .expect_err("refused");
                assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
            }
        }
        let rows = build(
            &space,
            &mixed_with_boson_operator(&ids),
            &all,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(matches!(rows.apply(&[]), Err(Error::InvalidInput(_))));
    }

    /// An operator that leaves the sector is refused with the message of
    /// `Expr::transitions` by both representations; two leaks that cancel
    /// are not, and the rows path gives the zero vector.
    #[test]
    fn a_leak_is_refused_and_a_cancelled_one_is_not() {
        let (space, _) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let lifting = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        for table in [true, false] {
            let err = build(
                &space,
                &lifting,
                &sector,
                true,
                DENSE_BUDGET,
                DENSE_BUDGET,
                table,
            )
            .expect_err("a leak");
            assert!(
                matches!(
                    &err,
                    Error::InvalidInput(message)
                        if message.starts_with("Expr::transitions: a term maps column")
                ),
                "{err:?}"
            );
        }
        let cancelled = lifting.clone() + lifting.scale(Complex::from(-1.0));
        let x = random(sector.len(), &mut Xorshift64::new(0x2468));
        for table in [true, false] {
            let action = build(
                &space,
                &cancelled,
                &sector,
                true,
                DENSE_BUDGET,
                DENSE_BUDGET,
                table,
            )
            .expect("no leak");
            assert!(
                action
                    .apply(&x)
                    .expect("apply")
                    .iter()
                    .all(|z| *z == Complex::ZERO)
            );
        }
    }

    /// A cached table is borrowed and converted when its conversion fits
    /// both allowances, its product that of the table bit for bit. The
    /// compiled terms of a cached expression outweigh its sparse matrix
    /// many times: one byte short of the peak bound the rows path is
    /// refused before the compilation, one byte short of the resident
    /// bound before the adjoint, and the conversion is never started.
    /// Forced, the rows path of the cached expression is its table up to
    /// rounding.
    #[test]
    fn a_cached_table_is_converted_only_when_its_conversion_fits() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let dim = sector.len();
        let expr = Expr::from_dense_matrix(&space, &sector, &dense_block(&space, &h, &sector))
            .expect("cached");
        let cached = expr
            .cached_transitions(&space, &sector, &sector, 0.0)
            .expect("cached");
        let bounds = csr_bounds(cached.len(), dim, cached.len().min(dim)).expect("bounds");
        let matrix = cached.to_csr(dim, dim);
        let x = random(dim, &mut Xorshift64::new(0x1357));
        let expected = matrix.mat_vec(&x);
        let terms = compiled_bytes(&expr).expect("bytes");
        let workspace = workspace_bytes(expr.terms().len()).expect("bytes");

        reset();
        let action = build(
            &space,
            &expr,
            &sector,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            true,
        )
        .expect("table");
        assert!(matches!(action, Action::Table { .. }));
        assert_eq!(
            allocated(),
            Allocations {
                conversions: 1,
                ..Allocations::default()
            }
        );
        assert_eq!(action.apply(&x).expect("apply"), expected);

        reset();
        let err = build(
            &space,
            &expr,
            &sector,
            true,
            bounds.peak - 1,
            DENSE_BUDGET,
            true,
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: terms + workspace,
                limit: bounds.peak - 1
            }
        );
        assert_eq!(allocated(), Allocations::default());
        reset();
        let err = build(
            &space,
            &expr,
            &sector,
            true,
            DENSE_BUDGET,
            bounds.resident - 1,
            true,
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: terms,
                limit: bounds.resident - 1
            }
        );
        assert_eq!(
            allocated(),
            Allocations {
                compilations: 1,
                workspaces: 1,
                ..Allocations::default()
            }
        );

        let rows = build(
            &space,
            &expr,
            &sector,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(matches!(rows, Action::Rows(_)));
        assert_vectors_close(&rows.apply(&x).expect("apply"), &expected);
    }

    /// One byte short of either bound of the table before the scan, that
    /// candidate is skipped for the table built from the counts; one byte
    /// short of either bound of the counted table, nothing is converted
    /// and the rows path is taken.
    #[test]
    fn a_candidate_one_byte_short_is_skipped() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let sizing = sizing();
        for (peak, resident) in [
            (sizing.early.peak - 1, DENSE_BUDGET),
            (DENSE_BUDGET, sizing.early.resident - 1),
        ] {
            reset();
            let action = build(&space, &h, &sector, true, peak, resident, true).expect("table");
            assert!(matches!(action, Action::Table { .. }));
            assert_eq!(allocated(), counted_table());
        }
        for (peak, resident) in [
            (sizing.counted.peak - 1, DENSE_BUDGET),
            (DENSE_BUDGET, sizing.counted.resident - 1),
        ] {
            reset();
            let action = build(&space, &h, &sector, true, peak, resident, true).expect("rows");
            assert!(matches!(action, Action::Rows(_)));
            // the workspaces of the check are those the allowance left
            let allocated = allocated();
            assert_eq!(
                (
                    allocated.conversions,
                    allocated.compilations,
                    allocated.adjoints
                ),
                (0, 1, 1)
            );
            assert!(allocated.workspaces >= 2);
        }
    }

    /// The rows path needs the compiled terms and one workspace at its
    /// peak, then the compiled terms resident and twice their bytes at
    /// the peak while the adjoint is built, and for the Hermiticity check
    /// as many workspaces as fit, one at least: exactly enough is enough,
    /// one byte short is `CapacityExceeded` with the bound that failed,
    /// before the allocation of that stage.
    #[test]
    fn the_rows_path_is_admitted_stage_by_stage() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let sizing = sizing();
        let (terms, workspace) = (sizing.terms, sizing.workspace);
        let refused = |expr: &Expr,
                       peak: usize,
                       resident: usize,
                       check: bool,
                       requested: usize,
                       limit: usize| {
            reset();
            let err =
                build(&space, expr, &sector, check, peak, resident, false).expect_err("refused");
            assert_eq!(err, Error::CapacityExceeded { requested, limit });
        };
        let taken = |expr: &Expr, peak: usize, resident: usize, check: bool| {
            reset();
            let action = build(&space, expr, &sector, check, peak, resident, false).expect("rows");
            assert!(matches!(action, Action::Rows(_)));
            allocated()
        };

        // the compiled terms and the workspace of the count: nothing is
        // started one byte short
        taken(&h, terms + workspace, DENSE_BUDGET, false);
        refused(
            &h,
            terms + workspace - 1,
            DENSE_BUDGET,
            false,
            terms + workspace,
            terms + workspace - 1,
        );
        assert_eq!(allocated(), Allocations::default());

        // the compiled terms resident: no adjoint is started one byte short
        taken(&h, DENSE_BUDGET, terms, false);
        refused(&h, DENSE_BUDGET, terms - 1, false, terms, terms - 1);
        assert_eq!(
            allocated(),
            Allocations {
                compilations: 1,
                workspaces: 1,
                ..Allocations::default()
            }
        );

        // the adjoint beside the terms: a term of twelve operators, whose
        // compiled bytes exceed its workspace
        let long = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0)); 12]);
        let bytes = compiled_bytes(&long).expect("bytes");
        assert!(bytes > workspace_bytes(1).expect("bytes"));
        taken(&long, 2 * bytes, DENSE_BUDGET, false);
        refused(
            &long,
            2 * bytes - 1,
            DENSE_BUDGET,
            false,
            2 * bytes,
            2 * bytes - 1,
        );

        // the check: one workspace beside the terms at least, then as
        // many as fit
        taken(&h, terms + workspace, DENSE_BUDGET, true);
        refused(
            &h,
            terms + workspace - 1,
            DENSE_BUDGET,
            true,
            terms + workspace,
            terms + workspace - 1,
        );
        assert_eq!(
            taken(&h, terms + 2 * workspace - 1, DENSE_BUDGET, true).workspaces,
            2
        );
        #[cfg(feature = "parallel")]
        let expected_threads = fir::parallel::available_threads();
        #[cfg(not(feature = "parallel"))]
        let expected_threads = 1usize;
        let expected = 1 + expected_threads.min(2);
        assert_eq!(
            taken(&h, terms + 2 * workspace, DENSE_BUDGET, true).workspaces,
            expected
        );

        // a byte is never enough for a non-empty expression
        refused(&h, 1, DENSE_BUDGET, false, terms + workspace, 1);
        refused(&h, DENSE_BUDGET, 1, false, terms, 1);
    }

    /// With ample allowances the transition table is built before any
    /// scan: only the terms of its own scan are compiled, no workspace.
    #[test]
    fn the_table_is_built_before_any_scan_when_its_bounds_fit() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        reset();
        let action =
            build(&space, &h, &sector, true, DENSE_BUDGET, DENSE_BUDGET, true).expect("table");
        assert!(matches!(action, Action::Table { .. }));
        assert_eq!(
            allocated(),
            Allocations {
                conversions: 1,
                compilations: 1,
                ..Allocations::default()
            }
        );
    }

    /// When the bounds before the scan are too large but those of the
    /// counts fit, the table is built after a scan of the compiled terms:
    /// two compilations, one workspace, one conversion.
    #[test]
    fn the_table_is_built_from_the_counts_of_a_scan() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let sizing = sizing();
        assert!(sizing.counted.peak < sizing.early.peak);
        assert!(sizing.counted.resident < sizing.early.resident);
        reset();
        let action = build(
            &space,
            &h,
            &sector,
            true,
            sizing.counted.peak,
            sizing.counted.resident,
            true,
        )
        .expect("table");
        assert!(matches!(action, Action::Table { .. }));
        assert_eq!(allocated(), counted_table());
    }

    /// `Action::table_within` is the decision of `build`: for the
    /// Hamiltonian of the 4-site chain, its number operator, a current
    /// of imaginary matrix elements and the Hamiltonian kept as a dense
    /// matrix with its table computed already, on every particle-number
    /// sector, under peak allowances from nothing to the dense budget
    /// and four resident allowances, the answer of `table_within` is
    /// whether `build` keeps the transition table under the same
    /// allowances; a construction refused for want of room keeps none.
    #[test]
    fn table_within_is_the_decision_of_build() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        let current = ring_current(&model, 4, Spin::Up);
        let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let peaks = [
            0usize,
            1,
            16,
            64,
            256,
            1024,
            4096,
            16384,
            65536,
            262_144,
            1 << 20,
            1 << 22,
            1 << 24,
            DENSE_BUDGET,
        ];
        let residents = [0usize, 1024, 1 << 20, DENSE_BUDGET];
        let (mut kept, mut refused) = (0usize, 0usize);
        for (n, basis) in fock_blocks(&space).into_iter().enumerate() {
            let BlockBasis::Fock(sector) = &basis else {
                continue;
            };
            let dense = h.assemble(&space, sector, sector, 0.0).expect("dense");
            let cached = Expr::from_dense_matrix(&space, sector, &dense).expect("cached");
            for expr in [&h, &number, &current, &cached] {
                for peak in peaks {
                    for resident in residents {
                        let within = Action::table_within(&space, expr, sector, peak, resident)
                            .expect("within");
                        let built = match build(&space, expr, sector, true, peak, resident, true) {
                            Ok(action) => {
                                kept += usize::from(matches!(action, Action::Table { .. }));
                                matches!(action, Action::Table { .. })
                            }
                            Err(Error::CapacityExceeded { .. }) => {
                                refused += 1;
                                false
                            }
                            other => panic!("{other:?}"),
                        };
                        assert_eq!(
                            within, built,
                            "the sector {n}, the peak {peak}, the resident {resident}"
                        );
                    }
                }
            }
        }
        assert!(kept > 0 && refused > 0, "{kept} kept, {refused} refused");
    }
}
