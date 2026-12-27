//
// Project : RustED (风荷)
// File    : src/assembly/hermiticity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hermiticity of an operator on a Fock sector checked by
//           streaming its columns, and the count of their applications
//

use std::ops::Range;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::map_items;

use crate::assembly::Entry;
use crate::assembly::compile::Compiled;
use crate::assembly::plan::{Counts, Outside, Stage};
use crate::error::Error;
use crate::hilbert::Sector;

use crate::assembly::HERMITICITY_TOLERANCE;

use crate::assembly::carried;
use crate::assembly::compile::chain;
use crate::assembly::plan::{exceeded, note, threads};
use crate::budget::ensure;

/// The buffers of the scan of one column: the applications landing
/// inside and outside of the sector, and their merged forms.
pub(super) struct Column {
    /// The applications landing inside, in the order of the terms.
    entries: Vec<Entry>,

    /// The applications landing outside, in the order of the terms.
    outside: Vec<Outside>,

    /// The applications inside merged by row, the zeros dropped.
    merged: Vec<Entry>,

    /// The applications outside merged by target state.
    leaks: Vec<Outside>,
}

impl Column {
    /// The buffers of the scan of a column by `terms` terms: one
    /// application of each kind per term at most, and their merged
    /// forms.
    pub(super) fn new(terms: usize) -> Column {
        note(Stage::Workspace);
        Column {
            entries: Vec::with_capacity(terms),
            outside: Vec::with_capacity(terms),
            merged: Vec::with_capacity(terms),
            leaks: Vec::with_capacity(terms),
        }
    }

    /// Scan the column `col` with the compiled `terms`: the applications
    /// landing inside and outside, as `Expr::scan` applies them.
    fn scan(&mut self, sector: &Sector, terms: &[Compiled], col: usize) {
        self.entries.clear();
        self.outside.clear();
        let state = sector.state(col);
        for term in terms {
            let Some((target, amplitude)) = chain(&term.steps, state) else {
                continue;
            };
            let value = term.coef * Complex::from(amplitude);
            // a term that leaves the state unchanged lands on the column
            // itself, without a lookup
            let row = if target == state {
                Some(col)
            } else {
                sector.position(target)
            };
            match row {
                Some(row) => self.entries.push(Entry { row, col, value }),
                None => self.outside.push((col, target, value)),
            }
        }
    }

    /// Merge the applications of the scanned column: the entries of
    /// equal rows summed in the order of the scan and the zeros dropped,
    /// as the transition table merges them; the applications outside
    /// summed per target state, as `Expr::transitions` sums them before
    /// it refuses a leak.
    fn merge(&mut self) {
        self.entries.sort_by_key(|entry| entry.row);
        self.merged.clear();
        for entry in self.entries.iter().copied() {
            match self.merged.last_mut() {
                Some(last) if last.row == entry.row => last.value += entry.value,
                _ => self.merged.push(entry),
            }
        }
        self.merged.retain(|entry| entry.value != Complex::ZERO);
        self.outside.sort_by_key(|&(_, target, _)| target);
        self.leaks.clear();
        let mut first = 0;
        while first < self.outside.len() {
            let (col, target) = (self.outside[first].0, self.outside[first].1);
            let last = first + self.outside[first..].partition_point(|e| e.1 == target);
            let sum = carried(self.outside[first..last].iter().map(|e| e.2));
            self.leaks.push((col, target, sum));
            first = last;
        }
    }
}

/// The Hermiticity test of a range of columns: the worst violation and
/// the squares of the merged entries.
struct Violation {
    /// Largest `|H_rc - conj(H_cr)|` met.
    worst: f64,

    /// The merged entries, for the Frobenius norm.
    squares: Squares,
}

/// The Frobenius norm of values met one by one: their largest magnitude
/// and the sum of the squared magnitudes over its square, scaled afresh
/// when a larger magnitude comes, as `norm_scale` scales them.
#[derive(Clone, Copy, Debug, Default)]
struct Squares {
    /// Largest magnitude met.
    scale: f64,

    /// Sum of the squared magnitudes over the square of `scale`.
    total: f64,
}

impl Squares {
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
    fn merge(&mut self, other: Squares) {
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
    terms: &[Compiled],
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
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))
    };
    // as many fixed ranges of columns as workspaces fit, one at least
    let slots = peak_allowance.saturating_sub(together(terms_bytes)?) / workspace.max(1);
    ensure(
        together(
            terms_bytes
                .checked_add(workspace)
                .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?,
        )?,
        peak_allowance,
    )?;
    let parts = threads().min(slots);
    let ranges: Vec<Range<usize>> = (0..parts)
        .map(|k| k * dim / parts..(k + 1) * dim / parts)
        .collect();
    let mut columns: Vec<Column> = (0..parts).map(|_| Column::new(terms.len())).collect();
    #[cfg(feature = "parallel")]
    let found: Vec<Violation> = map_items(
        threads(),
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
    let mut squares = Squares::default();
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

/// Scan the columns of the `sector` with the compiled `terms`, column by
/// column in `workspace`, and count the applications and the merged
/// entries.
///
/// # Errors
/// Returns the error of `Expr::transitions` for a column the terms map
/// outside the sector once they are summed.
pub(super) fn count(
    sector: &Sector,
    terms: &[Compiled],
    workspace: &mut Column,
) -> Result<Counts, Error> {
    let mut counts = Counts::default();
    for col in 0..sector.len() {
        workspace.scan(sector, terms, col);
        workspace.merge();
        counts.inside += workspace.entries.len();
        counts.outside += workspace.outside.len();
        counts.entries += workspace.merged.len();
        if let Some((col, _, _)) = workspace
            .leaks
            .iter()
            .find(|(_, _, sum)| *sum != Complex::ZERO)
        {
            return Err(Error::InvalidInput(format!(
                "Expr::transitions: a term maps column {col} outside the target sector"
            )));
        }
    }
    Ok(counts)
}

/// The Hermiticity test of the columns of `range`, scanned in
/// `workspace`: the merged entries `H_rc` of every column against
/// `conj(H_cr)`, the terms applied to the state of the row and summed on
/// the state of the column, as the transition table of the block would
/// hold both. With `held`, the columns and the rows it does not mark are
/// left out: the block of a structured projection.
fn worst_in(
    sector: &Sector,
    terms: &[Compiled],
    range: Range<usize>,
    workspace: &mut Column,
    held: Option<&[bool]>,
) -> Violation {
    let mut worst = 0.0f64;
    let mut squares = Squares::default();
    for col in range {
        if held.is_some_and(|held| !held[col]) {
            continue;
        }
        workspace.scan(sector, terms, col);
        workspace.merge();
        let column = sector.state(col);
        for entry in &workspace.merged {
            if held.is_some_and(|held| !held[entry.row]) {
                continue;
            }
            let row = sector.state(entry.row);
            let mut mirror = Complex::ZERO;
            for term in terms {
                if let Some((target, amplitude)) = chain(&term.steps, row)
                    && target == column
                {
                    mirror += term.coef * Complex::from(amplitude);
                }
            }
            worst = worst.max((entry.value - mirror.conj()).abs());
            squares.add(&entry.value);
        }
    }
    Violation { worst, squares }
}
