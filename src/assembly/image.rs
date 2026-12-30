//
// Project : RustED (风荷)
// File    : src/assembly/image.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the image of the columns of an operator in Fock coordinates,
//           its projection into the blocks and the coverage of the image
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::assembly::compensated::CompensatedSum;
use crate::assembly::compile::CompiledTerm;
use crate::blocks::{BlockBasis, BlockEntries};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::{Expr, TransitionTable};

use crate::assembly::compile::{chain, compile};
use crate::assembly::memory::compiled_bytes;
use crate::budget::{ensure, uncountable};

/// Maximum residual relative to one plus the largest image element.
pub(crate) const MAX_IMAGE_RESIDUAL: f64 = 1e-10;

/// A column of `O T_source` and the part reconstructed by the target
/// blocks. Use physical states as keys: the parents need not be the same,
/// and the operator can reach states outside all of them.
#[derive(Default)]
pub(crate) struct OperatorImage {
    /// The image, by Fock state: the values met for a state summed with
    /// their rounding compensated.
    values: BTreeMap<State, CompensatedSum>,

    /// The part of the image reconstructed by the projection of the last
    /// coverage test, `T T^dag image`, by Fock state.
    back: BTreeMap<State, Complex>,
}

impl OperatorImage {
    /// Take the `value` of the image at `state`: summed into the values
    /// met for the state so far, with the rounding compensated. A zero
    /// value changes nothing.
    pub(crate) fn add(&mut self, state: State, value: Complex) {
        if value != Complex::ZERO {
            self.values.entry(state).or_default().add(value);
        }
    }

    /// The image of the column `column` of the source block `source`
    /// under the transition `table`, whose columns are numbered on the
    /// sector `start` and whose rows on the states `onto`: for every
    /// Fock state of the column with its coefficient, the entries of the
    /// table in that column, their values times the coefficient, at the
    /// target states.
    pub(crate) fn from_table(
        source: &BlockEntries<'_>,
        column: usize,
        table: &TransitionTable,
        start: &Sector,
        onto: &[State],
    ) -> Self {
        let mut image = Self::default();
        let entries = table.entries();
        source.column(column, |state, z| {
            if let Some(col) = start.position(state) {
                let first = entries.partition_point(|entry| entry.col < col);
                for entry in entries[first..].iter().take_while(|entry| entry.col == col) {
                    image.add(onto[entry.row], entry.value * z);
                }
            }
        });
        image
    }

    /// The state of the largest element of the image, `None` when the
    /// image vanishes: a parent sector missing this state cannot hold
    /// the image.
    pub(super) fn dominant(&self) -> Option<State> {
        self.values
            .iter()
            .filter(|(_, sum)| sum.value() != Complex::ZERO)
            .max_by(|(_, a), (_, b)| a.value().abs().total_cmp(&b.value().abs()))
            .map(|(&state, _)| state)
    }

    /// The coefficients of the image in the block `target`, by column of
    /// the block: for every state of the image, the conjugate of the
    /// coefficient the column gives the state times the value of the
    /// image there, summed as `T^dag image` sums them. The coefficients
    /// that vanish are dropped.
    pub(crate) fn restrict(&self, target: &BlockEntries<'_>) -> BTreeMap<usize, Complex> {
        let mut part = BTreeMap::new();
        for (&state, sum) in &self.values {
            let value = sum.value();
            if value != Complex::ZERO {
                target.row(state, |i, z| {
                    *part.entry(i).or_insert(Complex::ZERO) += z.conj() * value
                });
            }
        }
        part.retain(|_, value| *value != Complex::ZERO);
        part
    }

    /// The coefficients of the image in the block `target`, as `restrict`
    /// gives them, and the part reconstructed so far, `T T^dag image`,
    /// accumulated by Fock state from the columns of the block.
    /// Consecutive projections test their combined coverage, not each one
    /// separately.
    pub(crate) fn project(&mut self, target: &BlockEntries<'_>) -> BTreeMap<usize, Complex> {
        let part = self.restrict(target);
        for (&i, &value) in &part {
            target.column(i, |state, z| {
                *self.back.entry(state).or_insert(Complex::ZERO) += z * value
            });
        }
        part
    }

    /// Whether the columns of the block `target` cover the image on their
    /// own, independently of earlier candidates: the part reconstructed
    /// so far is dropped, the image is projected into the block, and the
    /// coefficients of the image in the block are returned when the
    /// residual of the projection lies within `MAX_IMAGE_RESIDUAL` and
    /// the coefficients keep all but the `loss` fraction of the weight of
    /// the image; `None` otherwise.
    pub(super) fn covered_by(
        &mut self,
        target: &BlockEntries<'_>,
        loss: f64,
    ) -> Option<BTreeMap<usize, Complex>> {
        self.back.clear();
        let part = self.project(target);
        (self.residual() <= MAX_IMAGE_RESIDUAL && self.retained(&part, loss)).then_some(part)
    }

    /// The infinity norm of the uncovered part of the image, `(1 - T T^dag)
    /// image` on the Fock coordinates of the image and the states the
    /// projection lifted the image to, over one plus the largest element
    /// of the image. A component introduced by the lifting that was
    /// absent from the image counts as uncovered.
    pub(crate) fn residual(&self) -> f64 {
        let original = self.values.iter().map(|(state, sum)| {
            (
                sum.value(),
                self.back.get(state).copied().unwrap_or(Complex::ZERO),
            )
        });
        let extra = self
            .back
            .iter()
            .filter(|(state, _)| !self.values.contains_key(state))
            .map(|(_, &z)| (Complex::ZERO, z));
        relative_residual(original.chain(extra))
    }

    /// Whether a state of the image is reconstructed as nothing by the
    /// projection of the last coverage test. Even a truncated matrix
    /// element must not silently lose an entire destination state just
    /// because a different component was retained.
    pub(crate) fn missing_support(&self) -> bool {
        self.values.iter().any(|(state, sum)| {
            sum.value() != Complex::ZERO && self.back.get(state).is_none_or(|z| *z == Complex::ZERO)
        })
    }

    /// Whether the coefficients `part` of the image in a block keep all
    /// but the `loss` fraction of the weight of the image, the weights
    /// compared after scaling to the largest element: the squares of
    /// very large or very small coefficients are never formed. In
    /// particular a tiny nonzero image cannot select an unrelated block
    /// merely by passing an absolute tolerance.
    fn retained(&self, part: &BTreeMap<usize, Complex>, loss: f64) -> bool {
        let largest = self
            .values
            .values()
            .map(|v| v.value().abs())
            .fold(0.0_f64, f64::max);
        let weight = |z: Complex| (z.abs() / largest).powi(2);
        let whole: f64 = self.values.values().map(|v| weight(v.value())).sum();
        let kept: f64 = part.values().copied().map(weight).sum();
        kept >= (1.0 - loss) * whole
    }
}

/// The images of the columns of a Fock block: its columns, the compiled
/// terms the images come from or the precomputed table they are read
/// from, and the scratch held beside them against the peak.
pub(super) struct ImageSource<'a> {
    /// The sector of the source block, the rows of its columns.
    pub(super) sector: &'a Sector,

    /// The columns of the source block.
    pub(super) start: BlockEntries<'a>,

    /// The compiled terms, none when a precomputed table is read.
    terms: Vec<CompiledTerm>,

    /// The precomputed table of the expression towards a block, and the
    /// sector of that block.
    cached: Option<(&'a TransitionTable, &'a Sector)>,

    /// Bytes of the compiled terms and of the columns built for the
    /// target blocks, held beside the columns of the source.
    pub(super) scratch: usize,

    /// Bytes the construction may allocate at its peak.
    peak: usize,
}

impl<'a> ImageSource<'a> {
    /// The images of the columns of the Fock `basis` under `expr`: from
    /// the compiled terms when the expression holds no precomputed table
    /// towards any of the `blocks`, from the first such table otherwise.
    ///
    /// # Errors
    /// Returns the errors of `compile` and `Error::CapacityExceeded` when
    /// the terms or the columns do not fit the `peak` bytes.
    pub(super) fn new(
        space: &Space,
        expr: &'a Expr,
        blocks: &'a [BlockBasis],
        basis: &'a BlockBasis,
        peak: usize,
    ) -> Result<Self, Error> {
        let cached = blocks.iter().find_map(|block| {
            expr.cached_transitions(space, basis.sector(), block.sector())
                .map(|table| (table, block.sector()))
        });
        let (terms, mut scratch) = if cached.is_none() {
            let bytes = compiled_bytes(expr).ok_or_else(|| uncountable(peak))?;
            ensure(bytes, peak)?;
            (compile(space, expr, 0.0)?, bytes)
        } else {
            (Vec::new(), 0)
        };
        scratch = scratch
            .checked_add(BlockEntries::estimate(basis).ok_or_else(|| uncountable(peak))?)
            .ok_or_else(|| uncountable(peak))?;
        ensure(scratch, peak)?;
        Ok(Self {
            sector: basis.sector(),
            start: BlockEntries::new(basis)?,
            terms,
            cached,
            scratch,
            peak,
        })
    }

    /// The image of the column `col` of the source block: from the
    /// precomputed table towards the block it belongs to, or from the
    /// compiled terms applied to the states of the column.
    pub(super) fn image(&self, col: usize) -> OperatorImage {
        if let Some((table, onto)) = self.cached {
            return OperatorImage::from_table(&self.start, col, table, self.sector, onto.states());
        }
        let mut image = OperatorImage::default();
        self.start.column(col, |state, z| {
            for term in &self.terms {
                if let Some((dest, amplitude)) = chain(&term.steps, state) {
                    image.add(dest, term.coef * Complex::from(amplitude) * z);
                }
            }
        });
        image
    }

    /// The columns of the `block`, held beside those of the source within
    /// the peak.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when they do not fit.
    pub(super) fn columns(&mut self, block: &'a BlockBasis) -> Result<BlockEntries<'a>, Error> {
        self.scratch = self
            .scratch
            .checked_add(BlockEntries::estimate(block).ok_or_else(|| uncountable(self.peak))?)
            .ok_or_else(|| uncountable(self.peak))?;
        ensure(self.scratch, self.peak)?;
        BlockEntries::new(block)
    }
}

/// Infinity norm of `(1 - sum T T^dag) image` on the original Fock
/// coordinates, scaled identically for dense and sparse columns.
pub(crate) fn relative_residual(entries: impl Iterator<Item = (Complex, Complex)>) -> f64 {
    let mut largest = 0.0_f64;
    let mut residual = 0.0_f64;
    for (image, back) in entries {
        let missing = image - back;
        if !image.is_finite() || !missing.is_finite() {
            return f64::INFINITY;
        }
        largest = largest.max(image.abs());
        residual = residual.max(missing.abs());
    }
    residual / (1.0 + largest)
}
