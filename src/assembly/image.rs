//
// Project : RustED (风荷)
// File    : src/assembly/image.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : projection and coverage of a single operator image in Fock coordinates
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::assembly::carried::Carried;
use crate::blocks::BlockEntries;
use crate::hilbert::{Sector, State};
use crate::operators::TransitionTable;

/// Maximum residual relative to one plus the largest image element.
pub(crate) const MAX_IMAGE_RESIDUAL: f64 = 1e-10;

/// A column of `O T_source` and the part reconstructed by the target
/// blocks. Use physical states as keys: the parents need not be the same,
/// and the operator can reach states outside all of them.
#[derive(Default)]
pub(crate) struct OperatorImage {
    values: BTreeMap<State, Carried>,
    back: BTreeMap<State, Complex>,
}

impl OperatorImage {
    pub(crate) fn add(&mut self, state: State, value: Complex) {
        if value != Complex::ZERO {
            self.values.entry(state).or_default().add(value);
        }
    }

    /// Apply a table numbered on `start` and `onto` to one source column.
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

    /// A parent missing the largest component cannot hold this image.
    pub(super) fn dominant(&self) -> Option<State> {
        self.values
            .iter()
            .filter(|(_, sum)| sum.value() != Complex::ZERO)
            .max_by(|(_, a), (_, b)| a.value().abs().total_cmp(&b.value().abs()))
            .map(|(&state, _)| state)
    }

    /// Nonzero coefficients of the image in the target block.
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

    /// Accumulate `T T^dag image`. Consecutive projections test their
    /// combined coverage, not each one separately.
    pub(crate) fn project(&mut self, target: &BlockEntries<'_>) -> BTreeMap<usize, Complex> {
        let part = self.restrict(target);
        for (&i, &value) in &part {
            target.column(i, |state, z| {
                *self.back.entry(state).or_insert(Complex::ZERO) += z * value
            });
        }
        part
    }

    /// Test one candidate alone, independently of earlier candidates.
    pub(super) fn covered_by(
        &mut self,
        target: &BlockEntries<'_>,
        loss: f64,
    ) -> Option<BTreeMap<usize, Complex>> {
        self.back.clear();
        let part = self.project(target);
        (self.residual() <= MAX_IMAGE_RESIDUAL && self.retained(&part, loss)).then_some(part)
    }

    /// The infinity norm of the uncovered part, including components
    /// introduced by lifting which were absent from the original image.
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

    /// Even a truncated matrix element must not silently lose an entire
    /// destination state just because a different component was retained.
    pub(crate) fn missing_support(&self) -> bool {
        self.values.iter().any(|(state, sum)| {
            sum.value() != Complex::ZERO && self.back.get(state).is_none_or(|z| *z == Complex::ZERO)
        })
    }

    /// Compare weights after scaling to avoid squaring very large or
    /// very small coefficients. In particular a tiny nonzero image cannot
    /// select an unrelated block merely by passing an absolute tolerance.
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
