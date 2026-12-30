//
// Project : RustED (风荷)
// File    : src/blocks/entries.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the nonzero entries of the transform of a block, visited by
//           column and by Fock state
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::blocks::{BlockBasis, ProjectionRepr, Transform};
use crate::error::Error;
use crate::hilbert::{Sector, State};

use crate::blocks::orbit_coefficient;

/// Nonzero entries of the transform, accessible by column or by Fock
/// state without constructing the dense form of a symmetry projection.
/// Only an involution needs a separate list of column representatives.
pub(crate) struct BlockEntries<'a> {
    sector: &'a Sector,
    transform: Transform<'a>,
    representatives: Vec<usize>,
}

impl<'a> BlockEntries<'a> {
    /// The bytes the entries add to the block, an estimate that builds
    /// nothing and is `None` when they do not fit a `usize`: the lookup
    /// tables, and for an involution the reverse column index.
    pub(crate) fn estimate(block: &BlockBasis) -> Option<usize> {
        let BlockBasis::Projected(projection) = block else {
            return Some(0);
        };
        let lookups = projection.lookup_estimate()?;
        if matches!(projection.kind(), ProjectionRepr::Images(_)) {
            lookups.checked_add(block.len().checked_mul(size_of::<usize>())?)
        } else {
            Some(lookups)
        }
    }

    pub(crate) fn new(block: &'a BlockBasis) -> Result<Self, Error> {
        let transform = block.view()?;
        let representatives = match &transform {
            Transform::Images(basis) => {
                let mut representatives = Vec::with_capacity(basis.dimension());
                representatives.extend((0..basis.image.len()).filter(|&s| basis.represents(s)));
                representatives
            }
            _ => Vec::new(),
        };
        Ok(Self {
            sector: block.sector(),
            transform,
            representatives,
        })
    }

    /// Visit the support of a basis vector, in the order of the transform.
    pub(crate) fn column(&self, col: usize, mut visit: impl FnMut(State, Complex)) {
        let mut emit = |row, z| visit(self.sector.state(row), z);
        match &self.transform {
            Transform::Fock(_) => emit(col, Complex::ONE),
            Transform::Dense(matrix) => {
                for row in 0..matrix.nrows() {
                    let z = matrix.get(row, col);
                    if z != Complex::ZERO {
                        emit(row, z);
                    }
                }
            }
            Transform::Orbits(basis, rows) => {
                let tables = basis.tables(*rows);
                for &row in &tables.members[col] {
                    emit(row as usize, orbit_coefficient(basis, tables, row as usize));
                }
            }
            Transform::Orbits2(basis, rows) => {
                let tables = basis.tables(*rows);
                for &row in &tables.members[col] {
                    emit(row as usize, tables.coefficient[row as usize]);
                }
            }
            Transform::Images(basis) => {
                let row = self.representatives[col];
                emit(row, basis.coefficient(row));
                let image = basis.image[row];
                if image != row {
                    emit(image, basis.coefficient(image));
                }
            }
        }
    }

    /// A Fock state belongs to at most one column of a structured block.
    pub(crate) fn row(&self, state: State, mut visit: impl FnMut(usize, Complex)) {
        let Some(row) = self.sector.position(state) else {
            return;
        };
        match &self.transform {
            Transform::Fock(_) => visit(row, Complex::ONE),
            Transform::Dense(matrix) => {
                for col in 0..matrix.ncols() {
                    let z = matrix.get(row, col);
                    if z != Complex::ZERO {
                        visit(col, z);
                    }
                }
            }
            Transform::Orbits(basis, rows) => {
                let tables = basis.tables(*rows);
                let col = tables.orbit_of[row];
                if col != u32::MAX {
                    visit(col as usize, orbit_coefficient(basis, tables, row));
                }
            }
            Transform::Orbits2(basis, rows) => {
                let tables = basis.tables(*rows);
                let col = tables.orbit_of[row];
                if col != u32::MAX {
                    visit(col as usize, tables.coefficient[row]);
                }
            }
            Transform::Images(basis) => {
                let col = basis.column_of()[row];
                if col != u32::MAX {
                    visit(col as usize, basis.coefficient(row));
                }
            }
        }
    }
}
