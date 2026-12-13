//
// Project : RustED (风荷)
// File    : src/ops/action.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the action of an operator on the vectors of a Fock block
//

use std::f64::consts::TAU;
use std::fmt;
use std::mem::size_of;
use std::ops::Range;
use std::sync::OnceLock;

#[cfg(test)]
use std::cell::Cell;

use fir::complex::Complex;
#[cfg(feature = "parallel")]
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
};
#[cfg(feature = "parallel")]
use rayon::slice::ParallelSliceMut;

use crate::basis::{Sector, Space, State};
use crate::blocks::{BlockBasis, Kind};
use crate::dense::Matrix;
use crate::error::Error;
use crate::iterative::Csr;

use crate::blocks::{ImageBasis, Orbit2Basis, OrbitBasis, OrbitTables};
use crate::ops::step::Step;
use crate::ops::{Compiled, Entry, Expr, TransitionTable};

use crate::budget::DENSE_BUDGET;
use crate::ops::HERMITICITY_TOLERANCE;

use crate::budget::ensure;
use crate::ops::carried;
use crate::ops::compile;
use crate::ops::step::adjoint_of;

/// Rows of one task of the product: the rows are handed to the threads
/// in slices of this many, the sum of a row is never split.
const ROWS: usize = 4096;

/// Smallest block whose product is shared among the threads.
pub(crate) const PARALLEL_ROWS: usize = 1 << 16;

/// Bytes the lookup tables of a momentum block take per state of the
/// sector: the position of a member, the orbit, the rotation and the
/// sign.
const ORBIT_BYTES: usize = 3 * size_of::<u32>() + size_of::<i8>();

/// Smallest number of columns a range of a restriction through a dense
/// transform takes: fewer ranges than threads when the block is narrow.
#[cfg(feature = "parallel")]
const RESTRICT_COLUMNS: usize = 64;

/// An application of a term landing outside the sector: its column, the
/// target state and its value.
type Outside = (usize, State, Complex);

/// An allocation the tests of the admission tell apart.
#[derive(Clone, Copy)]
enum Stage {
    /// The conversion of a transition table into a sparse matrix.
    Conversion,

    /// The compilation of the expression.
    Compilation,

    /// The buffers of the scan of a column.
    Workspace,

    /// The adjoint of the compiled terms.
    Adjoint,
}

/// The action of an operator on the vectors of a block: the product of
/// the block with a vector and the dimension of the block. A Fock block
/// is applied through its transition table, as a sparse matrix or row
/// by row from the states of the sector, whatever the allowances hold.
/// A block projected by the orbits of a translation, of two
/// translations or by the images of an involution is applied as its
/// compression `T^dag O T`: the vector
/// is lifted to the states of the sector, the operator is applied to it
/// row by row there, and the image is restricted to the block; nothing
/// dense is generated.
///
/// The representations are the same operator up to rounding only: the
/// sparse matrix sums the entries of a row in the order of their
/// columns, the rows path the terms in the order of the expression. The
/// product of the sparse matrix is that of the transition table bit for
/// bit; the product of the rows path differs from it by the rounding of
/// the summation, the compression from the products with the dense
/// transform by the rounding of its passes.
pub(crate) enum Action<'a> {
    /// The sparse matrix of the block, from its transition table, with
    /// its diagonal formed on the first call.
    Table {
        /// The sparse matrix.
        matrix: Csr,

        /// The diagonal of the matrix, formed on the first call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// The block applied row by row.
    Rows(FockRows<'a>),

    /// A momentum block of a Fock sector: the orbits the momentum
    /// holds, the operator compressed into them.
    Orbits {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The orbits held, borrowed from the block.
        basis: &'a OrbitBasis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A momentum block of a Fock sector under two translations: the
    /// orbits their momentum holds, the operator compressed into them.
    Orbits2 {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The orbits held, borrowed from the block.
        basis: &'a Orbit2Basis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A parity block of a Fock sector: the images of the involution,
    /// the operator compressed into its eigenspace.
    Images {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The images and their phases, borrowed from the block.
        basis: &'a ImageBasis,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },

    /// A block projected by a transform kept in its dense form: the
    /// operator compressed into the block through that transform.
    Transformed {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The transform, borrowed from the block.
        transform: &'a Matrix,

        /// The diagonal of the compressed operator, formed on the first
        /// call.
        diagonal: OnceLock<Vec<f64>>,
    },
}

impl<'a> Action<'a> {
    /// The Hermitian operator `expr` on the Fock `sector` of `space` at
    /// the time `0.0`, checked to be Hermitian, through the candidates of
    /// `build` under the default allowances: for the tests of the Fock
    /// paths, the entries of the spectrum go through `Action::on_block`.
    ///
    /// # Errors
    /// Returns the errors of `build`.
    #[cfg(test)]
    pub(crate) fn hermitian(
        space: &Space,
        expr: &Expr,
        sector: &'a Sector,
    ) -> Result<Action<'a>, Error> {
        build(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, true)
    }

    /// The operator `expr` on the Fock `sector` of `space` at the time
    /// `0.0`, Hermitian or not, taken as `Action::hermitian` takes a
    /// Hermitian one; for the tests.
    ///
    /// # Errors
    /// Returns the errors of `build`.
    #[cfg(test)]
    pub(crate) fn general(
        space: &Space,
        expr: &Expr,
        sector: &'a Sector,
    ) -> Result<Action<'a>, Error> {
        build(space, expr, sector, false, DENSE_BUDGET, DENSE_BUDGET, true)
    }

    /// `Action::hermitian` within the `peak_allowance` bytes the
    /// construction may allocate at its peak and the `resident_allowance`
    /// bytes the representation may hold once built; for the tests of
    /// the admission of the Fock paths.
    ///
    /// # Errors
    /// Returns the errors of `build`.
    #[cfg(test)]
    pub(crate) fn within(
        space: &Space,
        expr: &Expr,
        sector: &'a Sector,
        check: bool,
        peak_allowance: usize,
        resident_allowance: usize,
        table: bool,
    ) -> Result<Action<'a>, Error> {
        build(
            space,
            expr,
            sector,
            check,
            peak_allowance,
            resident_allowance,
            table,
        )
    }

    /// Whether `build` keeps the transition table of the operator `expr`
    /// on the Fock `sector` within the `peak_allowance` bytes the
    /// construction may allocate at its peak and the `resident_allowance`
    /// bytes the representation may hold once built: the decision of
    /// `build` between its candidates, made without building anything. A
    /// table the expression keeps already is judged first, then the
    /// bounds known before any scan, then those of the counts, which
    /// cost the scan of the columns the rows path makes.
    ///
    /// # Errors
    /// Returns the errors of `compile` and of `count` when the counts
    /// are needed.
    pub(crate) fn table_under(
        space: &Space,
        expr: &Expr,
        sector: &Sector,
        peak_allowance: usize,
        resident_allowance: usize,
    ) -> Result<bool, Error> {
        let dim = sector.len();
        if let Some(cached) = expr.cached_transitions(space, sector, sector, 0.0) {
            let longest = cached.len().min(dim);
            return Ok(csr_bounds(cached.len(), dim, longest)
                .is_some_and(|bounds| bounds.within(peak_allowance, resident_allowance)));
        }
        if let Some(bounds) = scan_bounds(dim, expr.terms.len())
            && bounds.within(peak_allowance, resident_allowance)
        {
            return Ok(true);
        }
        // the compiled terms and one workspace of the columns go before
        // the counts: without room for them the rows path is refused and
        // no table kept
        let terms_bytes =
            compiled_bytes(expr).ok_or_else(|| exceeded(usize::MAX, peak_allowance))?;
        let workspace = workspace_bytes(expr.terms.len())
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?;
        if terms_bytes
            .checked_add(workspace)
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?
            > peak_allowance
        {
            return Ok(false);
        }
        let terms = compile(space, expr, 0.0)?;
        let mut column = Column::new(expr.terms.len());
        let counts = count(sector, &terms, &mut column)?;
        Ok(
            table_bounds(counts.inside, counts.outside, counts.entries, dim)
                .is_some_and(|bounds| bounds.within(peak_allowance, resident_allowance)),
        )
    }

    /// The action through the sparse matrix of the dense `matrix`: the
    /// transition-table representation of a block assembled by
    /// `Expr::assemble_projected`, for the tests of the spectrum.
    ///
    /// # Errors
    /// Returns the errors of `Csr::from_entries`.
    #[cfg(test)]
    pub(crate) fn of_matrix(matrix: &Matrix) -> Result<Action<'static>, Error> {
        let (rows, cols) = (matrix.nrows(), matrix.ncols());
        let entries: Vec<(usize, usize, Complex)> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c, matrix.get(r, c))))
            .filter(|(_, _, value)| *value != Complex::ZERO)
            .collect();
        Ok(Action::Table {
            matrix: Csr::from_entries(rows, cols, entries)?,
            diagonal: OnceLock::new(),
        })
    }

    /// Memory the representation holds, in bytes, by the capacity of its
    /// allocations: the sparse matrix, or the compiled adjoint of the
    /// rows path with the lookup tables of a structured projection; the
    /// sector and the dense transform of a projection are borrowed and
    /// not charged.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Action::Table { matrix, .. } => matrix.capacity_bytes(),
            Action::Rows(rows) => rows.bytes(),
            Action::Orbits { fock, basis, .. } => fock
                .bytes()
                .saturating_add(basis.tables(fock.sector.len()).bytes()),
            Action::Orbits2 { fock, basis, .. } => fock
                .bytes()
                .saturating_add(basis.tables(fock.sector.len()).bytes()),
            Action::Images { fock, basis, .. } => {
                fock.bytes().saturating_add(basis.columns_bytes())
            }
            Action::Transformed { fock, .. } => fock.bytes(),
        }
    }

    /// Dimension of the block.
    pub(crate) fn dim(&self) -> usize {
        match self {
            Action::Table { matrix, .. } => matrix.nrows(),
            Action::Rows(rows) => rows.sector.len(),
            Action::Orbits { basis, .. } => basis.orbits.len(),
            Action::Orbits2 { basis, .. } => basis.orbits.len(),
            Action::Images { basis, .. } => basis.dimension(),
            Action::Transformed { transform, .. } => transform.ncols(),
        }
    }

    /// Number of states of the Fock sector the block lives on: the
    /// block itself for a Fock block, the sector projected for any
    /// other.
    pub(crate) fn states(&self) -> usize {
        match self {
            Action::Table { matrix, .. } => matrix.nrows(),
            Action::Rows(rows)
            | Action::Orbits { fock: rows, .. }
            | Action::Orbits2 { fock: rows, .. }
            | Action::Images { fock: rows, .. }
            | Action::Transformed { fock: rows, .. } => rows.sector.len(),
        }
    }

    /// The diagonal of the operator on the block, `D_a = <a|O|a>` for
    /// a Hermitian one: the entries of the sparse matrix on the path of
    /// the transition table, on the rows path the terms of the adjoint
    /// that leave the state unchanged, on a structured projection the
    /// elements between the states of a column summed as the product
    /// and the restriction would, on a dense transform a collection of
    /// the rows for every column; formed on the first call and kept from
    /// then on, so that a search that needs no diagonal never pays for
    /// it.
    pub(crate) fn diagonal(&self) -> &[f64] {
        match self {
            Action::Table { matrix, diagonal } => {
                diagonal.get_or_init(|| (0..matrix.nrows()).map(|r| matrix.get(r, r).re).collect())
            }
            Action::Rows(rows) => rows.diagonal(),
            Action::Orbits {
                fock,
                basis,
                diagonal,
            } => diagonal.get_or_init(|| {
                let tables = basis.tables(fock.sector.len());
                compressed_diagonal(
                    fock,
                    basis.orbits.len(),
                    |s| tables.orbit_of[s],
                    |s| orbit_coefficient(basis, tables, s),
                )
            }),
            Action::Orbits2 {
                fock,
                basis,
                diagonal,
            } => diagonal.get_or_init(|| {
                let tables = basis.tables(fock.sector.len());
                compressed_diagonal(
                    fock,
                    basis.orbits.len(),
                    |s| tables.orbit_of[s],
                    |s| tables.coefficient[s],
                )
            }),
            Action::Images {
                fock,
                basis,
                diagonal,
            } => diagonal.get_or_init(|| {
                let columns = basis.columns();
                compressed_diagonal(
                    fock,
                    basis.dimension(),
                    |s| columns[s],
                    |s| basis.coefficient(s),
                )
            }),
            Action::Transformed {
                fock,
                transform,
                diagonal,
            } => diagonal.get_or_init(|| {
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
            }),
        }
    }

    /// Whether `apply` shares the rows among the threads: the rows path
    /// of a block, Fock, structured or of a dense transform, and the
    /// sparse matrix of a block, whose sector counts `PARALLEL_ROWS`
    /// states at least, when the feature `parallel` is on. The threads
    /// are taken there, and a caller that would start pools of its own
    /// handles one vector at a time instead.
    pub(crate) fn rows_parallel(&self) -> bool {
        #[cfg(feature = "parallel")]
        {
            match self {
                Action::Table { matrix, .. } => matrix.nrows() >= PARALLEL_ROWS,
                Action::Rows(rows)
                | Action::Orbits { fock: rows, .. }
                | Action::Orbits2 { fock: rows, .. }
                | Action::Images { fock: rows, .. }
                | Action::Transformed { fock: rows, .. } => rows.sector.len() >= PARALLEL_ROWS,
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            false
        }
    }

    /// The product of the block with the vector `x`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a vector that does not have
    /// one element per state of the block.
    pub(crate) fn apply(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.apply_with(x, PARALLEL_ROWS)
    }

    /// `apply` with the rows path shared among the threads from
    /// `min_rows` rows of the block on.
    fn apply_with(&self, x: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
        match self {
            Action::Table { matrix, .. } => matrix.matvec_shared(x, min_rows),
            Action::Rows(rows) => rows.apply(x, min_rows),
            Action::Orbits { .. }
            | Action::Orbits2 { .. }
            | Action::Images { .. }
            | Action::Transformed { .. } => {
                let lifted = self.lift(x)?;
                let image = self.image(&lifted, min_rows)?;
                self.restrict(&image)
            }
        }
    }

    /// The operator `expr` on the block `basis` of `space` at the time
    /// `0.0`, Hermitian when `check`: a Fock block through the candidates
    /// of `build`; a projected block as its compression `T^dag O T`,
    /// whatever the form the block keeps its transform in: by the orbits
    /// of a translation or the images of an involution, the operator
    /// applied on the states of the sector and the vectors lifted and
    /// restricted through the data of the projection, nothing dense
    /// generated; as a dense transform, the vectors lifted and
    /// restricted through that transform.
    ///
    /// On a projection the operator is whatever it is on the sector,
    /// compressed: one the symmetry does not leave invariant is accepted
    /// and gives its compression, exactly as `Expr::assemble_projected`
    /// would. The leak rule is the one of `Expr::transitions` on the
    /// sector. Hermitian, when `check`, a structured block asks the
    /// operator on the states it holds, the members of its orbits or the
    /// representatives of its columns with their images: more than its
    /// compression being Hermitian, which an operator can be without
    /// that; a dense transform asks every matrix element of the sector.
    /// The tolerance is the absolute one of the sector, and does not
    /// make the compressed matrix pass the relative tolerance of
    /// `Csr::check_hermitian` by itself. Whether a block is invariant
    /// under an operator is `check_block_invariance`, apart.
    ///
    /// # Errors
    /// Returns the errors of `build` for a Fock block, and for a
    /// projected one the errors of `compile` and the refusals of
    /// `Expr::transitions`, `Error::HermiticityViolation` when `check`
    /// and the operator is not Hermitian where the block asks it, and
    /// `Error::CapacityExceeded` when the lookup tables, the compiled
    /// terms or the workspaces of the check exceed the allowances.
    ///
    pub(crate) fn on_block<'b>(
        space: &Space,
        expr: &Expr,
        basis: &'b BlockBasis,
        check: bool,
    ) -> Result<Action<'b>, Error> {
        Self::on_block_within(space, expr, basis, check, DENSE_BUDGET, DENSE_BUDGET, true)
    }

    /// `Action::on_block` with the transition-table candidate refused
    /// when `table` is false: the tests of the spectrum force the rows
    /// path of a Fock block with it.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block`.
    pub(crate) fn on_block_as<'b>(
        space: &Space,
        expr: &Expr,
        basis: &'b BlockBasis,
        check: bool,
        table: bool,
    ) -> Result<Action<'b>, Error> {
        Self::on_block_within(space, expr, basis, check, DENSE_BUDGET, DENSE_BUDGET, table)
    }

    /// `Action::on_block` within the `peak_allowance` bytes the
    /// construction may allocate at its peak and the `resident_allowance`
    /// bytes the representation may hold once built, for a caller that
    /// accounts the memory of a whole call; the transition-table
    /// candidate of a Fock block refused when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block` and of `build`.
    pub(crate) fn on_block_within<'b>(
        space: &Space,
        expr: &Expr,
        basis: &'b BlockBasis,
        check: bool,
        peak_allowance: usize,
        resident_allowance: usize,
        table: bool,
    ) -> Result<Action<'b>, Error> {
        let projection = match basis {
            BlockBasis::Fock(sector) => {
                return build(
                    space,
                    expr,
                    sector,
                    check,
                    peak_allowance,
                    resident_allowance,
                    table,
                );
            }
            BlockBasis::Projected(projection) => projection,
        };
        let sector = projection.from();
        let dim = sector.len();
        let allowances = Bounds {
            peak: peak_allowance,
            resident: resident_allowance,
        };
        let uncountable = || exceeded(usize::MAX, peak_allowance);
        match projection.kind() {
            // every state of the sector is held, and nothing is held
            // beside the compiled terms: the transform is borrowed
            Kind::Dense(transform) => {
                let fock = compressed(space, expr, sector, None, check, allowances, 0)?;
                Ok(Action::Transformed {
                    fock,
                    transform,
                    diagonal: OnceLock::new(),
                })
            }
            // the lookup tables, then the mark of the states held
            Kind::Orbits(orbits) => {
                let beside = dim
                    .checked_mul(ORBIT_BYTES)
                    .and_then(|n| {
                        n.checked_add(orbits.orbits.len().checked_mul(size_of::<Vec<u32>>())?)
                    })
                    .and_then(|n| n.checked_add(dim))
                    .ok_or_else(uncountable)?;
                ensure(beside, peak_allowance)?;
                let tables = orbits.tables(dim);
                ensure(tables.bytes(), resident_allowance)?;
                let held: Vec<bool> = tables.orbit_of.iter().map(|&a| a != u32::MAX).collect();
                let fock = compressed(
                    space,
                    expr,
                    sector,
                    Some(&held),
                    check,
                    allowances,
                    tables.bytes(),
                )?;
                Ok(Action::Orbits {
                    fock,
                    basis: orbits,
                    diagonal: OnceLock::new(),
                })
            }
            // the lookup tables, twenty bytes per state, then the mark
            // of the states held
            Kind::Orbits2(orbits) => {
                let beside = dim
                    .checked_mul(size_of::<u32>() + size_of::<Complex>())
                    .and_then(|n| {
                        n.checked_add(orbits.orbits.len().checked_mul(size_of::<Vec<u32>>())?)
                    })
                    .and_then(|n| n.checked_add(dim))
                    .ok_or_else(uncountable)?;
                ensure(beside, peak_allowance)?;
                let tables = orbits.tables(dim);
                ensure(tables.bytes(), resident_allowance)?;
                let held: Vec<bool> = tables.orbit_of.iter().map(|&a| a != u32::MAX).collect();
                let fock = compressed(
                    space,
                    expr,
                    sector,
                    Some(&held),
                    check,
                    allowances,
                    tables.bytes(),
                )?;
                Ok(Action::Orbits2 {
                    fock,
                    basis: orbits,
                    diagonal: OnceLock::new(),
                })
            }
            Kind::Images(images) => {
                let beside = dim
                    .checked_mul(size_of::<u32>())
                    .and_then(|n| n.checked_add(dim))
                    .ok_or_else(uncountable)?;
                ensure(beside, peak_allowance)?;
                let columns = images.columns();
                ensure(images.columns_bytes(), resident_allowance)?;
                let held: Vec<bool> = columns.iter().map(|&a| a != u32::MAX).collect();
                let fock = compressed(
                    space,
                    expr,
                    sector,
                    Some(&held),
                    check,
                    allowances,
                    images.columns_bytes(),
                )?;
                Ok(Action::Images {
                    fock,
                    basis: images,
                    diagonal: OnceLock::new(),
                })
            }
        }
    }

    /// The bytes of the two vectors over the states of the sector a
    /// product on a structured projection needs beside those of the
    /// block, the lifted vector and its image; zero for a Fock block.
    ///
    /// Returns `None` when they do not fit a `usize`.
    pub(crate) fn lifted_bytes(&self) -> Option<usize> {
        match self {
            Action::Table { .. } | Action::Rows(_) => Some(0),
            _ => self
                .states()
                .checked_mul(2)?
                .checked_mul(size_of::<Complex>()),
        }
    }

    /// The vector `x` of the block lifted to the states of its sector,
    /// `T x`: `x` itself for a Fock block, the vector of the projection
    /// for a projected one, row by row through a dense transform.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a vector that does not have one
    /// element per state of the block.
    pub(crate) fn lift(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        let count = self.dim();
        if x.len() != count {
            return Err(Error::InvalidInput(format!(
                "Action::lift: the vector has {} elements, the block {count} states",
                x.len()
            )));
        }
        Ok(match self {
            Action::Orbits { fock, basis, .. } => {
                let tables = basis.tables(fock.sector.len());
                scatter(fock.sector.len(), PARALLEL_ROWS, x, |s| {
                    (tables.orbit_of[s] != u32::MAX).then(|| {
                        (
                            tables.orbit_of[s] as usize,
                            orbit_coefficient(basis, tables, s),
                        )
                    })
                })
            }
            Action::Orbits2 { fock, basis, .. } => {
                let tables = basis.tables(fock.sector.len());
                scatter(fock.sector.len(), PARALLEL_ROWS, x, |s| {
                    (tables.orbit_of[s] != u32::MAX)
                        .then(|| (tables.orbit_of[s] as usize, tables.coefficient[s]))
                })
            }
            Action::Images { fock, basis, .. } => {
                let columns = basis.columns();
                scatter(fock.sector.len(), PARALLEL_ROWS, x, |s| {
                    (columns[s] != u32::MAX).then(|| (columns[s] as usize, basis.coefficient(s)))
                })
            }
            Action::Transformed {
                fock, transform, ..
            } => gather(transform.nrows(), fock.sector.len(), PARALLEL_ROWS, |r| {
                (0..count).map(|a| transform.get(r, a) * x[a]).sum()
            }),
            Action::Table { .. } | Action::Rows(_) => x.to_vec(),
        })
    }

    /// The vector `z` of the states of the sector restricted to the
    /// block, `T^dag z`: `z` itself for a Fock block, column by column
    /// through a dense transform, a row of it read once for all its
    /// columns.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a vector that does not have one
    /// element per state of the sector.
    pub(crate) fn restrict(&self, z: &[Complex]) -> Result<Vec<Complex>, Error> {
        let total = self.states();
        if z.len() != total {
            return Err(Error::InvalidInput(format!(
                "Action::restrict: the vector has {} elements, the sector {total} states",
                z.len()
            )));
        }
        Ok(match self {
            Action::Orbits { fock, basis, .. } => {
                let tables = basis.tables(fock.sector.len());
                let k = TAU * basis.momentum as f64 / basis.order as f64;
                gather(basis.orbits.len(), total, PARALLEL_ROWS, |a| {
                    let members = &tables.members[a];
                    let norm = 1.0 / (members.len() as f64).sqrt();
                    members
                        .iter()
                        .enumerate()
                        .map(|(r, &position)| {
                            let angle = k * r as f64;
                            let coefficient =
                                Complex::from(f64::from(tables.sign[position as usize]))
                                    .scale(norm)
                                    * Complex::new(angle.cos(), -angle.sin());
                            coefficient.conj() * z[position as usize]
                        })
                        .sum()
                })
            }
            Action::Orbits2 { fock, basis, .. } => {
                let tables = basis.tables(fock.sector.len());
                gather(basis.orbits.len(), total, PARALLEL_ROWS, |a| {
                    tables.members[a]
                        .iter()
                        .map(|&position| {
                            tables.coefficient[position as usize].conj() * z[position as usize]
                        })
                        .sum()
                })
            }
            Action::Images { basis, .. } => restrict_images(basis, PARALLEL_ROWS, z),
            Action::Transformed {
                fock, transform, ..
            } => restrict_transformed(transform, fock.sector.len(), PARALLEL_ROWS, z),
            Action::Table { .. } | Action::Rows(_) => z.to_vec(),
        })
    }

    /// `O u` over the states of the sector: the product of the block for
    /// a Fock one, of the sector for a projected one.
    fn image(&self, u: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
        match self {
            Action::Table { matrix, .. } => matrix.matvec_shared(u, min_rows),
            Action::Rows(rows)
            | Action::Orbits { fock: rows, .. }
            | Action::Orbits2 { fock: rows, .. }
            | Action::Images { fock: rows, .. }
            | Action::Transformed { fock: rows, .. } => rows.apply(u, min_rows),
        }
    }

    /// `<x|O|x>` on the block: the sum over every state of the sector
    /// of the conjugate of the lifted `x` times the image of it; for a
    /// Fock block the lifted vector is `x` itself.
    ///
    /// # Errors
    /// Returns the errors of `lift` and of the product.
    pub(crate) fn quadratic(&self, x: &[Complex]) -> Result<Complex, Error> {
        let lifted = self.lift(x)?;
        let image = self.image(&lifted, PARALLEL_ROWS)?;
        Ok(lifted.iter().zip(&image).map(|(v, o)| v.conj() * *o).sum())
    }
}

impl fmt::Debug for Action<'_> {
    /// The representation and its dimensions.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Table { matrix, .. } => {
                write!(f, "Table({} x {})", matrix.nrows(), matrix.ncols())
            }
            Action::Rows(rows) => write!(f, "Rows({} states)", rows.sector.len()),
            Action::Orbits { fock, basis, .. } => write!(
                f,
                "Orbits({} orbits over {} states at the momentum {})",
                basis.orbits.len(),
                fock.sector.len(),
                basis.momentum
            ),
            Action::Orbits2 { fock, basis, .. } => write!(
                f,
                "Orbits2({} orbits over {} states at the momentum ({}, {}))",
                basis.orbits.len(),
                fock.sector.len(),
                basis.kx,
                basis.ky
            ),
            Action::Images { fock, basis, .. } => write!(
                f,
                "Images({} columns over {} states of the parity {:?})",
                basis.dimension(),
                fock.sector.len(),
                basis.parity
            ),
            Action::Transformed {
                fock, transform, ..
            } => write!(
                f,
                "Transformed({} columns over {} states)",
                transform.ncols(),
                fock.sector.len()
            ),
        }
    }
}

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
    sector: &'a Sector,

    /// The adjoint of the operator at the time `0.0`.
    adjoint: Vec<Compiled>,

    /// The diagonal of the operator, formed on the first call.
    diagonal: OnceLock<Vec<f64>>,
}

impl FockRows<'_> {
    /// Memory of the compiled adjoint, in bytes, by the capacity of its
    /// allocations.
    fn bytes(&self) -> usize {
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
    fn diagonal(&self) -> &[f64] {
        self.diagonal.get_or_init(|| {
            (0..self.sector.len())
                .map(|row| {
                    let state = self.sector.state(row);
                    let mut sum = Complex::ZERO;
                    for term in &self.adjoint {
                        if let Some((target, amplitude)) = chain(&term.steps, state)
                            && target == state
                        {
                            sum += (term.coef * Complex::from(amplitude)).conj();
                        }
                    }
                    sum.re
                })
                .collect()
        })
    }

    /// The product with `x`, the rows in slices of `ROWS`, the sum of
    /// every row in the order of the terms whatever the threads.
    fn apply(&self, x: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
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
            y.par_chunks_mut(ROWS)
                .enumerate()
                .for_each(|(index, rows)| self.product(rows, x, index * ROWS));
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
    fn product(&self, y: &mut [Complex], x: &[Complex], first: usize) {
        for (offset, out) in y.iter_mut().enumerate() {
            let row = first + offset;
            let state = self.sector.state(row);
            let mut sum = Complex::ZERO;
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
                sum += (term.coef * Complex::from(amplitude)).conj() * x[column];
            }
            *out = sum;
        }
    }
}

/// The bytes a candidate allocates at its peak and holds once built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    /// Largest number of bytes alive at the same time while the
    /// candidate is built, the representation itself included.
    peak: usize,

    /// Number of bytes the built representation holds.
    resident: usize,
}

impl Bounds {
    /// Whether both stay within the allowances.
    fn within(self, peak: usize, resident: usize) -> bool {
        self.peak <= peak && self.resident <= resident
    }
}

/// What the scan of the columns with the compiled terms counts: the
/// applications landing inside and outside of the sector, and the
/// entries left in the sector once they are merged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    /// Applications landing inside the sector.
    inside: usize,

    /// Applications landing outside of the sector.
    outside: usize,

    /// Merged entries of the sector, the zeros dropped.
    entries: usize,
}

/// The buffers of the scan of one column: the applications landing
/// inside and outside of the sector, and their merged forms.
struct Column {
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
    fn new(terms: usize) -> Column {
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

/// The allocations started on this thread, one counter per stage.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Allocations {
    /// Conversions started.
    pub(crate) conversions: usize,

    /// Compilations started.
    pub(crate) compilations: usize,

    /// Column workspaces started.
    pub(crate) workspaces: usize,

    /// Adjoints started.
    pub(crate) adjoints: usize,
}

#[cfg(test)]
thread_local! {
    /// The allocations started on this thread.
    static ALLOCATED: Cell<Allocations> = const {
        Cell::new(Allocations {
            conversions: 0,
            compilations: 0,
            workspaces: 0,
            adjoints: 0,
        })
    };
}

/// Count the start of a `stage` on this thread; nothing outside the
/// tests.
#[cfg(test)]
fn note(stage: Stage) {
    ALLOCATED.with(|allocated| {
        let mut count = allocated.get();
        match stage {
            Stage::Conversion => count.conversions += 1,
            Stage::Compilation => count.compilations += 1,
            Stage::Workspace => count.workspaces += 1,
            Stage::Adjoint => count.adjoints += 1,
        }
        allocated.set(count);
    });
}

/// Count the start of a `stage` on this thread; nothing outside the
/// tests.
#[cfg(not(test))]
fn note(_: Stage) {}

/// The allocations started on this thread, for the tests of the other
/// modules.
#[cfg(test)]
pub(crate) fn allocations() -> Allocations {
    ALLOCATED.with(Cell::get)
}

/// Forget the allocations started so far, for the tests of the other
/// modules.
#[cfg(test)]
pub(crate) fn forget_allocations() {
    ALLOCATED.with(|allocated| allocated.set(Allocations::default()));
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
fn build<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    let dim = sector.len();
    // a. the precomputed table: borrowed, converted when the conversion fits
    if let Some(cached) = expr.cached_transitions(space, sector, sector, 0.0) {
        let longest = cached.len().min(dim);
        if table
            && csr_bounds(cached.len(), dim, longest)
                .is_some_and(|bounds| bounds.within(peak_allowance, resident_allowance))
        {
            return Ok(Action::Table {
                matrix: to_matrix(cached, dim, longest, check)?,
                diagonal: OnceLock::new(),
            });
        }
        // the cached table is not cloned for the other candidates
        return by_rows(
            space,
            expr,
            sector,
            check,
            peak_allowance,
            resident_allowance,
            false,
        );
    }
    // b. the transition table from the bounds before any scan
    if table
        && let Some(bounds) = scan_bounds(dim, expr.terms.len())
        && bounds.within(peak_allowance, resident_allowance)
    {
        let applications = dim * expr.terms.len();
        let table =
            expr.transitions_within(space, sector, sector, 0.0, applications, applications)?;
        return Ok(Action::Table {
            matrix: to_matrix(&table, dim, table.len().min(dim), check)?,
            diagonal: OnceLock::new(),
        });
    }
    by_rows(
        space,
        expr,
        sector,
        check,
        peak_allowance,
        resident_allowance,
        table,
    )
}

/// The rows path: the expression compiled, its columns counted once,
/// then the transition table built from the counts when `table` and the
/// counts fit the allowances, otherwise the adjoint kept, its
/// Hermiticity checked by streaming when `check`.
///
/// # Errors
/// Returns the errors of `build`.
fn by_rows<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    let dim = sector.len();
    // c. the compiled terms and one workspace of the columns
    let terms_bytes = compiled_bytes(expr).ok_or_else(|| exceeded(usize::MAX, peak_allowance))?;
    let workspace =
        workspace_bytes(expr.terms.len()).ok_or_else(|| exceeded(usize::MAX, peak_allowance))?;
    ensure(
        terms_bytes
            .checked_add(workspace)
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?,
        peak_allowance,
    )?;
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = Column::new(expr.terms.len());
    let counts = count(sector, &terms, &mut column)?;
    if table {
        let bounds = table_bounds(counts.inside, counts.outside, counts.entries, dim);
        if bounds.is_some_and(|b| b.within(peak_allowance, resident_allowance)) {
            // the compiled terms and the workspace go before the table is built
            drop(column);
            drop(terms);
            let table =
                expr.transitions_within(space, sector, sector, 0.0, counts.inside, counts.outside)?;
            return Ok(Action::Table {
                matrix: to_matrix(&table, dim, table.len().min(dim), check)?,
                diagonal: OnceLock::new(),
            });
        }
    }
    // d. the rows path
    drop(column);
    ensure(terms_bytes, resident_allowance)?;
    ensure(
        terms_bytes
            .checked_mul(2)
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?,
        peak_allowance,
    )?;
    if check {
        check_by_streaming(
            sector,
            &terms,
            None,
            terms_bytes,
            workspace,
            peak_allowance,
            0,
        )?;
    }
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    drop(terms);
    Ok(Action::Rows(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    }))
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
fn check_by_streaming(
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
    let found: Vec<Violation> = ranges
        .into_par_iter()
        .zip(columns.par_iter_mut())
        .map(|(range, column)| worst_in(sector, terms, range, column, held))
        .collect();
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

/// The operator `expr` on the Fock states of the `sector`, for its
/// compression into a structured projection of it: the terms compiled,
/// the leak rule of `Expr::transitions` run over every state of the
/// sector, the Hermiticity of the operator checked by streaming over the
/// states the `held` marks when `check`, the adjoint kept; no transition
/// table, nothing dense. The `beside` bytes are held by the caller
/// during the construction, the lookup tables and the marks.
///
/// # Errors
/// Returns the errors of `compile` and the refusals of
/// `Expr::transitions`, `Error::CapacityExceeded` when the compiled
/// terms, a workspace or the ranges of the check do not fit the
/// allowances, and `Error::HermiticityViolation` when `check` and the
/// operator is not Hermitian on the states held.
fn compressed<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    held: Option<&[bool]>,
    check: bool,
    allowances: Bounds,
    beside: usize,
) -> Result<FockRows<'a>, Error> {
    let within_peak = |bytes: usize| {
        ensure(
            bytes
                .checked_add(beside)
                .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
            allowances.peak,
        )
    };
    let terms_bytes = compiled_bytes(expr).ok_or_else(|| exceeded(usize::MAX, allowances.peak))?;
    let workspace =
        workspace_bytes(expr.terms.len()).ok_or_else(|| exceeded(usize::MAX, allowances.peak))?;
    within_peak(
        terms_bytes
            .checked_add(workspace)
            .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
    )?;
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = Column::new(expr.terms.len());
    count(sector, &terms, &mut column)?;
    drop(column);
    ensure(terms_bytes, allowances.resident)?;
    within_peak(
        terms_bytes
            .checked_mul(2)
            .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
    )?;
    if check {
        check_by_streaming(
            sector,
            &terms,
            held,
            terms_bytes,
            workspace,
            allowances.peak,
            beside,
        )?;
    }
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    Ok(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    })
}

/// The coefficient of the state `position` of a momentum block in the
/// column of its orbit, the entry of the transform of the projection:
/// `p^{-1/2} A_r e^{-i k r}` from the lookup tables; `position` must be
/// held.
fn orbit_coefficient(basis: &OrbitBasis, tables: &OrbitTables, position: usize) -> Complex {
    let members = &tables.members[tables.orbit_of[position] as usize];
    let k = TAU * basis.momentum as f64 / basis.order as f64;
    let angle = k * tables.rotation[position] as f64;
    Complex::from(f64::from(tables.sign[position])).scale(1.0 / (members.len() as f64).sqrt())
        * Complex::new(angle.cos(), -angle.sin())
}

/// The vector over the `total` states of a sector whose element `s` is
/// the coefficient the `entry` of `s` gives times the element of `x` of
/// the column it names, zero outside the block: a lift. The states are
/// walked in slices of `ROWS`, among the threads when they are
/// `min_rows` at least.
fn scatter<T>(total: usize, min_rows: usize, x: &[Complex], entry: T) -> Vec<Complex>
where
    T: Fn(usize) -> Option<(usize, Complex)> + Sync,
{
    let fill = |first: usize, rows: &mut [Complex]| {
        for (offset, out) in rows.iter_mut().enumerate() {
            if let Some((a, coefficient)) = entry(first + offset) {
                *out = coefficient * x[a];
            }
        }
    };
    let mut out = vec![Complex::ZERO; total];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        out.par_chunks_mut(ROWS)
            .enumerate()
            .for_each(|(index, rows)| fill(index * ROWS, rows));
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = min_rows;
    fill(0, &mut out);
    out
}

/// The vector of the `count` columns of a block whose element `a` is
/// the `entry` of `a`: a restriction. The columns are walked in slices
/// of `ROWS`, among the threads when the `total` states of the sector
/// are `min_rows` at least.
fn gather<T>(count: usize, total: usize, min_rows: usize, entry: T) -> Vec<Complex>
where
    T: Fn(usize) -> Complex + Sync,
{
    let fill = |first: usize, rows: &mut [Complex]| {
        for (offset, out) in rows.iter_mut().enumerate() {
            *out = entry(first + offset);
        }
    };
    let mut out = vec![Complex::ZERO; count];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        out.par_chunks_mut(ROWS)
            .enumerate()
            .for_each(|(index, rows)| fill(index * ROWS, rows));
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (total, min_rows);
    fill(0, &mut out);
    out
}

/// The vector of the columns of a dense `transform` restricted from the
/// vector `z` over its rows, `y[a] = sum_r conj(T[r, a]) z[r]`: the
/// columns cut in ranges, every range walking the rows in their order
/// and reading a row of the transform once, for its columns, the
/// transform keeping a row contiguous; a range a thread when the rows
/// are `min_rows` at least. The sum of a column is taken in the order of
/// the rows on one thread and among any number of them, and nothing is
/// held beside the vector `y`.
fn restrict_transformed(
    transform: &Matrix,
    rows: usize,
    min_rows: usize,
    z: &[Complex],
) -> Vec<Complex> {
    let cols = transform.ncols();
    let raw = transform.raw();
    let mut y = vec![Complex::ZERO; cols];
    let range = |first: usize, columns: &mut [Complex]| {
        let last = first + columns.len();
        for (r, &value) in z.iter().enumerate() {
            let row = &raw[r * cols..r * cols + cols];
            for (out, &entry) in columns.iter_mut().zip(&row[first..last]) {
                *out += entry.conj() * value;
            }
        }
    };
    #[cfg(feature = "parallel")]
    if rows >= min_rows {
        let parts = threads().min(cols / RESTRICT_COLUMNS).max(1);
        let width = cols.div_ceil(parts);
        y.par_chunks_mut(width)
            .enumerate()
            .for_each(|(index, columns)| range(index * width, columns));
        return y;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (rows, min_rows);
    range(0, &mut y);
    y
}

/// The vector of a parity block restricted from `z`, a vector over the
/// states of its sector: the column of a fixed state takes `z` on it,
/// the column of a pair the conjugates of its two coefficients. The
/// columns are numbered by ascending representative, so the
/// representatives of a slice of states fill a slice of columns: the
/// slices are treated together among the threads when the states are
/// `min_rows` at least.
fn restrict_images(basis: &ImageBasis, min_rows: usize, z: &[Complex]) -> Vec<Complex> {
    let total = basis.image.len();
    let value = |s: usize| {
        let t = basis.image[s];
        if t == s {
            z[s]
        } else {
            basis.coefficient(s).conj() * z[s] + basis.coefficient(t).conj() * z[t]
        }
    };
    let mut out = vec![Complex::ZERO; basis.dimension()];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        let chunks = total.div_ceil(ROWS);
        let mut starts = Vec::with_capacity(chunks + 1);
        let mut next = 0usize;
        for s in 0..total {
            if s.is_multiple_of(ROWS) {
                starts.push(next);
            }
            if basis.represents(s) {
                next += 1;
            }
        }
        starts.push(next);
        let mut parts = Vec::with_capacity(chunks);
        let mut rest = out.as_mut_slice();
        for pair in starts.windows(2) {
            let (head, tail) = rest.split_at_mut(pair[1] - pair[0]);
            parts.push(head);
            rest = tail;
        }
        parts
            .into_par_iter()
            .enumerate()
            .for_each(|(index, columns)| {
                let first = index * ROWS;
                let mut k = 0usize;
                for s in first..(first + ROWS).min(total) {
                    if basis.represents(s) {
                        columns[k] = value(s);
                        k += 1;
                    }
                }
            });
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = min_rows;
    let mut k = 0usize;
    for s in 0..total {
        if basis.represents(s) {
            out[k] = value(s);
            k += 1;
        }
    }
    out
}

/// The diagonal of the operator compressed into a block: one pass of the
/// row collection over the states held. For a row `r'` the terms of the
/// adjoint are applied to its state, and a term landing on the column
/// state `r` with the coefficient `a_r` gives `O[r', r] = conj(a_r)` as
/// in the product; the element of the diagonal of the column is
/// `Re(conj(c_r') conj(a_r) c_r)`, `c` the coefficients of the lift.
/// The conjugate goes with the coefficient of the row, not with the one
/// of the landing state: otherwise a momentum block of a complex phase
/// gets the transpose of the operator.
fn compressed_diagonal(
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
                diagonal[a as usize] += (lifted * value.conj() * coefficient(other)).re;
            }
        }
    }
    diagonal
}

/// The sparse matrix of the transition `table` on `dim` states, its
/// longest row holding at most `longest` entries, checked to be
/// Hermitian when `check`.
///
/// # Errors
/// Returns the errors of `TransitionTable::to_csr_within` and of
/// `Csr::check_hermitian`.
fn to_matrix(
    table: &TransitionTable,
    dim: usize,
    longest: usize,
    check: bool,
) -> Result<Csr, Error> {
    note(Stage::Conversion);
    let matrix = table.to_csr_within(dim, dim, Some(longest))?;
    if check {
        matrix.check_hermitian()?;
    }
    Ok(matrix)
}

/// Scan the columns of the `sector` with the compiled `terms`, column by
/// column in `workspace`, and count the applications and the merged
/// entries.
///
/// # Errors
/// Returns the error of `Expr::transitions` for a column the terms map
/// outside the sector once they are summed.
fn count(sector: &Sector, terms: &[Compiled], workspace: &mut Column) -> Result<Counts, Error> {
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

/// Apply the `steps` in their order to `state`: the state reached and
/// the product of the amplitudes, `None` when a step annihilates the
/// state, as `apply_term` does.
fn chain(steps: &[Step], state: State) -> Option<(State, f64)> {
    let mut current = state;
    let mut amplitude = 1.0;
    for step in steps {
        let (next, factor) = step.apply(current)?;
        current = next;
        amplitude *= factor;
    }
    Some((current, amplitude))
}

/// The bounds of the conversion of a table of `n` entries on `dim` rows
/// whose longest row holds at most `longest` entries, by `size_of`: the
/// tuples, the sorted columns and values, three arrays of `dim + 1`
/// slots and the sorting buffer of one row at the peak; the columns, the
/// values and the row pointers resident, their capacity kept.
///
/// Returns `None` when a bound does not fit a `usize`.
fn csr_bounds(n: usize, dim: usize, longest: usize) -> Option<Bounds> {
    let entry = size_of::<(usize, usize, Complex)>() + size_of::<usize>() + size_of::<Complex>();
    let pair = size_of::<usize>() + size_of::<Complex>();
    let slots = size_of::<usize>() * 3;
    let rows = dim.checked_add(1)?;
    Some(Bounds {
        peak: entry
            .checked_mul(n)?
            .checked_add(slots.checked_mul(rows)?)?
            .checked_add(pair.checked_mul(longest)?)?,
        resident: pair
            .checked_mul(n)?
            .checked_add(size_of::<usize>() * rows)?,
    })
}

/// The bounds of the transition-table candidate from the counts of a
/// scan, the peak the largest of its three moments. In the scan the
/// `inside` applications, of the size of `Entry`, and the `outside`
/// ones, of the size of `Outside`, are alive together, and the merged
/// applications outside beside them. Then the merged entries are built
/// beside the entries. Then the table, whose capacity stays that of the
/// entries, stands beside the conversion of its `n` entries. The sort of
/// a buffer takes half of its bytes, freed before the buffer of the
/// merge is reserved.
///
/// Returns `None` when a bound does not fit a `usize`.
fn table_bounds(inside: usize, outside: usize, n: usize, dim: usize) -> Option<Bounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let scan = entry
        .checked_mul(inside)?
        .checked_add(leak.checked_mul(outside)?)?;
    let csr = csr_bounds(n, dim, n.min(dim))?;
    Some(Bounds {
        peak: scan
            .checked_add(leak.checked_mul(outside)?)?
            .max(entry.checked_mul(inside)?.checked_mul(2)?)
            .max(entry.checked_mul(inside)?.checked_add(csr.peak)?),
        resident: csr.resident,
    })
}

/// The bounds of the transition-table candidate before any scan: at
/// most one application per state and term, each landing inside or
/// outside, so at most `dim` times `terms` of them outside in the scan
/// and as many inside in the merge and in the conversion, as many
/// merged entries.
///
/// Returns `None` when a bound does not fit a `usize`.
fn scan_bounds(dim: usize, terms: usize) -> Option<Bounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let applications = dim.checked_mul(terms)?;
    let csr = csr_bounds(applications, dim, applications.min(dim))?;
    Some(Bounds {
        peak: leak
            .checked_mul(2)?
            .checked_mul(applications)?
            .max(entry.checked_mul(2)?.checked_mul(applications)?)
            .max(entry.checked_mul(applications)?.checked_add(csr.peak)?),
        resident: csr.resident,
    })
}

/// The bytes of one compiled representation of the expression: its
/// terms and their steps, reserved as they are compiled.
///
/// Returns `None` when the bound does not fit a `usize`.
fn compiled_bytes(expr: &Expr) -> Option<usize> {
    let steps = expr
        .terms
        .iter()
        .try_fold(0usize, |sum, term| sum.checked_add(term.ops.len()))?;
    size_of::<Compiled>()
        .checked_mul(expr.terms.len())?
        .checked_add(size_of::<Step>().checked_mul(steps)?)
}

/// The bytes of one workspace of a column scan: the applications inside
/// and outside, at most one per term, their merged forms and the buffer
/// that sorts them, within three times the bytes of both kinds of
/// applications.
///
/// Returns `None` when the bound does not fit a `usize`.
fn workspace_bytes(terms: usize) -> Option<usize> {
    (size_of::<Entry>() + size_of::<Outside>())
        .checked_mul(3)?
        .checked_mul(terms)
}

/// The threads a parallel check of the columns may use.
#[cfg(feature = "parallel")]
fn threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// The threads a parallel check of the columns may use.
#[cfg(not(feature = "parallel"))]
fn threads() -> usize {
    1
}

/// `Error::CapacityExceeded` for `requested` bytes against `limit`.
fn exceeded(requested: usize, limit: usize) -> Error {
    Error::CapacityExceeded { requested, limit }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Spin};
    use crate::blocks::{Kind, Parity, Projection, Translation};
    use crate::dense::Matrix;
    use crate::models::Heisenberg;
    use crate::ops::{Elem, Term};
    use crate::symmetry::{PointGroup, SymmetryMethod, Z2};
    use crate::testing::Rng;

    use crate::iterative::orthogonalize;
    use crate::models::{heisenberg_model, hubbard_chain, hubbard_cluster};
    use crate::ops::{hermitian_pair, to_dense};
    use crate::symmetry::build_blocks;
    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{
        fock_blocks, ring_current, ring_particle_hole, ring_symmetries, ring_translation,
        spin_exchange, structured,
    };

    /// The one-way hopping `c^dag_a c_b`.
    fn hopping(a: usize, b: usize) -> Expr {
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(a)),
                Elem::Annihilate(FactorId::new(b)),
            ],
        )
    }

    /// The particle-number sector of two particles of the 4-site chain.
    fn sector_of_two(space: &Space) -> Sector {
        Sector::new(space, &[Charge::NFermion(2)]).expect("sector")
    }

    /// The product of both constructors on a particle-number sector of
    /// the 4-site chain is the product of the dense matrix of the block
    /// with the vector, bit for bit.
    #[test]
    fn apply_is_the_product_of_the_dense_block() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let dim = sector.len();
        let table = h.transitions(&space, &sector, &sector, 0.0).expect("table");
        let dense = to_dense(&table, dim, dim);
        let mut noise = Rng(0x1234_5678_9ABC_DEF0);
        let x: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(noise.next(), noise.next()))
            .collect();
        for action in [
            Action::hermitian(&space, &h, &sector),
            Action::general(&space, &h, &sector),
        ] {
            let action = action.expect("action");
            assert_eq!(action.dim(), dim);
            let product: Vec<Complex> = (0..dim)
                .map(|row| (0..dim).map(|col| dense.get(row, col) * x[col]).sum())
                .collect();
            assert_eq!(action.apply(&x).expect("apply"), product);
        }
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

    /// An operator that leaves the sector is refused by both
    /// constructors with the message of `Expr::transitions`.
    #[test]
    fn an_operator_leaving_the_sector_is_refused() {
        let (space, _) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let lifting = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        let direct = lifting
            .transitions(&space, &sector, &sector, 0.0)
            .expect_err("the operator leaves the sector");
        assert!(matches!(direct, Error::InvalidInput(_)), "{direct:?}");
        for action in [
            Action::hermitian(&space, &lifting, &sector),
            Action::general(&space, &lifting, &sector),
        ] {
            assert_eq!(action.err(), Some(direct.clone()));
        }
    }

    /// A vector of another length than the dimension of the block is
    /// refused by both constructors.
    #[test]
    fn a_vector_of_the_wrong_length_is_refused() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let dim = sector.len();
        let short = vec![Complex::ONE; dim - 1];
        let long = vec![Complex::ONE; dim + 1];
        for action in [
            Action::hermitian(&space, &h, &sector),
            Action::general(&space, &h, &sector),
        ] {
            let action = action.expect("action");
            for x in [&short, &long] {
                assert!(
                    matches!(action.apply(x), Err(Error::InvalidInput(_))),
                    "{} elements",
                    x.len()
                );
            }
        }
    }

    /// The allocations started on this thread.
    fn allocated() -> Allocations {
        ALLOCATED.with(Cell::get)
    }

    /// Forget the allocations started so far.
    fn reset() {
        ALLOCATED.with(|allocated| allocated.set(Allocations::default()));
    }

    /// A pseudo-random vector of `dim` elements from the `seed`.
    fn random(dim: usize, seed: u64) -> Vec<Complex> {
        let mut noise = Rng(seed);
        (0..dim)
            .map(|_| Complex::new(noise.next() - 0.5, noise.next() - 0.5))
            .collect()
    }

    /// The dense block of `expr` on the `sector`, from its transition
    /// table.
    fn dense(space: &Space, expr: &Expr, sector: &Sector) -> Matrix {
        to_dense(
            &expr.transitions(space, sector, sector, 0.0).expect("table"),
            sector.len(),
            sector.len(),
        )
    }

    /// The product of the dense `block` with `x`.
    fn product(block: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..block.nrows())
            .map(|row| {
                (0..block.ncols())
                    .map(|col| block.get(row, col) * x[col])
                    .sum()
            })
            .collect()
    }

    /// Assert `y` is the `expected` product up to the rounding of the
    /// summation: every difference within `1e-13 (1 + |y|_inf)`.
    fn assert_close(y: &[Complex], expected: &[Complex]) {
        assert_eq!(y.len(), expected.len());
        let scale: f64 = 1.0 + y.iter().map(|z| z.abs()).fold(0.0, f64::max);
        for (a, b) in y.iter().zip(expected) {
            assert!((*a - *b).abs() <= 1e-13 * scale, "{a} against {b}");
        }
    }

    /// Both representations of the Hermitian `expr` on the `sector`
    /// multiply a pseudo-random vector as the dense block does.
    fn assert_agree(space: &Space, expr: &Expr, sector: &Sector, seed: u64) {
        let x = random(sector.len(), seed);
        let expected = product(&dense(space, expr, sector), &x);
        for table in [true, false] {
            let action = build(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, table)
                .expect("action");
            assert_eq!(matches!(action, Action::Table { .. }), table);
            assert_close(&action.apply(&x).expect("apply"), &expected);
        }
    }

    /// Two fermions of opposite spins, a boson with at most one boson
    /// and a spin `1/2`: the space and the identifiers of its factors.
    fn mixed() -> (Space, [FactorId; 4]) {
        let ids = [0, 1, 2, 3].map(FactorId::new);
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 1,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("Space::new");
        (space, ids)
    }

    /// A Hermitian operator on the mixed space: spin flips, a boson
    /// annihilated with a fermion moved, number and spin projections,
    /// projectors, complex coefficients.
    fn mixed_operator(ids: &[FactorId; 4]) -> Expr {
        let [f, g, b, s] = *ids;
        hermitian_pair(
            &[Elem::Create(f), Elem::Annihilate(g)],
            Complex::new(0.3, 0.4),
        ) + hermitian_pair(
            &[Elem::Annihilate(b), Elem::Create(f), Elem::Annihilate(g)],
            Complex::from_polar(0.7, 1.1),
        ) + hermitian_pair(&[Elem::Splus(s), Elem::Number(f)], Complex::I)
            + hermitian_pair(
                &[Elem::Sminus(s), Elem::Number(b)],
                Complex::from_polar(1.3, -0.2),
            )
            + Expr::new(Complex::from(0.5), vec![Elem::Sz(s)])
            + Expr::new(Complex::from(1.5), vec![Elem::Number(b)])
            + Expr::new(
                Complex::from(0.25),
                vec![Elem::Project(b, 1), Elem::Project(s, 0)],
            )
            + Expr::new(Complex::from(2.0), vec![Elem::Sminus(s), Elem::Splus(s)])
            + Expr::new(Complex::from(-0.75), vec![Elem::Number(g), Elem::Sz(s)])
    }

    /// On every particle-number sector of the 4-site chain the rows path
    /// and the transition table multiply a pseudo-random vector alike,
    /// and as the dense block does.
    #[test]
    fn the_rows_path_and_the_table_agree_on_every_particle_sector() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        for (seed, basis) in fock_blocks(&space).into_iter().enumerate() {
            let sector = basis.sector();
            if !sector.is_empty() {
                assert_agree(&space, &h, sector, 0x9E37_79B9_7F4A_7C15 ^ seed as u64);
            }
        }
    }

    /// On the mixed space the rows path and the transition table agree
    /// with the dense block: the steps of every kind are applied.
    #[test]
    fn the_rows_path_and_the_table_agree_on_a_mixed_space() {
        let (space, ids) = mixed();
        let all = Sector::new(&space, &[]).expect("sector");
        assert_agree(&space, &mixed_operator(&ids), &all, 0x1234_5678_9ABC_DEF0);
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
        assert_agree(&model.space, &phase, &sector, 0xABCD);
        assert_agree(&model.space, &imaginary, &sector, 0x1234);

        let x = random(sector.len(), 0x5678);
        for expr in [
            Expr::new(Complex::I, vec![Elem::Number(a)]),
            Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)]),
        ] {
            let expected = product(&dense(&model.space, &expr, &sector), &x);
            for table in [true, false] {
                let action = build(
                    &model.space,
                    &expr,
                    &sector,
                    false,
                    DENSE_BUDGET,
                    DENSE_BUDGET,
                    table,
                )
                .expect("action");
                assert_close(&action.apply(&x).expect("apply"), &expected);
            }
        }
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
        let x = random(sector.len(), 0x2468);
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

    /// A non-finite coefficient, an operator outside the space and one
    /// on the wrong kind of factor are refused by both representations
    /// without a panic; the rows path refuses a vector of another length.
    #[test]
    fn invalid_expressions_are_refused_by_both_representations() {
        let (space, ids) = mixed();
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
            &mixed_operator(&ids),
            &all,
            true,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        assert!(matches!(rows.apply(&[]), Err(Error::InvalidInput(_))));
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
        let expr =
            Expr::from_dense_matrix(&space, &sector, &dense(&space, &h, &sector)).expect("cached");
        let cached = expr
            .cached_transitions(&space, &sector, &sector, 0.0)
            .expect("cached");
        let bounds = csr_bounds(cached.len(), dim, cached.len().min(dim)).expect("bounds");
        let matrix = cached.to_csr(dim, dim).expect("csr");
        let x = random(dim, 0x1357);
        let expected = matrix.matvec(&x).expect("matvec");
        let terms = compiled_bytes(&expr).expect("bytes");
        let workspace = workspace_bytes(expr.terms.len()).expect("bytes");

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
        assert_close(&rows.apply(&x).expect("apply"), &expected);
    }
    /// With ample allowances the transition table is built before any
    /// scan: nothing is compiled.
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
                ..Allocations::default()
            }
        );
    }

    /// The bounds of the table of the Hamiltonian on the two-particle
    /// sector of the 4-site chain: before any scan, and from the counts
    /// of a scan of the compiled terms; with the bytes of the compiled
    /// terms and of one workspace.
    struct Sizing {
        /// Bounds before any scan.
        early: Bounds,

        /// Bounds from the counts.
        counted: Bounds,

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
        let mut column = Column::new(h.terms.len());
        let counts = count(&sector, &terms, &mut column).expect("counted");
        Sizing {
            early: scan_bounds(dim, h.terms.len()).expect("bounds"),
            counted: table_bounds(counts.inside, counts.outside, counts.entries, dim)
                .expect("bounds"),
            terms: compiled_bytes(&h).expect("bytes"),
            workspace: workspace_bytes(h.terms.len()).expect("bytes"),
        }
    }

    /// The allocations of a table built after a scan of the compiled
    /// terms.
    fn counted_table() -> Allocations {
        Allocations {
            conversions: 1,
            compilations: 1,
            workspaces: 1,
            adjoints: 0,
        }
    }

    /// When the bounds before the scan are too large but those of the
    /// counts fit, the table is built after a scan of the compiled terms:
    /// one compilation, one workspace, one conversion.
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
        let expected = 1 + threads().min(2);
        assert_eq!(
            taken(&h, terms + 2 * workspace, DENSE_BUDGET, true).workspaces,
            expected
        );

        // a byte is never enough for a non-empty expression
        refused(&h, 1, DENSE_BUDGET, false, terms + workspace, 1);
        refused(&h, DENSE_BUDGET, 1, false, terms, 1);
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
        assert_eq!(rows.apply(&x).expect("apply")[3], Complex::ONE);
        let table = build(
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

    /// The product of the sparse matrix shared among the threads is the
    /// serial one to the bit: on a small table, below the threshold, and
    /// on the 92,378 states of the nine-fermion sector of 19 modes, which
    /// takes the threads at the default threshold.
    #[test]
    fn the_shared_table_product_is_the_serial_one() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let small =
            build(&space, &h, &sector, true, DENSE_BUDGET, DENSE_BUDGET, true).expect("table");
        assert!(matches!(small, Action::Table { .. }));
        let x = random(sector.len(), 0x5A17);
        let serial = small.apply_with(&x, usize::MAX).expect("serial");
        assert_eq!(small.apply_with(&x, 1).expect("shared"), serial);
        assert_eq!(small.apply(&x).expect("below the threshold"), serial);
        assert!(!small.rows_parallel());

        // nineteen spinless fermions with a nearest-neighbour hopping
        let ids: Vec<FactorId> = (0..19).map(FactorId::new).collect();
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
        let mut hopping = Expr::default();
        for pair in ids.windows(2) {
            hopping = hopping
                + hermitian_pair(
                    &[Elem::Create(pair[1]), Elem::Annihilate(pair[0])],
                    Complex::ONE,
                );
        }
        let sector = Sector::new(&space, &[Charge::NFermion(9)]).expect("sector");
        assert_eq!(sector.len(), 92_378);
        let large = build(
            &space,
            &hopping,
            &sector,
            false,
            DENSE_BUDGET,
            DENSE_BUDGET,
            true,
        )
        .expect("table");
        assert!(matches!(large, Action::Table { .. }));
        let x = random(sector.len(), 0x7531);
        let serial = large.apply_with(&x, usize::MAX).expect("serial");
        assert_eq!(large.apply(&x).expect("at the threshold"), serial);
        assert_eq!(large.apply_with(&x, 1).expect("one row enough"), serial);
        #[cfg(feature = "parallel")]
        assert!(large.rows_parallel());
        #[cfg(not(feature = "parallel"))]
        assert!(!large.rows_parallel());
    }

    /// The parallel product is the serial one bit for bit, with a single
    /// task and on the 92,378 states of the nine-fermion sector of 19
    /// modes at the default threshold.
    #[test]
    fn the_parallel_product_is_the_serial_one() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let sector = sector_of_two(&space);
        let rows =
            build(&space, &h, &sector, true, DENSE_BUDGET, DENSE_BUDGET, false).expect("rows");
        let x = random(sector.len(), 0x369C);
        let serial = rows.apply_with(&x, usize::MAX).expect("serial");
        assert_eq!(rows.apply_with(&x, 1).expect("one task"), serial);
        assert_eq!(rows.apply(&x).expect("below the threshold"), serial);

        // nineteen spinless fermions with a nearest-neighbour hopping
        let ids: Vec<FactorId> = (0..19).map(FactorId::new).collect();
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
        let mut hopping = Expr::default();
        for pair in ids.windows(2) {
            hopping = hopping
                + hermitian_pair(
                    &[Elem::Create(pair[1]), Elem::Annihilate(pair[0])],
                    Complex::ONE,
                );
        }
        let sector = Sector::new(&space, &[Charge::NFermion(9)]).expect("sector");
        assert_eq!(sector.len(), 92_378);
        let start = Instant::now();
        let rows = build(
            &space,
            &hopping,
            &sector,
            false,
            DENSE_BUDGET,
            DENSE_BUDGET,
            false,
        )
        .expect("rows");
        let built = start.elapsed().as_secs_f64();
        let x = random(sector.len(), 0x7531);
        let start = Instant::now();
        let parallel = rows.apply(&x).expect("parallel");
        eprintln!(
            "19 modes, 9 fermions: built in {built:.3} s, one product in {:.3} s",
            start.elapsed().as_secs_f64()
        );
        assert_eq!(rows.apply_with(&x, usize::MAX).expect("serial"), parallel);
    }

    /// A product on the first million rows of the rows path, timed, and
    /// the position lookups it makes, timed alone: what is left of the
    /// product is the collection of the rows, or nothing when the two
    /// are within the noise of each other. Three measurements each,
    /// taken in turn, the smallest kept: one measurement alone moves by
    /// a fifth with what else runs on the machine.
    fn the_split(action: &Action<'_>, x: &[Complex]) {
        let Action::Rows(rows) = action else {
            panic!("the rows path");
        };
        let million = 1_000_000usize;
        let mut y = vec![Complex::ZERO; million];
        let (mut product, mut lookups) = (f64::INFINITY, f64::INFINITY);
        let mut found = 0usize;
        for _ in 0..3 {
            let start = Instant::now();
            rows.product(&mut y, x, 0);
            product = product.min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            let mut hits = 0usize;
            for &state in &rows.sector.states()[..million] {
                for term in &rows.adjoint {
                    let Some((target, _)) = chain(&term.steps, state) else {
                        continue;
                    };
                    if target != state {
                        hits += usize::from(rows.sector.position(target).is_some());
                    }
                }
            }
            lookups = lookups.min(start.elapsed().as_secs_f64());
            found = hits;
        }
        let rest = (product - lookups).max(0.0);
        eprintln!(
            "the product on a million rows: {product:.3} s of three, {:.3} s on the sector; \
             the {found} position lookups of the million rows alone: {lookups:.3} s of three; \
             the collection of the rows the rest, {rest:.3} s",
            product * rows.sector.len() as f64 / 1_000_000.0
        );
        assert!(y.iter().any(|z| *z != Complex::ZERO));
    }

    /// The largest block of the plan, the `Sz = 0` sector of 26 spins
    /// `1/2` with 10,400,600 states, applied row by row: the times of the
    /// sector, of the operator with its Hermiticity check, of a position
    /// lookup, of a product on a million rows apart from the position
    /// lookups it makes, of a product and of a reorthogonalization
    /// against 25 vectors are printed, with the peak resident memory,
    /// which must stay below 8 GiB.
    #[test]
    #[ignore = "minutes and some GiB: the Sz = 0 sector of 26 spins 1/2"]
    fn the_sector_of_26_spins_is_applied_row_by_row() {
        let parameters = Heisenberg {
            sites: vec![1; 26],
            bonds: (0..26).map(|i| (i, (i + 1) % 26, 1.0, 1.0)).collect(),
            field: 0.0,
        };
        let model = heisenberg_model(&parameters).expect("model");
        let start = Instant::now();
        let sector = Sector::new(&model.space, &[Charge::Sz(0)]).expect("sector");
        eprintln!(
            "the sector, {} states: {:.3} s",
            sector.len(),
            start.elapsed().as_secs_f64()
        );
        assert_eq!(sector.len(), 10_400_600);

        let start = Instant::now();
        let action = Action::hermitian(&model.space, &model.hamiltonian, &sector).expect("action");
        eprintln!(
            "the operator with the Hermiticity check: {:.3} s, {:?}",
            start.elapsed().as_secs_f64(),
            matches!(action, Action::Rows(_))
        );
        assert!(matches!(action, Action::Rows(_)));

        let start = Instant::now();
        let mut found = 0usize;
        for k in 0..1_000_000 {
            let i = (k * 7919) % sector.len();
            found += usize::from(sector.position(sector.state(i)).is_some());
        }
        eprintln!(
            "one million position lookups: {:.3} s",
            start.elapsed().as_secs_f64()
        );
        assert_eq!(found, 1_000_000);

        let x = random(sector.len(), 0x5EED);
        the_split(&action, &x);
        let start = Instant::now();
        let y = action.apply(&x).expect("apply");
        eprintln!("one product: {:.3} s", start.elapsed().as_secs_f64());
        assert!(y.iter().any(|z| *z != Complex::ZERO));

        let basis: Vec<Vec<Complex>> = (0..25).map(|k| random(sector.len(), k as u64)).collect();
        let mut v = random(sector.len(), 0x99);
        let start = Instant::now();
        let norm = crate::iterative::orthogonalize(&mut v, &basis);
        eprintln!(
            "one reorthogonalization against 25 vectors: {:.3} s",
            start.elapsed().as_secs_f64()
        );
        drop((basis, v, x, y));
        assert!(norm.is_finite());

        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
        assert!(peak < 8 * 1_048_576, "{peak} kB");
    }

    /// The other sector of the acceptance at 1e7 states, the `(7, 7)`
    /// sector of the Hubbard ring of 14 sites with 11,778,624 states,
    /// applied row by row: the times of the sector, of the operator with
    /// its Hermiticity check, of a position lookup, of a product on a
    /// million rows apart from the position lookups it makes, of a
    /// product and of a reorthogonalization against 21 vectors are
    /// printed, with the peak resident memory, which must stay below
    /// 8 GiB.
    #[test]
    #[ignore = "minutes and some GiB: the (7, 7) sector of the 14-site Hubbard ring"]
    fn the_sector_of_the_fourteen_site_ring_is_applied_row_by_row() {
        let sites = 14;
        let model = hubbard_cluster(
            sites,
            &vec![0.0; sites],
            &(0..sites)
                .map(|i| (i, (i + 1) % sites, 1.0))
                .collect::<Vec<_>>(),
            &vec![4.0; sites],
            0.0,
        )
        .expect("model");
        let start = Instant::now();
        let sector =
            Sector::new(&model.space, &[Charge::NUp(7), Charge::NDown(7)]).expect("sector");
        eprintln!(
            "the sector, {} states: {:.3} s",
            sector.len(),
            start.elapsed().as_secs_f64()
        );
        assert_eq!(sector.len(), 11_778_624);

        let start = Instant::now();
        let action = Action::hermitian(&model.space, &model.hamiltonian, &sector).expect("action");
        eprintln!(
            "the operator with the Hermiticity check: {:.3} s, {:?}",
            start.elapsed().as_secs_f64(),
            matches!(action, Action::Rows(_))
        );
        assert!(matches!(action, Action::Rows(_)));

        let start = Instant::now();
        let mut found = 0usize;
        for k in 0..1_000_000 {
            let i = (k * 7919) % sector.len();
            found += usize::from(sector.position(sector.state(i)).is_some());
        }
        eprintln!(
            "one million position lookups: {:.3} s",
            start.elapsed().as_secs_f64()
        );
        assert_eq!(found, 1_000_000);

        let x = random(sector.len(), 0x5EED);
        the_split(&action, &x);
        let start = Instant::now();
        let y = action.apply(&x).expect("apply");
        eprintln!("one product: {:.3} s", start.elapsed().as_secs_f64());
        assert!(y.iter().any(|z| *z != Complex::ZERO));

        let basis: Vec<Vec<Complex>> = (0..21).map(|k| random(sector.len(), k as u64)).collect();
        let mut v = random(sector.len(), 0x99);
        let start = Instant::now();
        let norm = orthogonalize(&mut v, &basis);
        eprintln!(
            "one reorthogonalization against 21 vectors: {:.3} s",
            start.elapsed().as_secs_f64()
        );
        drop((basis, v, x, y));
        assert!(norm.is_finite());

        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
        assert!(peak < 8 * 1_048_576, "{peak} kB");
    }

    /// The diagonal is the one of the dense block on both paths, and the
    /// second call gives the same slice.
    #[test]
    fn the_diagonal_is_the_dense_one_and_is_kept() {
        let (space, ids) = mixed();
        let all = Sector::new(&space, &[]).expect("sector");
        let expr = mixed_operator(&ids);
        let block = dense(&space, &expr, &all);
        let expected: Vec<f64> = (0..all.len()).map(|r| block.get(r, r).re).collect();
        assert!(expected.iter().any(|&d| d != 0.0));
        for table in [true, false] {
            let action = build(&space, &expr, &all, true, DENSE_BUDGET, DENSE_BUDGET, table)
                .expect("action");
            assert_eq!(matches!(action, Action::Rows(_)), !table);
            let first = action.diagonal();
            assert_eq!(first.len(), all.len());
            for (x, y) in first.iter().zip(&expected) {
                assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "{x} against {y}");
            }
            assert!(std::ptr::eq(first, action.diagonal()));
        }
    }

    /// The action of `expr` on the projected `block`, structured or of a
    /// dense transform, is the compression `Expr::assemble_projected`
    /// gives: the product of a random vector within `1e-13`, the
    /// quadratic form as much, the diagonal, and the identity restricted
    /// back within `1e-14`; a structured block never generates its dense
    /// form.
    fn check_compressed(space: &Space, expr: &Expr, block: &BlockBasis, seed: u64) {
        let BlockBasis::Projected(projection) = block else {
            panic!("a projected block");
        };
        let action = Action::on_block(space, expr, block, true).expect("action");
        assert!(
            matches!(
                action,
                Action::Orbits { .. }
                    | Action::Orbits2 { .. }
                    | Action::Images { .. }
                    | Action::Transformed { .. }
            ),
            "{action:?}"
        );
        let dim = action.dim();
        let reference = block.clone();
        let matrix = expr
            .assemble_projected(space, &reference, &reference, 0.0)
            .expect("dense");
        assert_eq!((matrix.nrows(), matrix.ncols()), (dim, dim));
        let x = random(dim, seed);
        let image = product(&matrix, &x);
        assert_close(&action.apply(&x).expect("apply"), &image);
        let value = action.quadratic(&x).expect("quadratic");
        let expected: Complex = x.iter().zip(&image).map(|(&v, &o)| v.conj() * o).sum();
        assert!(
            (value - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
            "{value} against {expected}"
        );
        let diagonal = action.diagonal();
        assert_eq!(diagonal.len(), dim);
        for (a, &d) in diagonal.iter().enumerate() {
            let expected = matrix.get(a, a).re;
            assert!(
                (d - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
                "the diagonal {a}: {d} against {expected}"
            );
        }
        let identity = Action::on_block(
            space,
            &Expr::from_terms(vec![Term::new(Complex::ONE, Vec::new())]),
            block,
            true,
        )
        .expect("identity");
        let lifted = identity.lift(&x).expect("lift");
        assert_eq!(lifted.len(), action.states());
        let back = identity.restrict(&lifted).expect("restrict");
        for (a, b) in back.iter().zip(&x) {
            assert!((*a - *b).abs() <= 1e-14, "{a} against {b}");
        }
        if !matches!(projection.kind(), Kind::Dense(_)) {
            assert!(
                projection.dense.get().is_none(),
                "the dense form was generated"
            );
        }
    }

    /// Every momentum block of every sector of fixed `Sz` and every
    /// parity block of the spin inversion on the sectors of equal
    /// numbers and of the particle-hole transformation at half filling
    /// of the 6-site Hubbard ring: the action is the
    /// compression `assemble_projected` gives, for the Hamiltonian, for
    /// the ring current of imaginary matrix elements on the momenta, for
    /// a spin exchange between two sites on the parities, and for `n_0`,
    /// an operator the translation does not leave invariant.
    #[test]
    fn the_structured_blocks_of_the_ring_act_as_their_compression() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let mut symmetries = ring_symmetries(&model, sites);
        let mut blocks = build_blocks(
            space,
            h,
            &symmetries,
            &[SymmetryMethod::Sz, SymmetryMethod::Translation],
        )
        .expect("momenta");
        blocks.extend(
            build_blocks(
                space,
                h,
                &symmetries,
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
            )
            .expect("parities"),
        );
        symmetries.involution = ring_particle_hole(&model, sites);
        blocks.extend(
            build_blocks(
                space,
                h,
                &symmetries,
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
            )
            .expect("particle-hole"),
        );
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let current = ring_current(&model, sites, Spin::Up);
        let exchange = spin_exchange(&model);
        let (mut momenta, mut parities) = (0, 0);
        for (seed, block) in structured(blocks).iter().enumerate() {
            let seed = seed as u64 + 1;
            let BlockBasis::Projected(projection) = block else {
                panic!("a structured block");
            };
            check_compressed(space, h, block, seed);
            match projection.kind() {
                Kind::Orbits(_) => {
                    momenta += 1;
                    check_compressed(space, &current, block, seed);
                }
                Kind::Images(_) => {
                    parities += 1;
                    check_compressed(space, &exchange, block, seed);
                }
                Kind::Dense(_) => panic!("a dense block came out of `structured`"),
                // `build_blocks` does not build the blocks of two translations
                Kind::Orbits2(_) => {
                    panic!("a block of two translations came out of `build_blocks`")
                }
            }
            if seed % 5 == 1 {
                check_compressed(space, &n0, block, seed);
            }
        }
        assert!(momenta >= 60, "{momenta} momentum blocks");
        assert!(parities >= 14, "{parities} parity blocks");
    }

    /// Odd particle numbers give the antiperiodic momenta and the short
    /// orbits: the spinless fermion rings of 4 and 5 sites with a
    /// nearest-neighbour repulsion, every particle number and every
    /// momentum (two particles on the ring of 4 sites make orbits of the
    /// period 2), and the Hubbard ring of 6 sites at 1, 3 and 5
    /// particles.
    #[test]
    fn odd_particle_numbers_and_short_orbits_act_as_their_compression() {
        for sites in [4usize, 5] {
            let space = Space::new(
                (0..sites)
                    .map(|site| Factor::Fermion {
                        site,
                        orbital: 0,
                        spin: Spin::Up,
                    })
                    .collect(),
            )
            .expect("Space::new");
            let mut terms = Vec::new();
            for site in 0..sites {
                let (a, b) = (FactorId::new(site), FactorId::new((site + 1) % sites));
                terms.push(Term::new(
                    -Complex::ONE,
                    vec![Elem::Create(a), Elem::Annihilate(b)],
                ));
                terms.push(Term::new(
                    -Complex::ONE,
                    vec![Elem::Create(b), Elem::Annihilate(a)],
                ));
                terms.push(Term::new(
                    Complex::from(2.0),
                    vec![Elem::Number(a), Elem::Number(b)],
                ));
            }
            let h = Expr::from_terms(terms);
            let image: Vec<FactorId> = (0..sites).map(|k| FactorId::new((k + 1) % sites)).collect();
            let mut short = false;
            for n in 0..=sites {
                let sector = Sector::new(&space, &[Charge::NFermion(n)]).expect("sector");
                let translation = Translation::new(&space, &sector, &image).expect("translation");
                for k in 0..translation.order() {
                    let block =
                        BlockBasis::Projected(translation.projection(k).expect("projection"));
                    if block.is_empty() {
                        continue;
                    }
                    if let BlockBasis::Projected(projection) = &block
                        && let Kind::Orbits(basis) = projection.kind()
                    {
                        short |= basis.orbits.iter().any(|orbit| orbit.path.len() < sites);
                    }
                    check_compressed(
                        &space,
                        &h,
                        &block,
                        100 * sites as u64 + 10 * n as u64 + k as u64,
                    );
                }
            }
            assert!(short, "the ring of {sites} sites has short orbits");
        }
        let model = hubbard_ring(6, 1.0, 4.0, 2.0);
        let image = ring_translation(&model, 6);
        for n in [1usize, 3, 5] {
            let sector = Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector");
            let translation = Translation::new(&model.space, &sector, &image).expect("translation");
            for k in 0..translation.order() {
                let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
                if !block.is_empty() {
                    check_compressed(
                        &model.space,
                        &model.hamiltonian,
                        &block,
                        n as u64 * 10 + k as u64,
                    );
                }
            }
        }
    }

    /// The lookup tables of every momentum block of the 6-site Hubbard
    /// ring at every particle number agree with the translation: the
    /// members of an orbit are its states by rotation number and as many
    /// as the period of the translation, every state held finds its
    /// orbit, its rotation and the sign of its amplitude, a step along
    /// the orbit turns the sign as the image does, the closing step
    /// gives the stabilizer, and a state outside the orbits held belongs
    /// to none.
    #[test]
    fn the_tables_of_the_orbits_agree_with_the_translation() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let image = ring_translation(&model, sites);
        for n in 0..=2 * sites {
            let sector = Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector");
            let dim = sector.len();
            let translation = Translation::new(&model.space, &sector, &image).expect("translation");
            for k in 0..translation.order() {
                let projection = translation.projection(k).expect("projection");
                let Kind::Orbits(basis) = projection.kind() else {
                    panic!("orbits");
                };
                let tables = basis.tables(dim);
                assert_eq!(tables.members.len(), basis.orbits.len());
                assert_eq!((tables.orbit_of.len(), tables.rotation.len()), (dim, dim));
                assert_eq!(tables.sign.len(), dim);
                let mut held = vec![false; dim];
                for (a, members) in tables.members.iter().enumerate() {
                    let period = members.len();
                    let first = members[0] as usize;
                    let orbit = (0..translation.orbits())
                        .find(|&o| translation.representative(o) == sector.state(first))
                        .expect("the orbit of the translation");
                    assert_eq!(period, translation.period(orbit));
                    assert_eq!(tables.sign[first], 1);
                    for (r, &position) in members.iter().enumerate() {
                        let position = position as usize;
                        assert!(!held[position], "the position {position} twice");
                        held[position] = true;
                        let (next, amplitude) = translation.image(position);
                        assert_eq!(tables.orbit_of[position] as usize, a);
                        assert_eq!(tables.rotation[position] as usize, r);
                        assert_eq!(tables.sign[position].abs(), 1);
                        let step = if amplitude.re < 0.0 { -1 } else { 1 };
                        if r + 1 < period {
                            assert_eq!(next, members[r + 1] as usize);
                            assert_eq!(
                                tables.sign[next],
                                tables.sign[position] * step,
                                "the orbit {a} at the rotation {r}"
                            );
                        } else {
                            // the orbit closes on its first state: the
                            // product of the steps is the stabilizer
                            assert_eq!(next, first);
                            assert_eq!(
                                f64::from(tables.sign[position] * step),
                                basis.orbits[a].stabilizer,
                                "the orbit {a} closes"
                            );
                        }
                    }
                }
                for (s, &is_held) in held.iter().enumerate() {
                    assert_eq!(tables.orbit_of[s] != u32::MAX, is_held);
                    assert_eq!(tables.rotation[s] != u32::MAX, is_held);
                    assert_eq!(tables.sign[s] != 0, is_held);
                }
            }
        }
    }

    /// The table of the columns of every parity block of the spin
    /// inversion on the sectors of `Sz = 0` of the 6-site ring agrees
    /// with the images: the two states of a pair share a column and
    /// belong to the block, a fixed state is its own column when its
    /// phase is the eigenvalue and outside otherwise, the columns are
    /// numbered by ascending representative, and the coefficient of a
    /// state is the entry of the transform.
    #[test]
    fn the_table_of_the_columns_agrees_with_the_involution() {
        let sites = 6;
        let model = hubbard_chain(sites, 1.0, 4.0, 2.0).expect("model");
        let symmetries = ring_symmetries(&model, sites);
        for n in 0..=sites {
            let sector =
                Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let symmetry =
                Z2::new(&model.space, &sector, &symmetries.involution).expect("symmetry");
            for parity in [Parity::Even, Parity::Odd] {
                let projection = symmetry.projection(parity).expect("projection");
                let Kind::Images(basis) = projection.kind() else {
                    panic!("images");
                };
                let columns = basis.columns();
                let dim = sector.len();
                assert_eq!(columns.len(), dim);
                let representatives: Vec<usize> =
                    (0..dim).filter(|&s| basis.represents(s)).collect();
                assert_eq!(representatives.len(), basis.dimension());
                for (a, &s) in representatives.iter().enumerate() {
                    assert_eq!(columns[s], a as u32);
                }
                for s in 0..dim {
                    let (t, phase) = symmetry.image(s);
                    if t == s {
                        assert_eq!(columns[s] != u32::MAX, phase.re == parity.sign());
                    } else {
                        assert_ne!(columns[s], u32::MAX);
                        assert_eq!(columns[s], columns[t]);
                    }
                }
                let transform = basis.transform(dim);
                for (s, &a) in columns.iter().enumerate() {
                    let expected = if a == u32::MAX {
                        Complex::ZERO
                    } else {
                        transform.get(s, a as usize)
                    };
                    assert_eq!(basis.coefficient(s), expected, "the state {s}");
                }
            }
        }
    }

    /// Hermitian, the check is on the states the block holds, more than
    /// on the compression: on the parity blocks of the particle-hole
    /// transformation at half filling, `c^dag_0 c_1 + c^dag_1 c_0 +
    /// c^dag_2 c_3` compresses to a Hermitian operator and is refused,
    /// while without the check its action is the compression of the
    /// dense path; a hopping one way is refused on a momentum block; an
    /// operator leaving the sector is `InvalidInput`; a block held as
    /// its dense transform is taken, the identity giving the Fock block.
    #[test]
    fn the_check_is_on_the_states_held() {
        let sites = 4;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let up = |site| model.mode(site, Spin::Up);
        let hop = |a: FactorId, b: FactorId| {
            Term::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)])
        };
        let one_way = Expr::from_terms(vec![
            hop(up(0), up(1)),
            hop(up(1), up(0)),
            hop(up(2), up(3)),
        ]);
        let half = Sector::new(space, &[Charge::NFermion(sites)]).expect("sector");
        let symmetry = Z2::new(space, &half, &ring_particle_hole(&model, sites)).expect("symmetry");
        for parity in [Parity::Even, Parity::Odd] {
            let block = BlockBasis::Projected(symmetry.projection(parity).expect("projection"));
            let err = Action::on_block(space, &one_way, &block, true).expect_err("refused");
            assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
            // the compression is Hermitian, the one of the dense path
            let reference = block.clone();
            let matrix = one_way
                .assemble_projected(space, &reference, &reference, 0.0)
                .expect("dense");
            for r in 0..matrix.nrows() {
                for c in 0..r {
                    assert!((matrix.get(r, c) - matrix.get(c, r).conj()).abs() < 1e-12);
                }
            }
            let action = Action::on_block(space, &one_way, &block, false).expect("no check");
            let x = random(action.dim(), 11);
            assert_close(&action.apply(&x).expect("apply"), &product(&matrix, &x));
        }
        let two = Sector::new(space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let translation =
            Translation::new(space, &two, &ring_translation(&model, sites)).expect("translation");
        let block = BlockBasis::Projected(translation.projection(0).expect("projection"));
        let err = Action::on_block(
            space,
            &Expr::from_terms(vec![hop(up(0), up(1))]),
            &block,
            true,
        )
        .expect_err("refused");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        let lifting = Expr::new(Complex::ONE, vec![Elem::Create(up(0))]);
        let err = Action::on_block(space, &lifting, &block, true).expect_err("refused");
        assert!(
            matches!(
                &err,
                Error::InvalidInput(message)
                    if message.starts_with("Expr::transitions: a term maps column")
            ),
            "{err:?}"
        );
        // a dense transform is taken: the identity gives the Fock block
        // through another path, the product equal up to the rounding
        let dense = BlockBasis::Projected(Projection::identity(two.clone()));
        let transformed = Action::on_block(space, h, &dense, true).expect("transformed");
        assert!(matches!(transformed, Action::Transformed { .. }));
        let rows =
            Action::within(space, h, &two, true, DENSE_BUDGET, DENSE_BUDGET, false).expect("rows");
        let x = random(two.len(), 0x1357);
        assert_close(
            &transformed.apply(&x).expect("apply"),
            &rows.apply(&x).expect("apply"),
        );
        let wrong = Action::on_block(space, h, &block, true).expect("action");
        assert!(matches!(
            wrong.lift(&[Complex::ONE]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            wrong.restrict(&[Complex::ONE]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The blocks of the sector `(3, 3)` of the 6-site Hubbard ring that
    /// keep their transform in a dense form: the action is the
    /// compression `assemble_projected` gives, the product of a random
    /// vector within `1e-13 (1 + |y|_inf)`, the quadratic form as much,
    /// the diagonal within `1e-13`, and `restrict(lift(x))` giving `x`
    /// back within `1e-14`, the columns being orthonormal; for the
    /// Hamiltonian, for `n_0` and for the ring current. The four blocks
    /// of `S^2`, the eight of the point group, and the blocks of the
    /// combinations of `S^2` and of the spin inversion with the
    /// translation.
    #[test]
    fn the_dense_blocks_of_the_ring_act_as_their_compression() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let sector = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        assert_eq!(sector.len(), 400);
        let mut blocks = Vec::new();
        // the point group of the ring: the blocks of every irrep
        let group = PointGroup::new(space, &sector, &symmetries.rotation, &symmetries.reflection)
            .expect("point group");
        let irreps = group.irreps().len();
        for irrep in group.irreps() {
            blocks.extend(
                group
                    .project(&irrep)
                    .expect("subspaces")
                    .into_iter()
                    .map(BlockBasis::Projected),
            );
        }
        // `S^2` alone and with the translation, the inversion with it
        for methods in [
            vec![SymmetryMethod::Numbers, SymmetryMethod::Su2],
            vec![
                SymmetryMethod::Numbers,
                SymmetryMethod::Su2,
                SymmetryMethod::Translation,
            ],
            vec![
                SymmetryMethod::Numbers,
                SymmetryMethod::Involution,
                SymmetryMethod::Translation,
            ],
        ] {
            blocks.extend(build_blocks(space, h, &symmetries, &methods).expect("blocks"));
        }
        // the blocks of the sector `(3, 3)` that keep a dense transform
        blocks.retain(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if matches!(projection.kind(), Kind::Dense(_))
                        && projection.from().len() == 400
                        && !projection.is_empty()
            )
        });
        assert!(irreps >= 5, "{irreps} irreducible representations");
        assert!(blocks.len() >= 4 + 8 + 6 + 6, "{} blocks", blocks.len());
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let current = ring_current(&model, sites, Spin::Up);
        for (seed, block) in blocks.iter().enumerate() {
            let seed = seed as u64 + 1;
            check_compressed(space, h, block, seed);
            check_compressed(space, &n0, block, seed);
            if seed % 3 == 1 {
                check_compressed(space, &current, block, seed);
            }
        }
    }

    /// Over `PARALLEL_ROWS` states at least the lift through a dense
    /// transform, its restriction, the walk of the orbits and the lift
    /// of a structured block take the threads: their vectors are those
    /// of one thread, bit for bit. A dense transform of 65,600 rows and
    /// 192 columns, two entries at most in a row, a pseudo-random vector
    /// over the states and one over the columns.
    #[test]
    fn the_parallel_lifts_and_restrictions_are_the_serial_ones() {
        let rows = PARALLEL_ROWS + 64;
        let cols = 3 * 64;
        let mut transform = Matrix::zeros_shape(rows, cols);
        for r in 0..rows {
            transform.set(r, (r * 7) % cols, Complex::from(0.125));
            if r % 3 == 0 {
                transform.add_to(r, (r + 5) % cols, Complex::from(0.25));
            }
        }
        let z = random(rows, 0x2468);
        let x = random(cols, 0x1357);
        let serial = restrict_transformed(&transform, rows, usize::MAX, &z);
        let parallel = restrict_transformed(&transform, rows, 1, &z);
        assert_eq!(serial.len(), cols);
        assert_eq!(serial, parallel);
        // the sum of every column in the order of the rows
        let mut expected = vec![Complex::ZERO; cols];
        for (r, &value) in z.iter().enumerate() {
            for (a, out) in expected.iter_mut().enumerate() {
                *out += transform.get(r, a).conj() * value;
            }
        }
        assert_eq!(serial, expected);
        // the lift through the transform, by rows
        let lift = |min_rows: usize| {
            gather(rows, rows, min_rows, |r| {
                (0..cols).map(|a| transform.get(r, a) * x[a]).sum()
            })
        };
        assert_eq!(lift(usize::MAX), lift(1));
        // the walk of the states of a structured lift
        let scatter = |min_rows: usize| {
            scatter(rows, min_rows, &x, |s| {
                Some(((s * 13) % cols, Complex::from(0.5)))
            })
        };
        assert_eq!(scatter(usize::MAX), scatter(1));
    }

    /// `Action::table_under` is the decision of `build`: for the
    /// Hamiltonian of the 4-site chain, its number operator, a current
    /// of imaginary matrix elements and the Hamiltonian kept as a dense
    /// matrix with its table computed already, on every particle-number
    /// sector, under peak allowances from nothing to the dense budget
    /// and four resident allowances, the answer of `table_under` is
    /// whether `build` keeps the transition table under the same
    /// allowances; a construction refused for want of room keeps none.
    #[test]
    fn table_under_is_the_decision_of_build() {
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
                        let under = Action::table_under(&space, expr, sector, peak, resident)
                            .expect("under");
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
                            under, built,
                            "the sector {n}, the peak {peak}, the resident {resident}"
                        );
                    }
                }
            }
        }
        assert!(kept > 0 && refused > 0, "{kept} kept, {refused} refused");
    }
}
