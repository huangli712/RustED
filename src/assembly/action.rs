//
// Project : RustED (风荷)
// File    : src/assembly/action.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the action of an operator on the vectors of a block
//

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::OnceLock;

use fir::complex::Complex;
#[cfg(test)]
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::assembly::builder::{build, count_columns, rows_within, table_within};
use crate::assembly::carried::Carried;
use crate::assembly::compile::chain;
use crate::assembly::memory::StorageBounds;
use crate::assembly::rows::{FockRows, ROWS};
use crate::blocks::PARALLEL_ROWS;
use crate::blocks::{BlockBasis, Transform, check_block, orbit_coefficient};
use crate::budget::{DENSE_BUDGET, ensure, uncountable};
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;
use crate::sparse::CsrExt;

/// The action of an operator on the vectors of a block: the product of
/// the block with a vector and the dimension of the block. A Fock block
/// is applied through its transition table, as a sparse matrix or row
/// by row from the states of the sector, whatever the allowances hold.
/// A block projected by the orbits of a translation, of two
/// translations, by the images of an involution or by a dense transform
/// is applied as its compression `T^dag O T`: the vector is lifted to
/// the states of the sector, the operator is applied to it row by row
/// there, and the image is restricted to the block; nothing dense is
/// generated.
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

    /// A block projected by the orbits of a translation, of two
    /// translations, by the images of an involution or by a transform kept
    /// in its dense form: the operator on the states of the sector,
    /// compressed into the block through the transform, `T^dag O T`.
    Compressed {
        /// The operator on the states of the sector.
        fock: FockRows<'a>,

        /// The transform of the block, borrowed from it, its rows the
        /// states of the sector.
        transform: Transform<'a>,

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
    /// Returns the errors of `compile` and of the count of the columns
    /// when the counts are needed.
    pub(crate) fn table_within(
        space: &Space,
        expr: &Expr,
        sector: &Sector,
        peak_allowance: usize,
        resident_allowance: usize,
    ) -> Result<bool, Error> {
        table_within(space, expr, sector, peak_allowance, resident_allowance)
    }

    /// The action through the sparse `matrix` of a block: a table
    /// between two blocks, or a block assembled elsewhere; its diagonal
    /// is formed on the first call.
    pub(super) fn from_csr(matrix: Csr) -> Action<'static> {
        Action::Table {
            matrix,
            diagonal: OnceLock::new(),
        }
    }

    /// The action through the sparse matrix of the dense `matrix`: the
    /// transition-table representation of a block assembled by
    /// `Expr::assemble_projected`, for the tests of the spectrum.
    #[cfg(test)]
    pub(crate) fn of_matrix(matrix: &DenseMat) -> Action<'static> {
        let (rows, cols) = (matrix.nrows(), matrix.ncols());
        let entries: Vec<(usize, usize, Complex)> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c, matrix.get(r, c))))
            .filter(|(_, _, value)| *value != Complex::ZERO)
            .collect();
        Action::from_csr(Csr::from_entries(rows, cols, entries))
    }

    /// Memory the representation holds, in bytes, by the capacity of its
    /// allocations: the sparse matrix, or the compiled adjoint of the
    /// rows path with the lookup tables of a structured projection; the
    /// sector and the dense transform of a projection are borrowed and
    /// not charged.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Action::Table { matrix, .. } => matrix.bytes(),
            Action::Rows(rows) => rows.bytes(),
            Action::Compressed {
                fock, transform, ..
            } => fock.bytes().saturating_add(transform.lookup_bytes()),
        }
    }

    /// Borrow the transform already admitted with the operator.
    fn transform(&self) -> Transform<'_> {
        match self {
            Action::Table { matrix, .. } => Transform::Fock(matrix.nrows()),
            Action::Rows(rows) => Transform::Fock(rows.sector.len()),
            Action::Compressed { transform, .. } => *transform,
        }
    }

    /// Dimension of the block.
    pub(crate) fn dim(&self) -> usize {
        self.transform().dim()
    }

    /// Number of states of the Fock sector the block lives on: the
    /// block itself for a Fock block, the sector projected for any
    /// other.
    pub(crate) fn states(&self) -> usize {
        self.transform().states()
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
            Action::Compressed {
                fock,
                transform,
                diagonal,
            } => diagonal.get_or_init(|| compressed_diagonal(fock, transform)),
        }
    }

    /// Whether `apply` shares the rows among the threads: the rows path
    /// of a block, Fock, structured or of a dense transform, and the
    /// sparse matrix of a block, whose sector counts `PARALLEL_ROWS`
    /// states at least, when the feature `parallel` is on. The threads
    /// are taken there, and a caller that would start pools of its own
    /// handles one vector at a time instead.
    pub(crate) fn rows_parallel(&self) -> bool {
        cfg!(feature = "parallel") && self.states() >= PARALLEL_ROWS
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
            Action::Compressed { .. } => {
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
    /// Returns `Error::InvalidInput` for a block without a state, the
    /// errors of `build` for a Fock block, and for a projected one the
    /// errors of `compile` and the refusals of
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

    /// `Action::on_block` with the transition-table candidate taken
    /// only when `table` is true: the tests of the spectrum force the
    /// rows path of a Fock block with it.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block`.
    pub(crate) fn on_block_with_table<'b>(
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
        check_block(basis, "Action::on_block")?;
        basis.sector().check_space(space, "Action::on_block")?;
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
        let allowances = StorageBounds {
            peak: peak_allowance,
            resident: resident_allowance,
        };
        // the transform of the block, borrowed, its rows the states of the
        // sector; a block without a state is refused by the check above
        let transform = Transform::of(basis).ok_or_else(|| {
            Error::InvalidInput("Action::on_block: the block holds no state".to_owned())
        })?;
        if !matches!(transform, Transform::Dense(_)) {
            // The lookup tables, then one mark per state for the check.
            let beside = projection
                .lookup_bytes()
                .and_then(|bytes| bytes.checked_add(dim))
                .ok_or_else(|| uncountable(peak_allowance))?;
            ensure(beside, peak_allowance)?;
        }
        // the lookup tables, built here and kept by the block
        let lookup = transform.lookup_bytes();
        ensure(lookup, resident_allowance)?;
        let held = transform.held();
        let counted = count_columns(space, expr, sector, allowances.peak, lookup)?;
        let fock = rows_within(sector, counted, held.as_deref(), check, allowances, lookup)?;
        Ok(Action::Compressed {
            fock,
            transform,
            diagonal: OnceLock::new(),
        })
    }

    /// The bytes of the two vectors over the states of the sector a
    /// product on a structured projection needs beside those of the
    /// block, the lifted vector and its image; zero for a Fock block.
    ///
    /// Returns `None` when they do not fit a `usize`.
    pub(crate) fn lifted_bytes(&self) -> Option<usize> {
        self.transform().lifted_bytes()
    }

    /// The vector `x` of the block lifted to the states of its sector,
    /// `T x`: `x` itself for a Fock block, the vector of the projection
    /// for a projected one, row by row through a dense transform.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a vector that does not have one
    /// element per state of the block.
    pub(crate) fn lift(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.transform().lift(x)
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
        self.transform().restrict(z)
    }

    /// `O u` over the states of the sector: the product of the block for
    /// a Fock one, of the sector for a projected one.
    fn image(&self, u: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
        match self {
            Action::Table { matrix, .. } => matrix.matvec_shared(u, min_rows),
            Action::Rows(rows) | Action::Compressed { fock: rows, .. } => rows.apply(u, min_rows),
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

impl Debug for Action<'_> {
    /// The representation and its dimensions.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Action::Table { matrix, .. } => {
                write!(f, "Table({} x {})", matrix.nrows(), matrix.ncols())
            }
            Action::Rows(rows) => write!(f, "Rows({} states)", rows.sector.len()),
            Action::Compressed { transform, .. } => Debug::fmt(transform, f),
        }
    }
}

/// The diagonal of the operator compressed into a block through the
/// `transform`: for a structured projection one pass of the row
/// collection over the states held, for a dense transform a collection of
/// the rows for every column, for a Fock block the diagonal of the
/// operator itself.
fn compressed_diagonal(fock: &FockRows<'_>, transform: &Transform<'_>) -> Vec<f64> {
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
            let columns = basis.columns();
            structured_diagonal(
                fock,
                basis.dimension(),
                |s| columns[s],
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use std::time::Instant;

    use fir::linalg::DenseMat;
    use fir::rng::{Rng, Xorshift64};

    use fir::sys::peak_rss_kib;

    use crate::blocks::{Parity, Projection, ProjectionRepr};
    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::models::Heisenberg;
    use crate::operators::{Elem, Term};
    use crate::symmetry::Z2;
    use crate::symmetry::{DihedralGroup, SymmetryMethod, Translation};

    use crate::assembly::builder::build;
    use crate::assembly::compile::chain;
    use crate::assembly::to_dense;
    use crate::models::{heisenberg_model, hubbard_chain, hubbard_cluster};
    use crate::operators::hermitian_pair;
    use crate::symmetry::build_blocks;
    use crate::vector::orthogonalize;

    use crate::testing::{hubbard, hubbard_ring, spin_exchange, structured};
    use crate::testing::{ring_current, ring_particle_hole, ring_symmetries, ring_translation};

    /// The one-way hopping `c^dag_a c_b`.
    pub(in crate::assembly) fn hopping(a: usize, b: usize) -> Expr {
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(a)),
                Elem::Annihilate(FactorId::new(b)),
            ],
        )
    }

    /// The particle-number sector of two particles of the 4-site chain.
    pub(in crate::assembly) fn sector_of_two(space: &Space) -> Sector {
        Sector::new(space, &[Charge::NFermion(2)]).expect("sector")
    }

    /// A pseudo-random vector of `dim` elements from the `seed`.
    pub(in crate::assembly) fn random(dim: usize, seed: u64) -> Vec<Complex> {
        let mut noise = Xorshift64::new(seed);
        (0..dim).map(|_| noise.rand_complex(1.0)).collect()
    }

    /// The dense block of `expr` on the `sector`, from its transition
    /// table.
    pub(in crate::assembly) fn dense(space: &Space, expr: &Expr, sector: &Sector) -> DenseMat {
        to_dense(
            &expr.transitions(space, sector, sector, 0.0).expect("table"),
            sector.len(),
            sector.len(),
        )
    }

    /// The product of the dense `block` with `x`.
    pub(in crate::assembly) fn product(block: &DenseMat, x: &[Complex]) -> Vec<Complex> {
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
    pub(in crate::assembly) fn assert_close(y: &[Complex], expected: &[Complex]) {
        assert_eq!(y.len(), expected.len());
        let scale: f64 = 1.0 + y.iter().map(|z| z.abs()).fold(0.0, f64::max);
        for (a, b) in y.iter().zip(expected) {
            assert!((*a - *b).abs() <= 1e-13 * scale, "{a} against {b}");
        }
    }

    /// Both representations of the Hermitian `expr` on the `sector`
    /// multiply a pseudo-random vector as the dense block does.
    pub(in crate::assembly) fn assert_agree(
        space: &Space,
        expr: &Expr,
        sector: &Sector,
        seed: u64,
    ) {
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
    pub(in crate::assembly) fn mixed() -> (Space, [FactorId; 4]) {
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
    pub(in crate::assembly) fn mixed_operator(ids: &[FactorId; 4]) -> Expr {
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
        assert!(matches!(action, Action::Compressed { .. }), "{action:?}");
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
        assert_eq!(lifted, block.lift(&x).expect("basis lift"));
        let back = identity.restrict(&lifted).expect("restrict");
        assert_eq!(back, block.restrict(&lifted).expect("basis restriction"));
        for (a, b) in back.iter().zip(&x) {
            assert!((*a - *b).abs() <= 1e-14, "{a} against {b}");
        }
        if !matches!(projection.kind(), ProjectionRepr::Dense(_)) {
            assert!(
                projection.dense.get().is_none(),
                "the dense form was generated"
            );
        }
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
        let mut noise = Xorshift64::new(0x1234_5678_9ABC_DEF0);
        let x: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(noise.next_f64(), noise.next_f64()))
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

    /// A block without a state is refused.
    #[test]
    fn a_block_without_a_state_is_refused() {
        let chain = hubbard_chain(3, 1.0, 4.0, 0.0).expect("chain");
        let empty = Sector::new(&chain.space, &[Charge::NFermion(7)]).expect("sector");
        match Action::on_block(
            &chain.space,
            &chain.hamiltonian,
            &BlockBasis::Fock(empty),
            true,
        ) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("the block holds no state"), "{message}")
            }
            Ok(_) => panic!("the empty block was expected to be refused"),
            Err(other) => panic!("the empty block was expected to be refused, got {other:?}"),
        }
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
        let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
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

        let basis: Vec<Vec<Complex>> = (0..25)
            .map(|k| random(sector.len(), k as u64 + 1))
            .collect();
        let mut v = random(sector.len(), 0x99);
        let start = Instant::now();
        let norm = orthogonalize(&mut v, &basis);
        eprintln!(
            "one reorthogonalization against 25 vectors: {:.3} s",
            start.elapsed().as_secs_f64()
        );
        drop((basis, v, x, y));
        assert!(norm.is_finite());

        // the peak resident memory of the process, in kB
        let peak = peak_rss_kib().expect("VmHWM");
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

        let basis: Vec<Vec<Complex>> = (0..21)
            .map(|k| random(sector.len(), k as u64 + 1))
            .collect();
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
        let peak = peak_rss_kib().expect("VmHWM");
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
                ProjectionRepr::Orbits(_) => {
                    momenta += 1;
                    check_compressed(space, &current, block, seed);
                }
                ProjectionRepr::Images(_) => {
                    parities += 1;
                    check_compressed(space, &exchange, block, seed);
                }
                ProjectionRepr::Dense(_) => panic!("a dense block came out of `structured`"),
                ProjectionRepr::Empty => panic!("an empty block came out of `build_blocks`"),
                // `build_blocks` does not build the blocks of two translations
                ProjectionRepr::Orbits2(_) => {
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

    /// The lookup tables of every momentum block of the 6-site Hubbard
    /// ring at every particle number agree with the translation: the
    /// members of an orbit are its states by rotation number and as many
    /// as the period of the translation, every state held finds its
    /// orbit, its rotation and the sign of its amplitude, a step along
    /// the orbit turns the sign as the image does, the closing step
    /// gives the stabilizer, and a state outside the orbits held belongs
    /// to none; a momentum without an orbit gives the empty projection,
    /// which holds no table.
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
                if projection.is_empty() {
                    // no orbit at this momentum: the empty projection
                    assert!(matches!(projection.kind, ProjectionRepr::Empty));
                    assert_eq!(translation.dimension(k), 0);
                    continue;
                }
                let ProjectionRepr::Orbits(basis) = projection.kind() else {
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
    /// state is the entry of the transform; an eigenspace without a state
    /// gives the empty projection, which holds no column.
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
                if projection.is_empty() {
                    // no state of the eigenspace: the empty projection
                    assert!(matches!(projection.kind, ProjectionRepr::Empty));
                    assert_eq!(symmetry.dimension(parity), 0);
                    continue;
                }
                let ProjectionRepr::Images(basis) = projection.kind() else {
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
        assert!(matches!(
            transformed,
            Action::Compressed {
                transform: Transform::Dense(_),
                ..
            }
        ));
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
        let group =
            DihedralGroup::new(space, &sector, &symmetries.rotation, &symmetries.reflection)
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
                    if matches!(projection.kind(), ProjectionRepr::Dense(_))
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
                        && let ProjectionRepr::Orbits(basis) = projection.kind()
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
}
