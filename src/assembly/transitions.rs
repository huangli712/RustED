//
// Project : RustED (风荷)
// File    : src/assembly/transitions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : transition tables between Fock sectors and the dense
//           blocks assembled from them
//

#[cfg(test)]
use std::cell::Cell;

use std::collections::BTreeMap;

#[cfg(test)]
use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::assembly::storage_plan::Outside;
use crate::assembly::{Entry, TransitionTable};
use crate::blocks::{BlockBasis, BlockColumns};
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Factor, Sector, Space};
use crate::operators::{Elem, Expr};

use crate::budget::DENSE_BUDGET;

use crate::assembly::apply_term;
use crate::assembly::table::{merge, merge_outside};
use crate::blocks::{check_block, check_sector};
use crate::budget::{dense, ensure};
use crate::dense::hermiticity;

/// Hermiticity tolerance relative to the Frobenius norm.
pub(crate) const HERMITICITY_TOLERANCE: f64 = 1e-12;

impl Expr {
    /// The transition table of the expression between the sectors `from`
    /// (columns) and `to` (rows) at time `t`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty or foreign sector, when
    /// an operator does not act on the factor it names, a coefficient
    /// is not finite, or the terms map a state of `from` outside `to`
    /// (the charges of the sectors do not match the operator): the
    /// applications of the terms are summed first, those that cancel or
    /// whose coefficient vanishes at `t` map nothing.
    pub fn transitions(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
    ) -> Result<TransitionTable, Error> {
        self.transitions_within(space, from, to, t, 0, 0)
    }

    /// `transitions` with the buffers of the scan reserved for `inside`
    /// entries and `outside` applications: no buffer grows while the
    /// counts stay within.
    ///
    /// # Errors
    /// Returns the errors of `transitions`.
    pub(crate) fn transitions_within(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
        inside: usize,
        outside: usize,
    ) -> Result<TransitionTable, Error> {
        self.transitions_from(space, from, to, t, (inside, outside), None)
    }

    /// A projected source can cancel a transition even when each of its
    /// contributing Fock states individually leaves the target sector.
    pub(crate) fn transitions_on_block(
        &self,
        space: &Space,
        basis: &BlockBasis,
        from: &Sector,
        to: &Sector,
        t: f64,
    ) -> Result<TransitionTable, Error> {
        self.transitions_from(space, from, to, t, (0, 0), Some(basis))
    }

    fn transitions_from(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
        (inside, outside): (usize, usize),
        basis: Option<&BlockBasis>,
    ) -> Result<TransitionTable, Error> {
        check_sector(space, from, "Expr::transitions")?;
        check_sector(space, to, "Expr::transitions")?;
        if let Some(cached) = self.cached_transitions(space, from, to, t) {
            return Ok(cached.clone());
        }
        check_expr(space, self)?;
        count_scan();
        let (entries, leaked) = self.scan(space, from, to, t, inside, outside)?;
        let leaked = merged_outside(leaked);
        if let Some(&(col, _, _)) = leaked.first() {
            let outside = if let Some(block @ BlockBasis::Projected(_)) = basis {
                let columns = BlockColumns::new(block)?;
                let mut sums = BTreeMap::new();
                for (row, state, value) in leaked {
                    columns.row(from.state(row), |j, z| {
                        sums.entry((j, state))
                            .or_insert_with(Carried::default)
                            .add(value * z);
                    });
                }
                sums.values().any(|sum| sum.value() != Complex::ZERO)
            } else {
                true
            };
            if outside {
                return Err(Error::InvalidInput(format!(
                    "Expr::transitions: a term maps column {col} outside the target sector"
                )));
            }
        }
        Ok(merge(entries))
    }

    /// The applications of the terms at time `t` on the states of
    /// `from` (columns): the entries landing in `to`, and those landing
    /// outside as `(column, target state, value)`, neither sorted nor
    /// merged; the buffers are reserved for `inside` entries and
    /// `outside` applications.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a term with a non-finite
    /// coefficient at time `t`.
    fn scan(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
        inside: usize,
        outside: usize,
    ) -> Result<(Vec<Entry>, Vec<Outside>), Error> {
        let mut entries = Vec::with_capacity(inside);
        let mut outside = Vec::with_capacity(outside);
        for (col, &state) in from.states().iter().enumerate() {
            for term in self.terms().iter() {
                let coef = term.coef.at(t);
                if !coef.is_finite() {
                    return Err(Error::InvalidInput(
                        "Expr::transitions: non-finite coefficient".to_owned(),
                    ));
                }
                if let Some((target, amplitude)) = apply_term(space, state, &term.ops) {
                    let value = coef * amplitude;
                    match to.position(target) {
                        Some(row) => entries.push(Entry { row, col, value }),
                        None => outside.push((col, target, value)),
                    }
                }
            }
        }
        Ok((entries, outside))
    }

    /// The transition table precomputed for the block `from -> to` of
    /// `space` at time `t`, when the expression carries one for exactly
    /// this block.
    pub(crate) fn cached_transitions(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
    ) -> Option<&TransitionTable> {
        self.cache
            .as_ref()
            .filter(|cached| cached.matches(space, from, to, t))
            .map(|cached| cached.table())
    }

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

    /// The dense block of the expression between the sectors `from`
    /// (columns) and `to` (rows) at time `t`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions`, and
    /// `Error::CapacityExceeded` when the block exceeds the budget of
    /// 2 GiB.
    pub fn assemble(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
        t: f64,
    ) -> Result<DenseMat, Error> {
        let table = self.transitions(space, from, to, t)?;
        ensure(dense(to.len(), from.len(), 1), DENSE_BUDGET)?;
        Ok(to_dense(&table, to.len(), from.len()))
    }
}

impl Expr {
    /// The dense block of the expression between the block bases `from`
    /// (columns) and `to` (rows) at time `t`: `T_to^dag O T_from` for
    /// projected blocks, the Fock block otherwise. With a projection the
    /// block comes from the transition table, without the dense block of
    /// the sectors: the same values as the products with it, bit for
    /// bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a block without a state, the
    /// errors of `Expr::assemble`, and `Error::CapacityExceeded` when the
    /// dense form of a projection or the product with a transform exceeds
    /// the budget of 2 GiB.
    pub fn assemble_projected(
        &self,
        space: &Space,
        from: &BlockBasis,
        to: &BlockBasis,
        t: f64,
    ) -> Result<DenseMat, Error> {
        check_block(from, "Expr::assemble_projected")?;
        check_block(to, "Expr::assemble_projected")?;
        from.sector()
            .check_space(space, "Expr::assemble_projected")?;
        to.sector().check_space(space, "Expr::assemble_projected")?;
        match (transform_of(to)?, transform_of(from)?) {
            (None, None) => self.assemble(space, from.sector(), to.sector(), t),
            // `T_to^dag D` from the entries of `D`, then the product
            // with `T_from`
            (Some(left), right) => {
                let cols = from.sector().len();
                let table = self.transitions(space, from.sector(), to.sector(), t)?;
                ensure(dense(left.ncols(), cols, 1), DENSE_BUDGET)?;
                let block = left_of_table(&table, left, cols);
                Ok(match right {
                    Some(right) => block.matmul(right),
                    None => block,
                })
            }
            // without `T_to`: `D T_from` from the entries of `D`
            (None, Some(right)) => {
                let rows = to.sector().len();
                let table = self.transitions(space, from.sector(), to.sector(), t)?;
                ensure(dense(rows, right.ncols(), 1), DENSE_BUDGET)?;
                let mut block = DenseMat::zeros_shape(rows, right.ncols());
                for entry in table.entries() {
                    for k in 0..right.ncols() {
                        block.add_to(entry.row, k, entry.value * right.get(entry.col, k));
                    }
                }
                Ok(block)
            }
        }
    }
}

impl Sector {
    /// Number of pairs of a state of the sector and a target state
    /// outside of it that the sum of the `ops` maps onto each other at
    /// time zero. The terms of all the `ops` are applied to every state
    /// of the sector and their amplitudes are summed per state and
    /// target state, the rounding carried along as for a transition
    /// table; the pairs whose sum does not vanish are counted. Zero
    /// means that the operators map the sector into itself:
    /// applications cancelling between the terms do not count.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty or foreign sector, and
    /// when an operator names a factor outside `space`, does not act on
    /// the kind of factor it names or holds a term with a non-finite
    /// coefficient.
    pub fn leaking(&self, space: &Space, ops: &[Expr]) -> Result<usize, Error> {
        leaking(space, self, ops)
    }
}

/// Independent running sums and rounding corrections for a complex entry.
#[derive(Clone, Copy, Default)]
pub(super) struct Carried([[f64; 2]; 2]);

impl Carried {
    pub(super) fn add(&mut self, z: Complex) {
        for (pair, value) in self.0.iter_mut().zip([z.re, z.im]) {
            let sum = pair[0];
            let next = sum + value;
            pair[1] += if sum.abs() >= value.abs() {
                (sum - next) + value
            } else {
                (value - next) + sum
            };
            pair[0] = next;
        }
    }

    pub(super) fn value(self) -> Complex {
        let [[re, re_error], [im, im_error]] = self.0;
        Complex::new(re + re_error, im + im_error)
    }
}

/// Number of pairs of a state of `sector` and a target state outside
/// of it that the sum of the `exprs` maps onto each other at time
/// zero: the applications of every term are summed per state and
/// target state as in `Expr::transitions`, and the pairs whose sum does
/// not vanish are counted. Zero means that the operators map the sector
/// into itself. An expression with a precomputed table for the block of
/// the sector maps nothing outside it.
///
/// # Errors
/// Returns the errors of `Expr::transitions` for an operator that does
/// not act on the kind of factor it names, names a factor outside
/// `space` or holds a term with a non-finite coefficient.
pub(crate) fn leaking(space: &Space, sector: &Sector, exprs: &[Expr]) -> Result<usize, Error> {
    check_sector(space, sector, "Sector::leaking")?;
    let mut outside = Vec::new();
    for expr in exprs {
        if expr
            .cached_transitions(space, sector, sector, 0.0)
            .is_some()
        {
            continue;
        }
        check_expr(space, expr)?;
        let (_, more) = expr.scan(space, sector, sector, 0.0, 0, 0)?;
        outside.extend(more);
    }
    Ok(merged_outside(outside).len())
}

/// The surviving applications outside, summed by column and target state.
fn merged_outside(mut outside: Vec<Outside>) -> Vec<Outside> {
    let mut merged = Vec::new();
    merge_outside(&mut outside, &mut merged);
    merged
}

/// The sum of the `values` with the rounding of its additions carried
/// along, real and imaginary parts apart: a small value among large
/// ones is not lost.
pub(crate) fn carried(values: impl Iterator<Item = Complex>) -> Complex {
    let mut sum = Carried::default();
    for z in values {
        sum.add(z);
    }
    sum.value()
}

/// The transform of a projected block basis, `None` for a Fock block.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the dense form of a
/// structured projection exceeds the budget of 2 GiB.
fn transform_of(basis: &BlockBasis) -> Result<Option<&DenseMat>, Error> {
    match basis {
        BlockBasis::Fock(_) => Ok(None),
        BlockBasis::Projected(projection) => Ok(Some(projection.materialize()?)),
    }
}

/// `T^dag D` for the transition table `D`, a block of `cols` columns,
/// and the transform `T`: the element `[k][c]` takes
/// `conj(T[r, k]) value` for every entry `(r, c, value)` with a
/// non-zero `T[r, k]`, the rows in ascending order, the sums of
/// `DenseMat::matmul` with the dense block in the same order bit for bit.
fn left_of_table(table: &TransitionTable, transform: &DenseMat, cols: usize) -> DenseMat {
    let mut left = DenseMat::zeros_shape(transform.ncols(), cols);
    for entry in table.entries() {
        for k in 0..transform.ncols() {
            let value = transform.get(entry.row, k);
            if value != Complex::ZERO {
                left.add_to(k, entry.col, value.conj() * entry.value);
            }
        }
    }
    left
}

#[cfg(test)]
thread_local! {
    /// Number of transition-table scans on this thread.
    static SCANS: Cell<usize> = const { Cell::new(0) };
}

/// Count a scan of the terms over the states of a sector.
#[cfg(test)]
fn count_scan() {
    SCANS.with(|scans| scans.set(scans.get() + 1));
}

/// Count a scan of the terms over the states of a sector.
#[cfg(not(test))]
fn count_scan() {}

/// Number of transition-table scans on this thread.
#[cfg(test)]
pub(crate) fn scans() -> usize {
    SCANS.with(|scans| scans.get())
}

/// Reject operators that do not act on the kind of factor they name.
fn check_expr(space: &Space, expr: &Expr) -> Result<(), Error> {
    for term in expr.terms().iter() {
        for elem in &term.ops {
            let id = elem.factor();
            if id.index() >= space.n_factors() {
                return Err(Error::InvalidInput(format!(
                    "operator {elem:?} names factor {}, the space has {}",
                    id.index(),
                    space.n_factors()
                )));
            }
            let acts = matches!(
                (elem, space.stored(space.slot(id))),
                (
                    Elem::Annihilate(_) | Elem::Create(_) | Elem::Number(_),
                    Factor::Fermion { .. } | Factor::Boson { .. }
                ) | (
                    Elem::Splus(_) | Elem::Sminus(_) | Elem::Sz(_),
                    Factor::Spin { .. }
                ) | (Elem::Project(..), _)
            );
            if !acts {
                return Err(Error::InvalidInput(format!(
                    "operator {elem:?} does not act on a {:?} factor",
                    space.factor(id)
                )));
            }
        }
    }
    Ok(())
}

/// The dense `rows * cols` matrix of a transition table.
pub fn to_dense(table: &TransitionTable, rows: usize, cols: usize) -> DenseMat {
    let mut out = DenseMat::zeros_shape(rows, cols);
    for entry in table.entries() {
        out.set(entry.row, entry.col, entry.value);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::blocks::Projection;
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, FactorId, Spin};
    use crate::operators::{Coef, Term};
    use crate::sparse::CsrExt;

    use crate::models::hubbard_chain;
    use crate::operators::hermitian_pair;
    use crate::testing::{assert_close, hubbard};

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

    /// Assemble `expr` from sector `k` to sector `l` at time 0.
    fn block(space: &Space, expr: &Expr, k: usize, l: usize) -> DenseMat {
        expr.assemble(space, &sector(space, k), &sector(space, l), 0.0)
            .expect("assemble")
    }

    #[test]
    fn the_same_carried_sum_decides_an_edge_and_a_leak() {
        use crate::assembly::Action;
        use crate::symmetry::{PartitionOpts, connected_components};

        let (space, ids) = fermions(1);
        let all = Sector::new(&space, &[]).expect("sector");
        let vacuum = sector(&space, 0);
        let op = Expr::from_terms(
            [1e16, 1.0, -1e16]
                .into_iter()
                .map(|value| Term::new(Complex::from(value), vec![Elem::Create(ids[0])]))
                .collect(),
        );
        let components = |sector: &Sector| {
            connected_components(
                &space,
                std::slice::from_ref(sector),
                &op,
                &PartitionOpts::default(),
            )
        };
        assert_eq!(
            vacuum
                .leaking(&space, std::slice::from_ref(&op))
                .expect("leaks"),
            1
        );
        assert!(matches!(components(&vacuum), Err(Error::InvalidInput(_))));
        assert_eq!(components(&all).expect("components").len(), 1);
        let table = op.transitions(&space, &all, &all, 0.0).expect("table");
        assert_eq!(table.len(), 1);
        assert_eq!(table.entries()[0].value, Complex::ONE);
        let rows = Action::within(&space, &op, &all, false, DENSE_BUDGET, DENSE_BUDGET, false)
            .expect("rows");
        assert_eq!(
            rows.apply(&[Complex::ONE, Complex::ZERO]).expect("image"),
            [Complex::ZERO, Complex::ONE]
        );
    }

    /// Add `src` into `dst` entry by entry.
    fn add_into(dst: &mut DenseMat, src: &DenseMat) {
        for i in 0..dst.nrows() {
            for j in 0..dst.ncols() {
                dst.add_to(i, j, src.get(i, j));
            }
        }
    }

    /// The sparse matrix of a transition table is the dense block of
    /// `assemble` entry by entry, for a Hermitian block and for a block
    /// between two sectors.
    #[test]
    fn csr_is_the_dense_block() {
        let (space, h) = hubbard(4, 1.0, 4.0, 0.5);
        let fixed = Sector::new(&space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        assert_eq!(fixed.len(), 36);
        let dense = h.assemble(&space, &fixed, &fixed, 0.0).expect("assemble");
        let csr = h
            .transitions(&space, &fixed, &fixed, 0.0)
            .expect("table")
            .to_csr(fixed.len(), fixed.len());
        assert_close(&csr.to_dense(), &dense, 1e-15);
        csr.check_hermitian().expect("hermitian");

        let (space, ids) = fermions(6);
        let annihilation = one(Elem::Annihilate(ids[2]));
        let (from, to) = (sector(&space, 4), sector(&space, 3));
        let dense = annihilation
            .assemble(&space, &from, &to, 0.0)
            .expect("assemble");
        let csr = annihilation
            .transitions(&space, &from, &to, 0.0)
            .expect("table")
            .to_csr(to.len(), from.len());
        assert_close(&csr.to_dense(), &dense, 1e-15);
    }

    /// The half-filled spin-zero sector of the 10-site Hubbard chain
    /// has 63,504 states, too many for a dense block: the sparse matrix
    /// of the Hamiltonian comes from the transition table alone, is
    /// Hermitian, holds the non-zeros counted by hand, and its memory
    /// is the entries plus the row pointers.
    #[test]
    fn csr_of_a_large_sector() {
        let model = hubbard_chain(10, 1.0, 4.0, 0.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(5), Charge::NDown(5)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 63_504);
        let csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim);
        csr.check_hermitian().expect("hermitian");

        // by hand: a state with a doubly occupied site has a diagonal
        // element, and a hop of an electron to an empty neighbour an
        // off-diagonal one
        let offset = |site: usize, spin: Spin| model.space.bit_offset(model.mode(site, spin));
        let mut expected = 0usize;
        for &state in sector.states() {
            let occupied = |site: usize, spin: Spin| ((state >> offset(site, spin)) & 1) == 1;
            if (0..10).any(|site| occupied(site, Spin::Up) && occupied(site, Spin::Down)) {
                expected += 1;
            }
            for site in 0..9 {
                for spin in [Spin::Up, Spin::Down] {
                    for (i, j) in [(site, site + 1), (site + 1, site)] {
                        if occupied(i, spin) && !occupied(j, spin) {
                            expected += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(csr.nnz(), expected);
        assert!(csr.nnz() > dim);
        assert_eq!(
            csr.bytes(),
            expected * (size_of::<usize>() + size_of::<Complex>()) + (dim + 1) * size_of::<usize>()
        );
        assert!(dense(dim, dim, 1) > DENSE_BUDGET);

        // one product: the image of a basis vector is its column
        let mut e = vec![Complex::ZERO; dim];
        e[123] = Complex::ONE;
        let column = csr.mat_vec(&e);
        for (row, &value) in column.iter().enumerate() {
            assert_eq!(value, csr.get(row, 123));
        }
    }

    /// `{c_a, c^dag_b} = delta_ab` on every state of every sector.
    #[test]
    fn canonical_anticommutation_relations() {
        let (space, ids) = fermions(4);
        let n = ids.len();
        for k in 0..=n {
            for (a, id_a) in ids.iter().enumerate() {
                for (b, id_b) in ids.iter().enumerate() {
                    let size = sector(&space, k).len();
                    let mut anti = DenseMat::zeros(size);
                    if k < n {
                        let up = block(&space, &one(Elem::Create(*id_b)), k, k + 1);
                        let back = block(&space, &one(Elem::Annihilate(*id_a)), k + 1, k);
                        add_into(&mut anti, &back.matmul(&up));
                    }
                    if k > 0 {
                        let down = block(&space, &one(Elem::Annihilate(*id_a)), k, k - 1);
                        let up = block(&space, &one(Elem::Create(*id_b)), k - 1, k);
                        add_into(&mut anti, &up.matmul(&down));
                    }
                    for i in 0..size {
                        for j in 0..size {
                            let expected = if a == b && i == j { 1.0 } else { 0.0 };
                            assert!((anti.get(i, j).re - expected).abs() < 1e-15, "{k} {a} {b}");
                        }
                    }
                }
            }
        }
    }

    /// A truncated boson keeps `[b, b^dag] = 1 - (n_max + 1) P_{n_max}`
    /// and `b^dag b = n`.
    #[test]
    fn boson_boundary() {
        let space = Space::new(vec![Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 3,
        }])
        .expect("Space::new");
        let all = Sector::new(&space, &[]).expect("sector");
        let b = space.storage_order()[0];
        let annih = one(Elem::Annihilate(b))
            .assemble(&space, &all, &all, 0.0)
            .expect("assemble");
        let create = one(Elem::Create(b))
            .assemble(&space, &all, &all, 0.0)
            .expect("assemble");
        let mut comm = annih.matmul(&create);
        add_into(
            &mut comm,
            &create.matmul(&annih).scaled(Complex::from(-1.0)),
        );
        for i in 0..4 {
            for j in 0..4 {
                let expected = match (i == j, i) {
                    (false, _) => 0.0,
                    (true, 3) => -3.0,
                    (true, _) => 1.0,
                };
                assert!((comm.get(i, j).re - expected).abs() < 1e-15);
            }
        }
        let number = create.matmul(&annih);
        for i in 0..4 {
            assert!((number.get(i, i).re - i as f64).abs() < 1e-15);
        }
    }

    /// Spin operators satisfy `[S^+, S^-] = 2 S^z` and
    /// `S^+ S^- + S^z (S^z - 1) = S(S + 1)` for every spin up to 3.
    #[test]
    fn spin_algebra() {
        for s2 in 1..=6 {
            let space = Space::new(vec![Factor::Spin { site: 0, s2 }]).expect("Space::new");
            let all = Sector::new(&space, &[]).expect("sector");
            let s = space.storage_order()[0];
            let block = |elem| {
                one(elem)
                    .assemble(&space, &all, &all, 0.0)
                    .expect("assemble")
            };
            let (sp, sm, sz) = (
                block(Elem::Splus(s)),
                block(Elem::Sminus(s)),
                block(Elem::Sz(s)),
            );
            let plus = sp.matmul(&sm);
            let minus = sm.matmul(&sp);
            let big = (s2 as f64 / 2.0) * (s2 as f64 / 2.0 + 1.0);
            for i in 0..=s2 {
                for j in 0..=s2 {
                    let comm = plus.get(i, j) - minus.get(i, j) - sz.get(i, j).scale(2.0);
                    assert!(comm.abs() < 1e-14, "[S+, S-] for s2 = {s2}");
                }
                let s_sq = plus.get(i, i) + sz.get(i, i) * (sz.get(i, i) - Complex::ONE);
                assert!((s_sq.re - big).abs() < 1e-14, "S^2 for s2 = {s2}");
            }
        }
    }

    /// The dense block of a table equals the assembled block, and a
    /// Hermitian pair with time-dependent coefficients assembles to a
    /// Hermitian block.
    #[test]
    fn dense_blocks_and_hermitian_pairs() {
        let (space, ids) = fermions(4);
        let sector = sector(&space, 2);
        let term = Term {
            coef: Coef::Time(Arc::new(|t| Complex::from_polar(t, t))),
            ops: vec![Elem::Create(ids[0]), Elem::Annihilate(ids[2])],
        };
        let hop = Expr::from_terms(vec![term.clone(), term.dagger()]);
        let table = hop
            .transitions(&space, &sector, &sector, 0.7)
            .expect("transitions");
        assert_eq!(
            to_dense(&table, sector.len(), sector.len()),
            hop.assemble(&space, &sector, &sector, 0.7)
                .expect("assemble")
        );
        for t in [0.0, 0.3, 0.7, 1.1, 2.0] {
            let m = hop.assemble(&space, &sector, &sector, t).expect("assemble");
            assert_close(&m.adjoint(), &m, 1e-14);
        }
        let real_pair = hermitian_pair(&[Elem::Number(ids[1])], Complex::from(0.5));
        let m = real_pair
            .assemble(&space, &sector, &sector, 0.0)
            .expect("assemble");
        assert_close(&m.adjoint(), &m, 1e-14);
    }

    /// Projected blocks are `T_to^dag O T_from`; the identity transform
    /// reproduces the Fock block.
    #[test]
    fn projected_blocks() {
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
        ])
        .expect("Space::new");
        let (up, down) = (FactorId::new(0), FactorId::new(1));
        let n1 = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let hop = hermitian_pair(&[Elem::Create(up), Elem::Annihilate(down)], Complex::ONE);
        let direct = hop.assemble(&space, &n1, &n1, 0.0).expect("assemble");
        let identity = BlockBasis::Projected(Projection::identity(n1.clone()));
        let via_identity = hop
            .assemble_projected(&space, &identity, &identity, 0.0)
            .expect("projected");
        assert_close(&direct, &via_identity, 1e-15);

        let r = 1.0 / 2f64.sqrt();
        let rotation = DenseMat::from_real(2, 2, &[r, r, r, -r]);
        let rotated =
            BlockBasis::Projected(Projection::new(n1.clone(), rotation).expect("projection"));
        let m = hop
            .assemble_projected(&space, &rotated, &rotated, 0.0)
            .expect("projected");
        assert!((m.get(0, 0).re - 1.0).abs() < 1e-14);
        assert!(m.get(0, 1).abs() < 1e-14);
        assert!(m.get(1, 0).abs() < 1e-14);
        assert!((m.get(1, 1).re + 1.0).abs() < 1e-14);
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

    /// Misapplied operators, non-finite coefficients and sectors that
    /// do not match the operator are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Spin { site: 1, s2: 1 },
        ])
        .expect("Space::new");
        let all = Sector::new(&space, &[]).expect("sector");
        let (f, s) = (FactorId::new(0), FactorId::new(1));
        for bad in [
            one(Elem::Annihilate(s)),
            one(Elem::Number(FactorId::new(7))),
            Expr::new(Complex::new(f64::NAN, 0.0), vec![Elem::Number(f)]),
        ] {
            let err = bad
                .transitions(&space, &all, &all, 0.0)
                .expect_err("invalid");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        }
        let empty = Sector::new(&space, &[Charge::NFermion(0)]).expect("sector");
        let one_particle = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let up = one(Elem::Create(f));
        let err = up
            .transitions(&space, &empty, &empty, 0.0)
            .expect_err("outside");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        up.transitions(&space, &empty, &one_particle, 0.0)
            .expect("consistent sectors");
    }

    /// Terms whose applications cancel, or whose coefficient vanishes at
    /// the time, map nothing outside the target sector: `c^dag - c^dag`
    /// and `t c^dag c^dag` at `t = 0` have an empty table on the vacuum,
    /// while a surviving sum is still rejected.
    #[test]
    fn vanishing_terms_map_nothing_outside() {
        let (space, ids) = fermions(2);
        let vacuum = sector(&space, 0);
        let create = || Term::new(Complex::ONE, vec![Elem::Create(ids[0])]);
        let opposite = Term::new(-Complex::ONE, vec![Elem::Create(ids[0])]);
        let cancel = Expr::from_terms(vec![create(), opposite]);
        assert!(
            cancel
                .transitions(&space, &vacuum, &vacuum, 0.0)
                .expect("cancel")
                .is_empty()
        );
        let pair = Term {
            coef: Coef::Time(Arc::new(|t| Complex::new(t, 0.0))),
            ops: vec![Elem::Create(ids[0]), Elem::Create(ids[1])],
        };
        let pair = Expr::from_terms(vec![pair]);
        assert!(
            pair.transitions(&space, &vacuum, &vacuum, 0.0)
                .expect("zero at t = 0")
                .is_empty()
        );
        let err = pair
            .transitions(&space, &vacuum, &vacuum, 1.0)
            .expect_err("non-zero");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let survive = Expr::from_terms(vec![
            create(),
            Term::new(Complex::from(2.0), vec![Elem::Create(ids[0])]),
        ]);
        let err = survive
            .transitions(&space, &vacuum, &vacuum, 0.0)
            .expect_err("surviving sum");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The applications landing outside the target sector are summed
    /// without losing the small ones among the large ones: `2^54`, `1`
    /// and `-2^54` times `c^dag` on the vacuum cancel by rounding and
    /// would let the operator leave the sector unnoticed.
    #[test]
    fn the_outside_applications_keep_their_sum() {
        let (space, ids) = fermions(2);
        let vacuum = sector(&space, 0);
        let big = Complex::from(2f64.powi(54));
        let leak = Expr::from_terms(vec![
            Term::new(big, vec![Elem::Create(ids[0])]),
            Term::new(
                Complex::ONE,
                vec![Elem::Project(ids[1], 0), Elem::Create(ids[0])],
            ),
            Term::new(big.scale(-1.0), vec![Elem::Create(ids[0])]),
        ]);
        let err = leak
            .transitions(&space, &vacuum, &vacuum, 0.0)
            .expect_err("a leak of one");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// Equal state bits in a different space do not describe this block.
    #[test]
    fn transitions_and_leaks_reject_foreign_sectors() {
        let (space, _) = fermions(1);
        let spin = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let local = Sector::new(&space, &[]).expect("local sector");
        let foreign = Sector::new(&spin, &[]).expect("foreign sector");
        assert_eq!(local.states(), foreign.states());
        for (from, to) in [(&foreign, &local), (&local, &foreign)] {
            assert!(matches!(
                Expr::default().transitions(&space, from, to, 0.0),
                Err(Error::InvalidInput(_))
            ));
        }
        assert!(matches!(
            foreign.leaking(&space, &[]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A sector without a state is refused by the transition table, the
    /// dense block, the Hermiticity check and the count of the leaking
    /// pairs, on either side of the block.
    #[test]
    fn a_sector_without_a_state_is_refused() {
        fn refused<T>(found: Result<T, Error>, what: &str) {
            match found {
                Err(Error::InvalidInput(message)) => {
                    assert!(message.contains(what), "{message}")
                }
                Ok(_) => panic!("{what} was expected"),
                Err(other) => panic!("{what} was expected, got {other:?}"),
            }
        }
        let (space, ids) = fermions(2);
        let h = one(Elem::Number(ids[0]));
        let empty = BlockBasis::Fock(sector(&space, 3));
        let full = BlockBasis::Fock(sector(&space, 1));
        refused(
            h.transitions(&space, empty.sector(), full.sector(), 0.0),
            "Expr::transitions: the sector holds no state",
        );
        refused(
            h.transitions(&space, full.sector(), empty.sector(), 0.0),
            "Expr::transitions: the sector holds no state",
        );
        refused(
            h.assemble(&space, empty.sector(), full.sector(), 0.0),
            "Expr::transitions: the sector holds no state",
        );
        refused(
            h.assemble_projected(&space, &empty, &full, 0.0),
            "Expr::assemble_projected: the block holds no state",
        );
        refused(
            h.check_hermitian(&space, empty.sector(), 0.0),
            "Expr::transitions: the sector holds no state",
        );
        refused(
            empty.sector().leaking(&space, std::slice::from_ref(&h)),
            "Sector::leaking: the sector holds no state",
        );
    }
}
