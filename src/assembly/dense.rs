//
// Project : RustED (风荷)
// File    : src/assembly/dense.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dense blocks assembled from the transition tables between
//           Fock sectors and between projected block bases
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::{Expr, TransitionTable};

use crate::budget::DENSE_BUDGET;

use crate::blocks::check_block;
use crate::budget::{dense, ensure};

impl Expr {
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

    use fir::testing::is_close_complex;

    use crate::blocks::Projection;
    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::operators::{Coef, Elem, Term};
    use crate::sparse::CsrExt;

    use crate::operators::hermitian_pair;
    use crate::testing::hubbard;

    /// Assert two matrices agree entry by entry.
    fn assert_close(a: &DenseMat, b: &DenseMat, tol: f64) {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!(
                    is_close_complex(a.get(i, j), b.get(i, j), tol, 0.0),
                    "({i}, {j}): {} vs {}",
                    a.get(i, j),
                    b.get(i, j)
                );
            }
        }
    }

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
        let real_pair = hermitian_pair(Complex::from(0.5), &[Elem::Number(ids[1])]);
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
        let hop = hermitian_pair(Complex::ONE, &[Elem::Create(up), Elem::Annihilate(down)]);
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
}
