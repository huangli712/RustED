//
// Project : RustED (风荷)
// File    : src/testing/operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operators of the unit tests and what is done with a dense
//           matrix
//

use std::array::from_fn;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use fir::linalg::slice_dotc;

use crate::error::Error;
use crate::hilbert::{FactorId, Sector, Space, Spin};
use crate::models::Model;
use crate::operators::{Elem, Expr, Term};

use crate::assembly::to_dense;
use crate::dense::eigh;
use crate::operators::hermitian_pair;
use crate::testing::space::times;

/// The ring current of the spin `spin` of a Hubbard ring of `sites`
/// sites, `i (c^dag_j c_{j+1} - c^dag_{j+1} c_j)` summed over the ring:
/// Hermitian, invariant under the translation, of imaginary matrix
/// elements.
pub(crate) fn ring_current(model: &Model, sites: usize, spin: Spin) -> Expr {
    let mut terms = Vec::new();
    for site in 0..sites {
        let (a, b) = (model.mode(site, spin), model.mode((site + 1) % sites, spin));
        terms.push(Term::new(
            Complex::I,
            vec![Elem::Create(a), Elem::Annihilate(b)],
        ));
        terms.push(Term::new(
            -Complex::I,
            vec![Elem::Create(b), Elem::Annihilate(a)],
        ));
    }
    Expr::from_terms(terms)
}

/// `S^+_0 S^-_1 + S^-_0 S^+_1` between the first two sites of a Hubbard
/// `model` as fermion bilinears, `S^+_i = c^dag_{i up} c_{i down}`:
/// Hermitian, not invariant under the translation.
pub(crate) fn spin_exchange(model: &Model) -> Expr {
    let up = |site| model.mode(site, Spin::Up);
    let down = |site| model.mode(site, Spin::Down);
    Expr::from_terms(vec![
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(up(0)),
                Elem::Annihilate(down(0)),
                Elem::Create(down(1)),
                Elem::Annihilate(up(1)),
            ],
        ),
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(down(0)),
                Elem::Annihilate(up(0)),
                Elem::Create(up(1)),
                Elem::Annihilate(down(1)),
            ],
        ),
    ])
}

/// The hopping `c^dag_{i up} c_{j up} + h.c.` between the sites `i`
/// and `j`: Hermitian, not commuting with a Hubbard Hamiltonian of a
/// finite `U`.
pub(crate) fn hopping(i: usize, j: usize) -> Expr {
    Expr::from_terms(vec![
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(2 * i)),
                Elem::Annihilate(FactorId::new(2 * j)),
            ],
        ),
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(2 * j)),
                Elem::Annihilate(FactorId::new(2 * i)),
            ],
        ),
    ])
}

/// A Hermitian operator on the space of `mixed_with_boson`: spin flips,
/// a boson annihilated with a fermion moved, number and spin
/// projections, projectors, complex coefficients.
pub(crate) fn mixed_with_boson_operator(ids: &[FactorId; 4]) -> Expr {
    let [f, g, b, s] = *ids;
    hermitian_pair(
        Complex::new(0.3, 0.4),
        &[Elem::Create(f), Elem::Annihilate(g)],
    ) + hermitian_pair(
        Complex::from_polar(0.7, 1.1),
        &[Elem::Annihilate(b), Elem::Create(f), Elem::Annihilate(g)],
    ) + hermitian_pair(Complex::I, &[Elem::Splus(s), Elem::Number(f)])
        + hermitian_pair(
            Complex::from_polar(1.3, -0.2),
            &[Elem::Sminus(s), Elem::Number(b)],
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

/// The product by the matrix `a`, which the closure owns: it
/// outlives `a`.
pub(crate) fn product_with(a: DenseMat) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
    move |x| times(&a, x)
}

/// The product of two matrices.
pub(crate) fn product(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
    (0..a.len())
        .map(|i| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum::<Complex>())
                .collect()
        })
        .collect()
}

/// The diagonal matrix of the `entries`.
pub(crate) fn diagonal(entries: &[f64]) -> DenseMat {
    let mut m = DenseMat::zeros(entries.len());
    for (k, &e) in entries.iter().enumerate() {
        m.set(k, k, Complex::from(e));
    }
    m
}

/// The adjoint of the matrix.
pub(crate) fn adjoint(a: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
    (0..a[0].len())
        .map(|i| (0..a.len()).map(|j| a[j][i].conj()).collect())
        .collect()
}

/// `a x` for the dense `a`.
pub(crate) fn applied(a: &DenseMat, x: &[Complex]) -> Vec<Complex> {
    (0..a.nrows())
        .map(|m| (0..a.ncols()).map(|n| a.get(m, n) * x[n]).sum())
        .collect()
}

/// The largest departure of a matrix from Hermiticity.
pub(crate) fn hermiticity(m: &DenseMat) -> f64 {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
        .fold(0.0, f64::max)
}

/// `S^+` of the site `site`.
pub(crate) fn splus(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
}

/// `S^z` of the site `site`.
pub(crate) fn sz(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
}

/// `S^x` of the spin `site`: half the sum of the raising and the
/// lowering operator.
pub(crate) fn sx(site: FactorId) -> Expr {
    Expr::new(Complex::from(0.5), vec![Elem::Splus(site)])
        + Expr::new(Complex::from(0.5), vec![Elem::Sminus(site)])
}

/// The column `k` of the dense `a`.
pub(crate) fn column(a: &DenseMat, k: usize) -> Vec<Complex> {
    (0..a.nrows()).map(|m| a.get(m, k)).collect()
}

/// The column `k` of the dense `a` as a matrix of one column.
pub(crate) fn column_matrix(a: &DenseMat, k: usize) -> DenseMat {
    DenseMat::from_vec(a.nrows(), 1, column(a, k))
}

/// The eigenvalues of the Hermitian matrix `h`, in ascending order.
pub(crate) fn eigenvalues(h: &DenseMat) -> Vec<f64> {
    eigh(h).expect("eigh").0
}

/// The dense block of `expr` on the `sector`, from its transition
/// table.
pub(crate) fn dense_block(space: &Space, expr: &Expr, sector: &Sector) -> DenseMat {
    to_dense(
        &expr.transitions(space, sector, sector, 0.0).expect("table"),
        sector.len(),
        sector.len(),
    )
}

/// The diagonal of the dense matrix `a`.
pub(crate) fn diagonal_of(a: &DenseMat) -> Vec<f64> {
    (0..a.nrows()).map(|r| a.get(r, r).re).collect()
}

/// The `n_eigen` lowest eigenvalues of the dense matrix `a`.
pub(crate) fn dense_lowest(a: &DenseMat, n_eigen: usize) -> Vec<f64> {
    eigh(a).expect("eigh").0[..n_eigen].to_vec()
}

/// The diagonal of the sparse matrix.
pub(crate) fn diagonal_of_sparse(csr: &Csr) -> Vec<f64> {
    (0..csr.nrows()).map(|r| csr.get(r, r).re).collect()
}

/// `<x|y>`.
pub(crate) fn overlap(x: &[Complex], y: &[Complex]) -> Complex {
    slice_dotc(x, y)
}

/// The product by the matrix `a`, which the closure borrows.
pub(crate) fn product_by(a: &DenseMat) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
    move |x| times(a, x)
}

/// `coef` times the number operator of the mode `a`.
pub(crate) fn number_operator(coef: f64, a: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![Elem::Number(FactorId::new(a))],
    )])
}

/// `coef` times the sum of the number operators of `modes`.
pub(crate) fn number_sum(coef: f64, modes: &[FactorId]) -> Expr {
    Expr::from_terms(
        modes
            .iter()
            .map(|id| Term::new(Complex::from(coef), vec![Elem::Number(*id)]))
            .collect(),
    )
}

/// The operator of the total number of fermions of the `space`.
pub(crate) fn total_number(space: &Space) -> Expr {
    Expr::from_terms(
        (0..space.n_factors())
            .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
            .collect(),
    )
}

/// `c_a^dag c_b`.
pub(crate) fn excitation(a: usize, b: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::ONE,
        vec![
            Elem::Create(FactorId::new(a)),
            Elem::Annihilate(FactorId::new(b)),
        ],
    )])
}

/// The product by the diagonal operator of the `entries`.
pub(crate) fn diagonal_product(
    entries: Vec<f64>,
) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
    move |x| {
        Ok(x.iter()
            .zip(&entries)
            .map(|(&x, &d)| x * Complex::from(d))
            .collect())
    }
}

/// `(z - a)^-1 b` by the spectral decomposition, `a` Hermitian.
pub(crate) fn spectral(a: &DenseMat, b: &[Complex], z: Complex) -> Vec<Complex> {
    let (values, vectors) = eigh(a).expect("eigh");
    let n = a.nrows();
    let mut x = vec![Complex::ZERO; n];
    for (k, &value) in values.iter().enumerate() {
        let overlap: Complex = b
            .iter()
            .enumerate()
            .map(|(i, &b_i)| vectors.get(i, k).conj() * b_i)
            .sum();
        let weight = overlap / (z - Complex::from(value));
        for (i, x_i) in x.iter_mut().enumerate() {
            *x_i += weight * vectors.get(i, k);
        }
    }
    x
}

/// The absorption of the atom moves a core electron into the
/// valence orbital, keeping its spin.
pub(crate) fn absorption() -> Expr {
    excitation(0, 2) + excitation(1, 3)
}

/// The real part of a polarization.
pub(crate) fn real(v: [Complex; 3]) -> [f64; 3] {
    from_fn(|i| v[i].re)
}

/// The imaginary part of a polarization.
pub(crate) fn imaginary(v: [Complex; 3]) -> [f64; 3] {
    from_fn(|i| v[i].im)
}
