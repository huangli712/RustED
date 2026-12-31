//
// Project : RustED (风荷)
// File    : src/testing/operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operators of the unit tests and what is done with a dense
//           matrix
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use fir::linalg::slice_dotc;

use crate::error::Error;
use crate::hilbert::{Charge, FactorId, Sector, Space, Spin};
use crate::models::Model;
use crate::operators::{Elem, Expr, Term};

use crate::dense::eigh;
use crate::models::hubbard_chain;
use crate::operators::hermitian_pair;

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

/// The diagonal matrix of the `entries`.
pub(crate) fn diagonal(entries: &[f64]) -> DenseMat {
    let mut m = DenseMat::zeros(entries.len());
    for (k, &e) in entries.iter().enumerate() {
        m.set(k, k, Complex::from(e));
    }
    m
}

/// `a x` for the dense `a`.
pub(crate) fn applied(a: &DenseMat, x: &[Complex]) -> Vec<Complex> {
    (0..a.nrows())
        .map(|m| (0..a.ncols()).map(|n| a.get(m, n) * x[n]).sum())
        .collect()
}

/// The largest departure of a matrix from Hermiticity.
pub(crate) fn hermiticity_violation(m: &DenseMat) -> f64 {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
        .fold(0.0, f64::max)
}

/// `S^+` of the site `site`.
pub(crate) fn splus(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
}

/// `S^-` of the site `site`.
pub(crate) fn sminus(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sminus(FactorId::new(site))])
}

/// `S^z` of the site `site`.
pub(crate) fn sz(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
}

/// `S^z_i S^z_j` between the sites `i` and `j`.
pub(crate) fn sz_pair(i: usize, j: usize) -> Expr {
    Expr::new(
        Complex::ONE,
        vec![Elem::Sz(FactorId::new(i)), Elem::Sz(FactorId::new(j))],
    )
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
    expr.transitions(space, sector, sector, 0.0)
        .expect("table")
        .to_dense(sector.len(), sector.len())
}

/// The dense block of the `operator` on the sector of the `charges` of
/// a Hubbard cluster of `sites` sites, one mode of each spin a site.
pub(crate) fn operator_block(operator: &Expr, sites: usize, charges: &[Charge]) -> DenseMat {
    let cluster = hubbard_chain(sites, 0.0, 0.0, 0.0).expect("cluster");
    let sector = Sector::new(&cluster.space, charges).expect("sector");
    dense_block(&cluster.space, operator, &sector)
}

/// The diagonal of the dense matrix `a`.
pub(crate) fn diagonal_of(a: &DenseMat) -> Vec<f64> {
    (0..a.nrows()).map(|r| a.get(r, r).re).collect()
}

/// The `n_eigen` lowest eigenpairs of the dense matrix `a`: the
/// eigenvalues and their vectors.
pub(crate) fn dense_lowest_with_vectors(
    a: &DenseMat,
    n_eigen: usize,
) -> (Vec<f64>, Vec<Vec<Complex>>) {
    let (w, v) = eigh(a).expect("eigh");
    let eigenvalues: Vec<f64> = w.iter().take(n_eigen).copied().collect();
    let eigenvectors: Vec<Vec<Complex>> = (0..n_eigen)
        .map(|i| (0..a.nrows()).map(|r| v.get(r, i)).collect())
        .collect();
    (eigenvalues, eigenvectors)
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

/// The product of the matrix `a` and the vector `x`.
fn times(a: &DenseMat, x: &[Complex]) -> Result<Vec<Complex>, Error> {
    let mut y = vec![Complex::ZERO; a.nrows()];
    for (i, y_i) in y.iter_mut().enumerate() {
        for (j, &x_j) in x.iter().enumerate() {
            *y_i += a.get(i, j) * x_j;
        }
    }
    Ok(y)
}

/// `coef` times the number operator of the mode `a`.
pub(crate) fn number_operator(coef: f64, a: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![Elem::Number(FactorId::new(a))],
    )])
}

/// The Zeeman term `- field (n_up - n_down) / 2` of a site in the
/// field `field` on its spin.
pub(crate) fn zeeman(field: f64, up: FactorId, down: FactorId) -> Expr {
    Expr::new(Complex::from(-field / 2.0), vec![Elem::Number(up)])
        + Expr::new(Complex::from(field / 2.0), vec![Elem::Number(down)])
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

/// `coef` times the product of the number operators of `a` and `b`.
pub(crate) fn pair(coef: f64, a: usize, b: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![
            Elem::Number(FactorId::new(a)),
            Elem::Number(FactorId::new(b)),
        ],
    )])
}

/// The sample operators of the tests of the operator blocks between
/// the blocks of a three-site Hubbard cluster: single ladder
/// operators, a number, their products and a sum reaching two blocks.
pub(crate) fn sample_operators() -> [Expr; 6] {
    [
        one(Elem::Annihilate(FactorId::new(1))),
        one(Elem::Create(FactorId::new(4))),
        one(Elem::Number(FactorId::new(3))),
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Annihilate(FactorId::new(2)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        ),
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(2)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        ),
        one(Elem::Annihilate(FactorId::new(0))) + one(Elem::Create(FactorId::new(1))),
    ]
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

/// The absorption of the atom moves a core electron into the
/// valence orbital, keeping its spin.
pub(crate) fn absorption() -> Expr {
    excitation(0, 2) + excitation(1, 3)
}

/// The annihilator of the mode.
pub(crate) fn c(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
}

/// The creation operator of the mode.
pub(crate) fn cd(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
}

/// The expression of the single operator `elem`.
pub(crate) fn one(elem: Elem) -> Expr {
    Expr::new(Complex::ONE, vec![elem])
}

/// The eigenstates of the Hamiltonian on the Fock `sector`.
pub(crate) fn eigen(h: &Expr, space: &Space, sector: &Sector) -> (Vec<f64>, DenseMat) {
    let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
    let (energies, vectors) = eigh(&dense).expect("eigh");
    (energies, vectors)
}
