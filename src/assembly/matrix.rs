//
// Project : RustED (风荷)
// File    : src/assembly/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : import of a dense block as an operator expression with a
//           precomputed transition table
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::hilbert::{Factor, Sector, Space, State};
use crate::operators::{Elem, Entry, Expr, Term};

use crate::dense::HERMITICITY_TOLERANCE;

use crate::assembly::apply_term;
use crate::assembly::merge::merge;
use crate::blocks::check_sector;
use crate::dense::hermiticity;
use crate::hilbert::occupation;

impl Expr {
    /// The operator expression of the Hermitian block `a` of a sector:
    /// every non-zero element becomes one term, the projector onto its
    /// column followed by the operators mapping the column state onto
    /// the row state. The transition table of the block comes
    /// precomputed.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a sector without a state, when
    /// `a` is not square with one row per state of `sector` or holds a
    /// non-finite element, and
    /// `Error::HermiticityViolation` when
    /// `|a_ij - a_ji^*|` exceeds `1e-12` times the Frobenius norm.
    pub fn from_dense_matrix(space: &Space, sector: &Sector, a: &DenseMat) -> Result<Expr, Error> {
        check_sector(space, sector, "Expr::from_dense_matrix")?;
        let n = sector.len();
        if a.nrows() != n || a.ncols() != n {
            return Err(Error::InvalidInput(format!(
                "Expr::from_dense_matrix: the matrix is {}x{}, the sector has {n} states",
                a.nrows(),
                a.ncols()
            )));
        }
        for i in 0..n {
            for j in 0..n {
                let value = a.get(i, j);
                if !value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "Expr::from_dense_matrix: the entry ({i}, {j}) is not finite"
                    )));
                }
            }
        }
        let mut worst = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                worst = worst.max((a.get(i, j) - a.get(j, i).conj()).abs());
            }
        }
        let (violation, tolerance) = hermiticity(worst, HERMITICITY_TOLERANCE, a.as_slice().iter());
        if violation > tolerance {
            return Err(Error::HermiticityViolation {
                violation,
                tolerance,
            });
        }

        let mut terms = Vec::new();
        let mut entries = Vec::new();
        for (j, &col) in sector.states().iter().enumerate() {
            let pin = pin(space, col);
            for (i, &row) in sector.states().iter().enumerate() {
                let value = a.get(i, j);
                if value == Complex::ZERO {
                    continue;
                }
                let mut ops = steps(space, col, row);
                ops.extend(pin.iter().copied());
                let (target, amplitude) = match apply_term(space, col, &ops) {
                    Some(hit) => hit,
                    None => unreachable!("a transition string maps its column onto its row"),
                };
                debug_assert_eq!(target, row);
                terms.push(Term::new(value / amplitude, ops));
                entries.push(Entry {
                    row: i,
                    col: j,
                    value,
                });
            }
        }
        let table = merge(entries);
        Ok(Expr::from_terms(terms).with_table(space, sector, table))
    }
}

/// The operators mapping `col` onto `row`: one creation, annihilation
/// or spin step per unit of occupation difference of every factor.
fn steps(space: &Space, col: State, row: State) -> Vec<Elem> {
    let mut ops = Vec::new();
    for slot in 0..space.n_factors() {
        let (from, to) = (occupation(space, slot, col), occupation(space, slot, row));
        let id = space.storage_order()[slot];
        let count = from.abs_diff(to);
        let chain = match space.stored(slot) {
            Factor::Fermion { .. } | Factor::Boson { .. } => {
                if to > from {
                    std::iter::repeat_n(Elem::Create(id), count)
                } else {
                    std::iter::repeat_n(Elem::Annihilate(id), count)
                }
            }
            Factor::Spin { .. } => {
                if to > from {
                    std::iter::repeat_n(Elem::Splus(id), count)
                } else {
                    std::iter::repeat_n(Elem::Sminus(id), count)
                }
            }
        };
        ops.extend(chain);
    }
    ops
}

/// The projector onto the occupations of `state`.
fn pin(space: &Space, state: State) -> Vec<Elem> {
    (0..space.n_factors())
        .map(|slot| Elem::Project(space.storage_order()[slot], occupation(space, slot, state)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    use crate::hilbert::{Charge, FactorId, Spin};

    /// A random Hermitian matrix, with real elements when `real`.
    fn hermitian(n: usize, real: bool, rng: &mut Xorshift64) -> DenseMat {
        let mut a = DenseMat::zeros(n);
        for i in 0..n {
            for j in i..n {
                let z = Complex::new(
                    rng.next_f64() - 0.5,
                    if real { 0.0 } else { rng.next_f64() - 0.5 },
                );
                if i == j {
                    a.set(i, i, Complex::from(z.re));
                } else {
                    a.set(i, j, z);
                    a.set(j, i, z.conj());
                }
            }
        }
        a
    }

    /// Space of four spin-up fermions.
    fn fermions() -> (Space, Vec<FactorId>) {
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
        (space, ids)
    }

    /// Largest distance between the assembled block of the imported `a`
    /// and `a` itself.
    fn round_trip(space: &Space, sector: &Sector, a: &DenseMat) -> f64 {
        let expr = Expr::from_dense_matrix(space, sector, a).expect("import");
        let block = expr.assemble(space, sector, sector, 0.0).expect("assemble");
        let mut worst: f64 = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((block.get(i, j) - a.get(i, j)).abs());
            }
        }
        worst
    }

    /// Random real symmetric and complex Hermitian blocks, with boson
    /// and spin factors and elements across particle number and spin,
    /// round-trip through an operator expression.
    #[test]
    fn round_trips_dense_blocks() {
        let mut rng = Xorshift64::new(11);
        let (space, _) = fermions();
        let n2 = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let a = hermitian(6, true, &mut rng);
        assert!(round_trip(&space, &n2, &a) < 1e-15);

        let mixed = Space::new(vec![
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
                n_max: 2,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("Space::new");
        let all = Sector::new(&mixed, &[]).expect("sector");
        assert_eq!(all.len(), 24);
        let a = hermitian(24, false, &mut rng);
        assert!(round_trip(&mixed, &all, &a) < 1e-15);
        let expr = Expr::from_dense_matrix(&mixed, &all, &a).expect("import");
        let nonzeros = a.as_slice().iter().filter(|z| **z != Complex::ZERO).count();
        assert_eq!(expr.n_terms(), nonzeros);
        let diagonal = &expr.terms()[0].ops;
        assert_eq!(diagonal.len(), mixed.n_factors());
    }

    /// The imported expression returns its precomputed table, scans
    /// again on another sector, and loses the cache when combined.
    #[test]
    fn cached_table_contract() {
        let mut rng = Xorshift64::new(5);
        let (space, ids) = fermions();
        let n2 = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let a = hermitian(6, true, &mut rng);
        let expr = Expr::from_dense_matrix(&space, &n2, &a).expect("import");
        let first = expr
            .transitions(&space, &n2, &n2, 0.0)
            .expect("transitions");
        assert_eq!(
            first,
            expr.transitions(&space, &n2, &n2, 0.0)
                .expect("transitions")
        );
        let n1 = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let elsewhere = expr
            .transitions(&space, &n1, &n1, 0.0)
            .expect("transitions");
        assert!(elsewhere.is_empty());

        let mut expected = a.clone();
        for (i, &state) in n2.states().iter().enumerate() {
            let occupied = (state & 1) as f64;
            expected.add_to(i, i, Complex::from(2.0 * occupied));
        }
        let sum = expr + Expr::new(Complex::from(2.0), vec![Elem::Number(ids[0])]);
        let block = sum.assemble(&space, &n2, &n2, 0.0).expect("assemble");
        for i in 0..6 {
            for j in 0..6 {
                assert!((block.get(i, j) - expected.get(i, j)).abs() < 1e-15);
            }
        }
    }

    /// Wrong shapes, non-finite elements and non-Hermitian blocks are
    /// rejected.
    #[test]
    fn rejects_bad_blocks() {
        let mut rng = Xorshift64::new(3);
        let (space, _) = fermions();
        let n2 = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let err = Expr::from_dense_matrix(&space, &n2, &DenseMat::zeros(3))
            .err()
            .expect("shape");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let mut a = hermitian(6, false, &mut rng);
        a.set(2, 2, Complex::new(f64::NAN, 0.0));
        let err = Expr::from_dense_matrix(&space, &n2, &a).err().expect("nan");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let mut a = hermitian(6, true, &mut rng);
        a.set(0, 1, Complex::ONE);
        a.set(1, 0, Complex::ZERO);
        let err = Expr::from_dense_matrix(&space, &n2, &a)
            .err()
            .expect("not hermitian");
        assert!(
            matches!(err, Error::HermiticityViolation { violation, tolerance } if violation > tolerance),
            "{err:?}"
        );
        let mut a = hermitian(6, true, &mut rng);
        a.set(2, 2, Complex::new(0.0, 0.5));
        let err = Expr::from_dense_matrix(&space, &n2, &a)
            .err()
            .expect("imaginary diagonal");
        assert!(
            matches!(err, Error::HermiticityViolation { violation, tolerance } if violation > tolerance),
            "{err:?}"
        );
        // a norm beyond the largest number leaves the check relative
        let mut a = DenseMat::zeros(6);
        for k in 0..6 {
            a.set(k, k, Complex::from(1.4e308));
        }
        a.set(0, 1, Complex::from(1e307));
        let err = Expr::from_dense_matrix(&space, &n2, &a)
            .err()
            .expect("not hermitian, huge entries");
        assert!(
            matches!(err, Error::HermiticityViolation { violation, tolerance } if violation > tolerance),
            "{err:?}"
        );
    }

    /// A sector without a state is refused, whatever the matrix.
    #[test]
    fn a_sector_without_a_state_is_refused() {
        let (space, _) = fermions();
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        let err = Expr::from_dense_matrix(&space, &empty, &DenseMat::zeros(1))
            .err()
            .expect("refused");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message.contains("the sector holds no state")),
            "{err:?}"
        );
    }
}
