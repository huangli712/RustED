//
// Project : RustED (风荷)
// File    : src/assembly/transitions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : transition tables between Fock sectors and the pairs an
//           operator maps out of a sector
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::assembly::carried::Carried;
use crate::assembly::compile::CompiledTerm;
use crate::assembly::merge::Outside;
use crate::blocks::{BlockBasis, BlockColumns};
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::{Entry, Expr, TransitionTable};

use crate::assembly::compile::{chain, compile};
use crate::assembly::merge::{merge, merge_outside};
use crate::blocks::check_sector;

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
        self.transitions_with_capacities(space, from, to, t, 0, 0)
    }

    /// `transitions` with the buffers of the scan reserved for `inside`
    /// entries and `outside` applications: no buffer grows while the
    /// counts stay within.
    ///
    /// # Errors
    /// Returns the errors of `transitions`.
    pub(super) fn transitions_with_capacities(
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
        let terms = compile(space, self, t)?;
        let (entries, leaked) = scan(from, to, &terms, inside, outside);
        drop(terms);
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
fn leaking(space: &Space, sector: &Sector, exprs: &[Expr]) -> Result<usize, Error> {
    check_sector(space, sector, "Sector::leaking")?;
    let mut outside = Vec::new();
    for expr in exprs {
        if expr
            .cached_transitions(space, sector, sector, 0.0)
            .is_some()
        {
            continue;
        }
        let terms = compile(space, expr, 0.0)?;
        let (_, more) = scan(sector, sector, &terms, 0, 0);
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

/// The applications of the compiled `terms` on the states of `from`
/// (columns): the entries landing in `to`, and those landing outside as
/// `(column, target state, value)`, neither sorted nor merged; the
/// buffers are reserved for `inside` entries and `outside` applications.
fn scan(
    from: &Sector,
    to: &Sector,
    terms: &[CompiledTerm],
    inside: usize,
    outside: usize,
) -> (Vec<Entry>, Vec<Outside>) {
    let mut entries = Vec::with_capacity(inside);
    let mut outside = Vec::with_capacity(outside);
    for (col, &state) in from.states().iter().enumerate() {
        for term in terms {
            if let Some((target, amplitude)) = chain(&term.steps, state) {
                let value = term.coef * Complex::from(amplitude);
                match to.position(target) {
                    Some(row) => entries.push(Entry { row, col, value }),
                    None => outside.push((col, target, value)),
                }
            }
        }
    }
    (entries, outside)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use std::mem::size_of;
    use std::slice::from_ref;

    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::operators::{Coef, Elem, Term};
    use crate::sparse::CsrExt;
    use crate::symmetry::PartitionOpts;

    use crate::budget::DENSE_BUDGET;

    use crate::budget::dense;
    use crate::models::hubbard_chain;
    use crate::symmetry::connected_components;
    use crate::testing::action_within;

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

    #[test]
    fn the_same_carried_sum_decides_an_edge_and_a_leak() {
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
            connected_components(&space, from_ref(sector), &op, &PartitionOpts::default())
        };
        assert_eq!(vacuum.leaking(&space, from_ref(&op)).expect("leaks"), 1);
        assert!(matches!(components(&vacuum), Err(Error::InvalidInput(_))));
        assert_eq!(components(&all).expect("components").len(), 1);
        let table = op.transitions(&space, &all, &all, 0.0).expect("table");
        assert_eq!(table.len(), 1);
        assert_eq!(table.entries()[0].value, Complex::ONE);
        let rows = action_within(&space, &op, &all, false, DENSE_BUDGET, DENSE_BUDGET, false)
            .expect("rows");
        assert_eq!(
            rows.apply(&[Complex::ONE, Complex::ZERO]).expect("image"),
            [Complex::ZERO, Complex::ONE]
        );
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
            empty.sector().leaking(&space, from_ref(&h)),
            "Sector::leaking: the sector holds no state",
        );
    }
}
