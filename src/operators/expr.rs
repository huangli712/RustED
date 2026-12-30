//
// Project : RustED (风荷)
// File    : src/operators/expr.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator expressions: coefficients, terms and the constructor
//           combinators
//

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::ops::{Add, Sub};
use std::sync::Arc;

use fir::complex::Complex;

use crate::hilbert::{Sector, Space};
use crate::operators::table::CachedTransitions;
use crate::operators::{Elem, TransitionTable};

use crate::operators::normalize::canonical;

/// The coefficient of a term.
#[derive(Clone)]
pub enum Coef {
    /// A time-independent coefficient.
    Const(Complex),

    /// A time-dependent coefficient `f(t)`.
    Time(Arc<dyn Fn(f64) -> Complex + Send + Sync>),
}

impl Debug for Coef {
    /// Write the constant or the time the coefficient is read at.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Coef::Const(z) => f.debug_tuple("Const").field(z).finish(),
            Coef::Time(_) => f
                .debug_tuple("Time")
                .field(&format_args!("<function>"))
                .finish(),
        }
    }
}

impl Coef {
    /// The coefficient at time `t`.
    pub fn at(&self, t: f64) -> Complex {
        match self {
            Coef::Const(z) => *z,
            Coef::Time(f) => f(t),
        }
    }

    /// The coefficient with the function `f` applied to its value at
    /// every time.
    fn mapped(&self, f: impl Fn(Complex) -> Complex + Send + Sync + 'static) -> Coef {
        match self {
            Coef::Const(z) => Coef::Const(f(*z)),
            Coef::Time(g) => {
                let g = Arc::clone(g);
                Coef::Time(Arc::new(move |t| f(g(t))))
            }
        }
    }

    /// Scale the coefficient by the sign of a fermionic permutation.
    fn signed(&self, sign: f64) -> Coef {
        if sign > 0.0 {
            self.clone()
        } else {
            self.mapped(|z| -z)
        }
    }

    /// The sum of the coefficients of two like terms.
    fn added(self, other: Coef) -> Coef {
        match (self, other) {
            (Coef::Const(x), Coef::Const(y)) => Coef::Const(x + y),
            (Coef::Const(x), Coef::Time(g)) => Coef::Time(Arc::new(move |t| x + g(t))),
            (Coef::Time(f), Coef::Const(y)) => Coef::Time(Arc::new(move |t| f(t) + y)),
            (Coef::Time(f), Coef::Time(g)) => Coef::Time(Arc::new(move |t| f(t) + g(t))),
        }
    }
}

/// A term `coef * ops[0] * ops[1] * ...`; the operator product acts
/// right-to-left.
#[derive(Clone, Debug)]
pub struct Term {
    /// The coefficient.
    pub coef: Coef,

    /// The ordered operator product.
    pub ops: Vec<Elem>,
}

impl Term {
    /// The term `coef` times the operator product `ops`.
    pub fn new(coef: Complex, ops: Vec<Elem>) -> Term {
        Term {
            coef: Coef::Const(coef),
            ops,
        }
    }

    /// The Hermitian conjugate term.
    pub fn dagger(&self) -> Term {
        Term {
            coef: self.coef.mapped(Complex::conj),
            ops: self.ops.iter().rev().map(|op| op.dagger()).collect(),
        }
    }
}

/// An operator expression: a sum of terms.
#[derive(Clone, Default)]
pub struct Expr {
    /// The terms of the sum.
    terms: Vec<Term>,

    /// Transition table precomputed for the block of one sector, if any.
    cache: Option<CachedTransitions>,
}

impl Debug for Expr {
    /// Write the terms and whether a transition table is kept.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Expr")
            .field("terms", &self.terms)
            .field("cached", &self.cache.is_some())
            .finish()
    }
}

impl Expr {
    /// The sum of `terms`.
    pub fn from_terms(terms: Vec<Term>) -> Expr {
        Expr { terms, cache: None }
    }

    /// The terms of the sum.
    pub fn terms(&self) -> &[Term] {
        &self.terms
    }

    /// The expression with the single term `coef` times `ops`.
    pub fn new(coef: Complex, ops: Vec<Elem>) -> Expr {
        Expr::from_terms(vec![Term::new(coef, ops)])
    }

    /// The expression scaled by `z`.
    pub fn scale(self, z: Complex) -> Expr {
        Expr::from_terms(
            self.terms
                .into_iter()
                .map(|term| Term {
                    coef: term.coef.mapped(move |c| c * z),
                    ops: term.ops,
                })
                .collect(),
        )
    }

    /// Whether a coefficient of the expression depends on the time.
    pub fn is_time_dependent(&self) -> bool {
        self.terms
            .iter()
            .any(|term| matches!(term.coef, Coef::Time(_)))
    }

    /// The expression with every coefficient evaluated at the time `t`
    /// and held constant from then on: the operator at `t`, `h(t)`,
    /// frozen at `t`. A transition table the expression keeps is kept
    /// when no coefficient depends on the time and dropped when one
    /// does: a table built of a time-dependent expression holds at one
    /// time alone.
    pub fn freeze(self, t: f64) -> Expr {
        if !self.is_time_dependent() {
            return self;
        }
        Expr::from_terms(
            self.terms
                .into_iter()
                .map(|term| Term {
                    coef: Coef::Const(term.coef.at(t)),
                    ops: term.ops,
                })
                .collect(),
        )
    }

    /// The expression frozen at the time `t` as by `freeze`, the
    /// expression itself being left as it is.
    pub fn frozen_at(&self, t: f64) -> Expr {
        self.clone().freeze(t)
    }

    /// The transition table precomputed for the block `from -> to` of
    /// `space`, when the expression carries one for exactly this block.
    pub(crate) fn cached_transitions(
        &self,
        space: &Space,
        from: &Sector,
        to: &Sector,
    ) -> Option<&TransitionTable> {
        self.cache
            .as_ref()
            .filter(|cached| cached.matches(space, from, to))
            .map(|cached| cached.table())
    }

    /// The expression keeping the transition `table` of its block on the
    /// `sector` of `space` at every time: the table is never built again,
    /// for the expressions whose block comes already assembled. `freeze`
    /// keeps it only while no coefficient depends on the time.
    pub(crate) fn with_table(
        mut self,
        space: &Space,
        sector: &Sector,
        table: TransitionTable,
    ) -> Expr {
        self.cache = Some(CachedTransitions {
            space: space.clone(),
            states: sector.states().to_vec(),
            table,
        });
        self
    }

    /// The expression in canonical form: the operators of every term
    /// grouped by factor, vanishing terms dropped and like terms merged.
    /// Like terms keep the place of their first appearance.
    ///
    /// Terms naming an unknown factor are left untouched (they are
    /// reported by `Expr::transitions`).
    pub fn normalize(&self, space: &Space) -> Expr {
        let mut merged: Vec<Term> = Vec::new();
        let mut place: HashMap<Vec<Elem>, usize> = HashMap::new();
        for term in &self.terms {
            let Some((ops, sign)) = canonical(space, &term.ops) else {
                continue;
            };
            let coef = term.coef.signed(sign);
            if let Some(&k) = place.get(&ops) {
                merged[k].coef = merged[k].coef.clone().added(coef);
            } else {
                place.insert(ops.clone(), merged.len());
                merged.push(Term { coef, ops });
            }
        }
        merged.retain(|term| !matches!(term.coef, Coef::Const(z) if z == Complex::ZERO));
        Expr::from_terms(merged)
    }

    /// The Hermitian conjugate expression.
    pub fn dagger(&self) -> Expr {
        Expr::from_terms(self.terms.iter().map(Term::dagger).collect())
    }

    /// Number of terms.
    pub fn n_terms(&self) -> usize {
        self.terms.len()
    }
}

impl Add for Expr {
    /// The sum is an expression.
    type Output = Expr;

    /// The concatenation of the terms.
    ///
    /// `rhs` is the right-hand side.
    fn add(self, rhs: Expr) -> Expr {
        let mut terms = self.terms;
        terms.extend(rhs.terms);
        Expr::from_terms(terms)
    }
}

impl Sub for Expr {
    /// The difference is an expression.
    type Output = Expr;

    /// The sum with the negated right-hand side.
    ///
    /// `rhs` is the right-hand side.
    fn sub(self, rhs: Expr) -> Expr {
        self + rhs.scale(Complex::from(-1.0))
    }
}

/// The constant operator expression `z` times the identity.
pub fn constant(z: Complex) -> Expr {
    Expr::from_terms(vec![Term::new(z, Vec::new())])
}

/// The Hermitian pair of the operator product `O = ops[0] * ops[1] * ...`,
/// `coef^* * O^dag + coef * O`, the conjugated term first.
pub fn hermitian_pair(coef: Complex, ops: &[Elem]) -> Expr {
    let term = Term::new(coef, ops.to_vec());
    Expr::from_terms(vec![term.dagger(), term])
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::{Factor, FactorId, Spin};

    /// Add, scale and conjugate combine the terms as expected.
    #[test]
    fn add_scale_and_dagger() {
        let a = FactorId::new(0);
        let h = Expr::new(Complex::from(2.0), vec![Elem::Number(a)])
            + Expr::new(Complex::from(3.0), vec![Elem::Number(a)]);
        assert_eq!(h.n_terms(), 2);
        let scaled = h.clone().scale(Complex::from(0.5));
        assert_eq!(scaled.terms[0].coef.at(0.0), Complex::from(1.0));
        let d = h.dagger();
        assert_eq!(d.terms[1].coef.at(0.0), Complex::from(3.0));
        let (a, a1) = (FactorId::new(0), FactorId::new(1));
        let hop = Expr::new(
            Complex::from(1.0),
            vec![Elem::Create(a), Elem::Annihilate(a1)],
        );
        let hd = hop.dagger();
        assert_eq!(hd.terms[0].ops, [Elem::Create(a1), Elem::Annihilate(a)]);
        let diff = h.clone() - h;
        assert_eq!(diff.n_terms(), 4);
    }

    /// Hermitian pairs hold the conjugated, reversed operator product.
    #[test]
    fn hermitian_pairs() {
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let pair = hermitian_pair(Complex::from(1.5), &[Elem::Create(a), Elem::Annihilate(b)]);
        assert_eq!(pair.n_terms(), 2);
        assert_eq!(pair.terms[0].ops, [Elem::Create(b), Elem::Annihilate(a)]);
        assert_eq!(pair.terms[1].ops, [Elem::Create(a), Elem::Annihilate(b)]);
        assert_eq!(pair.terms[0].coef.at(0.0), Complex::from(1.5));
        let c = hermitian_pair(Complex::new(0.0, 1.0), &[Elem::Number(a)]);
        assert_eq!(c.terms[0].coef.at(0.0), Complex::new(0.0, -1.0));
        assert_eq!(c.terms[1].coef.at(0.0), Complex::new(0.0, 1.0));
    }

    /// Time-dependent coefficients evaluate and conjugate correctly.
    #[test]
    fn time_dependent_coefficients() {
        let a = FactorId::new(0);
        let term = Term {
            coef: Coef::Time(Arc::new(|t| Complex::new(t, -t))),
            ops: vec![Elem::Number(a)],
        };
        assert_eq!(term.coef.at(2.0), Complex::new(2.0, -2.0));
        let d = term.dagger();
        assert_eq!(d.coef.at(2.0), Complex::new(2.0, 2.0));
        let e = Expr::from_terms(vec![term]).scale(Complex::from(2.0));
        assert_eq!(e.terms[0].coef.at(1.0), Complex::new(2.0, -2.0));
        assert_eq!(constant(Complex::ONE).terms[0].ops.len(), 0);
    }

    /// A frozen expression holds its coefficients at the time it was
    /// frozen at, whatever the time they are read at, and leaves the
    /// expression it comes from as it is. A transition table the
    /// expression keeps is kept when no coefficient depends on the time
    /// and dropped when one does: a table built of a time-dependent
    /// expression holds at one time alone.
    #[test]
    fn a_frozen_expression_holds_its_coefficients() {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let a = FactorId::new(0);
        let timed = Expr::from_terms(vec![
            Term {
                coef: Coef::Time(Arc::new(|t| Complex::new(t, -t))),
                ops: vec![Elem::Number(a)],
            },
            Term::new(Complex::from(2.0), vec![Elem::Number(a)]),
        ]);
        let frozen = timed.clone().freeze(1.5);
        assert_eq!(frozen.n_terms(), 2);
        for t in [0.0, 1.5, 7.0] {
            assert_eq!(frozen.terms()[0].coef.at(t), Complex::new(1.5, -1.5));
            assert_eq!(frozen.terms()[1].coef.at(t), Complex::from(2.0));
        }
        assert_eq!(frozen.terms()[0].ops, [Elem::Number(a)]);
        assert_eq!(timed.terms()[0].coef.at(2.0), Complex::new(2.0, -2.0));
        let clone = timed.frozen_at(1.5);
        assert_eq!(clone.terms()[0].coef.at(0.0), Complex::new(1.5, -1.5));
        assert_eq!(clone.terms()[1].coef.at(0.0), Complex::from(2.0));
        assert!(timed.is_time_dependent());
        assert!(!frozen.is_time_dependent());

        // a transition table of the whole sector on each expression
        let table = timed
            .transitions(&space, &sector, &sector, 0.0)
            .expect("table");
        let timed = timed.with_table(&space, &sector, table);
        let plain = Expr::new(Complex::from(2.0), vec![Elem::Number(a)]);
        let table = plain
            .transitions(&space, &sector, &sector, 0.0)
            .expect("table");
        let plain = plain.with_table(&space, &sector, table);
        let frozen = timed.freeze(1.0);
        assert!(
            frozen
                .cached_transitions(&space, &sector, &sector)
                .is_none(),
            "a table built of a time-dependent coefficient was kept"
        );
        let frozen = plain.frozen_at(1.0);
        assert!(
            frozen
                .cached_transitions(&space, &sector, &sector)
                .is_some(),
            "the table was dropped by freezing a clone"
        );
        let frozen = plain.freeze(1.0);
        assert!(
            frozen
                .cached_transitions(&space, &sector, &sector)
                .is_some(),
            "the table of an expression without time dependence was dropped"
        );
    }

    /// Like terms are merged into the place of their first appearance,
    /// the terms between kept in their order, and a term cancelling out
    /// is dropped.
    #[test]
    fn like_terms_keep_the_place_of_their_first_appearance() {
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let expr = Expr::from_terms(vec![
            Term::new(Complex::from(1.0), vec![Elem::Number(a)]),
            Term::new(Complex::ONE, vec![Elem::Number(b)]),
            Term::new(Complex::from(2.0), vec![Elem::Number(a)]),
            Term::new(Complex::from(-3.0), vec![Elem::Number(a)]),
            Term::new(Complex::ONE, vec![Elem::Number(b)]),
        ]);
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("space");
        let merged = expr.normalize(&space);
        assert_eq!(merged.n_terms(), 1);
        assert_eq!(merged.terms()[0].ops, [Elem::Number(b)]);
        assert_eq!(merged.terms()[0].coef.at(0.0), Complex::from(2.0));
        let text = format!("{expr:?}");
        assert!(
            text.starts_with("Expr { terms: [Term { coef: Const("),
            "{text}"
        );
        assert!(text.contains("cached: false"), "{text}");
        assert_eq!(
            format!("{:?}", Coef::Time(Arc::new(|t| Complex::from(t)))),
            "Time(<function>)"
        );
    }
}
