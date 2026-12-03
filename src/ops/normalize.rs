//
// Project : RustED (风荷)
// File    : src/ops/normalize.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : canonical form of an expression: operators grouped by
//           factor and like terms merged
//

use std::sync::Arc;

use crate::basis::{Factor, Space};
use crate::complex::Complex;
use crate::ops::{Coef, Elem, Expr, Term};

impl Expr {
    /// The expression in canonical form: the operators of every term
    /// grouped by factor, vanishing terms dropped and like terms merged.
    ///
    /// Terms naming an unknown factor are left untouched (they are
    /// reported by `Expr::transitions`).
    pub fn normalize(&self, space: &Space) -> Expr {
        let mut merged: Vec<Term> = Vec::new();
        for term in &self.terms {
            let Some(term) = canonical(space, term) else {
                continue;
            };
            match merged.iter_mut().find(|other| other.ops == term.ops) {
                Some(other) => other.coef = added(other.coef.clone(), term.coef),
                None => merged.push(term),
            }
        }
        merged.retain(|term| !matches!(term.coef, Coef::Const(z) if z == Complex::ZERO));
        Expr::from_terms(merged)
    }
}

/// Whether `elem` changes the occupation of a fermionic factor (the
/// only operators that anticommute).
fn is_fermionic(space: &Space, elem: &Elem) -> bool {
    matches!(elem, Elem::Annihilate(_) | Elem::Create(_))
        && matches!(space.factor(elem.factor()), Factor::Fermion { .. })
}

/// Scale `coef` by the sign `sign`.
fn signed(sign: f64, coef: &Coef) -> Coef {
    if sign > 0.0 {
        coef.clone()
    } else {
        match coef {
            Coef::Const(z) => Coef::Const(-*z),
            Coef::Time(f) => {
                let f = Arc::clone(f);
                Coef::Time(Arc::new(move |t| -f(t)))
            }
        }
    }
}

/// The sum `a + b` of two coefficients.
fn added(a: Coef, b: Coef) -> Coef {
    match (a, b) {
        (Coef::Const(x), Coef::Const(y)) => Coef::Const(x + y),
        (Coef::Const(x), Coef::Time(g)) => Coef::Time(Arc::new(move |t| x + g(t))),
        (Coef::Time(f), Coef::Const(y)) => Coef::Time(Arc::new(move |t| f(t) + y)),
        (Coef::Time(f), Coef::Time(g)) => Coef::Time(Arc::new(move |t| f(t) + g(t))),
    }
}

/// Whether a product of operators on one fermionic factor vanishes: an
/// operator hits an occupation known for sure (applied right-to-left).
fn vanishes(block: &[Elem]) -> bool {
    // Occupation known for sure: `None` unknown, `Some(false)` empty
    // and `Some(true)` occupied.
    let mut known: Option<bool> = None;
    for elem in block.iter().rev() {
        match elem {
            Elem::Annihilate(_) => {
                if known == Some(false) {
                    return true;
                }
                known = Some(false);
            }
            Elem::Create(_) => {
                if known == Some(true) {
                    return true;
                }
                known = Some(true);
            }
            Elem::Number(_) => {
                if known == Some(false) {
                    return true;
                }
            }
            Elem::Project(_, v) => {
                if *v > 1 {
                    return true;
                }
                let full = *v == 1;
                if known == Some(!full) {
                    return true;
                }
                known = Some(full);
            }
            _ => {}
        }
    }
    false
}

/// The term in canonical form: the operators grouped by factor (the
/// groups in storage order, the operators inside a group in their
/// original order), the sign of the regrouping of the fermionic ladder
/// operators, `None` for a term that vanishes.
fn canonical(space: &Space, term: &Term) -> Option<Term> {
    if term
        .ops
        .iter()
        .any(|e| e.factor().index() >= space.n_factors())
    {
        return Some(term.clone());
    }
    let mut groups: Vec<Vec<(usize, Elem)>> = vec![Vec::new(); space.n_factors()];
    for (i, elem) in term.ops.iter().enumerate() {
        groups[space.slot(elem.factor())].push((i, *elem));
    }
    let mut position = vec![0; term.ops.len()];
    let mut ops = Vec::with_capacity(term.ops.len());
    let flat: Vec<(usize, Elem)> = groups.iter().flatten().copied().collect();
    for (index, (i, elem)) in flat.into_iter().enumerate() {
        position[i] = index;
        ops.push(elem);
    }

    let ladder: Vec<usize> = (0..term.ops.len())
        .filter(|i| is_fermionic(space, &term.ops[*i]))
        .map(|i| position[i])
        .collect();
    let mut sign = 1.0;
    for p in 0..ladder.len() {
        for q in p + 1..ladder.len() {
            if ladder[p] > ladder[q] {
                sign = -sign;
            }
        }
    }
    for (slot, group) in groups.iter().enumerate() {
        if matches!(space.stored(slot), Factor::Fermion { .. }) {
            let block: Vec<Elem> = group.iter().map(|(_, elem)| *elem).collect();
            if vanishes(&block) {
                return None;
            }
        }
    }
    Some(Term {
        coef: signed(sign, &term.coef),
        ops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector, Spin};

    /// Two fermions, a boson with three levels and a spin 1/2.
    fn mixed() -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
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
                n_max: 2,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("Space::new");
        (space, ids)
    }

    /// Regrouped ladder operators pick up the Jordan-Wigner sign and
    /// like terms add up.
    #[test]
    fn like_terms_merge() {
        let (space, ids) = mixed();
        let expr = Expr::new(
            Complex::from(1.0),
            vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])],
        ) + Expr::new(
            Complex::from(2.0),
            vec![Elem::Annihilate(ids[1]), Elem::Create(ids[0])],
        ) + Expr::new(Complex::from(1.0), vec![Elem::Number(ids[0])])
            + Expr::new(Complex::from(1.0), vec![Elem::Number(ids[0])]);
        let normalized = expr.normalize(&space);
        assert_eq!(normalized.n_terms(), 2);
        let hop = normalized
            .terms
            .iter()
            .find(|term| term.ops.len() == 2)
            .expect("hopping term");
        assert_eq!(hop.ops, [Elem::Create(ids[0]), Elem::Annihilate(ids[1])]);
        assert_eq!(hop.coef.at(0.0), Complex::from(-1.0));
        let number = normalized
            .terms
            .iter()
            .find(|term| term.ops.len() == 1)
            .expect("number term");
        assert_eq!(number.coef.at(0.0), Complex::from(2.0));
    }

    /// Operators on one factor keep their order: `c n` survives while
    /// `n c` and a projector onto a second fermion level vanish.
    #[test]
    fn same_factor_order_is_kept() {
        let (space, ids) = mixed();
        let keep = Expr::new(
            Complex::ONE,
            vec![Elem::Annihilate(ids[0]), Elem::Number(ids[0])],
        );
        assert_eq!(keep.normalize(&space).n_terms(), 1);
        let drop = Expr::new(
            Complex::ONE,
            vec![Elem::Number(ids[0]), Elem::Annihilate(ids[0])],
        );
        assert_eq!(drop.normalize(&space).n_terms(), 0);
        let misplaced = Expr::new(Complex::ONE, vec![Elem::Project(ids[0], 2)]);
        assert_eq!(misplaced.normalize(&space).n_terms(), 0);
    }

    /// Vanishing products and cancelling terms disappear.
    #[test]
    fn vanishing_terms_are_dropped() {
        let (space, ids) = mixed();
        let expr = Expr::new(
            Complex::ONE,
            vec![Elem::Annihilate(ids[0]), Elem::Annihilate(ids[0])],
        ) + Expr::new(Complex::ONE, vec![Elem::Number(ids[0])])
            + Expr::new(Complex::ONE, vec![Elem::Number(ids[0])])
            - Expr::new(Complex::ONE, vec![Elem::Number(ids[0])]);
        let normalized = expr.normalize(&space);
        assert_eq!(normalized.n_terms(), 1);
        assert_eq!(normalized.terms[0].ops, [Elem::Number(ids[0])]);
    }

    /// Normalization keeps the transition tables, for random operator
    /// products over fermions, bosons and spins.
    #[test]
    fn normalization_keeps_transition_tables() {
        let (space, ids) = mixed();
        let all = Sector::new(&space, &[]).expect("sector");
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut pick = move |n: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 33) as usize % n
        };
        let mut terms = Vec::new();
        for _ in 0..60 {
            let mut ops = Vec::new();
            for _ in 0..=pick(4) {
                let id = ids[pick(4)];
                let elem = if id == ids[3] {
                    match pick(4) {
                        0 => Elem::Splus(id),
                        1 => Elem::Sminus(id),
                        2 => Elem::Sz(id),
                        _ => Elem::Project(id, pick(3)),
                    }
                } else {
                    match pick(4) {
                        0 => Elem::Annihilate(id),
                        1 => Elem::Create(id),
                        2 => Elem::Number(id),
                        _ => Elem::Project(id, pick(3)),
                    }
                };
                ops.push(elem);
            }
            terms.push(Term::new(
                Complex::new(pick(100) as f64 - 50.0, pick(100) as f64 - 50.0),
                ops,
            ));
        }
        let expr = Expr::from_terms(terms);
        let normalized = expr.normalize(&space);
        let before = expr.transitions(&space, &all, &all, 0.0).expect("table");
        let after = normalized
            .transitions(&space, &all, &all, 0.0)
            .expect("table");
        assert_eq!(before.entries().len(), after.entries().len());
        for (x, y) in before.entries().iter().zip(after.entries()) {
            assert_eq!((x.row, x.col), (y.row, y.col));
            assert!(
                (x.value - y.value).abs() <= 1e-13 * (1.0 + y.value.abs()),
                "{x:?} vs {y:?}"
            );
        }
    }

    /// Terms naming an unknown factor pass through untouched.
    #[test]
    fn unknown_factors_pass_through() {
        let (space, _) = mixed();
        let expr = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(9))]);
        let normalized = expr.normalize(&space);
        assert_eq!(normalized.n_terms(), 1);
        assert_eq!(normalized.terms[0].ops, expr.terms[0].ops);
        assert_eq!(normalized.terms[0].coef.at(0.0), Complex::ONE);
        let all = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        assert!(
            expr.transitions(&space, &all, &all, 0.0)
                .expect_err("unknown")
                .to_string()
                .contains("names factor 9")
        );
    }
}
