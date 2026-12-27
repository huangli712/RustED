//
// Project : RustED
// File    : src/operators/product.rs
// Purpose : products of operator expressions at time zero
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::operators::{Elem, Expr, Term};

/// The sort key of an operator string.
type Key = Vec<(u8, usize, usize)>;

/// The product `x y` of the expressions at time 0: the operator strings
/// are concatenated in the order of the product, and equal strings are
/// summed.
pub(crate) fn product(x: &Expr, y: &Expr) -> Expr {
    let mut merged: BTreeMap<Key, (Vec<Elem>, Complex)> = BTreeMap::new();
    for tx in x.terms().iter() {
        for ty in y.terms().iter() {
            let mut ops = tx.ops.clone();
            ops.extend_from_slice(&ty.ops);
            let coef = tx.coef.at(0.0) * ty.coef.at(0.0);
            merged.entry(key(&ops)).or_insert((ops, Complex::ZERO)).1 += coef;
        }
    }
    Expr::from_terms(
        merged
            .into_values()
            .filter(|(_, coef)| *coef != Complex::ZERO)
            .map(|(ops, coef)| Term::new(coef, ops))
            .collect(),
    )
}

/// The sort key of the operator string `ops`: the kind, the factor and
/// the projected occupation of each elementary operator.
fn key(ops: &[Elem]) -> Key {
    ops.iter()
        .map(|op| match op {
            Elem::Annihilate(id) => (0, id.index(), 0),
            Elem::Create(id) => (1, id.index(), 0),
            Elem::Number(id) => (2, id.index(), 0),
            Elem::Project(id, v) => (3, id.index(), *v),
            Elem::Splus(id) => (4, id.index(), 0),
            Elem::Sminus(id) => (5, id.index(), 0),
            Elem::Sz(id) => (6, id.index(), 0),
        })
        .collect()
}
