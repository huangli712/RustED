//
// Project : RustED (风荷)
// File    : src/assembly/compile.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : elementary operators compiled against a space, and whole
//           expressions with their coefficients frozen at a time
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, Space, State};
use crate::operators::{Elem, Expr};
#[cfg(test)]
use crate::testing::{Stage, note};

/// An elementary operator with the bit offset and the parameters of its
/// factor resolved once: the same arithmetic as `apply_elem`, the
/// amplitude a real number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// Annihilate the fermion: `c`.
    Annihilate {
        /// Bit offset of the fermion.
        off: u32,
    },

    /// Create in the fermion: `c^dag`.
    Create {
        /// Bit offset of the fermion.
        off: u32,
    },

    /// Annihilate the boson: `b`. The largest occupation is carried
    /// along for the adjoint alone: the width of the field does not fix
    /// it.
    BosonAnnihilate {
        /// Bit offset of the occupation field.
        off: u32,

        /// Bit width of the occupation field.
        width: u32,

        /// Largest occupation of the boson.
        n_max: usize,
    },

    /// Create in the boson: `b^dag`.
    BosonCreate {
        /// Bit offset of the occupation field.
        off: u32,

        /// Bit width of the occupation field.
        width: u32,

        /// Largest occupation of the boson.
        n_max: usize,
    },

    /// Number operator `c^dag c` or `b^dag b`.
    Number {
        /// Bit offset of the occupation field.
        off: u32,

        /// Bit width of the occupation field.
        width: u32,
    },

    /// Spin raising operator `S^+`.
    Splus {
        /// Bit offset of the projection field.
        off: u32,

        /// Bit width of the projection field.
        width: u32,

        /// Twice the spin.
        s2: usize,
    },

    /// Spin lowering operator `S^-`.
    Sminus {
        /// Bit offset of the projection field.
        off: u32,

        /// Bit width of the projection field.
        width: u32,

        /// Twice the spin.
        s2: usize,
    },

    /// Spin projection `S^z`.
    Sz {
        /// Bit offset of the projection field.
        off: u32,

        /// Bit width of the projection field.
        width: u32,

        /// Twice the spin.
        s2: usize,
    },

    /// Project onto the occupation `value` of the factor.
    Project {
        /// Bit offset of the occupation field.
        off: u32,

        /// Bit width of the occupation field.
        width: u32,

        /// The occupation kept.
        value: usize,
    },
}

impl Step {
    /// The step of the elementary operator `elem` on its factor of
    /// `space`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput`, with the message of
    /// `Expr::transitions`, when `elem` names a factor outside `space` or
    /// does not act on the kind of factor it names.
    pub(super) fn new(space: &Space, elem: Elem) -> Result<Step, Error> {
        let id = elem.factor();
        if id.index() >= space.n_factors() {
            return Err(Error::InvalidInput(format!(
                "operator {elem:?} names factor {}, the space has {}",
                id.index(),
                space.n_factors()
            )));
        }
        let slot = space.slot(id);
        let off = space.offset(slot);
        let width = space.width(slot);
        let wrong = || {
            Error::InvalidInput(format!(
                "operator {elem:?} does not act on a {:?} factor",
                space.factor(id)
            ))
        };
        Ok(match (elem, space.stored(slot)) {
            (Elem::Annihilate(_), Factor::Fermion { .. }) => Step::Annihilate { off },
            (Elem::Create(_), Factor::Fermion { .. }) => Step::Create { off },
            (Elem::Annihilate(_), Factor::Boson { n_max, .. }) => Step::BosonAnnihilate {
                off,
                width,
                n_max: *n_max,
            },
            (Elem::Create(_), Factor::Boson { n_max, .. }) => Step::BosonCreate {
                off,
                width,
                n_max: *n_max,
            },
            (Elem::Number(_), Factor::Fermion { .. } | Factor::Boson { .. }) => {
                Step::Number { off, width }
            }
            (Elem::Splus(_), Factor::Spin { s2, .. }) => Step::Splus {
                off,
                width,
                s2: *s2,
            },
            (Elem::Sminus(_), Factor::Spin { s2, .. }) => Step::Sminus {
                off,
                width,
                s2: *s2,
            },
            (Elem::Sz(_), Factor::Spin { s2, .. }) => Step::Sz {
                off,
                width,
                s2: *s2,
            },
            (Elem::Project(_, value), _) => Step::Project { off, width, value },
            _ => return Err(wrong()),
        })
    }

    /// Apply the step to `state`: the resulting state and its real
    /// amplitude, `None` when the step annihilates the state. The
    /// arithmetic is that of `apply_elem`.
    pub(super) fn apply(&self, state: State) -> Option<(State, f64)> {
        // the occupation of the field of the step
        let field = |off: u32, width: u32| ((state >> off) & ((1u128 << width) - 1)) as usize;
        match *self {
            Step::Annihilate { off } => {
                let bit = 1u128 << off;
                if state & bit == 0 {
                    return None;
                }
                let odd = (state & (bit - 1)).count_ones() % 2 == 1;
                Some((state & !bit, if odd { -1.0 } else { 1.0 }))
            }
            Step::Create { off } => {
                let bit = 1u128 << off;
                if state & bit != 0 {
                    return None;
                }
                let odd = (state & (bit - 1)).count_ones() % 2 == 1;
                Some((state | bit, if odd { -1.0 } else { 1.0 }))
            }
            Step::BosonAnnihilate { off, width, .. } => {
                let n = field(off, width);
                if n == 0 {
                    return None;
                }
                Some((state - (1u128 << off), (n as f64).sqrt()))
            }
            Step::BosonCreate { off, width, n_max } => {
                let n = field(off, width);
                if n == n_max {
                    return None;
                }
                Some((state + (1u128 << off), ((n + 1) as f64).sqrt()))
            }
            Step::Number { off, width } => match field(off, width) {
                0 => None,
                n => Some((state, n as f64)),
            },
            Step::Splus { off, width, s2 } => {
                let m = field(off, width);
                if m == s2 {
                    return None;
                }
                Some((state + (1u128 << off), (((s2 - m) * (m + 1)) as f64).sqrt()))
            }
            Step::Sminus { off, width, s2 } => {
                let m = field(off, width);
                if m == 0 {
                    return None;
                }
                Some((state - (1u128 << off), ((m * (s2 - m + 1)) as f64).sqrt()))
            }
            Step::Sz { off, width, s2 } => {
                let twice = 2 * field(off, width);
                let sz = (if twice >= s2 {
                    (twice - s2) as f64
                } else {
                    -((s2 - twice) as f64)
                }) / 2.0;
                if sz == 0.0 { None } else { Some((state, sz)) }
            }
            Step::Project { off, width, value } => {
                if field(off, width) == value {
                    Some((state, 1.0))
                } else {
                    None
                }
            }
        }
    }

    /// The Hermitian conjugate step, by the rule of `Elem::dagger`.
    fn adjoint(&self) -> Step {
        match *self {
            Step::Annihilate { off } => Step::Create { off },
            Step::Create { off } => Step::Annihilate { off },
            Step::BosonAnnihilate { off, width, n_max } => Step::BosonCreate { off, width, n_max },
            Step::BosonCreate { off, width, n_max } => Step::BosonAnnihilate { off, width, n_max },
            Step::Splus { off, width, s2 } => Step::Sminus { off, width, s2 },
            Step::Sminus { off, width, s2 } => Step::Splus { off, width, s2 },
            step @ (Step::Number { .. } | Step::Sz { .. } | Step::Project { .. }) => step,
        }
    }
}

/// A term of an expression at a given time: its coefficient evaluated
/// once and its steps in the order of their action, the reverse of
/// `Term::ops`, as `apply_term` applies them.
#[derive(Debug, PartialEq)]
pub(super) struct CompiledTerm {
    /// The coefficient.
    pub coef: Complex,

    /// The steps, the first one applied first.
    pub steps: Vec<Step>,
}

/// The terms of `expr` at time `t` compiled against `space`.
///
/// # Errors
/// Returns the errors of `Expr::transitions`: `Error::InvalidInput` for
/// an operator that names a factor outside `space` or does not act on
/// the kind of factor it names, and for a non-finite coefficient, the
/// operators of the whole expression validated before the coefficients.
pub(super) fn compile(space: &Space, expr: &Expr, t: f64) -> Result<Vec<CompiledTerm>, Error> {
    for term in expr.terms().iter() {
        for elem in &term.ops {
            Step::new(space, *elem)?;
        }
    }
    let mut compiled = Vec::with_capacity(expr.terms().len());
    #[cfg(test)]
    note(Stage::Compilation);
    for term in expr.terms().iter() {
        let coef = term.coef.at(t);
        if !coef.is_finite() {
            return Err(Error::InvalidInput(
                "Expr::transitions: non-finite coefficient".to_owned(),
            ));
        }
        let mut steps = Vec::with_capacity(term.ops.len());
        for elem in term.ops.iter().rev() {
            steps.push(Step::new(space, *elem)?);
        }
        compiled.push(CompiledTerm { coef, steps });
    }
    Ok(compiled)
}

/// The adjoint of the compiled `terms`: the steps reversed and taken
/// adjoint one by one, the coefficients conjugated. The result of
/// `compile` on the adjoint expression, without evaluating a coefficient
/// a second time.
pub(super) fn adjoint_of(terms: &[CompiledTerm]) -> Vec<CompiledTerm> {
    terms
        .iter()
        .map(|term| CompiledTerm {
            coef: term.coef.conj(),
            steps: term.steps.iter().rev().map(|step| step.adjoint()).collect(),
        })
        .collect()
}

/// Apply the `steps` in their order to `state`: the state reached and
/// the product of the amplitudes, `None` when a step annihilates the
/// state, as `apply_term` does.
pub(super) fn chain(steps: &[Step], state: State) -> Option<(State, f64)> {
    let mut current = state;
    let mut amplitude = 1.0;
    for step in steps {
        let (next, factor) = step.apply(current)?;
        current = next;
        amplitude *= factor;
    }
    Some((current, amplitude))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use fir::rng::{Lcg, Rng};

    use crate::hilbert::{FactorId, Sector, Spin};
    use crate::operators::{Coef, Term};

    use crate::assembly::{apply_elem, apply_term};

    /// Two fermions, a boson with at most two bosons and a spin 1: the
    /// space and the identifiers of its factors in this order.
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
            Factor::Spin { site: 0, s2: 2 },
        ])
        .expect("Space::new");
        (space, ids)
    }

    /// The elementary operators that act on the mixed space.
    fn elems(ids: &[FactorId]) -> Vec<Elem> {
        let [f, g, b, s] = [ids[0], ids[1], ids[2], ids[3]];
        vec![
            Elem::Annihilate(f),
            Elem::Create(f),
            Elem::Annihilate(g),
            Elem::Create(g),
            Elem::Annihilate(b),
            Elem::Create(b),
            Elem::Number(f),
            Elem::Number(b),
            Elem::Project(f, 1),
            Elem::Project(b, 2),
            Elem::Project(s, 1),
            Elem::Splus(s),
            Elem::Sminus(s),
            Elem::Sz(s),
        ]
    }

    /// A non-finite coefficient, an operator outside the space and an
    /// operator on the wrong kind of factor are refused by `compile`;
    /// the operators are validated before the coefficients.
    #[test]
    fn compile_refuses_invalid_expressions() {
        let (space, ids) = mixed();
        let nan = Expr::new(Complex::new(f64::NAN, 0.0), vec![Elem::Number(ids[0])]);
        let err = compile(&space, &nan, 0.0).expect_err("non-finite");
        assert_eq!(
            err,
            Error::InvalidInput("Expr::transitions: non-finite coefficient".to_owned())
        );
        let outside = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(9))]);
        assert!(matches!(
            compile(&space, &outside, 0.0),
            Err(Error::InvalidInput(_))
        ));
        // the operator of the second term before the coefficient of the first
        let both = nan + outside;
        let err = compile(&space, &both, 0.0).expect_err("operator first");
        assert!(err.to_string().contains("names factor 9"), "{err}");
        let time = Expr::from_terms(vec![Term {
            coef: Coef::Time(Arc::new(|t| Complex::new(1.0 / t, 0.0))),
            ops: vec![Elem::Number(ids[0])],
        }]);
        assert_eq!(compile(&space, &time, 1.0).expect("finite at 1").len(), 1);
        assert!(matches!(
            compile(&space, &time, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Over every state of the mixed space, every elementary operator
    /// gives the same state and amplitude as `apply_elem`, `None`
    /// included; the imaginary part of the original amplitude is a zero.
    #[test]
    fn the_steps_are_the_elementary_operators() {
        let (space, ids) = mixed();
        for elem in elems(&ids) {
            let step = Step::new(&space, elem).expect("step");
            for state in 0..space.dim() as State {
                match (step.apply(state), apply_elem(&space, state, elem)) {
                    (None, None) => {}
                    (Some((next, amplitude)), Some((expected, z))) => {
                        assert_eq!(next, expected, "{elem:?} on {state:#x}");
                        assert_eq!(
                            amplitude.to_bits(),
                            z.re.to_bits(),
                            "{elem:?} on {state:#x}"
                        );
                        assert_eq!(z.im, 0.0, "{elem:?} on {state:#x}");
                    }
                    (found, expected) => {
                        panic!("{elem:?} on {state:#x}: {found:?} against {expected:?}")
                    }
                }
            }
        }
    }

    /// An operator outside the space or on the wrong kind of factor is
    /// refused with the error of `Expr::transitions`.
    #[test]
    fn the_steps_refuse_what_the_expression_refuses() {
        let (space, ids) = mixed();
        let all = Sector::new(&space, &[]).expect("sector");
        for elem in [
            Elem::Number(FactorId::new(4)),
            Elem::Annihilate(ids[3]),
            Elem::Splus(ids[0]),
            Elem::Splus(ids[2]),
            Elem::Number(ids[3]),
        ] {
            let expected = Expr::new(Complex::ONE, vec![elem])
                .transitions(&space, &all, &all, 0.0)
                .expect_err("refused");
            assert_eq!(Step::new(&space, elem), Err(expected));
        }
    }

    /// The adjoint of the compiled terms is the compiled adjoint
    /// expression, steps and coefficients bit for bit: fermions, bosons,
    /// spins, constant and time-dependent coefficients.
    #[test]
    fn the_adjoint_of_the_compiled_terms_is_the_compiled_adjoint() {
        let (space, ids) = mixed();
        let [f, g, b, s] = [ids[0], ids[1], ids[2], ids[3]];
        let expr = Expr::from_terms(vec![
            Term::new(
                Complex::new(0.3, -0.7),
                vec![Elem::Create(f), Elem::Annihilate(g)],
            ),
            Term {
                coef: Coef::Time(Arc::new(|t| Complex::from_polar(1.0 + t, 2.0 * t))),
                ops: vec![Elem::Annihilate(b), Elem::Create(b), Elem::Create(b)],
            },
            Term::new(
                Complex::from_polar(2.0, 0.4),
                vec![Elem::Splus(s), Elem::Sz(s)],
            ),
            Term::new(Complex::ONE, vec![Elem::Sminus(s), Elem::Project(b, 1)]),
            Term::new(Complex::I, vec![Elem::Number(f), Elem::Number(g)]),
        ]);
        for t in [0.0, 0.3, 1.7] {
            let compiled = compile(&space, &expr, t).expect("compiled");
            let direct = compile(&space, &expr.dagger(), t).expect("compiled adjoint");
            assert_eq!(adjoint_of(&compiled), direct);
            assert_eq!(adjoint_of(&direct), compiled);
        }
    }

    /// The chain of the steps of a compiled term is `apply_term`: the
    /// same state, the amplitude the real part of the original one, and
    /// the coefficient times either the same number.
    #[test]
    fn the_chain_of_steps_is_the_term() {
        let (space, ids) = mixed();
        let pool = elems(&ids);
        let mut noise = Lcg::new(0x2545_F491_4F6C_DD1D);
        let mut next = move || (noise.next_u64() >> 11) as usize;
        for length in [2usize, 3] {
            for _ in 0..400 {
                let ops: Vec<Elem> = (0..length).map(|_| pool[next() % pool.len()]).collect();
                let coef = Complex::new(
                    (next() % 17) as f64 / 3.0 - 2.5,
                    (next() % 13) as f64 / 4.0 - 1.5,
                );
                let term = Term::new(coef, ops.clone());
                let expr = Expr::from_terms(vec![term.clone()]);
                let compiled = compile(&space, &expr, 0.0).expect("compiled");
                assert_eq!(compiled.len(), 1);
                for state in 0..space.dim() as State {
                    let mut current = state;
                    let mut amplitude = 1.0;
                    let mut alive = true;
                    for step in &compiled[0].steps {
                        match step.apply(current) {
                            Some((after, factor)) => {
                                current = after;
                                amplitude *= factor;
                            }
                            None => {
                                alive = false;
                                break;
                            }
                        }
                    }
                    let found = alive.then_some((current, amplitude));
                    match (found, apply_term(&space, state, &term.ops)) {
                        (None, None) => {}
                        (Some((after, amplitude)), Some((expected, z))) => {
                            assert_eq!(after, expected, "{ops:?}");
                            assert_eq!(amplitude.to_bits(), z.re.to_bits(), "{ops:?}");
                            assert_eq!(z.im, 0.0);
                            assert_eq!(coef * Complex::from(amplitude), coef * z, "{ops:?}");
                        }
                        (found, expected) => {
                            panic!("{ops:?} on {state:#x}: {found:?} against {expected:?}")
                        }
                    }
                }
            }
        }
    }
}
