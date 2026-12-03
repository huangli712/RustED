//
// Project : RustED (风荷)
// File    : src/ops/apply.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the action of elementary operators and operator products
//           on a Fock state
//

use crate::basis::{Factor, Space, State};
use crate::complex::Complex;
use crate::ops::Elem;

/// Occupation of `slot` in `state`.
pub(crate) fn occupation(space: &Space, slot: usize, state: State) -> usize {
    let mask = (1u128 << space.width(slot)) - 1;
    ((state >> space.offset(slot)) & mask) as usize
}

/// Jordan-Wigner sign `(-1)^{n_below}` of acting on the fermion at bit
/// `off`.
fn sign(state: State, off: u32) -> f64 {
    let odd = (state & ((1u128 << off) - 1)).count_ones() % 2 == 1;
    if odd { -1.0 } else { 1.0 }
}

/// Apply the elementary operator `elem` to the state `state` of
/// `space`: the resulting state and its amplitude, `None` when the
/// operator annihilates the state.
///
/// # Panics
/// Panics if `elem` does not act on the kind of factor it names (a
/// programming error; `Expr::transitions` validates the expression).
pub fn apply_elem(space: &Space, state: State, elem: Elem) -> Option<(State, Complex)> {
    let slot = space.slot(elem.factor());
    let off = space.offset(slot);
    let bit = 1u128 << off;
    let real = |x: f64| Some((state, Complex::new(x, 0.0)));
    match (elem, space.stored(slot)) {
        (Elem::Annihilate(_), Factor::Fermion { .. }) => {
            if state & bit == 0 {
                return None;
            }
            Some((state & !bit, Complex::new(sign(state, off), 0.0)))
        }
        (Elem::Create(_), Factor::Fermion { .. }) => {
            if state & bit != 0 {
                return None;
            }
            Some((state | bit, Complex::new(sign(state, off), 0.0)))
        }
        (Elem::Annihilate(_), Factor::Boson { .. }) => {
            let n = occupation(space, slot, state);
            if n == 0 {
                return None;
            }
            Some((state - bit, Complex::new((n as f64).sqrt(), 0.0)))
        }
        (Elem::Create(_), Factor::Boson { n_max, .. }) => {
            let n = occupation(space, slot, state);
            if n == *n_max {
                return None;
            }
            Some((state + bit, Complex::new(((n + 1) as f64).sqrt(), 0.0)))
        }
        (Elem::Number(_), Factor::Fermion { .. } | Factor::Boson { .. }) => {
            let n = occupation(space, slot, state);
            if n == 0 { None } else { real(n as f64) }
        }
        (Elem::Splus(_), Factor::Spin { s2, .. }) => {
            let m = occupation(space, slot, state);
            if m == *s2 {
                return None;
            }
            let amp = (((s2 - m) * (m + 1)) as f64).sqrt();
            Some((state + bit, Complex::new(amp, 0.0)))
        }
        (Elem::Sminus(_), Factor::Spin { s2, .. }) => {
            let m = occupation(space, slot, state);
            if m == 0 {
                return None;
            }
            let amp = ((m * (s2 - m + 1)) as f64).sqrt();
            Some((state - bit, Complex::new(amp, 0.0)))
        }
        (Elem::Sz(_), Factor::Spin { s2, .. }) => {
            let twice = 2 * occupation(space, slot, state);
            let sz = if twice >= *s2 {
                (twice - *s2) as f64
            } else {
                -((*s2 - twice) as f64)
            } / 2.0;
            if sz == 0.0 { None } else { real(sz) }
        }
        (Elem::Project(_, v), _) => {
            if occupation(space, slot, state) == v {
                Some((state, Complex::ONE))
            } else {
                None
            }
        }
        _ => panic!("apply_elem: {elem:?} does not act on this factor"),
    }
}

/// Apply the operator product `ops` (acting right-to-left) to the
/// state `state` of `space`.
///
/// # Panics
/// Panics if an operator does not act on the kind of factor it names.
pub fn apply_term(space: &Space, state: State, ops: &[Elem]) -> Option<(State, Complex)> {
    let mut current = state;
    let mut amplitude = Complex::ONE;
    for elem in ops.iter().rev() {
        let (next, factor) = apply_elem(space, current, *elem)?;
        current = next;
        amplitude *= factor;
    }
    Some((current, amplitude))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{FactorId, Spin};

    /// Fermions: creation carries the Jordan-Wigner sign of the modes
    /// below, annihilation the sign of the remaining lower modes.
    #[test]
    fn fermion_signs() {
        let ids: Vec<FactorId> = (0..3).map(FactorId::new).collect();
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
        let (s, z) = apply_elem(&space, 0b00, Elem::Create(ids[0])).expect("create");
        assert_eq!((s, z), (0b001, Complex::ONE));
        let (s, z) = apply_elem(&space, s, Elem::Create(ids[1])).expect("create");
        assert_eq!((s, z), (0b011, Complex::from(-1.0)));
        let (s, z) = apply_elem(&space, s, Elem::Create(ids[2])).expect("create");
        assert_eq!((s, z), (0b111, Complex::ONE));
        assert_eq!(apply_elem(&space, 0b111, Elem::Create(ids[0])), None);
        let (s, z) = apply_elem(&space, 0b111, Elem::Annihilate(ids[1])).expect("annihilate");
        assert_eq!((s, z), (0b101, Complex::from(-1.0)));
        assert_eq!(apply_elem(&space, 0b101, Elem::Number(ids[1])), None);
        assert_eq!(
            apply_elem(&space, 0b101, Elem::Number(ids[2])),
            Some((0b101, Complex::ONE))
        );
    }

    /// Products act right-to-left and multiply the amplitudes.
    #[test]
    fn products() {
        let space = Space::new(vec![
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 3,
            },
            Factor::Spin { site: 0, s2: 2 },
        ])
        .expect("Space::new");
        let (b, s) = (FactorId::new(0), FactorId::new(1));
        let (state, z) = apply_term(
            &space,
            0,
            &[Elem::Create(b), Elem::Create(b), Elem::Splus(s)],
        )
        .expect("term");
        assert_eq!(state, 0b01_10);
        assert!((z.re - 2.0).abs() < 1e-15);
        let pair = [Elem::Annihilate(b), Elem::Create(b)];
        assert_eq!(apply_term(&space, 0, &pair), Some((0, Complex::ONE)));
        let swapped = [Elem::Create(b), Elem::Annihilate(b)];
        assert_eq!(apply_term(&space, 0, &swapped), None);
    }
}
