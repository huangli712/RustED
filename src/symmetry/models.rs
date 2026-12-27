//
// Project : RustED (风荷)
// File    : src/symmetry/models.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Z2 symmetries of the models: the spin inversion and the
//           particle-hole transformation as lists of factors
//

use fir::complex::Complex;

use crate::hilbert::FactorId;
use crate::operators::{Elem, Expr, Term};

/// The factors of the spin inversion `exp(-i pi S_x)` exchanging the
/// modes of each pair `(up, down)`: per pair the projectors onto the
/// empty and the doubly occupied states and `-i` times the two
/// exchanges, `1 - n_up - n_down + 2 n_up n_down - i (c^dag_down c_up +
/// c^dag_up c_down)`. The exchanges carry the phase of the rotation:
/// a mere swap of the modes is not a symmetry when a site can be
/// doubly occupied. The product squares to `(-1)^N`: an involution on
/// the sectors of even particle number, as the spin-zero ones.
pub fn spin_inversion(pairs: &[(FactorId, FactorId)]) -> Vec<Expr> {
    pairs
        .iter()
        .map(|&(up, down)| {
            let number = |id: FactorId| vec![Elem::Number(id)];
            let exchange = |create: FactorId, annihilate: FactorId| {
                vec![Elem::Create(create), Elem::Annihilate(annihilate)]
            };
            let flip = Complex::new(0.0, -1.0);
            let mut both = number(up);
            both.push(Elem::Number(down));
            Expr::from_terms(vec![
                Term::new(Complex::ONE, Vec::new()),
                Term::new(-Complex::ONE, number(up)),
                Term::new(-Complex::ONE, number(down)),
                Term::new(Complex::from(2.0), both),
                Term::new(flip, exchange(down, up)),
                Term::new(flip, exchange(up, down)),
            ])
        })
        .collect()
}

/// The factors of the particle-hole transformation `c_m -> s_m c^dag_m`
/// of the `modes` with the signs `s_m`: the product of the `M`
/// factors `c^dag_m + s_m c_m` turns `c_m` into
/// `(-1)^(M - 1) s_m c^dag_m` and squares to
/// `(-1)^(M (M - 1) / 2) prod_m s_m`, so the signs are flipped when
/// `M` is even and the first factor carries the phase `i` when the
/// count without it is odd.
pub fn particle_hole(modes: &[(FactorId, f64)]) -> Vec<Expr> {
    let count = modes.len();
    // the factors anticommute, the first one squares to `s_1`: a phase
    // `i` on it turns a `-1` into `+1`. Flipping the signs of an even
    // number of modes leaves their product alone.
    let odd =
        count * count.saturating_sub(1) / 2 + modes.iter().filter(|&&(_, sign)| sign < 0.0).count();
    let phase = if odd.is_multiple_of(2) {
        Complex::ONE
    } else {
        Complex::new(0.0, 1.0)
    };
    modes
        .iter()
        .enumerate()
        .map(|(k, &(mode, sign))| {
            let sign = if count.is_multiple_of(2) { -sign } else { sign };
            let phase = if k == 0 { phase } else { Complex::ONE };
            Expr::from_terms(vec![
                Term::new(phase, vec![Elem::Create(mode)]),
                Term::new(phase * Complex::from(sign), vec![Elem::Annihilate(mode)]),
            ])
        })
        .collect()
}
