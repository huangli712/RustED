//
// Project : RustED (风荷)
// File    : examples/nio/adapted.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbital basis adapted to the quarter turn about the bond
//           of the two nickel sites
//

//! The orbital basis of the cluster of `cluster`: a quarter turn about
//! the bond of the two sites, the `z` axis, turns the orbitals and the
//! spin together and is a symmetry of every term of the Hamiltonian,
//! the spin-orbit coupling included, when the exchange fields lie along
//! `z`. In each shell the cosine-like and the sine-like orbital of a
//! pair `(c, s)` of the real harmonics of EDRIXS are replaced by
//! `(c - i rho s)` and `(rho c + i s)`, of the magnetic quantum number
//! `-k` and `+k`, the label `real_order` of the library gives the pair
//! and `rho` the ratio of the two in the polynomials; the other orbitals
//! stay. Every orbital of a shell then takes a
//! phase under the turn, the spinors `e^{-i pi / 4}` and `e^{+i pi / 4}`,
//! and a Fock state the product of the phases of its electrons. The
//! states of a sector fall into four classes by that phase and no term
//! of the Hamiltonian joins two classes. The interaction tensors, the
//! one-body matrices and the light operators are turned into the basis
//! here, and the sectors of the classes are cut out of a sector.

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::atomic::CoulombTensor;
use rusted::dense::MatrixExt;
use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::operators::{Coef, Elem, Expr, Term};

use rusted::dense::with_spin;

/// The magnetic quantum numbers of the orbitals of the shell `l` in the
/// order of EDRIXS, those of `real_order` of the library.
fn magnet(l: usize) -> Vec<isize> {
    if l == 1 {
        return vec![-1, 1, 0];
    }
    let mut order = vec![0];
    for k in 1..=l as isize {
        order.push(-k);
        order.push(k);
    }
    order
}

/// The cosine-like and the sine-like orbital of the pair `k` of the shell
/// `l`.
fn pair(l: usize, k: usize) -> (usize, usize) {
    if l == 1 { (0, 1) } else { (2 * k - 1, 2 * k) }
}

/// The unitary `W` of the shell of the angular momentum `l`: its column
/// `a` is the orbital `a` of the adapted basis over the real harmonics
/// of EDRIXS. A pair `(c, s)` of the cosine-like and the sine-like
/// orbital of the angle `k phi` becomes `(c - i rho s)` and
/// `(rho c + i s)` over their norm, `rho` the ratio of the two in the
/// polynomials, of the magnetic quantum number `-k` and `+k`.
///
/// # Panics
/// Panics for a shell above `d`, whose pairs are not written out.
pub fn shell(l: usize) -> DenseMat {
    assert!(l <= 2, "the adapted basis is made for the p and d shells");
    let mut w = DenseMat::identity(2 * l + 1);
    for k in 1..=l {
        let (c, s) = pair(l, k);
        let rho = ratio(k);
        let norm = 1.0 / (1.0 + rho * rho).sqrt();
        w.set(c, c, Complex::from(norm));
        w.set(s, c, Complex::new(0.0, -rho * norm));
        w.set(c, s, Complex::from(rho * norm));
        w.set(s, s, Complex::new(0.0, norm));
    }
    w
}

/// The ratio of the sine-like orbital of the pair `k` to the cosine-like
/// one in the polynomials of the angle `k phi`: `Im (x + i y)^k` against
/// `Re (x + i y)^k`, `1` for the pair of `y`, of `zy`, where the
/// sine-like orbital is the imaginary part itself, and `2` for the pair
/// of `x y`, `Im (x + i y)^2 = 2 x y`.
fn ratio(k: usize) -> f64 {
    if k == 1 { 1.0 } else { 2.0 }
}

/// `W` over the spin orbitals `2 a + s` of the shell.
pub fn lifted(l: usize) -> DenseMat {
    with_spin(&shell(l))
}

/// The one-body matrix `h` over the orbitals turned: `W^dag h W`.
pub fn turned(h: &DenseMat, w: &DenseMat) -> DenseMat {
    w.adjoint().matmul(h).matmul(w)
}

/// The unitary over the shells turned one after the other, each by its
/// own `w`: the direct sum of the list.
pub fn joined(ws: &[&DenseMat]) -> DenseMat {
    let mut out = DenseMat::identity(ws.iter().map(|w| w.nrows()).sum::<usize>());
    let mut start = 0;
    for w in ws {
        for i in 0..w.nrows() {
            for j in 0..w.ncols() {
                out.set(start + i, start + j, w.get(i, j));
            }
        }
        start += w.nrows();
    }
    out
}

/// The Coulomb tensor over the spin orbitals turned by the unitary `w`:
/// a creator of the expression takes the conjugate of `w`, an annihilator
/// `w`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `w` that is not the square of the
/// order of the tensor, and the errors of `CoulombTensor::new`.
pub fn tensor(u: &CoulombTensor, w: &DenseMat) -> Result<CoulombTensor, Error> {
    let n = u.order();
    if w.nrows() != n || w.ncols() != n {
        return Err(Error::InvalidInput(format!(
            "a unitary of {} x {} for a tensor of order {n}",
            w.nrows(),
            w.ncols()
        )));
    }
    let mut data = u.elements().to_vec();
    // the index of the position `p` counts for `n^(3 - p)` in the flat
    // index; each position is turned in its place
    for (p, creator) in [(0, true), (1, true), (2, false), (3, false)] {
        let span = n.pow(3 - p as u32);
        let mut next = vec![Complex::ZERO; data.len()];
        for q in 0..n.pow(p as u32) {
            for a in 0..n {
                for i in 0..n {
                    let f = w.get(i, a);
                    let f = if creator { f.conj() } else { f };
                    if f == Complex::ZERO {
                        continue;
                    }
                    let (from, to) = ((q * n + i) * span, (q * n + a) * span);
                    for r in 0..span {
                        next[to + r] += f * data[from + r];
                    }
                }
            }
        }
        data = next;
    }
    CoulombTensor::new(n, data)
}

/// The one-body operator `expr` over the `modes` turned: the operator is
/// `sum M_ij c_i^dag c_j` over the modes, its matrix is turned by the
/// direct sum of the unitaries `ws`, one per block of consecutive modes,
/// and the turned operator is built term by term.
///
/// # Errors
/// Returns `Error::InvalidInput` for a term that depends on time or that
/// is not one creator and one annihilator among the modes.
pub fn operator(expr: &Expr, modes: &[FactorId], ws: &[&DenseMat]) -> Result<Expr, Error> {
    let n = modes.len();
    let refuse = |what: &str| Error::InvalidInput(format!("turned operator: {what}"));
    let mut m = DenseMat::zeros(n);
    for term in expr.terms() {
        let z = match &term.coef {
            Coef::Const(z) => *z,
            Coef::Time(_) => return Err(refuse("a term depends on time")),
        };
        let mut found: [Option<usize>; 2] = [None, None];
        for op in &term.ops {
            let mut place = |f: &FactorId, slot: usize| {
                if let Some(k) = modes.iter().position(|g| g == f) {
                    found[slot] = Some(k);
                }
            };
            match op {
                Elem::Create(f) => place(f, 0),
                Elem::Annihilate(f) => place(f, 1),
                _ => {}
            }
        }
        match found {
            [Some(i), Some(j)] => m.add_to(i, j, z),
            _ => return Err(refuse("a term is not one creator and one annihilator")),
        }
    }
    let turned = &turned(&m, &joined(ws));
    let terms = (0..n)
        .flat_map(|i| {
            (0..n).filter_map(move |j| {
                let z = turned.get(i, j);
                (z != Complex::ZERO)
                    .then(|| Term::new(z, vec![Elem::Create(modes[i]), Elem::Annihilate(modes[j])]))
            })
        })
        .collect();
    Ok(Expr::from_terms(terms))
}

/// The exponent `e` of the phase `exp(i pi e / 8)` an electron on the
/// spin orbital `2 a + s` of the shell `l` takes under the quarter turn:
/// the orbital of the magnetic quantum number `m` takes `exp(- i m pi /
/// 2)`, the spin up `exp(- i pi / 4)` and the spin down `exp(i pi / 4)`.
fn exponent(l: usize, a: usize, s: usize) -> i32 {
    let m = magnet(l)[a] as i32;
    (-2 * m + if s == 0 { -1 } else { 1 }).rem_euclid(8)
}

/// The class of a state of the exponent `e`: the phase of the state is
/// `exp(i pi e / 8)`, a multiple of `exp(i pi / 4)` when the number of
/// electrons is even and a multiple of `exp(i pi / 4)` shifted by
/// `exp(i pi / 8)` when it is odd.
fn class(e: i32) -> usize {
    let e = e.rem_euclid(8);
    ((e - (e & 1)) / 2) as usize
}

/// The states of the `sector` by the phase they take under the quarter
/// turn: the four sectors of its classes. The `shells` give the first
/// mode and the angular momentum of every complete shell of the space.
///
/// # Errors
/// Returns `Error::InvalidInput` for a class without a state and for a
/// mode outside the shells, the errors of `Sector::from_states`.
pub fn classes(
    space: &Space,
    sector: &Sector,
    shells: &[(usize, usize)],
) -> Result<[Sector; 4], Error> {
    let n = space.n_factors();
    let offsets: Vec<u32> = (0..n).map(|k| space.bit_offset(FactorId::new(k))).collect();
    let added: Vec<i32> = (0..n)
        .map(|k| {
            let (first, l) = *shells
                .iter()
                .find(|&&(first, l)| (first..first + 2 * (2 * l + 1)).contains(&k))
                .ok_or_else(|| Error::InvalidInput(format!("the mode {k} lies in no shell",)))?;
            Ok(exponent(l, (k - first) / 2, (k - first) % 2))
        })
        .collect::<Result<_, Error>>()?;
    let mut states: [Vec<_>; 4] = Default::default();
    for &state in sector.states() {
        let mut e = 0;
        for k in 0..n {
            if (state >> offsets[k]) & 1 == 1 {
                e += added[k];
            }
        }
        states[class(e)].push(state);
    }
    let [a, b, c, d] = states;
    Ok([
        Sector::from_states(space, a)?,
        Sector::from_states(space, b)?,
        Sector::from_states(space, c)?,
        Sector::from_states(space, d)?,
    ])
}
