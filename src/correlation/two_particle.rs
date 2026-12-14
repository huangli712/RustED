//
// Project : RustED (风荷)
// File    : src/correlation/two_particle.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fermionic two-particle Green's function in Lehmann
//           representation
//

use std::array::from_fn;
use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space};
use crate::dense::Matrix;
use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::ops::{Elem, Expr};

use crate::budget::DENSE_BUDGET;

use crate::greens::iomega;

/// The orderings of the three operators at positive times by decreasing
/// time `(p, q, r)`, the fourth operator staying at the time zero.
const ORDERINGS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// A channel `(i, j, k, l)` of the two-particle Green's function, the
/// operators `c_i`, `c_j`, `c^dag_k` and `c^dag_l` in the order of the
/// definition of `TwoParticle`.
pub type TwoParticleModes = (FactorId, FactorId, FactorId, FactorId);

/// The blocks an operator leads to from one block, with the matrix
/// elements between the eigenstates of the two blocks.
type Targets = Vec<(usize, Matrix)>;

/// Per source block, the blocks an operator leads to.
type FromBlocks = Vec<Targets>;

/// One chain of eigenstates `m -> s -> t -> u -> m` read against the
/// time order: the operators `O_p`, `O_q`, `O_r` and `O_3` of an
/// ordering take `s` to `m`, `t` to `s`, `u` to `t` and `m` to `u`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Term {
    /// The sign of the ordering times
    /// `<m|O_p|s><s|O_q|t><t|O_r|u><u|O_3|m>`.
    matrix: Complex,

    /// The shifted energies of `m`, `s`, `t` and `u`.
    energies: [f64; 4],

    /// The weights `e^{-beta (E - E_min)}` of `m`, `s`, `t` and `u`.
    weights: [f64; 4],
}

impl Term {
    /// The thermal weight of `m` times the integral of
    /// `exp(a1 T1 + a2 T2 + a3 T3)` over `0 < T3 < T2 < T1 < beta`.
    ///
    /// The rates are those of the operators `O_p`, `O_q` and `O_r`: the
    /// energy the operator absorbs and the rate of its phase. The sums
    /// `a1 + a2` and `a2 + a3` carry no phase when the two phases
    /// cancel, `cancel_pq` and `cancel_qr` tell it, and their
    /// denominators then vanish on degenerate levels: the limit is taken
    /// through `exprel`, so that the degenerate chains need no special
    /// case.
    fn integral(
        &self,
        beta: f64,
        a1: Complex,
        a2: Complex,
        a3: Complex,
        cancel_pq: bool,
        cancel_qr: bool,
    ) -> Complex {
        let [em, es, et, eu] = self.energies;
        let [wm, ws, wt, wu] = self.weights;
        let (a12, a123) = (a1 + a2, a1 + a2 + a3);

        // `(w_u - w_s) / (a2 + a3)`, the difference through `exp_m1`
        let gap = beta * (es - eu);
        let difference = if gap > 1.0 {
            wu - ws
        } else {
            ws * gap.exp_m1()
        };
        let over_d = if cancel_qr {
            Complex::from(ws * beta * exprel(gap))
        } else {
            Complex::from(difference) / (a2 + a3)
        };

        // `(w_t - w_m) / (a1 + a2)`
        let gap = beta * (em - et);
        let difference = if gap > 1.0 {
            wt - wm
        } else {
            wm * gap.exp_m1()
        };
        let over_12 = if cancel_pq {
            Complex::from(wm * beta * exprel(gap))
        } else {
            Complex::from(difference) / a12
        };

        -over_d / (a123 * a3)
            - (a1 + a3).scale(ws + wm) / (a1 * a2 * a123 * a3)
            - over_12 / (a2 * a3)
    }
}

/// The candidate chains of the six orderings of one channel.
#[derive(Clone, Debug, PartialEq)]
struct ChannelTerms {
    /// Per ordering, its chains.
    terms: [Vec<Term>; 6],
}

/// The settings of the two-particle Green's functions.
#[derive(Clone, Debug)]
pub struct TwoParticleOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for TwoParticleOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> TwoParticleOpts {
        TwoParticleOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The fermionic two-particle Green's functions
/// `chi_ijkl(t1, t2, t3) = <T c_i(t1) c_j(t2) c^dag_k(t3) c^dag_l(0)>`
/// of fermionic modes on a thermal state, on the imaginary time and the
/// Matsubara axis
/// `chi_ijkl(i w_1, i w_2, i w_3) = int_0^beta dt1 dt2 dt3 chi_ijkl(t1, t2, t3) exp(i w_1 t1 + i w_2 t2 - i w_3 t3)`.
#[derive(Clone, Debug)]
pub struct TwoParticle {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The channels.
    channels: Vec<ChannelTerms>,
}

impl TwoParticle {
    /// The functions of the `channels` on the thermal state `ts`.
    fn assemble(ts: &ThermalState, channels: Vec<ChannelTerms>) -> TwoParticle {
        TwoParticle {
            beta: ts.beta(),
            z_shift: ts.shifted_partition_function(),
            channels,
        }
    }

    /// The channels.
    fn channel(&self, channel: usize) -> Result<&ChannelTerms, Error> {
        self.channels.get(channel).ok_or_else(|| {
            Error::InvalidInput(format!(
                "TwoParticle: no channel {channel} of {}",
                self.channels.len()
            ))
        })
    }

    /// The number of channels.
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    /// Whether there is no channel.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// The candidate chains of the `channel`, over its six orderings.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel.
    pub fn candidates(&self, channel: usize) -> Result<usize, Error> {
        let terms = &self.channel(channel)?.terms;
        Ok(terms.iter().map(Vec::len).sum())
    }

    /// `chi_ijkl(i w_n1, i w_n2, i w_n3)` of the `channel` at the
    /// Matsubara triples.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel.
    pub fn imfreq(
        &self,
        channel: usize,
        triples: &[(i64, i64, i64)],
    ) -> Result<Vec<Complex>, Error> {
        let terms = &self.channel(channel)?.terms;
        Ok(triples
            .iter()
            .map(|&(n1, n2, n3)| {
                // the rates of the phases: `c_i` and `c_j` carry
                // `exp(i w t)`, `c^dag_k` carries `exp(-i w t)` and the
                // last operator stays at the time zero
                let phases = [
                    Complex::new(0.0, iomega(self.beta, n1)),
                    Complex::new(0.0, iomega(self.beta, n2)),
                    Complex::new(0.0, -iomega(self.beta, n3)),
                    Complex::ZERO,
                ];
                let mut sum = Complex::ZERO;
                for (k, [p, q, r]) in ORDERINGS.iter().enumerate() {
                    let (lambda_p, lambda_q, lambda_r) = (phases[*p], phases[*q], phases[*r]);
                    let (cancel_pq, cancel_qr) = (
                        lambda_p + lambda_q == Complex::ZERO,
                        lambda_q + lambda_r == Complex::ZERO,
                    );
                    for term in &terms[k] {
                        let [em, es, et, eu] = term.energies;
                        let a1 = Complex::from(em - es) + lambda_p;
                        let a2 = Complex::from(es - et) + lambda_q;
                        let a3 = Complex::from(et - eu) + lambda_r;
                        sum += term.matrix
                            * term.integral(self.beta, a1, a2, a3, cancel_pq, cancel_qr);
                    }
                }
                sum.scale(1.0 / self.z_shift)
            })
            .collect())
    }

    /// `chi_ijkl(t1, t2, t3)` of the `channel` at the time triples, the
    /// times in `[0, beta)` and pairwise distinct.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, a time
    /// outside `[0, beta)` or two equal times.
    pub fn tau(&self, channel: usize, triples: &[(f64, f64, f64)]) -> Result<Vec<Complex>, Error> {
        let terms = &self.channel(channel)?.terms;
        let mut out = Vec::with_capacity(triples.len());
        for &(t1, t2, t3) in triples {
            let times = [t1, t2, t3];
            if times
                .iter()
                .any(|&t| !t.is_finite() || !(0.0..self.beta).contains(&t))
            {
                return Err(Error::InvalidInput(format!(
                    "TwoParticle::tau: a time is outside [0, {})",
                    self.beta
                )));
            }
            // the operators by decreasing time
            let mut order = [0, 1, 2];
            order.sort_by(|a, b| times[*b].total_cmp(&times[*a]));
            if times[order[0]] == times[order[1]] || times[order[1]] == times[order[2]] {
                return Err(Error::InvalidInput(
                    "TwoParticle::tau: the times must differ".to_owned(),
                ));
            }
            let mut sum = Complex::ZERO;
            for (k, [p, q, r]) in ORDERINGS.iter().enumerate() {
                if [*p, *q, *r] != order {
                    continue;
                }
                let (tp, tq, tr) = (times[*p], times[*q], times[*r]);
                for term in &terms[k] {
                    let [em, es, et, eu] = term.energies;
                    let decay = (-(self.beta - tp) * em).exp()
                        * (-(tp - tq) * es).exp()
                        * (-(tq - tr) * et).exp()
                        * (-tr * eu).exp();
                    sum += term.matrix.scale(decay);
                }
            }
            out.push(sum.scale(1.0 / self.z_shift));
        }
        Ok(out)
    }
}

/// `(exp(x) - 1) / x`, `1` at the origin.
fn exprel(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.exp_m1() / x }
}

/// The sign of the ordering `(p, q, r)`: the parity of the permutation
/// that brings the operators to decreasing time.
fn ordering_sign(p: usize, q: usize, r: usize) -> Complex {
    let sequence = [p, q, r];
    let inversions = (0..3)
        .flat_map(|a| (a + 1..3).map(move |b| usize::from(sequence[a] > sequence[b])))
        .sum::<usize>();
    if inversions.is_multiple_of(2) {
        Complex::ONE
    } else {
        Complex::from(-1.0)
    }
}

/// The operators `c_i`, `c_j`, `c^dag_k` and `c^dag_l` of a channel.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode outside the space or one
/// that is not fermionic.
fn operators(space: &Space, channel: &TwoParticleModes) -> Result<[Expr; 4], Error> {
    let modes = [channel.0, channel.1, channel.2, channel.3];
    for &mode in &modes {
        if !space.storage_order().contains(&mode) {
            return Err(Error::InvalidInput(format!(
                "two_particle: no mode {mode:?}"
            )));
        }
        if !matches!(*space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "two_particle: the mode {mode:?} is not fermionic"
            )));
        }
    }
    Ok([
        Expr::new(Complex::ONE, vec![Elem::Annihilate(modes[0])]),
        Expr::new(Complex::ONE, vec![Elem::Annihilate(modes[1])]),
        Expr::new(Complex::ONE, vec![Elem::Create(modes[2])]),
        Expr::new(Complex::ONE, vec![Elem::Create(modes[3])]),
    ])
}

/// Per operator and source block, the blocks it leads to with the matrix
/// elements between the eigenstates.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
fn links(diag: &Diagonalized, operators: &[Expr; 4]) -> Result<[FromBlocks; 4], Error> {
    let mut found: [FromBlocks; 4] = from_fn(|_| vec![Vec::new(); diag.blocks().len()]);
    for (op, from) in operators.iter().zip(&mut found) {
        for (source, targets) in from.iter_mut().enumerate() {
            *targets = diag.connect(op, source, 0.0)?;
        }
    }
    Ok(found)
}

/// The candidate chains of the six orderings of the operators: the
/// blocks are chased along the operators and a chain of eigenstates is a
/// candidate when its four matrix elements are all non-zero.
///
/// # Errors
/// Returns `Error::CapacityExceeded` once the candidates would need more
/// than the `budget` bytes: the search stops there, the lists growing
/// by doubling holding at most twice the budget at that point.
fn pruned(
    ts: &ThermalState,
    links: &[FromBlocks; 4],
    budget: usize,
) -> Result<ChannelTerms, Error> {
    let diag = ts.diagonalized();
    // the candidates the budget holds
    let limit = budget / size_of::<Term>();
    let mut count = 0usize;
    let mut terms: [Vec<Term>; 6] = from_fn(|_| Vec::new());
    for (k, [p, q, r]) in ORDERINGS.iter().enumerate() {
        let sign = ordering_sign(*p, *q, *r);
        // `m` goes to `u` by the operator at the time zero, `u` to `t` by
        // the earliest operator, `t` to `s` by the middle one and `s`
        // back to `m` by the latest one
        for (m_block, _) in diag.blocks().iter().enumerate() {
            for (u_block, last) in &links[3][m_block] {
                for (t_block, early) in &links[*r][*u_block] {
                    for (s_block, middle) in &links[*q][*t_block] {
                        let Some((_, latest)) = links[*p][*s_block]
                            .iter()
                            .find(|(target, _)| *target == m_block)
                        else {
                            continue;
                        };
                        let (e_m, e_s, e_t, e_u) = (
                            &diag.blocks()[m_block].evals,
                            &diag.blocks()[*s_block].evals,
                            &diag.blocks()[*t_block].evals,
                            &diag.blocks()[*u_block].evals,
                        );
                        let (w_m, emin, beta) = (ts.weights(m_block), diag.emin, ts.beta());
                        // the states met on the way keep their weight before
                        // the masking
                        let unmasked = |evals: &[f64]| -> Vec<f64> {
                            evals.iter().map(|e| (-beta * (e - emin)).exp()).collect()
                        };
                        let (w_s, w_t, w_u) = (unmasked(e_s), unmasked(e_t), unmasked(e_u));
                        // latest[m, s], middle[s, t], early[t, u], last[u, m]
                        for m in 0..latest.nrows() {
                            // a masked state is no origin of a trace
                            if ts.mask(m_block)[m] {
                                continue;
                            }
                            for s in 0..latest.ncols() {
                                let first = latest.get(m, s);
                                if first == Complex::ZERO {
                                    continue;
                                }
                                for t in 0..middle.ncols() {
                                    let second = middle.get(s, t);
                                    if second == Complex::ZERO {
                                        continue;
                                    }
                                    for u in 0..early.ncols() {
                                        let (third, fourth) = (early.get(t, u), last.get(u, m));
                                        if third == Complex::ZERO || fourth == Complex::ZERO {
                                            continue;
                                        }
                                        // the budget stops the search here
                                        if count == limit {
                                            return Err(Error::CapacityExceeded {
                                                requested: (limit + 1) * size_of::<Term>(),
                                                limit: budget,
                                            });
                                        }
                                        count += 1;
                                        terms[k].push(Term {
                                            matrix: sign * first * second * third * fourth,
                                            energies: [
                                                e_m[m] - emin,
                                                e_s[s] - emin,
                                                e_t[t] - emin,
                                                e_u[u] - emin,
                                            ],
                                            weights: [w_m[m], w_s[s], w_t[t], w_u[u]],
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(ChannelTerms { terms })
}

/// The two-particle Green's functions of the channels of `opts` on the
/// thermal state `ts`.
///
/// The candidates of a channel are the chains of four eigenstates
/// `m -> s -> t -> u -> m` joined by its four operators: their number,
/// not the dimension of the space alone, decides whether a channel fits
/// the memory.
///
/// # Errors
/// Returns `Error::InvalidInput` without a channel, for a mode outside
/// the space or one that is not fermionic, the errors of
/// `Diagonalized::connect`, and `Error::CapacityExceeded` when the
/// candidates of a channel need more than the budget.
pub fn two_particle(ts: &ThermalState, opts: &TwoParticleOpts) -> Result<TwoParticle, Error> {
    let diag = ts.diagonalized();
    if opts.channels.is_empty() {
        return Err(Error::InvalidInput(
            "two_particle: at least one channel".to_owned(),
        ));
    }
    let mut channels = Vec::with_capacity(opts.channels.len());
    for channel in &opts.channels {
        let operators = operators(&diag.space, channel)?;
        let found = pruned(ts, &links(diag, &operators)?, opts.budget)?;
        channels.push(found);
    }
    Ok(TwoParticle::assemble(ts, channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Spin;

    use crate::diagonalization::TruncatedThermal;
    use crate::models::hubbard_chain;
    use crate::testing::thermal;

    use crate::testing::{dense_weights, gauss, ordered_diagonal};

    /// The pair correlation `<T c_up(t1) c_down(t2) c^dag_up(t3) c^dag_down(0)>` of the Hubbard atom by its closed form: six chains of eigenstates contribute, three from the empty state and three from the singly occupied one.
    ///
    /// The frequency triples stay away from `n1 = n3`, `n2 = n3` and `n2 = -n1 - 1`, where the closed form has removable singularities.
    fn atom_exact(u: f64, mu: f64, beta: f64, triples: &[(i64, i64, i64)]) -> Vec<Complex> {
        // the addition energy and the weights of the empty, the singly
        // and the doubly occupied states
        let p = u - mu;
        let (w0, w1, w2) = (1.0, (beta * mu).exp(), (-beta * (u - 2.0 * mu)).exp());
        let z = w0 + 2.0 * w1 + w2;

        // `int_0^beta exp(x t) dt`
        let phi = |x: Complex| {
            if x == Complex::ZERO {
                Complex::from(beta)
            } else {
                (x.scale(beta).exp() - Complex::ONE) / x
            }
        };
        // `int_{0 < T3 < T2 < T1 < beta} exp(a1 T1 + a2 T2 + a3 T3)`
        let simplex = |a1: Complex, a2: Complex, a3: Complex| -> Complex {
            let d = a2 + a3;
            phi(a1 + d) / (a3 * d) + phi(a1) / (a2 * d) - phi(a1 + a2) / (a2 * a3)
        };

        triples
            .iter()
            .map(|&(n1, n2, n3)| {
                let (o1, o2, o3) = (
                    Complex::new(0.0, iomega(beta, n1)),
                    Complex::new(0.0, iomega(beta, n2)),
                    Complex::new(0.0, iomega(beta, n3)),
                );
                let (m, plus, minus) = (Complex::from(mu), Complex::from(p), Complex::from(-p));
                // the chains of the empty state
                let empty = simplex(m + o1, minus + o2, plus - o3)
                    + simplex(m + o1, -m - o3, m + o2)
                    + simplex(m + o2, minus + o1, plus - o3);
                // the chains of the singly occupied state: the first one
                // turns it into the doubly occupied state and back, the
                // other two start from the empty state
                let single = simplex(minus + o2, plus - o3, minus + o1)
                    + simplex(-m - o3, m + o1, minus + o2)
                    + simplex(-m - o3, m + o2, minus + o1);
                (single.scale(w1) - empty.scale(w0)).scale(1.0 / z)
            })
            .collect()
    }

    /// The Hubbard atom, a chain of three spinless modes and the Hubbard
    /// dimer: their spaces, Hamiltonians and modes.
    fn samples() -> Vec<(Space, Expr, Vec<FactorId>)> {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");

        let space = Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let ids: Vec<FactorId> = space.storage_order().to_vec();
        let number = |mode: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(mode)]);
        let hop = |a: FactorId, b: FactorId, t: f64| {
            Expr::new(Complex::from(t), vec![Elem::Create(a), Elem::Annihilate(b)])
                + Expr::new(Complex::from(t), vec![Elem::Create(b), Elem::Annihilate(a)])
        };
        let hamiltonian = number(ids[0]).scale(Complex::from(0.3))
            + number(ids[1]).scale(Complex::from(-0.2))
            + number(ids[2]).scale(Complex::from(0.5))
            + hop(ids[0], ids[1], 0.7)
            + hop(ids[1], ids[2], -0.4)
            + Expr::new(
                Complex::from(1.9),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            );
        let atom_modes = [atom.mode(0, Spin::Up), atom.mode(0, Spin::Down)];
        let dimer_modes = [
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
            dimer.mode(1, Spin::Down),
        ];
        vec![
            (atom.space, atom.hamiltonian, atom_modes.to_vec()),
            (space, hamiltonian, ids),
            (dimer.space, dimer.hamiltonian, dimer_modes.to_vec()),
        ]
    }

    /// The candidate chains of the six orderings by the plain
    /// enumeration: the matrix of every operator between all the
    /// eigenstates, and every chain of four eigenstates with a non-zero
    /// matrix element.
    fn naive(ts: &ThermalState, links: &[FromBlocks; 4]) -> ChannelTerms {
        let diag = ts.diagonalized();
        let mut offsets = vec![0];
        for block in diag.blocks().iter() {
            offsets.push(offsets[offsets.len() - 1] + block.evals.len());
        }
        let size = offsets[offsets.len() - 1];

        // the matrix of every operator between all the eigenstates
        let whole: Vec<Matrix> = links
            .iter()
            .map(|from| {
                let mut matrix = Matrix::zeros_shape(size, size);
                for (source, targets) in from.iter().enumerate() {
                    for (target, part) in targets {
                        for a in 0..part.nrows() {
                            for b in 0..part.ncols() {
                                matrix.set(
                                    offsets[*target] + a,
                                    offsets[source] + b,
                                    part.get(a, b),
                                );
                            }
                        }
                    }
                }
                matrix
            })
            .collect();
        let states: Vec<(f64, f64)> = diag
            .blocks()
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block
                    .evals
                    .iter()
                    .zip(ts.weights(b))
                    .map(move |(&e, &w)| (e - diag.emin, w))
            })
            .collect();

        let mut terms: [Vec<Term>; 6] = from_fn(|_| Vec::new());
        for (k, [p, q, r]) in ORDERINGS.iter().enumerate() {
            let sign = ordering_sign(*p, *q, *r);
            for m in 0..size {
                for s in 0..size {
                    let first = whole[*p].get(m, s);
                    if first == Complex::ZERO {
                        continue;
                    }
                    for t in 0..size {
                        let second = whole[*q].get(s, t);
                        if second == Complex::ZERO {
                            continue;
                        }
                        for u in 0..size {
                            let (third, fourth) = (whole[*r].get(t, u), whole[3].get(u, m));
                            if third == Complex::ZERO || fourth == Complex::ZERO {
                                continue;
                            }
                            terms[k].push(Term {
                                matrix: sign * first * second * third * fourth,
                                energies: [states[m].0, states[s].0, states[t].0, states[u].0],
                                weights: [states[m].1, states[s].1, states[t].1, states[u].1],
                            });
                        }
                    }
                }
            }
        }
        ChannelTerms { terms }
    }

    /// The pair correlation of the Hubbard atom against its closed form.
    #[test]
    fn the_hubbard_atom_is_exact() {
        let (u, mu, beta) = (1.3, 0.5, 7.0);
        let atom = hubbard_chain(1, 0.0, u, mu).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, beta);
        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (2, 0, -1),
            (-2, -1, 0),
            (3, -2, 1),
        ];
        let exact = atom_exact(u, mu, beta, &triples);
        let found = functions.imfreq(0, &triples).expect("imfreq");
        for (found, exact) in found.iter().zip(&exact) {
            assert!(
                (*found - *exact).abs() < 1e-12 * (1.0 + exact.abs()),
                "{found} vs {exact}"
            );
        }
    }

    /// `chi(i w_1, i w_2, i w_3)` is the Fourier integral of
    /// `chi(t1, t2, t3)`: the numerical integration of the imaginary
    /// time over the six orderings agrees, at generic Matsubara indices
    /// and at the ones where two phases cancel.
    #[test]
    fn the_matsubara_function_is_the_fourier_integral() {
        let (t, u, mu, beta) = (0.6, 2.3, 1.1, 5.0);
        let dimer = hubbard_chain(2, t, u, mu).expect("chain");
        let state = thermal(&dimer.hamiltonian, &dimer.space, beta);
        let (up0, down0, up1) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let opts = TwoParticleOpts {
            channels: vec![(up0, down0, up0, down0), (up0, up1, up0, up1)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");

        // the last four indices make two phases cancel
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (1, 0, 1),
            (0, -1, 2),
            (2, 1, 1),
            (1, 1, 1),
        ];
        let (nodes, weights) = gauss(32);
        let count = nodes.len();
        for channel in 0..functions.len() {
            // the times of the six orderings on the unit cube, the latest
            // one `beta u1`, the middle one `beta u1 u2` and the earliest
            // one `beta u1 u2 u3`, with the weight of the rule and the
            // Jacobian `beta^3 u1^2 u2`
            let mut points: Vec<((f64, f64, f64), f64)> =
                Vec::with_capacity(6 * count * count * count);
            for [p, q, r] in ORDERINGS {
                for (u1, w1) in nodes.iter().zip(&weights) {
                    for (u2, w2) in nodes.iter().zip(&weights) {
                        for (u3, w3) in nodes.iter().zip(&weights) {
                            let mut t = [0.0; 3];
                            t[p] = beta * u1;
                            t[q] = beta * u1 * u2;
                            t[r] = beta * u1 * u2 * u3;
                            points.push((
                                (t[0], t[1], t[2]),
                                beta.powi(3) * u1 * u1 * u2 * w1 * w2 * w3,
                            ));
                        }
                    }
                }
            }
            let times: Vec<(f64, f64, f64)> = points.iter().map(|(time, _)| *time).collect();
            let values = functions.tau(channel, &times).expect("tau");
            let analytic = functions.imfreq(channel, &triples).expect("imfreq");
            for (analytic, &(n1, n2, n3)) in analytic.iter().zip(&triples) {
                let mut integral = Complex::ZERO;
                for (point, value) in points.iter().zip(&values) {
                    let ((t1, t2, t3), factor) = point;
                    let exponent =
                        iomega(beta, n1) * t1 + iomega(beta, n2) * t2 - iomega(beta, n3) * t3;
                    integral += Complex::new(0.0, exponent).exp().scale(*factor) * *value;
                }
                assert!(
                    (integral - *analytic).abs() < 1e-9 * (1.0 + analytic.abs()),
                    "channel {channel} at ({n1}, {n2}, {n3}): {integral} vs {analytic}"
                );
            }
        }
    }

    /// The chains kept by chasing the blocks and the matrix elements
    /// are the chains of the plain enumeration, on the Hubbard atom, on
    /// the chain of three modes and on the Hubbard dimer.
    #[test]
    fn the_pruned_path_agrees_with_the_naive_path() {
        for (space, hamiltonian, modes) in samples() {
            let state = thermal(&hamiltonian, &space, 4.0);
            let channel = (modes[0], modes[1], modes[0], modes[1]);
            let operators = operators(&space, &channel).expect("operators");
            let links = links(state.diagonalized(), &operators).expect("links");
            let kept = TwoParticle::assemble(
                &state,
                vec![pruned(&state, &links, DENSE_BUDGET).expect("candidates")],
            );
            let plain = TwoParticle::assemble(&state, vec![naive(&state, &links)]);
            assert_eq!(
                kept.candidates(0).expect("count"),
                plain.candidates(0).expect("count")
            );

            let triples = [(0, 1, 2), (-1, 0, 1), (1, 1, 1), (2, -1, 0)];
            for (kept, plain) in kept
                .imfreq(0, &triples)
                .expect("imfreq")
                .iter()
                .zip(&plain.imfreq(0, &triples).expect("imfreq"))
            {
                assert!(
                    (*kept - *plain).abs() < 1e-13 * (1.0 + kept.abs()),
                    "{kept} vs {plain}"
                );
            }
            let times = [(0.1, 0.7, 2.9), (2.5, 0.3, 1.1), (3.9, 3.8, 0.2)];
            for (kept, plain) in kept
                .tau(0, &times)
                .expect("tau")
                .iter()
                .zip(&plain.tau(0, &times).expect("tau"))
            {
                assert!(
                    (*kept - *plain).abs() < 1e-13 * (1.0 + kept.abs()),
                    "{kept} vs {plain}"
                );
            }
        }
    }

    /// Exchanging the two annihilators with their times changes the sign,
    /// `chi_ijkl(n1, n2, n3) = -chi_jikl(n2, n1, n3)`, and so does
    /// exchanging the two creation operators,
    /// `chi_ijkl(n1, n2, n3) = -chi_ijlk(n1, n2, n4)` with
    /// `n4 = n1 + n2 - n3`.
    #[test]
    fn the_operators_anticommute() {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (a, b, c, d) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(1, Spin::Down),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 4.0);
        let opts = TwoParticleOpts {
            channels: vec![(a, b, c, d), (b, a, c, d), (a, b, d, c)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");

        let triples = [(0, 1, 2), (-1, 3, 0), (2, -1, 1), (1, 1, 0)];
        let annihilators: Vec<(i64, i64, i64)> =
            triples.iter().map(|&(n1, n2, n3)| (n2, n1, n3)).collect();
        let creators: Vec<(i64, i64, i64)> = triples
            .iter()
            .map(|&(n1, n2, n3)| (n1, n2, n1 + n2 - n3))
            .collect();
        let plain = functions.imfreq(0, &triples).expect("imfreq");
        let swapped = functions.imfreq(1, &annihilators).expect("imfreq");
        let moved = functions.imfreq(2, &creators).expect("imfreq");
        for ((plain, swapped), moved) in plain.iter().zip(&swapped).zip(&moved) {
            assert!(
                (*plain + *swapped).abs() < 1e-13 * (1.0 + plain.abs()),
                "{plain} vs {swapped}"
            );
            assert!(
                (*plain + *moved).abs() < 1e-13 * (1.0 + plain.abs()),
                "{plain} vs {moved}"
            );
        }
    }

    /// No channel, a mode outside the space, a mode that is not
    /// fermionic, an unknown channel and a time outside `[0, beta)` or
    /// equal to another one are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, 4.0);
        assert!(matches!(
            two_particle(&state, &TwoParticleOpts::default()),
            Err(Error::InvalidInput(_))
        ));

        let outside = TwoParticleOpts {
            channels: vec![(up, down, FactorId::new(7), up)],
            ..TwoParticleOpts::default()
        };
        assert!(matches!(
            two_particle(&state, &outside),
            Err(Error::InvalidInput(_))
        ));

        // a bosonic mode is not a fermionic one
        let mixed = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Boson {
                site: 1,
                orbital: 0,
                n_max: 2,
            },
        ])
        .expect("Space::new");
        let (fermion, boson) = (mixed.storage_order()[0], mixed.storage_order()[1]);
        assert!(matches!(
            operators(&mixed, &(fermion, fermion, boson, fermion)),
            Err(Error::InvalidInput(_))
        ));

        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");
        assert!(matches!(
            functions.imfreq(1, &[(0, 0, 0)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(1, &[(0.1, 0.2, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(-0.1, 0.2, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(0.1, 0.2, 4.0)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(0.5, 0.5, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(functions.tau(0, &[(0.0, 0.2, 3.9)]).is_ok());
    }

    /// The candidates of a channel need more than the budget.
    #[test]
    fn a_small_budget_is_exceeded() {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, 4.0);
        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            budget: 1,
        };
        assert!(matches!(
            two_particle(&state, &opts),
            Err(Error::CapacityExceeded { limit: 1, .. })
        ));
    }

    /// The search of the candidates stops at the budget instead of
    /// collecting every chain first: with a budget of ten candidates the
    /// error reports the eleventh, not the many the channel holds.
    #[test]
    fn the_search_of_the_candidates_stops_at_the_budget() {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (a, b, c, d) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(1, Spin::Down),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 4.0);
        let channels = vec![(a, b, c, d)];
        let full = two_particle(
            &state,
            &TwoParticleOpts {
                channels: channels.clone(),
                ..TwoParticleOpts::default()
            },
        )
        .expect("two-particle");
        assert!(full.candidates(0).expect("count") > 10);

        let budget = 10 * size_of::<Term>();
        let found = two_particle(&state, &TwoParticleOpts { channels, budget });
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 11 * size_of::<Term>() && limit == budget
            ),
            "{found:?}"
        );
    }

    /// The dimer at `beta = 5` with the channels `(up0, down0, up0,
    /// down0)` and `(up0, up1, up0, up1)`, whole and truncated at
    /// `0.05`: the space, the Hamiltonian, the two states and the
    /// channels.
    fn truncated() -> (
        Space,
        Expr,
        ThermalState,
        TruncatedThermal,
        Vec<TwoParticleModes>,
    ) {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (up0, down0, up1) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 5.0);
        let cut = state.clone().truncate(0.05).expect("truncate");
        let channels = vec![(up0, down0, up0, down0), (up0, up1, up0, up1)];
        (dimer.space, dimer.hamiltonian, state, cut, channels)
    }

    /// A masked state is no origin of the chains: on the truncated dimer
    /// the pair correlation of times in decreasing order is the dense
    /// trace over the unmasked states alone, its distance to the
    /// untruncated one stays below `omitted` times the largest diagonal
    /// element of the time-ordered product on a masked state, and a
    /// cutoff of zero changes nothing.
    #[test]
    fn masked_states_in_the_pair_correlation() {
        let (beta, cutoff) = (5.0, 0.05);
        let (space, h, state, cut, channels) = truncated();
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let opts = TwoParticleOpts {
            channels: channels.clone(),
            ..TwoParticleOpts::default()
        };
        let full = two_particle(&state, &opts).expect("full");
        let masked = two_particle(&cut.state, &opts).expect("masked");
        let same = two_particle(&plain, &opts).expect("plain");

        // the dense weights decide which eigenstates the cutoff masks
        let [first, _, _, _] = operators(&space, &channels[0]).expect("operators");
        let (evals, _) = ordered_diagonal(&space, &h, &[], &[], &first);
        let weights = dense_weights(&evals, beta);
        let hidden: Vec<usize> = (0..evals.len()).filter(|&i| weights[i] < cutoff).collect();
        assert!(!hidden.is_empty() && hidden.len() < evals.len());
        // the times in decreasing order
        let triples: Vec<(f64, f64, f64)> = [
            [0.9, 0.5, 0.2],
            [0.6, 0.55, 0.05],
            [0.3, 0.2, 0.1],
            [0.95, 0.9, 0.85],
        ]
        .iter()
        .map(|&[a, b, c]| (beta * a, beta * b, beta * c))
        .collect();
        let ns = [(-2, 0, 1), (1, 1, 1), (3, -1, 0)];
        for (channel, ops) in channels.iter().enumerate() {
            assert!(
                masked.candidates(channel).expect("candidates")
                    < full.candidates(channel).expect("candidates")
            );
            let whole = full.tau(channel, &triples).expect("tau");
            assert_eq!(whole, same.tau(channel, &triples).expect("tau"));
            assert_eq!(
                full.imfreq(channel, &ns).expect("imfreq"),
                same.imfreq(channel, &ns).expect("imfreq")
            );
            let found = masked.tau(channel, &triples).expect("tau");
            let [ci, cj, cdk, cdl] = operators(&space, ops).expect("operators");
            for (k, &(t1, t2, t3)) in triples.iter().enumerate() {
                let (_, diag) =
                    ordered_diagonal(&space, &h, &[&ci, &cj, &cdk], &[t1, t2, t3], &cdl);
                let dense: Complex = (0..evals.len())
                    .filter(|&i| !hidden.contains(&i))
                    .map(|i| diag[i].scale(weights[i]))
                    .fold(Complex::ZERO, |sum, z| sum + z);
                assert!(
                    (found[k] - dense).abs() < 1e-11 * (1.0 + dense.abs()),
                    "channel {channel} at ({t1}, {t2}, {t3}): {} vs {dense}",
                    found[k]
                );
                let bound = cut.omitted * hidden.iter().map(|&i| diag[i].abs()).fold(0.0, f64::max);
                assert!(
                    (whole[k] - found[k]).abs() <= bound * (1.0 + 1e-12),
                    "channel {channel} at ({t1}, {t2}, {t3}): {} vs {bound}",
                    (whole[k] - found[k]).abs()
                );
            }
        }
    }

    /// `chi(i w_1, i w_2, i w_3)` of the truncated dimer is the Fourier
    /// integral of its `chi(t1, t2, t3)`: the numerical integration over
    /// the six orderings agrees, and the truncation changed the function.
    #[test]
    fn the_matsubara_function_of_a_truncated_state() {
        let beta = 5.0;
        let (_, _, state, cut, channels) = truncated();
        let opts = TwoParticleOpts {
            channels,
            ..TwoParticleOpts::default()
        };
        let full = two_particle(&state, &opts).expect("full");
        let masked = two_particle(&cut.state, &opts).expect("masked");
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (1, 0, 1),
            (0, -1, 2),
            (2, 1, 1),
            (1, 1, 1),
        ];
        let (nodes, weights) = gauss(32);
        let count = nodes.len();
        for channel in 0..opts.channels.len() {
            // the times of the six orderings on the unit cube, with the
            // weight of the rule and the Jacobian `beta^3 u1^2 u2`
            let mut points: Vec<((f64, f64, f64), f64)> =
                Vec::with_capacity(6 * count * count * count);
            for [p, q, r] in ORDERINGS {
                for (u1, w1) in nodes.iter().zip(&weights) {
                    for (u2, w2) in nodes.iter().zip(&weights) {
                        for (u3, w3) in nodes.iter().zip(&weights) {
                            let mut t = [0.0; 3];
                            t[p] = beta * u1;
                            t[q] = beta * u1 * u2;
                            t[r] = beta * u1 * u2 * u3;
                            points.push((
                                (t[0], t[1], t[2]),
                                beta.powi(3) * u1 * u1 * u2 * w1 * w2 * w3,
                            ));
                        }
                    }
                }
            }
            let times: Vec<(f64, f64, f64)> = points.iter().map(|(time, _)| *time).collect();
            let values = masked.tau(channel, &times).expect("tau");
            let analytic = masked.imfreq(channel, &triples).expect("imfreq");
            let whole = full.imfreq(channel, &triples).expect("imfreq");
            for ((analytic, &whole), &(n1, n2, n3)) in analytic.iter().zip(&whole).zip(&triples) {
                let mut integral = Complex::ZERO;
                for (point, value) in points.iter().zip(&values) {
                    let ((t1, t2, t3), factor) = point;
                    let exponent =
                        iomega(beta, n1) * t1 + iomega(beta, n2) * t2 - iomega(beta, n3) * t3;
                    integral += Complex::new(0.0, exponent).exp().scale(*factor) * *value;
                }
                assert!(
                    (integral - *analytic).abs() < 1e-9 * (1.0 + analytic.abs()),
                    "channel {channel} at ({n1}, {n2}, {n3}): {integral} vs {analytic}"
                );
                // the masked chains carried weight
                assert!((whole - *analytic).abs() > 1e-6);
            }
        }
    }
}
