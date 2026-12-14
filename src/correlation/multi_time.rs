//
// Project : RustED (风荷)
// File    : src/correlation/multi_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions of several imaginary times in Lehmann
//           representation
//

use std::f64::consts::PI;
use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{Factor, Space};
use crate::dense::Matrix;
use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::ops::{Elem, Expr};

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense, ensure};

/// The blocks an operator leads to from one block, with the matrix
/// elements between the eigenstates of the two blocks.
type Targets = Vec<(usize, Matrix)>;

/// Per operator and source block, the blocks the operator leads to
/// with the matrix elements between the eigenstates.
pub(super) type Links = Vec<Vec<Targets>>;

/// One chain of eigenstates through the operators of a sequence, in
/// the order they act: the operator at the time zero takes `m_0` to
/// `m_k`, the operator at the earliest time takes `m_k` to `m_{k-1}`
/// and so on, until the operator at the latest time takes `m_1` back
/// to `m_0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Chain {
    /// The product of the matrix elements
    /// `<m_0|O_1|m_1> <m_1|O_2|m_2> ... <m_k|B|m_0>`, with the sign
    /// of the sequence.
    pub(super) matrix: Complex,

    /// The rates of the times: `E_{m_{j-1}} - E_{m_j}` is the rate of
    /// the time of the operator `O_j`; the rates of the missing
    /// operators are `0`.
    pub(super) rates: [f64; 3],

    /// The logarithm of the Boltzmann weight of `m_0`,
    /// `-beta (E_{m_0} - E_min)`: the weight itself underflows at a low
    /// temperature, while the propagation of the chain up to the time
    /// `beta` turns the logarithm into the Boltzmann factor of the state
    /// the chain reaches there, which does not.
    pub(super) log_weight: f64,
}

/// The settings of the Green's functions of several imaginary times.
#[derive(Clone, Debug)]
pub struct MultiTimeOpts {
    /// Maximal memory of the chains of one ordering, in bytes.
    pub budget: usize,
}

impl Default for MultiTimeOpts {
    /// The default budget `DENSE_BUDGET`.
    fn default() -> MultiTimeOpts {
        MultiTimeOpts {
            budget: DENSE_BUDGET,
        }
    }
}

/// A Green's function of several imaginary times on a thermal state:
/// `G(t_1, ..., t_k) = (1/Z) <T A_1(t_1) ... A_k(t_k) B>`, with the
/// operators `A_1` to `A_k` at the times and `B` at the time zero.
/// Every operator at a time is even or odd in the fermionic ladder
/// operators, each of its terms alike; the time ordering sorts them by
/// decreasing time with the sign of the transpositions of two odd ones,
/// `B` staying the earliest.
#[derive(Clone, Debug)]
pub struct MultiTime {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The number of operators at the times, `k`.
    k: usize,

    /// The orderings of the operators at the times.
    orderings: Vec<Vec<usize>>,

    /// Per ordering, its chains.
    chains: Vec<Vec<Chain>>,

    /// For two operators of the same parity, whether they are odd in
    /// the fermionic ladder operators: the statistics of
    /// `MultiTime::imfreq`. `None` for more operators or for a pair
    /// of different parities, whose average vanishes.
    fermionic: Option<bool>,
}

impl MultiTime {
    /// The Green's function of the `operators` on the thermal state
    /// `ts`: the last one sits at the time zero, the one to three
    /// others at the times.
    ///
    /// The chains of an ordering are the sequences of eigenstates
    /// `m_0 -> m_k -> ... -> m_1 -> m_0` joined by its operators: their
    /// number, not the dimension of the space alone, decides whether
    /// the function fits the memory.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` without two to four operators or
    /// with an operator at a time whose terms are not all even or all
    /// odd in the fermionic ladder operators, the errors of
    /// `Diagonalized::connect`, and
    /// `Error::CapacityExceeded` when the chains of an ordering need
    /// more than the budget.
    pub fn new(
        ts: &ThermalState,
        operators: &[Expr],
        opts: &MultiTimeOpts,
    ) -> Result<MultiTime, Error> {
        let diag = ts.diagonalized();
        if !(2..=4).contains(&operators.len()) {
            return Err(Error::InvalidInput(format!(
                "MultiTime::new: two to four operators, the last one at the time zero, got {}",
                operators.len()
            )));
        }
        let k = operators.len() - 1;
        let mut parities = Vec::with_capacity(k);
        for op in &operators[..k] {
            match oddness(&diag.space, op) {
                Some(odd) => parities.push(odd),
                None => {
                    return Err(Error::InvalidInput(
                        "MultiTime::new: the terms of an operator at a time must be all even or all odd in the fermionic ladder operators"
                            .to_owned(),
                    ));
                }
            }
        }
        let linked = links(diag, operators)?;
        // the statistics of the transform of the two-point function
        let fermionic = if k == 1 && oddness(&diag.space, &operators[1]) == Some(parities[0]) {
            Some(parities[0])
        } else {
            None
        };
        let mut orders = Vec::new();
        let mut lists = Vec::new();
        for order in orderings(k) {
            let found = chains(ts, &linked, &order, k, sign(&order, &parities), opts.budget)?;
            orders.push(order);
            lists.push(found);
        }
        Ok(MultiTime {
            beta: ts.beta(),
            z_shift: ts.shifted_partition_function(),
            k,
            orderings: orders,
            chains: lists,
            fermionic,
        })
    }

    /// The number of operators at the times, `k`.
    pub fn order(&self) -> usize {
        self.k
    }

    /// The number of chains, over the orderings.
    pub fn len(&self) -> usize {
        self.chains.iter().map(Vec::len).sum()
    }

    /// Whether there is no chain.
    pub fn is_empty(&self) -> bool {
        self.chains.iter().all(Vec::is_empty)
    }

    /// The value at the times `times`, one per operator, for the
    /// ordering `found`.
    fn value(&self, found: usize, order: &[usize], times: &[f64]) -> Complex {
        let mut sum = Complex::ZERO;
        for chain in &self.chains[found] {
            // the weight of the origin in the exponent: at a low
            // temperature it underflows while the rates, close to the
            // time `beta`, grow it back into a finite factor
            let mut exponent = chain.log_weight;
            for (slot, &rate) in chain.rates[..self.k].iter().enumerate() {
                exponent += times[order[slot]] * rate;
            }
            sum += chain.matrix.scale(exponent.exp());
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// `G(t_1, ..., t_k)` at the `points`, each holding the `k` times
    /// of the operators, pairwise distinct.
    ///
    /// The times need not lie in `[0, beta)`: the function is defined
    /// for any times, which makes its symmetries reachable. The
    /// points of two equal times are left out, the function being
    /// discontinuous there.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a point without `k` times, a
    /// time that is not finite or two equal times.
    pub fn tau(&self, points: &[&[f64]]) -> Result<Vec<Complex>, Error> {
        let mut out = Vec::with_capacity(points.len());
        for times in points {
            if times.len() != self.k {
                return Err(Error::InvalidInput(format!(
                    "MultiTime::tau: a point holds {} times, got {}",
                    self.k,
                    times.len()
                )));
            }
            if times.iter().any(|t| !t.is_finite()) {
                return Err(Error::InvalidInput(
                    "MultiTime::tau: a time is not finite".to_owned(),
                ));
            }
            // the operators by decreasing time
            let mut order: Vec<usize> = (0..self.k).collect();
            order.sort_by(|a, b| times[*b].total_cmp(&times[*a]));
            if (1..self.k).any(|slot| times[order[slot - 1]] == times[order[slot]]) {
                return Err(Error::InvalidInput(
                    "MultiTime::tau: the times must differ".to_owned(),
                ));
            }
            let found = self
                .orderings
                .iter()
                .position(|listed| listed == &order)
                .expect("every ordering is listed");
            out.push(self.value(found, &order, times));
        }
        Ok(out)
    }

    /// `G(i w_n)`, the transform of the two-point function
    /// `G(tau) = (1/Z) <T A(tau) B>` over `[0, beta]`: every chain of
    /// eigenstates contributes `c (exp((r + i w_n) beta) - 1) / (r + i w_n)`,
    /// `c` its matrix element times the weight of its origin (masked by
    /// `ThermalState::truncate`), `r` the rate of its time, and `beta c`
    /// where `r + i w_n` vanishes. The statistics is that of the
    /// operators: two odd ones take the fermionic frequencies
    /// `(2 n + 1) pi / beta`, two even ones the bosonic `2 n pi / beta`.
    /// `G` is the function itself: with `A = c_a` and `B = c^dag_a` it is
    /// the negative of the single-particle Green's function.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for other than two operators, for
    /// operators of different parities, at `beta = 0` and for a
    /// Matsubara index out of range.
    pub fn imfreq(&self, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        if self.k != 1 {
            return Err(Error::InvalidInput(format!(
                "MultiTime::imfreq: the transform needs two operators, the function has {}",
                self.k + 1
            )));
        }
        let Some(odd) = self.fermionic else {
            return Err(Error::InvalidInput(
                "MultiTime::imfreq: the operators at the time and at the time zero have different parities, the average vanishes"
                    .to_owned(),
            ));
        };
        if self.beta == 0.0 {
            return Err(Error::InvalidInput(
                "MultiTime::imfreq: beta must be positive".to_owned(),
            ));
        }
        ns.iter()
            .map(|&n| {
                if n.unsigned_abs() > 1 << 52 {
                    return Err(Error::InvalidInput(format!(
                        "MultiTime::imfreq: the Matsubara index {n} is out of range"
                    )));
                }
                let omega = (2.0 * n as f64 + if odd { 1.0 } else { 0.0 }) * PI / self.beta;
                // `exp(i w beta)` is `-1` for the fermionic frequencies and
                // `1` for the bosonic ones
                let sign = if odd { -1.0 } else { 1.0 };
                let mut sum = Complex::ZERO;
                for chain in &self.chains[0] {
                    let (rate, pole) = (chain.rates[0], Complex::new(chain.rates[0], omega));
                    let weight = chain.log_weight.exp();
                    if pole.abs() * self.beta < 1e-3 {
                        // the limit through the series of
                        // `beta (exp(x) - 1) / x`
                        let x = pole.scale(self.beta);
                        sum += chain.matrix.scale(weight)
                            * Complex::from(self.beta)
                            * (Complex::ONE
                                + x.scale(0.5)
                                + (x * x).scale(1.0 / 6.0)
                                + (x * x * x).scale(1.0 / 24.0));
                        continue;
                    }
                    // `w exp(beta r)` is the Boltzmann weight of the state
                    // the time leads to, `e^{-beta (E_1 - E_min)}`: taken
                    // from the logarithm of the weight of the origin, it
                    // neither overflows with a large rate nor vanishes
                    // with an origin whose weight underflowed
                    let grown = (chain.log_weight + self.beta * rate).exp();
                    sum += chain.matrix * (Complex::from(sign * grown - weight) / pole);
                }
                Ok(sum.scale(1.0 / self.z_shift))
            })
            .collect()
    }

    /// `G` on the `k`-fold grid `axis x ... x axis`, in the row-major
    /// order of the indices, the index of the first operator varying
    /// slowest.
    ///
    /// The points are enumerated ordering by ordering: the cube of the
    /// times is cut into its `k!` tetrahedra and every tetrahedron is
    /// evaluated with the chains of its ordering. The points of two
    /// equal times lie on no tetrahedron and are left undefined.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty axis or a time that
    /// is not finite or outside `[0, beta)`, and
    /// `Error::CapacityExceeded` when the grid would exceed the budget
    /// of 2 GiB.
    pub fn grid(&self, axis: &[f64]) -> Result<Vec<Complex>, Error> {
        if axis.is_empty() {
            return Err(Error::InvalidInput(
                "MultiTime::grid: an empty axis".to_owned(),
            ));
        }
        if axis
            .iter()
            .any(|t| !t.is_finite() || !(0.0..self.beta).contains(t))
        {
            return Err(Error::InvalidInput(format!(
                "MultiTime::grid: a time is outside [0, {})",
                self.beta
            )));
        }
        // the budget: a complex number per point of the grid, a number
        // that overflows a `usize` or the budget alike
        let points = axis.len().checked_pow(self.k as u32).unwrap_or(usize::MAX);
        ensure(dense(points, 1, 1), DENSE_BUDGET)?;
        let mut out = vec![Complex::new(f64::NAN, f64::NAN); points];
        let mut indices = vec![0usize; self.k];
        for found in 0..self.orderings.len() {
            self.scatter(found, axis, &mut indices, 0, f64::INFINITY, &mut out);
        }
        Ok(out)
    }

    /// Fills the tetrahedron of the ordering `found`: the slot `slot`
    /// takes every index of the axis whose time is below `above`, the
    /// time of the previous slot, the slots before it being fixed in
    /// `indices`.
    fn scatter(
        &self,
        found: usize,
        axis: &[f64],
        indices: &mut [usize],
        slot: usize,
        above: f64,
        out: &mut [Complex],
    ) {
        let order = &self.orderings[found];
        for (index, &t) in axis.iter().enumerate() {
            if t >= above {
                continue;
            }
            indices[order[slot]] = index;
            if slot + 1 == self.k {
                let mut position = 0;
                for &index in indices.iter() {
                    position = position * axis.len() + index;
                }
                let times: Vec<f64> = indices.iter().map(|&i| axis[i]).collect();
                out[position] = self.value(found, order, &times);
            } else {
                self.scatter(found, axis, indices, slot + 1, t, out);
            }
        }
    }
}

/// The search of the chains of one sequence of operators.
struct Search<'a> {
    /// The operators, in the order they act.
    action: Vec<usize>,

    /// The links of the operators.
    links: &'a Links,

    /// The thermal state.
    ts: &'a ThermalState,

    /// The sign of the sequence.
    sign: Complex,

    /// The bytes the chains may take: the search stops once they would
    /// need more.
    budget: usize,
}

impl Search<'_> {
    /// One step of the search: the operator `self.action[level]` acts
    /// on the eigenstate `current`, `first` being `m_0`, `product` the
    /// matrix elements met so far and `path` the shifted energies of
    /// the states met so far.
    fn step(
        &self,
        level: usize,
        current: (usize, usize),
        first: (usize, usize),
        product: Complex,
        path: &mut Vec<f64>,
        found: &mut Vec<Chain>,
    ) -> Result<(), Error> {
        let diag = self.ts.diagonalized();
        for (target, matrix) in &self.links[self.action[level]][current.0] {
            for row in 0..matrix.nrows() {
                let element = matrix.get(row, current.1);
                if element == Complex::ZERO {
                    continue;
                }
                let product = product * element;
                if level + 1 == self.action.len() {
                    // the operator at the latest time closes the chain
                    if (*target, row) == first {
                        // the budget stops the search here
                        let limit = self.budget / size_of::<Chain>();
                        if found.len() == limit {
                            return Err(Error::CapacityExceeded {
                                requested: (limit + 1) * size_of::<Chain>(),
                                limit: self.budget,
                            });
                        }
                        found.push(self.chain(product, path));
                    }
                    continue;
                }
                path.push(diag.blocks()[*target].evals[row] - diag.emin);
                self.step(level + 1, (*target, row), first, product, path, found)?;
                path.pop();
            }
        }
        Ok(())
    }

    /// The closed chain of the states met, `path` holding the shifted
    /// energies of `m_0` and then of the state after every operator but
    /// the last.
    fn chain(&self, product: Complex, path: &[f64]) -> Chain {
        let k = path.len() - 1;
        let mut rates = [0.0; 3];
        for (slot, rate) in rates.iter_mut().enumerate().take(k) {
            let before = if slot == 0 {
                path[0]
            } else {
                path[k + 1 - slot]
            };
            *rate = before - path[k - slot];
        }
        Chain {
            matrix: self.sign * product,
            rates,
            log_weight: -self.ts.beta() * path[0],
        }
    }
}

/// Per operator and source block, the blocks it leads to with the
/// matrix elements between the eigenstates.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn links(diag: &Diagonalized, operators: &[Expr]) -> Result<Links, Error> {
    operators
        .iter()
        .map(|op| {
            (0..diag.blocks().len())
                .map(|from| diag.connect(op, from, 0.0))
                .collect()
        })
        .collect()
}

/// The orderings of the numbers `0..k`.
fn orderings(k: usize) -> Vec<Vec<usize>> {
    let mut found = vec![Vec::new()];
    for value in 0..k {
        let mut next = Vec::new();
        for order in &found {
            for position in 0..=order.len() {
                let mut extended = order.clone();
                extended.insert(position, value);
                next.push(extended);
            }
        }
        found = next;
    }
    found
}

/// The sign of the permutation `order` of operators odd in the fermionic
/// ladder operators where `parities` says so: the parity of the pairs of
/// odd operators it meets in the wrong order.
fn sign(order: &[usize], parities: &[bool]) -> Complex {
    let inversions = (0..order.len())
        .flat_map(|a| {
            (a + 1..order.len()).map(move |b| {
                usize::from(order[a] > order[b] && parities[order[a]] && parities[order[b]])
            })
        })
        .sum::<usize>();
    if inversions.is_multiple_of(2) {
        Complex::ONE
    } else {
        Complex::from(-1.0)
    }
}

/// The chains of the sequence `order` of the operators:
/// `operators[order[0]]` sits at the latest time, ...,
/// `operators[order[k-1]]` at the earliest positive time and
/// `operators[last]` at the time zero, where it acts first. The chains
/// of a state `m_0` whose weight is masked are left out.
///
/// # Errors
/// Returns `Error::CapacityExceeded` once the chains would need more
/// than the `budget` bytes: the search stops there, a list growing by
/// doubling holding at most twice the budget at that point.
pub(super) fn chains(
    ts: &ThermalState,
    links: &Links,
    order: &[usize],
    last: usize,
    sign: Complex,
    budget: usize,
) -> Result<Vec<Chain>, Error> {
    let diag = ts.diagonalized();
    let mut action: Vec<usize> = order.iter().rev().copied().collect();
    action.insert(0, last);
    let search = Search {
        action,
        links,
        ts,
        sign,
        budget,
    };
    let mut found = Vec::new();
    let mut path: Vec<f64> = Vec::with_capacity(search.action.len() + 1);
    for (block, spectrum) in diag.blocks().iter().enumerate() {
        let masked = ts.mask(block);
        for (m, energy) in spectrum.evals.iter().enumerate() {
            // a masked state is no origin of a trace
            if masked[m] {
                continue;
            }
            path.push(energy - diag.emin);
            search.step(
                0,
                (block, m),
                (block, m),
                Complex::ONE,
                &mut path,
                &mut found,
            )?;
            path.pop();
        }
    }
    Ok(found)
}

/// Whether the operator `op` is odd in the fermionic ladder operators:
/// `Some(true)` when every term holds an odd number of them,
/// `Some(false)` when every term holds an even number, `None` when the
/// terms differ, the sign of a time ordering being then no number. A
/// mode outside the space is none of them: the operator is refused
/// afterwards, by the operator layer.
pub(super) fn oddness(space: &Space, op: &Expr) -> Option<bool> {
    let count = |term: &crate::ops::Term| {
        term.ops
            .iter()
            .filter(|elem| {
                matches!(elem, Elem::Create(id) | Elem::Annihilate(id)
                    if space.storage_order().contains(id)
                        && matches!(space.factor(*id), Factor::Fermion { .. }))
            })
            .count()
    };
    let mut parities = op.terms().iter().map(|term| count(term) % 2 == 1);
    let first = parities.next()?;
    parities.all(|odd| odd == first).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use crate::basis::{FactorId, Sector, Spin};
    use crate::correlation::TwoParticleOpts;
    use crate::greens::LehmannOpts;

    use crate::constant;
    use crate::correlation::{susceptibility, two_particle};
    use crate::dense::eigh;
    use crate::greens::{iomega, lehmann_single};
    use crate::models::hubbard_chain;
    use crate::testing::{atom, dense_weights, hubbard, ordered_diagonal, thermal};

    /// The annihilator of the mode.
    fn c(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
    }

    /// The creation operator of the mode.
    fn cd(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
    }

    /// The occupation of the mode.
    fn n(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(mode))])
    }

    /// The largest distance of the values `found` to the values `expected`.
    fn distance(found: &[Complex], expected: &[Complex]) -> f64 {
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// The jump of the function across its first two times meeting at
    /// `tau`, the other times in `rest`: twice the difference at `1e-5`
    /// minus the one at `2e-5`, which removes the linear term.
    fn jump(function: &MultiTime, tau: f64, rest: &[f64]) -> Complex {
        let difference = |eps: f64| {
            let mut above = vec![tau + eps, tau];
            let mut below = vec![tau - eps, tau];
            above.extend_from_slice(rest);
            below.extend_from_slice(rest);
            let found = function.tau(&[&above, &below]).expect("tau");
            found[0] - found[1]
        };
        difference(1e-5).scale(2.0) - difference(2e-5)
    }

    /// `<A B(t)>`: `sum_{mn} w_m A_mn B_nm e^{t (E_n - E_m)} / Z_shift`, `A` and `B` leading from one block to another.
    fn product(state: &ThermalState, a: &Expr, b: &Expr, t: f64) -> Complex {
        let diag = state.diagonalized();
        let mut sum = Complex::ZERO;
        for source in 0..diag.blocks().len() {
            for (target, first) in diag.connect(a, source, 0.0).expect("connect") {
                let back = diag.connect(b, target, 0.0).expect("connect");
                let Some((_, second)) = back.into_iter().find(|(block, _)| *block == source) else {
                    continue;
                };
                for (m, em) in diag.blocks()[target].evals.iter().enumerate() {
                    for (n, en) in diag.blocks()[source].evals.iter().enumerate() {
                        let element = first.get(m, n) * second.get(n, m);
                        sum += element.scale(state.weights(target)[m] * (t * (en - em)).exp());
                    }
                }
            }
        }
        sum.scale(1.0 / state.shifted_partition_function())
    }

    /// With one time the function is the negative of the single-particle
    /// Green's function of `SingleParticleGreen`, and its jump across the time zero
    /// is the thermal anticommutator.
    #[test]
    fn the_two_point_function_is_the_lehmann_one() {
        let beta = 7.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let grid: Vec<f64> = (0..=24).map(|k| beta * f64::from(k) / 24.0).collect();
        for (a, b) in [(0, 0), (0, 2), (1, 3), (2, 0)] {
            // the channel is `(0, 0)` for two equal modes and `(0, 1)` otherwise
            let (x, y) = if a == b { (0, 0) } else { (0, 1) };
            let lehmann = lehmann_single(
                &state,
                LehmannOpts {
                    channels: vec![(FactorId::new(a), FactorId::new(b))],
                    ..LehmannOpts::default()
                },
            )
            .expect("lehmann");
            let function =
                MultiTime::new(&state, &[c(a), cd(b)], &MultiTimeOpts::default()).expect("multi");
            let expected: Vec<Complex> = lehmann
                .tau(x, y, &grid)
                .expect("tau")
                .iter()
                .map(|z| -*z)
                .collect();
            let points: Vec<&[f64]> = grid.iter().map(from_ref).collect();
            let found = function.tau(&points).expect("tau");
            assert!(distance(&found, &expected) < 1e-13, "({a}, {b})");

            // `G(0+) + G(beta-) = <{c_a, c^dag_b}>`: the left limit at the
            // time zero is `-G(beta-)` by the antiperiodicity
            let found = function.tau(&[&[0.0], &[beta]]).expect("tau");
            let found = found[0] + found[1];
            let expected = lehmann.anticommutator(x, y).expect("anticommutator");
            assert!((found - expected).abs() < 1e-13, "the jump, ({a}, {b})");
        }
    }

    /// At a low temperature the exponential of the rate times `beta`
    /// overflows while the weight of the origin underflows: the chain
    /// `|1> -> |0> -> |1>` of a lone mode of `800` at `beta = 1`, with
    /// `c` at the time zero and `c^dag` at the time, starts at the
    /// weight `e^{-800}`, zero, and its rate `+800` overflows the
    /// exponential. Their product is the Boltzmann factor of the empty
    /// level: the transform is `-1 / (level + i w_n)`, the value of the
    /// lone mode at any temperature, and no `NaN`; close to the time
    /// `beta` the chain weighs that factor again.
    #[test]
    fn the_matsubara_transform_stays_finite_at_a_low_temperature() {
        let (beta, ns) = (1.0_f64, [-3i64, -1, 0, 2, 5]);
        // the weight of the level `800` underflows and its rate
        // overflows the exponential
        assert!((-(800.0 * beta)).exp() == 0.0 && (800.0 * beta).exp().is_infinite());
        for level in [3.0, 800.0] {
            let space = Space::new(vec![Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            }])
            .expect("space");
            let h = n(0).scale(Complex::from(level));
            let state = thermal(&h, &space, beta);
            // the chain of the occupied level, the only one: `c`
            // annihilates the empty level
            let function =
                MultiTime::new(&state, &[cd(0), c(0)], &MultiTimeOpts::default()).expect("multi");
            assert_eq!(function.len(), 1, "the chain of the occupied level alone");

            let found = function.imfreq(&ns).expect("matsubara");
            for (&n, &z) in ns.iter().zip(&found) {
                let expected = -Complex::ONE / Complex::new(level, iomega(beta, n));
                assert!(
                    (z - expected).abs() < 1e-13,
                    "level {level}, n {n}: {z} vs {expected}"
                );
            }

            // `G(tau) = e^{-level (beta - tau)} / Z`
            let t = beta - 1e-3;
            let found = function.tau(&[&[t]]).expect("tau");
            let expected =
                Complex::from((-level * (beta - t)).exp() / state.shifted_partition_function());
            assert!(
                (found[0] - expected).abs() < 1e-12,
                "level {level}: {} vs {expected}",
                found[0]
            );
        }
    }

    /// With three times the function is the two-particle Green's
    /// function of `TwoParticle`.
    #[test]
    fn the_four_time_function_is_the_two_particle_one() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let channels = [(0, 1, 2, 3), (0, 0, 2, 2), (0, 2, 0, 2), (1, 3, 3, 1)];
        let pair = two_particle(
            &state,
            &TwoParticleOpts {
                channels: channels
                    .iter()
                    .map(|&(i, j, k, l)| {
                        (
                            FactorId::new(i),
                            FactorId::new(j),
                            FactorId::new(k),
                            FactorId::new(l),
                        )
                    })
                    .collect(),
                ..TwoParticleOpts::default()
            },
        )
        .expect("two_particle");
        let axis = [0.11, 0.37, 0.9, 1.6, 2.3, 3.05, 4.4];
        let mut triples = Vec::new();
        for (i, &t1) in axis.iter().enumerate() {
            for (j, &t2) in axis.iter().enumerate() {
                for (k, &t3) in axis.iter().enumerate() {
                    if i != j && j != k && i != k {
                        triples.push((t1, t2, t3));
                    }
                }
            }
        }
        let points: Vec<Vec<f64>> = triples.iter().map(|t| vec![t.0, t.1, t.2]).collect();
        let borrowed: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
        for (index, &(i, j, k, l)) in channels.iter().enumerate() {
            let function = MultiTime::new(
                &state,
                &[c(i), c(j), cd(k), cd(l)],
                &MultiTimeOpts::default(),
            )
            .expect("multi");
            let expected = pair.tau(index, &triples).expect("tau");
            let found = function.tau(&borrowed).expect("tau");
            assert!(distance(&found, &expected) < 1e-13, "({i}, {j}, {k}, {l})");
        }
    }

    /// The jump across two meeting times is the correlator of their
    /// anticommutator with the other operators.
    #[test]
    fn the_jumps_are_the_contact_correlators() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let opts = MultiTimeOpts::default();

        // `{c_0(t), c^dag_0(t)}` is the identity: the jump is `<n_1>`
        let function = MultiTime::new(&state, &[c(0), cd(0), n(1)], &opts).expect("multi");
        let expected = state.expectation(&n(1)).expect("expectation");
        for tau in [0.4, 1.7, 3.3] {
            let found = jump(&function, tau, &[]);
            assert!(
                (found - expected).abs() < 1e-9,
                "tau {tau}: {found:?} vs {expected:?}"
            );
        }

        // `{c_0(t), c_1(t)}` vanishes: there is no jump
        let function = MultiTime::new(&state, &[c(0), c(1), n(1)], &opts).expect("multi");
        for tau in [0.4, 1.7, 3.3] {
            let found = jump(&function, tau, &[]);
            assert!(found.abs() < 1e-9, "tau {tau}: {found:?}");
        }

        // with three times the jump is the two-point function of the
        // remaining operators
        let function = MultiTime::new(&state, &[c(0), cd(0), cd(2), c(2)], &opts).expect("multi");
        let remaining = MultiTime::new(&state, &[cd(2), c(2)], &opts).expect("multi");
        for (tau, t3) in [(0.4, 2.9), (2.1, 0.6), (3.3, 3.9)] {
            let found = jump(&function, tau, &[t3]);
            let expected = remaining.tau(&[&[t3]]).expect("tau")[0];
            assert!(
                (found - expected).abs() < 1e-9,
                "({tau}, {t3}): {found:?} vs {expected:?}"
            );
        }

        // across the time zero, with the identity at the time zero:
        // `G(0+, t2) + G(beta-, t2)` is `<{c_0, c_1(t2)}>`. With three odd
        // operators the jump would vanish, the left limit then being
        // `G(0+, t2)` itself.
        let function =
            MultiTime::new(&state, &[c(0), c(1), constant(Complex::ONE)], &opts).expect("multi");
        for t2 in [0.6, 2.2, 4.0] {
            let found = function.tau(&[&[0.0, t2], &[beta, t2]]).expect("tau");
            let found = found[0] + found[1];
            let expected = product(&state, &c(0), &c(1), t2) + product(&state, &c(1), &c(0), t2);
            assert!(
                (found - expected).abs() < 1e-12,
                "t2 {t2}: {found:?} vs {expected:?}"
            );
        }
    }

    /// The KMS symmetry: the operator at the latest time, its time
    /// lowered by `beta`, becomes the one at the time zero,
    /// `G_[O1, ..., Ok, B](t1, ..., tk) =
    /// G_[O2, ..., Ok, B, O1](t2 + beta - t1, ..., tk + beta - t1, beta - t1)`
    /// for `t1` the latest time. The operators at the times must be
    /// ladder operators, so `B` is one too.
    #[test]
    fn the_latest_operator_moves_to_the_time_zero() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let opts = MultiTimeOpts::default();
        let build = |operators: &[Expr]| MultiTime::new(&state, operators, &opts).expect("multi");
        let one = (build(&[c(0), cd(2)]), build(&[cd(2), c(0)]));
        let two = (build(&[c(0), c(1), cd(2)]), build(&[c(1), cd(2), c(0)]));
        let three = (
            build(&[c(0), c(1), cd(2), cd(3)]),
            build(&[c(1), cd(2), cd(3), c(0)]),
        );

        // the limits of the two-point case: `G_AB(0+) = G_BA(beta-)`
        let found = one.0.tau(&[&[0.0]]).expect("tau")[0];
        let expected = one.1.tau(&[&[beta]]).expect("tau")[0];
        assert!((found - expected).abs() < 1e-12, "the limits");

        for t1 in [1.7, 3.3, 4.6] {
            let found = one.0.tau(&[&[t1]]).expect("tau")[0];
            let expected = one.1.tau(&[&[beta - t1]]).expect("tau")[0];
            assert!((found - expected).abs() < 1e-12, "one time, {t1}");
            for t2 in [0.9, 1.2] {
                let found = two.0.tau(&[&[t1, t2]]).expect("tau")[0];
                let expected = two.1.tau(&[&[t2 + beta - t1, beta - t1]]).expect("tau")[0];
                assert!((found - expected).abs() < 1e-12, "two times, ({t1}, {t2})");
                for t3 in [0.2, 0.5] {
                    let found = three.0.tau(&[&[t1, t2, t3]]).expect("tau")[0];
                    let expected = three
                        .1
                        .tau(&[&[t2 + beta - t1, t3 + beta - t1, beta - t1]])
                        .expect("tau")[0];
                    assert!(
                        (found - expected).abs() < 1e-12,
                        "three times, ({t1}, {t2}, {t3})"
                    );
                }
            }
        }
    }

    /// The grid is filled tetrahedron by tetrahedron with the values of
    /// `MultiTime::tau`, and the points of two equal times are left out.
    #[test]
    fn the_grid_agrees_with_the_points() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let axis = [0.13, 0.8, 1.5, 2.2, 3.1, 3.9, 4.6];
        let size = axis.len();
        for (operators, expected_defined) in [
            (vec![c(0), cd(2)], size),
            (vec![c(0), c(1), cd(2)], size * (size - 1)),
            (
                vec![c(0), cd(1), c(2), cd(3)],
                size * (size - 1) * (size - 2),
            ),
        ] {
            let function =
                MultiTime::new(&state, &operators, &MultiTimeOpts::default()).expect("multi");
            let grid = function.grid(&axis).expect("grid");
            assert_eq!(grid.len(), size.pow(function.order() as u32));
            let mut defined = 0;
            for (position, value) in grid.iter().enumerate() {
                // the indices of the point, the first operator varying slowest
                let mut rest = position;
                let mut times = vec![0.0; function.order()];
                for time in times.iter_mut().rev() {
                    *time = axis[rest % size];
                    rest /= size;
                }
                let distinct = times
                    .iter()
                    .enumerate()
                    .all(|(a, t)| !times[..a].contains(t));
                if !distinct {
                    assert!(value.re.is_nan() && value.im.is_nan(), "{times:?}");
                    continue;
                }
                defined += 1;
                let expected = function.tau(&[&times]).expect("tau")[0];
                assert!((*value - expected).abs() < 1e-13, "{times:?}");
            }
            assert_eq!(defined, expected_defined);
        }
    }

    /// The search of the chains stops at the budget instead of
    /// collecting every chain first: with a budget of ten chains the
    /// error reports the eleventh, not the many the orderings hold.
    #[test]
    fn the_search_of_the_chains_stops_at_the_budget() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let operators = [c(0), c(1), cd(2), cd(3)];
        let full = MultiTime::new(&state, &operators, &MultiTimeOpts::default()).expect("multi");
        assert!(full.len() > 11);

        let budget = 10 * size_of::<Chain>();
        let found = MultiTime::new(&state, &operators, &MultiTimeOpts { budget });
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 11 * size_of::<Chain>() && limit == budget
            ),
            "{found:?}"
        );
    }

    /// A grid beyond the budget, or whose number of points overflows a
    /// `usize`, is refused before anything is allocated.
    #[test]
    fn a_grid_beyond_the_budget_is_refused() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let function = MultiTime::new(
            &state,
            &[c(0), cd(1), c(2), cd(3)],
            &MultiTimeOpts::default(),
        )
        .expect("multi");

        // `513^3` complex numbers take a little more than 2 GiB
        let axis: Vec<f64> = (0..513).map(|i| beta * i as f64 / 513.0).collect();
        let found = function.grid(&axis);
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 513 * 513 * 513 * size_of::<Complex>()
                        && limit == DENSE_BUDGET
            ),
            "{found:?}"
        );

        // `3_000_000^3` overflows a `usize`
        let axis: Vec<f64> = (0..3_000_000)
            .map(|i| beta * i as f64 / 3_000_000.0)
            .collect();
        let found = function.grid(&axis);
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == usize::MAX && limit == DENSE_BUDGET
            ),
            "{found:?}"
        );
    }

    /// Invalid requests are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let opts = MultiTimeOpts::default();
        let build = |operators: &[Expr]| MultiTime::new(&state, operators, &opts);
        assert!(matches!(build(&[]), Err(Error::InvalidInput(_))));
        assert!(matches!(build(&[c(0)]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            build(&[c(0), c(1), c(2), c(3), c(0)]),
            Err(Error::InvalidInput(_))
        ));
        // an operator at a time whose terms are of both parities; an
        // even operator and a sum of odd operators are taken
        assert!(matches!(
            build(&[n(0) + c(1), c(1)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(build(&[n(0), c(1)]).is_ok());
        assert!(build(&[c(0) + c(1), c(1)]).is_ok());
        // an operator naming a mode outside the space: refused by the
        // operator layer, no panic on its parity
        let outside = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(9))]);
        assert!(matches!(
            build(&[outside, c(0)]),
            Err(Error::InvalidInput(_))
        ));
        // a chain does not fit the budget
        let found = MultiTime::new(
            &state,
            &[c(0), c(1), cd(2), cd(3)],
            &MultiTimeOpts { budget: 1 },
        );
        assert!(
            matches!(found, Err(Error::CapacityExceeded { requested, limit }) if requested > limit),
            "{found:?}"
        );

        let function = MultiTime::new(&state, &[c(0), c(1), cd(2)], &opts).expect("multi");
        assert!(matches!(
            function.tau(&[&[0.1]]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            function.tau(&[&[0.1, f64::NAN, 0.2]]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            function.tau(&[&[0.1, 0.3, 0.1]]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(function.grid(&[]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            function.grid(&[0.1, beta]),
            Err(Error::InvalidInput(_))
        ));
    }
    /// The eigenstates of every block of the state one after the other:
    /// their shifted energies, their weights and the `operators` between
    /// them, dense over all the blocks.
    fn global(state: &ThermalState, operators: &[Expr]) -> (Vec<f64>, Vec<f64>, Vec<Matrix>) {
        let diag = state.diagonalized();
        let (mut energies, mut weights, mut offset) = (Vec::new(), Vec::new(), Vec::new());
        for block in 0..diag.blocks().len() {
            offset.push(energies.len());
            energies.extend(diag.blocks()[block].evals.iter().map(|e| e - diag.emin));
            weights.extend_from_slice(state.weights(block));
        }
        let size = energies.len();
        let matrices = operators
            .iter()
            .map(|op| {
                let mut matrix = Matrix::zeros_shape(size, size);
                for source in 0..diag.blocks().len() {
                    for (target, link) in diag.connect(op, source, 0.0).expect("connect") {
                        for i in 0..link.nrows() {
                            for j in 0..link.ncols() {
                                matrix.set(offset[target] + i, offset[source] + j, link.get(i, j));
                            }
                        }
                    }
                }
                matrix
            })
            .collect();
        (energies, weights, matrices)
    }

    /// `(1/Z) <O_a(t_a) O_b(t_b) B>` from the dense matrices of the
    /// operators `[O_a, O_b, B]`, `O_a` sitting at the later time.
    fn dense(
        energies: &[f64],
        weights: &[f64],
        matrices: &[Matrix; 3],
        times: [f64; 2],
    ) -> Complex {
        let size = energies.len();
        let [first, second, last] = matrices;
        let mut sum = Complex::ZERO;
        for m in 0..size {
            for n in 0..size {
                // `<m|O_a(t_a)|n>`
                let a =
                    first.get(m, n) * Complex::from((times[0] * (energies[n] - energies[m])).exp());
                if a == Complex::ZERO {
                    continue;
                }
                for p in 0..size {
                    // `<n|O_b(t_b)|p>`
                    let b = second.get(n, p)
                        * Complex::from((times[1] * (energies[p] - energies[n])).exp());
                    if b == Complex::ZERO {
                        continue;
                    }
                    sum += (a * b * last.get(p, m)).scale(weights[m]);
                }
            }
        }
        sum.scale(1.0 / weights.iter().sum::<f64>())
    }

    /// Operators of every kind at the times, both orders of the times
    /// against the dense definition `<T A_1(t_1) A_2(t_2) B>`: even
    /// ones, odd ones that are no single ladder operator, a sum of odd
    /// ones, and a sign only when two odd ones trade their times; the
    /// operator at the time zero may mix the parities. An operator at a
    /// time with terms of both parities is rejected.
    #[test]
    fn operators_of_either_parity_follow_their_definition() {
        let beta = 6.0;
        let (space, h) = hubbard(1, 1.0, 3.0, 0.8);
        let state = thermal(&h, &space, beta);
        let opts = MultiTimeOpts::default();
        let plus = Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        );
        let minus = Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(1)),
                Elem::Annihilate(FactorId::new(0)),
            ],
        );
        let sz = Expr::new(Complex::from(0.5), vec![Elem::Number(FactorId::new(0))])
            - Expr::new(Complex::from(0.5), vec![Elem::Number(FactorId::new(1))]);
        // an odd operator of three ladder operators
        let three = Expr::new(
            Complex::ONE,
            vec![
                Elem::Annihilate(FactorId::new(1)),
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(0)),
            ],
        );
        let mixed = n(0) + c(1);
        // the operators and whether the two at the times are both odd
        let cases = [
            (vec![n(0), plus.clone(), mixed.clone()], false),
            (vec![plus, minus, sz], false),
            (vec![n(0), c(1), mixed.clone()], false),
            (vec![three.clone(), cd(0), mixed.clone()], true),
            (vec![c(0) + c(1), three, n(0)], true),
            (vec![c(1), cd(0), mixed.clone()], true),
        ];
        let times = [
            [0.3, 0.8],
            [0.8, 0.3],
            [0.15, 0.55],
            [0.6, 0.25],
            [0.45, 0.1],
        ];
        for (case, (operators, odd)) in cases.into_iter().enumerate() {
            let function = MultiTime::new(&state, &operators, &opts).expect("multi");
            let (energies, weights, matrices) = global(&state, &operators);
            let [first, second, last]: [&Matrix; 3] = [&matrices[0], &matrices[1], &matrices[2]];
            for pair in times {
                let [t1, t2] = pair.map(|t| t * beta);
                let found = function.tau(&[&[t1, t2]]).expect("tau")[0];
                // the operators by decreasing time
                let (a, b) = if t1 > t2 {
                    (first, second)
                } else {
                    (second, first)
                };
                let exact = dense(
                    &energies,
                    &weights,
                    &[a.clone(), b.clone(), last.clone()],
                    [t1.max(t2), t1.min(t2)],
                );
                // two odd operators change sign when the order of the
                // times is the other one
                let sign = if t1 > t2 || !odd {
                    Complex::ONE
                } else {
                    Complex::from(-1.0)
                };
                let error = (found - sign * exact).abs();
                assert!(
                    error < 1e-11 * (1.0 + exact.abs()),
                    "the case {case} at {pair:?}: {found} vs {exact}"
                );
            }
        }
        assert!(matches!(
            MultiTime::new(&state, &[mixed, c(1), n(0)], &opts),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A masked state is no origin of the chains: on the Hubbard atom
    /// at `beta = 20` truncated at `1e-6` and on the dimer at `beta = 5`
    /// truncated at `0.05`, the functions of one to three times are the
    /// dense traces over the unmasked states alone, their distance to
    /// the untruncated functions stays below `omitted` times the largest
    /// diagonal element of the time-ordered product on a masked state,
    /// and a cutoff of zero changes nothing.
    #[test]
    fn masked_states_are_no_origins() {
        let dimer = hubbard(2, 0.6, 2.3, 1.1);
        let (space, h, _, _) = atom(3.0, 1.5);
        let models = [(space, h, 20.0, 1e-6), (dimer.0, dimer.1, 5.0, 0.05)];
        let cases: Vec<Vec<Expr>> = vec![
            vec![c(0), c(1), cd(1), cd(0)],
            vec![c(0), cd(0), n(0)],
            vec![n(0), cd(1), c(1)],
            vec![n(0), n(1)],
        ];
        // the times as fractions of the inverse temperature, decreasing
        let points: Vec<Vec<Vec<f64>>> = vec![
            vec![
                vec![0.6, 0.35, 0.15],
                vec![0.95, 0.5, 0.05],
                vec![0.2, 0.1, 0.025],
            ],
            vec![vec![0.45, 0.15], vec![0.75, 0.1]],
            vec![vec![0.55, 0.3]],
            vec![vec![0.4]],
        ];
        let opts = MultiTimeOpts::default();
        for (space, h, beta, cutoff) in models {
            let state = thermal(&h, &space, beta);
            let cut = state.clone().truncate(cutoff).expect("truncate");
            let plain = state.clone().truncate(0.0).expect("zero").state;
            // the dense weights decide which eigenstates the cutoff masks
            let (evals, _) = ordered_diagonal(&space, &h, &[], &[], &n(0));
            let weights = dense_weights(&evals, beta);
            let hidden: Vec<usize> = (0..evals.len()).filter(|&i| weights[i] < cutoff).collect();
            assert!(!hidden.is_empty() && hidden.len() < evals.len());
            for (case, operators) in cases.iter().enumerate() {
                let full = MultiTime::new(&state, operators, &opts).expect("full");
                let masked = MultiTime::new(&cut.state, operators, &opts).expect("masked");
                let same = MultiTime::new(&plain, operators, &opts).expect("plain");
                assert!(masked.len() < full.len(), "the case {case}");
                let times: Vec<Vec<f64>> = points[case]
                    .iter()
                    .map(|point| point.iter().map(|&x| x * beta).collect())
                    .collect();
                let borrowed: Vec<&[f64]> = times.iter().map(|t| t.as_slice()).collect();
                let whole = full.tau(&borrowed).expect("tau");
                let found = masked.tau(&borrowed).expect("tau");
                assert_eq!(whole, same.tau(&borrowed).expect("tau"));
                for (k, times) in times.iter().enumerate() {
                    let k_times = times.len();
                    let at_times: Vec<&Expr> = operators[..k_times].iter().collect();
                    let (_, diag) =
                        ordered_diagonal(&space, &h, &at_times, times, &operators[k_times]);
                    let dense: Complex = (0..evals.len())
                        .filter(|&i| !hidden.contains(&i))
                        .map(|i| diag[i].scale(weights[i]))
                        .fold(Complex::ZERO, |sum, z| sum + z);
                    assert!(
                        (found[k] - dense).abs() < 1e-11 * (1.0 + dense.abs()),
                        "beta {beta}, the case {case} at {times:?}: {} vs {dense}",
                        found[k]
                    );
                    let bound =
                        cut.omitted * hidden.iter().map(|&i| diag[i].abs()).fold(0.0, f64::max);
                    assert!(
                        (whole[k] - found[k]).abs() <= bound * (1.0 + 1e-12),
                        "beta {beta}, the case {case} at {times:?}: {} vs {bound}",
                        (whole[k] - found[k]).abs()
                    );
                }
            }
        }
    }

    /// The Matsubara transform of the two-point function: with `A = c_a`
    /// and `B = c^dag_a` it is the negative of the single-particle
    /// function of `LehmannTerms::imfreq`, on the dimer and against the closed
    /// form of the half-filled Hubbard atom; an odd string agrees with a
    /// direct sum over the eigenstates, an even pair with
    /// `Susceptibility::imfreq`; the terms of equal energy take their limit
    /// at `n = 0`; the trapezoidal rule on a fine grid agrees, on the plain
    /// and on the truncated state; other than two operators, a pair of
    /// different parities and an index out of range are refused.
    #[test]
    fn the_matsubara_transform_of_two_points() {
        let (t, u, mu, beta) = (0.6, 2.3, 1.1, 5.0);
        let dimer = hubbard_chain(2, t, u, mu).expect("chain");
        let (space, h) = (dimer.space.clone(), dimer.hamiltonian.clone());
        let state = thermal(&h, &space, beta);
        let opts = MultiTimeOpts::default();
        let ns: Vec<i64> = (-8..=8).collect();

        // `<T c(tau) c^dag>` is the negative of the single-particle
        // function
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(0)),
                    (FactorId::new(2), FactorId::new(2)),
                ],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let ladder = MultiTime::new(&state, &[c(0), cd(0)], &opts).expect("multi");
        for (channel, mode) in [(0, 0usize), (1, 2)] {
            let function = if mode == 0 {
                &ladder
            } else {
                &MultiTime::new(&state, &[c(mode), cd(mode)], &opts).expect("multi")
            };
            let found = function.imfreq(&ns).expect("matsubara");
            let expected: Vec<Complex> = lehmann
                .term_list(channel, channel, &LehmannOpts::default())
                .expect("terms")
                .imfreq(&ns)
                .into_iter()
                .map(|z| -z)
                .collect();
            assert!(distance(&found, &expected) < 1e-12, "the mode {mode}");
        }

        // an odd string against the direct sum over the eigenstates of the
        // whole space
        let string = Expr::new(
            Complex::ONE,
            vec![
                Elem::Annihilate(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
                Elem::Annihilate(FactorId::new(2)),
            ],
        );
        let dagger = string.dagger();
        let function =
            MultiTime::new(&state, &[string.clone(), dagger.clone()], &opts).expect("multi");
        let found = function.imfreq(&ns).expect("matsubara");
        assert!(found.iter().any(|z| z.abs() > 1e-3));
        let whole = Sector::new(&space, &[]).expect("sector");
        let dense = |op: &Expr| op.assemble(&space, &whole, &whole, 0.0).expect("block");
        let (evals, vectors) = eigh(&dense(&h)).expect("eigh");
        let rotate = |op: &Expr| vectors.adjoint().matmul(&dense(op)).matmul(&vectors);
        let (first, second) = (rotate(&string), rotate(&dagger));
        let weights = dense_weights(&evals, beta);
        let size = evals.len();
        for (&index, &value) in ns.iter().zip(&found) {
            let omega = iomega(beta, index);
            let mut expected = Complex::ZERO;
            for m in 0..size {
                for k in 0..size {
                    let kernel = first.get(m, k) * second.get(k, m);
                    if kernel == Complex::ZERO || weights[m] == 0.0 {
                        continue;
                    }
                    let pole = Complex::new(evals[m] - evals[k], omega);
                    let integral = if pole == Complex::ZERO {
                        Complex::from(beta)
                    } else {
                        (pole.scale(beta).exp() - Complex::ONE) / pole
                    };
                    expected += kernel.scale(weights[m]) * integral;
                }
            }
            assert!(
                (value - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                "n = {index}: {value} vs {expected}"
            );
        }

        // an even pair is the bosonic correlation
        let pair = MultiTime::new(&state, &[n(0), n(1)], &opts).expect("multi");
        let found = pair.imfreq(&ns).expect("matsubara");
        let chi = susceptibility(&state, &[(n(0), n(1))]).expect("susceptibility");
        let expected = chi.imfreq(0, &ns).expect("imfreq");
        assert!(distance(&found, &expected) < 1e-12);

        // the half-filled Hubbard atom: `- i w / ((i w)^2 - (U / 2)^2)`
        let big = 2.4;
        let (space, h) = hubbard(1, 0.0, big, big / 2.0);
        let state = thermal(&h, &space, beta);
        let function = MultiTime::new(&state, &[c(0), cd(0)], &opts).expect("multi");
        let found = function.imfreq(&ns).expect("matsubara");
        for (&index, &value) in ns.iter().zip(&found) {
            let z = Complex::new(0.0, iomega(beta, index));
            let expected = -z / (z * z - Complex::from(big * big / 4.0));
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {index}: {value} vs {expected}"
            );
        }

        // the terms of equal energy: the spin flip of the atom at `mu`,
        // constant in time, `beta` times the weight of the doublet at
        // `n = 0` and nothing elsewhere
        let (mu, beta) = (0.5, 4.0);
        let (space, h) = hubbard(1, 0.0, 1.0, mu);
        let state = thermal(&h, &space, beta);
        let flip = |a: usize, b: usize| {
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(a)),
                    Elem::Annihilate(FactorId::new(b)),
                ],
            )
        };
        let function = MultiTime::new(&state, &[flip(0, 1), flip(1, 0)], &opts).expect("multi");
        let ns = [-2, 0, 3];
        let found = function.imfreq(&ns).expect("matsubara");
        let exact = Complex::from(1.0 / (2.0 + 2.0 * (-beta * mu).exp()));
        for (&index, &value) in ns.iter().zip(&found) {
            let expected = if index == 0 {
                exact.scale(beta)
            } else {
                Complex::ZERO
            };
            assert!(
                (value - expected).abs() < 1e-12,
                "n = {index}: {value} vs {expected}"
            );
        }

        // the trapezoidal rule on a fine grid, on the plain and on the
        // truncated state
        let (t, u, mu, beta) = (0.6, 2.3, 1.1, 5.0);
        let dimer = hubbard_chain(2, t, u, mu).expect("chain");
        let plain = thermal(&dimer.hamiltonian, &dimer.space, beta);
        let cut = plain.clone().truncate(0.05).expect("truncate").state;
        let steps = 80_000;
        let points: Vec<f64> = (0..=steps)
            .map(|k| beta * k as f64 / steps as f64)
            .collect();
        let borrowed: Vec<&[f64]> = points.iter().map(from_ref).collect();
        for state in [&plain, &cut] {
            let function = MultiTime::new(state, &[c(0), cd(0)], &opts).expect("multi");
            let values = function.tau(&borrowed).expect("tau");
            let ns = [-3, 0, 2];
            let found = function.imfreq(&ns).expect("matsubara");
            for (&index, &value) in ns.iter().zip(&found) {
                let omega = iomega(beta, index);
                let mut integral = Complex::ZERO;
                for k in 0..=steps {
                    let weight = if k == 0 || k == steps { 0.5 } else { 1.0 };
                    let phase = Complex::new(0.0, omega * points[k]).exp();
                    integral += phase * values[k].scale(weight);
                }
                let integral = integral.scale(beta / steps as f64);
                assert!(
                    (value - integral).abs() < 1e-6 * (1.0 + integral.abs()),
                    "n = {index}: {value} vs {integral}"
                );
            }
            // other than two operators, a pair of different parities and
            // an index out of range are refused
            let three = MultiTime::new(state, &[c(0), c(1), cd(1), cd(0)], &opts).expect("multi");
            assert!(matches!(three.imfreq(&[0]), Err(Error::InvalidInput(_))));
            let mixed = MultiTime::new(state, &[c(0), n(0)], &opts).expect("multi");
            assert!(matches!(mixed.imfreq(&[0]), Err(Error::InvalidInput(_))));
            assert!(matches!(
                function.imfreq(&[1 << 53]),
                Err(Error::InvalidInput(_))
            ));
            assert!(function.imfreq(&[1 << 52]).is_ok());
        }
    }
}
