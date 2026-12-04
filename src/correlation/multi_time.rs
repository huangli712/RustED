//
// Project : RustED (风荷)
// File    : src/correlation/multi_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions of several imaginary times in Lehmann
//           representation
//

use std::mem::size_of;

use crate::basis::{Factor, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::{Diagonalized, ThermalState};

/// Default memory of the chains of one ordering, in bytes.
const CHAIN_BUDGET: usize = 2 << 30;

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

    /// The Boltzmann weight of `m_0`.
    pub(super) weight: f64,
}

/// The settings of the Green's functions of several imaginary times.
#[derive(Clone, Debug)]
pub struct MultiTimeOpts {
    /// Maximal memory of the chains of one ordering, in bytes.
    pub budget: usize,
}

impl Default for MultiTimeOpts {
    /// The memory of `CHAIN_BUDGET`.
    fn default() -> MultiTimeOpts {
        MultiTimeOpts {
            budget: CHAIN_BUDGET,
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
    ) {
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
                        found.push(self.chain(product, path, first));
                    }
                    continue;
                }
                path.push(diag.blocks[*target].evals[row] - diag.emin);
                self.step(level + 1, (*target, row), first, product, path, found);
                path.pop();
            }
        }
    }

    /// The closed chain of the states met, `path` holding the shifted
    /// energies of `m_0` and then of the state after every operator but
    /// the last.
    fn chain(&self, product: Complex, path: &[f64], first: (usize, usize)) -> Chain {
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
            weight: self.ts.weights(first.0)[first.1],
        }
    }
}

/// A Green's function of several imaginary times on a thermal state:
/// `G(t_1, ..., t_k) = (1/Z) <T A_1(t_1) ... A_k(t_k) B>`, with the
/// operators `A_1` to `A_k` at the times and `B` at the time zero.
/// The operators at the times are single fermionic ladder operators;
/// the time ordering sorts them by decreasing time with the sign of
/// the permutation, `B` staying the earliest.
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
    /// with an operator at a time that is not a single fermionic ladder
    /// operator, the errors of `Diagonalized::connect`, and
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
        for op in &operators[..k] {
            if !ladder(&diag.space, op) {
                return Err(Error::InvalidInput(
                    "MultiTime::new: an operator at a time must be a single fermionic ladder operator"
                        .to_owned(),
                ));
            }
        }
        let linked = links(diag, operators)?;
        let mut orders = Vec::new();
        let mut lists = Vec::new();
        for order in orderings(k) {
            let found = chains(ts, &linked, &order, k, sign(&order));
            let requested = found.len() * size_of::<Chain>();
            if requested > opts.budget {
                return Err(Error::CapacityExceeded {
                    requested,
                    limit: opts.budget,
                });
            }
            orders.push(order);
            lists.push(found);
        }
        Ok(MultiTime {
            beta: ts.beta(),
            z_shift: ts.shifted_partition_function(),
            k,
            orderings: orders,
            chains: lists,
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
            let mut decay = chain.weight;
            for (slot, &rate) in chain.rates[..self.k].iter().enumerate() {
                decay *= (times[order[slot]] * rate).exp();
            }
            sum += chain.matrix.scale(decay);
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
    /// is not finite or outside `[0, beta)`.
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
        let mut out = vec![Complex::new(f64::NAN, f64::NAN); axis.len().pow(self.k as u32)];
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

/// Per operator and source block, the blocks it leads to with the
/// matrix elements between the eigenstates.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn links(diag: &Diagonalized, operators: &[Expr]) -> Result<Links, Error> {
    operators
        .iter()
        .map(|op| {
            (0..diag.blocks.len())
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

/// The sign of the permutation `order`: the parity of its inversions.
fn sign(order: &[usize]) -> Complex {
    let inversions = (0..order.len())
        .flat_map(|a| (a + 1..order.len()).map(move |b| usize::from(order[a] > order[b])))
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
/// `operators[last]` at the time zero, where it acts first.
pub(super) fn chains(
    ts: &ThermalState,
    links: &Links,
    order: &[usize],
    last: usize,
    sign: Complex,
) -> Vec<Chain> {
    let diag = ts.diagonalized();
    let mut action: Vec<usize> = order.iter().rev().copied().collect();
    action.insert(0, last);
    let search = Search {
        action,
        links,
        ts,
        sign,
    };
    let mut found = Vec::new();
    let mut path: Vec<f64> = Vec::with_capacity(search.action.len() + 1);
    for (block, spectrum) in diag.blocks.iter().enumerate() {
        for (m, energy) in spectrum.evals.iter().enumerate() {
            path.push(energy - diag.emin);
            search.step(
                0,
                (block, m),
                (block, m),
                Complex::ONE,
                &mut path,
                &mut found,
            );
            path.pop();
        }
    }
    found
}

/// Whether `op` is a single fermionic ladder operator of the space.
fn ladder(space: &Space, op: &Expr) -> bool {
    op.terms.len() == 1
        && op.terms[0].ops.len() == 1
        && match &op.terms[0].ops[0] {
            Elem::Annihilate(id) | Elem::Create(id) => {
                matches!(space.factor(*id), Factor::Fermion { .. })
            }
            _ => false,
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use crate::basis::FactorId;
    use crate::correlation::TwoParticleOpts;
    use crate::greens::LehmannOpts;

    use crate::constant;
    use crate::correlation::two_particle;
    use crate::greens::lehmann_single;
    use crate::testing::{hubbard, thermal};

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
        for source in 0..diag.blocks.len() {
            for (target, first) in diag.connect(a, source, 0.0).expect("connect") {
                let back = diag.connect(b, target, 0.0).expect("connect");
                let Some((_, second)) = back.into_iter().find(|(block, _)| *block == source) else {
                    continue;
                };
                for (m, em) in diag.blocks[target].evals.iter().enumerate() {
                    for (n, en) in diag.blocks[source].evals.iter().enumerate() {
                        let element = first.get(m, n) * second.get(n, m);
                        sum += element.scale(state.weights(target)[m] * (t * (en - em)).exp());
                    }
                }
            }
        }
        sum.scale(1.0 / state.shifted_partition_function())
    }

    /// With one time the function is the negative of the single-particle
    /// Green's function of `Lehmann`, and its jump across the time zero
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
        // an operator at a time that is not a single ladder operator
        assert!(matches!(build(&[n(0), c(1)]), Err(Error::InvalidInput(_))));
        let sum = c(0) + c(1);
        assert!(matches!(
            build(&[sum.clone(), c(1)]),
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
}
