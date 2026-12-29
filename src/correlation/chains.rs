//
// Project : RustED (风荷)
// File    : src/correlation/chains.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : closed chains of eigenstates for multi-time correlation functions
//

use std::cell::Cell;
use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::spectral::Links;
use crate::thermal::ThermalState;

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

/// The search of the chains of one function: the sequences of its
/// operators searched one after the other share the budget.
pub(super) struct ChainSearch<'a> {
    /// The operators, in the order they act, of the sequence being
    /// searched.
    action: Vec<usize>,

    /// The links of the operators.
    links: &'a Links,

    /// The thermal state.
    ts: &'a ThermalState,

    /// The sign of the sequence being searched.
    sign: Complex,

    /// The chains met so far, over the sequences searched.
    met: Cell<usize>,

    /// The bytes the chains may take, over the sequences: the search
    /// stops once they would need more.
    budget: usize,
}

impl<'a> ChainSearch<'a> {
    /// The search of the operators of the `links` on the thermal state
    /// `ts`, the chains of all its sequences taking at most the
    /// `budget` bytes.
    pub(super) fn new(ts: &'a ThermalState, links: &'a Links, budget: usize) -> ChainSearch<'a> {
        ChainSearch {
            action: Vec::new(),
            links,
            ts,
            sign: Complex::ONE,
            met: Cell::new(0),
            budget,
        }
    }

    /// The chains of the sequence `order` of the operators:
    /// `operators[order[0]]` sits at the latest time, ...,
    /// `operators[order[k-1]]` at the earliest positive time and
    /// `operators[last]` at the time zero, where it acts first. The chains
    /// of a state `m_0` whose weight is masked are left out. The chains
    /// count against those of the sequences searched before.
    ///
    /// # Panics
    /// Panics in a debug build for more than three operators at the
    /// times, the slots of `Chain::rates`.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` once the chains of the sequences
    /// of this search would need more than the `budget` bytes: the
    /// search stops there, the lists growing by doubling holding at most
    /// twice the budget at that point.
    pub(super) fn chains(
        &mut self,
        order: &[usize],
        last: usize,
        sign: Complex,
    ) -> Result<Vec<Chain>, Error> {
        debug_assert!(
            order.len() <= 3,
            "ChainSearch::chains: at most three operators at the times"
        );
        self.action = order.iter().rev().copied().collect();
        self.action.insert(0, last);
        self.sign = sign;
        let diag = self.ts.diagonalized();
        let mut found = Vec::new();
        let mut path: Vec<f64> = Vec::with_capacity(self.action.len() + 1);
        for (block, spectrum) in diag.blocks().iter().enumerate() {
            let masked = self.ts.mask(block);
            for (m, energy) in spectrum.evals.iter().enumerate() {
                // a masked state is no origin of a trace
                if masked[m] {
                    continue;
                }
                path.push(energy - diag.emin);
                self.step(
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
                        if self.met.get() == limit {
                            return Err(Error::CapacityExceeded {
                                requested: (limit + 1) * size_of::<Chain>(),
                                limit: self.budget,
                            });
                        }
                        self.met.set(self.met.get() + 1);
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

/// The orderings of the numbers `0..k`.
pub(super) fn orderings(k: usize) -> Vec<Vec<usize>> {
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
pub(super) fn sign(order: &[usize], parities: &[bool]) -> Complex {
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

/// Check that the `modes` are fermionic modes of the `space`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode outside the space or one
/// that is not fermionic, the messages naming the `caller`.
pub(super) fn check_modes(
    space: &Space,
    modes: impl IntoIterator<Item = FactorId>,
    caller: &str,
) -> Result<(), Error> {
    for mode in modes {
        if !space.storage_order().contains(&mode) {
            return Err(Error::InvalidInput(format!("{caller}: no mode {mode:?}")));
        }
        if !matches!(*space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the mode {mode:?} is not fermionic"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::combinatorics::permutation_sign;

    use crate::correlation::chains::{check_modes, orderings, sign};
    use crate::hilbert::Spin;

    use crate::budget::DENSE_BUDGET;

    use crate::spectral::links;
    use crate::testing::{c, cd, hubbard, thermal};

    /// Every ordering of `0..k` is a permutation of them and no two
    /// are equal: there are `k!` of them.
    #[test]
    fn the_orderings_are_the_permutations() {
        let mut expected = 1;
        for k in 0..=3 {
            let found = orderings(k);
            assert_eq!(found.len(), expected, "k = {k}");
            expected *= k + 1;
            for (a, order) in found.iter().enumerate() {
                let mut sorted = order.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..k).collect::<Vec<usize>>());
                assert!(!found[..a].contains(order), "{order:?}");
            }
        }
    }

    /// The sign of an ordering is the parity of the pairs of odd
    /// operators it meets in the wrong order: the sign of the
    /// permutation when every operator is odd, one whatever the order
    /// when the odd ones are met in the right order or are even.
    #[test]
    fn the_sign_counts_the_odd_pairs_in_the_wrong_order() {
        let odd = [true, true, true];
        for order in orderings(3) {
            assert_eq!(
                sign(&order, &odd),
                Complex::from(permutation_sign(&order) as f64),
                "{order:?}"
            );
        }
        let even = [false, false, false];
        for order in orderings(3) {
            assert_eq!(sign(&order, &even), Complex::ONE, "{order:?}");
        }
        // the first and the third operator odd, the second even
        let mixed = [true, false, true];
        assert_eq!(sign(&[2, 0, 1], &mixed), Complex::from(-1.0));
        assert_eq!(sign(&[0, 2, 1], &mixed), Complex::ONE);
        assert_eq!(sign(&[1, 2, 0], &mixed), Complex::from(-1.0));
    }

    /// The search of the chains stops at the budget instead of
    /// collecting every chain first: with a budget of ten chains the
    /// error reports the eleventh, not the many the orderings hold, and
    /// the orderings of a search share the budget: one chain short of
    /// all of them, the search fails on the last chain.
    #[test]
    fn the_search_of_the_chains_stops_at_the_budget() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let operators = [c(0), c(1), cd(2), cd(3)];
        let links = links(state.diagonalized(), &operators).expect("links");
        let odd = [true; 3];
        let mut counts = Vec::new();
        for order in orderings(3) {
            let found = ChainSearch::new(&state, &links, DENSE_BUDGET)
                .chains(&order, 3, sign(&order, &odd))
                .expect("chains");
            counts.push(found.len());
        }
        let total: usize = counts.iter().sum();
        assert!(
            total > 11 && counts.iter().all(|&count| count < total),
            "{counts:?}"
        );

        let budget = 10 * size_of::<Chain>();
        let mut search = ChainSearch::new(&state, &links, budget);
        let mut found = Ok(());
        for order in orderings(3) {
            found = search.chains(&order, 3, sign(&order, &odd)).map(|_| ());
        }
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 11 * size_of::<Chain>() && limit == budget
            ),
            "{found:?}"
        );

        let budget = (total - 1) * size_of::<Chain>();
        let mut search = ChainSearch::new(&state, &links, budget);
        let mut found = Ok(());
        for order in orderings(3) {
            found = search.chains(&order, 3, sign(&order, &odd)).map(|_| ());
        }
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == total * size_of::<Chain>() && limit == budget
            ),
            "{found:?}"
        );
    }

    /// A mode outside the space or one that is not fermionic is
    /// refused, the message naming the caller.
    #[test]
    fn check_modes_names_the_caller() {
        let space = Space::new(vec![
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
        let (fermion, boson) = (space.storage_order()[0], space.storage_order()[1]);
        assert!(check_modes(&space, [fermion], "caller").is_ok());
        let found = check_modes(&space, [FactorId::new(7)], "caller");
        assert!(
            matches!(
                found,
                Err(Error::InvalidInput(ref message)) if message == "caller: no mode FactorId(7)"
            ),
            "{found:?}"
        );
        let found = check_modes(&space, [fermion, boson], "caller");
        assert!(
            matches!(
                found,
                Err(Error::InvalidInput(ref message))
                    if *message == format!("caller: the mode {boson:?} is not fermionic")
            ),
            "{found:?}"
        );
    }
}
