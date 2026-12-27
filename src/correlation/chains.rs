//
// Project : RustED (风荷)
// File    : src/correlation/chains.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : closed chains of eigenstates for multi-time correlation functions
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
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

/// The search of the chains of one sequence of operators.
struct ChainSearch<'a> {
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

impl ChainSearch<'_> {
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
    let search = ChainSearch {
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
