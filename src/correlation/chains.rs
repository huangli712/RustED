//
// Project : RustED (风荷)
// File    : src/correlation/chains.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the links of the operators between the blocks, the parity
//           of the operators and the chains of eigenstates a sequence
//           of operators closes
//

use std::collections::BTreeSet;
use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::basis::{Factor, Space};
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::thermal::ThermalState;

/// The blocks an operator leads to from one block, with the matrix
/// elements between the eigenstates of the two blocks.
type Targets = Vec<(usize, DenseMat)>;

/// Per operator and source block, the blocks the operator leads to
/// with the matrix elements between the eigenstates.
pub(super) type Links = Vec<Vec<Targets>>;

/// The links of the first operators `a` of the pairs `(a, b)` away from
/// the block they act on: per pair, the blocks `a` leads it to with the
/// matrix elements between the eigenstates.
pub(super) type Forward = Vec<Vec<(usize, DenseMat)>>;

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

/// The matrix of the operator leading the block it acts on to the block
/// `target` among the `links`, `None` when it does not lead there.
pub(super) fn leading(links: &[(usize, DenseMat)], target: usize) -> Option<&DenseMat> {
    links
        .iter()
        .find(|(found, _)| *found == target)
        .map(|(_, matrix)| matrix)
}

/// The matrix of the operator `op` between the eigenstates of the block
/// `source` and those of the block `target`, `None` when the operator
/// does not lead there.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn leading_to(
    diag: &Diagonalized,
    op: &Expr,
    source: usize,
    target: usize,
) -> Result<Option<DenseMat>, Error> {
    Ok(leading(&diag.connect(op, source, 0.0)?, target).cloned())
}

/// The block `source` paired with every block the first operators `a`
/// of the `operators` `(a, b)` lead it to, itself included, with the
/// links of the `a`: the targets and, per pair, the links to look them
/// up in.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn leading_pairs(
    diag: &Diagonalized,
    operators: &[(&Expr, &Expr)],
    source: usize,
) -> Result<(BTreeSet<usize>, Forward), Error> {
    let forward: Forward = operators
        .iter()
        .map(|(a, _)| diag.connect(a, source, 0.0))
        .collect::<Result<_, Error>>()?;
    let mut targets = BTreeSet::from([source]);
    for links in &forward {
        for (target, _) in links {
            targets.insert(*target);
        }
    }
    Ok((targets, forward))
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
