//
// Project : RustED (风荷)
// File    : src/spectral/targets.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator links between eigenstates of connected blocks
//

use std::collections::BTreeSet;
use std::ops::Deref;

use fir::linalg::DenseMat;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::operators::Expr;

/// The blocks an operator leads to from one block, with the matrix
/// elements between the eigenstates of the two blocks.
pub(crate) type Targets = Vec<(usize, DenseMat)>;

/// Per operator and source block, the blocks the operator leads to
/// with the matrix elements between the eigenstates: `links[op][from]`.
#[derive(Clone, Debug)]
pub(crate) struct Links(Vec<Vec<Targets>>);

impl Links {
    /// The links of the `operators` from every block.
    ///
    /// # Errors
    /// Returns the errors of `Diagonalized::connect` and rejects an
    /// incomplete projection of the intermediate states.
    pub(crate) fn of(diag: &Diagonalized, operators: &[Expr]) -> Result<Links, Error> {
        let links = operators
            .iter()
            .map(|op| {
                (0..diag.blocks().len())
                    .map(|from| diag.connect_complete(op, from, 0.0))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(Links(links))
    }
}

impl Deref for Links {
    /// The links per operator and source block.
    type Target = [Vec<Targets>];

    fn deref(&self) -> &[Vec<Targets>] {
        &self.0
    }
}

/// The links of the operators from one source block.
#[derive(Clone, Debug)]
pub(crate) struct Forward {
    /// The blocks the operators lead the source block to.
    pub(crate) targets: BTreeSet<usize>,

    /// Per operator, the targets reached from the source block with
    /// the matrix elements.
    pub(crate) links: Vec<Targets>,
}

impl Forward {
    /// The links of the `operators` from the block `source`: the blocks
    /// they lead it to, and per operator the targets with the matrix
    /// elements.
    ///
    /// # Errors
    /// Returns the errors of `Diagonalized::connect` and rejects an
    /// incomplete projection of the intermediate states.
    pub(crate) fn of<'a>(
        diag: &Diagonalized,
        operators: impl IntoIterator<Item = &'a Expr>,
        source: usize,
    ) -> Result<Forward, Error> {
        let links: Vec<Targets> = operators
            .into_iter()
            .map(|op| diag.connect_complete(op, source, 0.0))
            .collect::<Result<_, _>>()?;
        let targets = links.iter().flatten().map(|(target, _)| *target).collect();
        Ok(Forward { targets, links })
    }
}

/// The matrix of the operator leading the block it acts on to the block
/// `target` among its `targets`, `None` when it does not lead there.
pub(crate) fn leading(targets: &[(usize, DenseMat)], target: usize) -> Option<&DenseMat> {
    targets
        .iter()
        .find(|(found, _)| *found == target)
        .map(|(_, matrix)| matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::iter::empty;

    use fir::complex::Complex;

    use crate::operators::Elem;

    use crate::testing::{atom, atom_blocks};

    /// The creation of the spin-up electron and the number of the
    /// spin-down one on the Hubbard atom `(u, 0)`.
    fn operators() -> (Expr, Expr) {
        let (_, _, up, down) = atom(1.0, 0.0);
        (
            Expr::new(Complex::ONE, vec![Elem::Create(up)]),
            Expr::new(Complex::ONE, vec![Elem::Number(down)]),
        )
    }

    /// The blocks a list of `targets` names, in its order.
    fn blocks_of(targets: &[(usize, DenseMat)]) -> Vec<usize> {
        targets.iter().map(|(target, _)| *target).collect()
    }

    /// The links cover every operator and every block; the targets of a
    /// creation are the blocks of one electron more, of a number operator
    /// the block itself, and `leading` finds a matrix or nothing.
    #[test]
    fn the_links_lead_where_the_operators_do() {
        let diag = atom_blocks(1.0, 0.0);
        let (create, number) = operators();
        let links = Links::of(&diag, &[create.clone(), number.clone()]).expect("links");
        assert_eq!(links.len(), 2);
        for (from, targets) in links[0].iter().enumerate() {
            assert_eq!(
                blocks_of(targets),
                if from < 2 { vec![from + 1] } else { vec![] },
                "the creation from the block {from}"
            );
        }
        // one electron moves: the matrix of the creation has one element
        // of modulus one, between the eigenstates of the two blocks
        let matrix = leading(&links[0][1], 2).expect("the doubly occupied state");
        assert_eq!((matrix.nrows(), matrix.ncols()), (1, 2));
        assert_eq!(
            matrix.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>(),
            1.0
        );
        assert!(leading(&links[0][1], 0).is_none());
        assert!(leading(&links[0][2], 0).is_none());
        // the number operator leaves the empty block: its matrix there is
        // zero; elsewhere it stays in the block
        assert!(links[1][0].is_empty());
        for from in [1, 2] {
            assert_eq!(blocks_of(&links[1][from]), [from], "the number operator");
            let matrix = leading(&links[1][from], from).expect("the block itself");
            // the block of `from` electrons has `2 choose from` states
            assert_eq!((matrix.nrows(), matrix.ncols()), (3 - from, 3 - from));
        }

        // from one block: the targets of all the operators together, and
        // the links of each of them
        let forward = Forward::of(&diag, &[create, number], 1).expect("forward");
        assert_eq!(forward.targets.iter().copied().collect::<Vec<_>>(), [1, 2]);
        assert_eq!(forward.links.len(), 2);
        assert_eq!(blocks_of(&forward.links[0]), [2]);
        assert_eq!(blocks_of(&forward.links[1]), [1]);
        let forward = Forward::of(&diag, empty(), 0).expect("forward");
        assert!(forward.targets.is_empty());
        assert!(forward.links.is_empty());
    }
}
