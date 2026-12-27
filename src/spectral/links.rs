//
// Project : RustED (风荷)
// File    : src/spectral/links.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator links between eigenstates of connected blocks
//

use std::collections::BTreeSet;

use fir::linalg::DenseMat;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::operators::Expr;

/// The blocks an operator leads to from one block, with the matrix
/// elements between the eigenstates of the two blocks.
type Targets = Vec<(usize, DenseMat)>;

/// Per operator and source block, the blocks the operator leads to
/// with the matrix elements between the eigenstates.
pub(crate) type Links = Vec<Vec<Targets>>;

/// Matrix elements for each operator from one source block.
type Forward = Vec<Targets>;

/// The matrix of the operator leading the block it acts on to the block
/// `target` among the `links`, `None` when it does not lead there.
pub(crate) fn leading(links: &[(usize, DenseMat)], target: usize) -> Option<&DenseMat> {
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
/// Returns the errors of `Diagonalized::connect` and rejects an
/// incomplete projection of the intermediate states.
pub(crate) fn leading_to(
    diag: &Diagonalized,
    op: &Expr,
    source: usize,
    target: usize,
) -> Result<Option<DenseMat>, Error> {
    Ok(leading(&diag.connect_complete(op, source, 0.0)?, target).cloned())
}

/// The targets reached from the source and the links to them, per operator.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect` and rejects an
/// incomplete projection of the intermediate states.
pub(crate) fn forward<'a>(
    diag: &Diagonalized,
    operators: impl IntoIterator<Item = &'a Expr>,
    source: usize,
) -> Result<(BTreeSet<usize>, Forward), Error> {
    let forward: Forward = operators
        .into_iter()
        .map(|op| diag.connect_complete(op, source, 0.0))
        .collect::<Result<_, Error>>()?;
    let targets = forward
        .iter()
        .flatten()
        .map(|(target, _)| *target)
        .collect();
    Ok((targets, forward))
}

/// Per operator and source block, the blocks it leads to with the
/// matrix elements between the eigenstates.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect` and rejects an
/// incomplete projection of the intermediate states.
pub(crate) fn links(diag: &Diagonalized, operators: &[Expr]) -> Result<Links, Error> {
    operators
        .iter()
        .map(|op| {
            (0..diag.blocks().len())
                .map(|from| diag.connect_complete(op, from, 0.0))
                .collect()
        })
        .collect()
}
