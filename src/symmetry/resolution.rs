//
// Project : RustED (风荷)
// File    : src/symmetry/resolution.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolution inside the cut blocks: by the total spin, by an
//           involution, and the check of the time reversal
//

use std::collections::BTreeMap;
use std::ops::Range;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, Projection};
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;
use crate::symmetry::{Su2, SymmetrySpec, TimeReversal, Z2};

use crate::dense::eigh;

/// The tolerance of the check of the time reversal, `SymmetryMethod::TimeReversal`.
const REVERSAL_TOLERANCE: f64 = 1e-8;

/// The check of the time reversal on every Fock sector it closes: the
/// Hamiltonian is left invariant within `REVERSAL_TOLERANCE`. A sector
/// the reversal maps onto another, `N_up` apart from `N_down` or `Sz`
/// apart from `0`, is passed over; that none is closed is refused.
///
/// # Errors
/// Returns `Error::InvalidInput` when no sector is closed, and the errors
/// of `TimeReversal::check`.
pub(super) fn check_reversal(
    space: &Space,
    hamiltonian: &Expr,
    symmetries: &SymmetrySpec,
    sectors: &[Sector],
) -> Result<(), Error> {
    let mut closed = 0;
    for sector in sectors {
        // the refusals of `TimeReversal::new` being all of the invalid
        // input, a sector the reversal leaves open is passed over
        if let Ok(reversal) =
            TimeReversal::new(space, sector, &symmetries.pairs, &symmetries.reversal_spins)
        {
            reversal.check(space, hamiltonian, REVERSAL_TOLERANCE)?;
            closed += 1;
        }
    }
    if closed == 0 {
        return Err(Error::InvalidInput(
            "build_blocks: the time reversal closes no Fock sector; list it with Numbers or with Sz, \
             and give the pairs it exchanges"
                .to_owned(),
        ));
    }
    Ok(())
}

/// The basis of the `block` as a projection, the identity for a Fock
/// block.
fn basis_of(block: &BlockBasis) -> Projection {
    match block {
        BlockBasis::Projected(projection) => projection.clone(),
        BlockBasis::Fock(sector) => Projection::identity(sector.clone()),
    }
}

/// The block of the `basis` carried onto the columns `a` of the
/// `vectors`.
///
/// # Errors
/// Returns the errors of `Projection::materialize` and `Projection::new`.
fn carried(basis: &Projection, vectors: &DenseMat, a: Range<usize>) -> Result<BlockBasis, Error> {
    let mut pick = DenseMat::zeros_shape(vectors.nrows(), a.len());
    for (column, a) in a.enumerate() {
        for row in 0..vectors.nrows() {
            pick.set(row, column, vectors.get(row, a));
        }
    }
    let transform = basis.materialize()?.matmul(&pick);
    Ok(BlockBasis::Projected(Projection::new(
        basis.sector().clone(),
        transform,
    )?))
}

/// The blocks of the eigenspaces of a Hermitian operator inside the
/// `basis`: its eigenvalues in ascending order with their eigenvectors,
/// the eigenvalues closer than `tolerance` being taken as equal.
///
/// # Errors
/// Returns the errors of `carried`.
fn eigenspaces(
    basis: &Projection,
    values: &[f64],
    vectors: &DenseMat,
    tolerance: f64,
) -> Result<Vec<BlockBasis>, Error> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < values.len() {
        let mut end = start + 1;
        while end < values.len() && values[end] - values[start] < tolerance {
            end += 1;
        }
        out.push(carried(basis, vectors, start..end)?);
        start = end;
    }
    Ok(out)
}

/// The block of the columns `chosen` of the `basis`.
///
/// # Errors
/// Returns the errors of `Projection::materialize` and `Projection::new`.
fn selected(basis: &Projection, chosen: &[usize]) -> Result<BlockBasis, Error> {
    let mut pick = DenseMat::zeros_shape(basis.len(), chosen.len());
    for (column, &a) in chosen.iter().enumerate() {
        pick.set(a, column, Complex::ONE);
    }
    let transform = basis.materialize()?.matmul(&pick);
    Ok(BlockBasis::Projected(Projection::new(
        basis.sector().clone(),
        transform,
    )?))
}

/// The blocks of every total spin of the sector `k` of the coupled
/// basis: the columns of the coupled basis of each total spin, the
/// multiplicity of the spin being the dimension.
///
/// # Errors
/// Returns the errors of `selected`.
pub(super) fn multiplets(coupled: &Su2, k: usize) -> Result<Vec<BlockBasis>, Error> {
    let basis = coupled.projection(k);
    let mut columns: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (column, member) in coupled.members(k).iter().enumerate() {
        columns.entry(member.s2).or_default().push(column);
    }
    columns
        .into_values()
        .map(|chosen| selected(&basis, &chosen))
        .collect()
}

/// The blocks of the spatial methods resolved by the total spin:
/// `S^2` is diagonalized inside every block, the eigenvalues being
/// `S (S + 1)`.
///
/// # Errors
/// Returns `Error::InvalidInput` when an eigenvalue of `S^2` is not
/// `S (S + 1)` for an integer or half-integer `S`; and the errors
/// of `Expr::assemble_projected`, `eigh` and `eigenspaces`.
pub(super) fn resolved_by_spin(
    space: &Space,
    s2: &Expr,
    blocks: &[BlockBasis],
) -> Result<Vec<BlockBasis>, Error> {
    let mut out = Vec::new();
    for block in blocks {
        let basis = basis_of(block);
        let matrix = s2.assemble_projected(space, block, block, 0.0)?;
        let (values, vectors) = eigh(&matrix)?;
        for value in &values {
            let twice = (1.0 + 4.0 * value).sqrt() - 1.0;
            if (twice - twice.round()).abs() > 1e-8 {
                return Err(Error::InvalidInput(format!(
                    "build_blocks: S^2 = {value} on a block, inconsistent with its spin objects"
                )));
            }
        }
        out.extend(eigenspaces(&basis, &values, &vectors, 1e-8)?);
    }
    Ok(out)
}

/// The blocks of the spatial methods split by the involution: it is
/// diagonalized inside every block; a sector it leaves keeps its
/// blocks.
///
/// # Errors
/// Returns `Error::InvalidInput` when the involution is not one on a
/// block, an eigenvalue of its square root of one missing; and the
/// errors of `Projection::materialize`, `eigh` and `eigenspaces`.
pub(super) fn resolved_by_involution(
    space: &Space,
    sector: &Sector,
    involution: &[Expr],
    blocks: &[BlockBasis],
) -> Result<Vec<BlockBasis>, Error> {
    let Ok(symmetry) = Z2::new(space, sector, involution) else {
        // the sector keeps its blocks, as dense projections
        return blocks
            .iter()
            .map(|block| match block {
                BlockBasis::Fock(_) => Ok(block.clone()),
                BlockBasis::Projected(projection) => {
                    Ok(BlockBasis::Projected(projection.clone().into_dense()?))
                }
            })
            .collect();
    };
    let mut out = Vec::new();
    for block in blocks {
        let basis = basis_of(block);
        let transform = basis.materialize()?;
        let mut image = DenseMat::zeros_shape(transform.nrows(), transform.ncols());
        for row in 0..transform.nrows() {
            let (at, amplitude) = symmetry.image(row);
            for column in 0..transform.ncols() {
                image.add_to(at, column, amplitude * transform.get(row, column));
            }
        }
        let restricted = transform.adjoint().matmul(&image);
        let (values, vectors) = eigh(&restricted)?;
        for value in &values {
            if (value.abs() - 1.0).abs() > 1e-10 {
                return Err(Error::InvalidInput(format!(
                    "build_blocks: the involution has the eigenvalue {value} on a block, not one of {{-1, 1}}"
                )));
            }
        }
        out.extend(eigenspaces(&basis, &values, &vectors, 1e-8)?);
    }
    Ok(out)
}
