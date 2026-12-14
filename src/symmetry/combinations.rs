//
// Project : RustED (风荷)
// File    : src/symmetry/combinations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the table of the supported combinations of symmetry
//           methods with the fallback for the others, and the blocks
//           of a supported combination
//

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::ops::Range;

use fir::complex::Complex;

use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::blocks::{BlockBasis, Parity, Projection};
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};
use crate::symmetry::{PartitionOpts, PointGroup, Su2, Translation, Z2};

use crate::dense::eigh;
use crate::symmetry::autopartition;

/// The table of the supported combinations. The Fock sectors come
/// first: `Numbers`, or `Sz`, or both. `AutoPartition` then refines
/// sectors of either kind. An `Involution` projects a whole Fock sector
/// onto its two eigenspaces; it does not combine with `AutoPartition`,
/// which cuts the sectors the involution needs whole, nor with `Su2`,
/// which needs the sectors of a fixed `Sz`. `Su2` resolves the total
/// spin inside the sectors of a fixed `Sz`, which it takes itself when
/// neither `Numbers` nor `Sz` is listed. `Translation` and `PointGroup`
/// cut every Fock sector into momenta and irreducible representations;
/// they come before `Su2`, which then diagonalizes `S^2` inside their
/// blocks, and before `Involution`, which then splits their blocks by
/// its eigenvectors. A combination that is not listed is unsupported.
pub const SYMMETRY_COMBINATIONS: [SupportedCombination; 41] = [
    entry(&[]),
    entry(&[SymmetryMethod::Numbers]),
    entry(&[SymmetryMethod::Sz]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Sz]),
    entry(&[SymmetryMethod::AutoPartition]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::AutoPartition]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::AutoPartition]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::AutoPartition,
    ]),
    entry(&[SymmetryMethod::Involution]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Involution]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Involution]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
    ]),
    // `S^2`
    entry(&[SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Su2]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Su2]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
    ]),
    // the momenta
    entry(&[SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::Translation]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Translation,
    ]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::Translation,
    ]),
    // the point group
    entry(&[SymmetryMethod::PointGroup]),
    entry(&[SymmetryMethod::Numbers, SymmetryMethod::PointGroup]),
    entry(&[SymmetryMethod::Sz, SymmetryMethod::PointGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::PointGroup,
    ]),
    entry(&[SymmetryMethod::Involution, SymmetryMethod::PointGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Involution,
        SymmetryMethod::PointGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::PointGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Involution,
        SymmetryMethod::PointGroup,
    ]),
    // `S^2` and the momenta
    entry(&[SymmetryMethod::Su2, SymmetryMethod::Translation]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::Translation,
    ]),
    // `S^2` and the point group
    entry(&[SymmetryMethod::Su2, SymmetryMethod::PointGroup]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Su2,
        SymmetryMethod::PointGroup,
    ]),
    entry(&[
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::PointGroup,
    ]),
    entry(&[
        SymmetryMethod::Numbers,
        SymmetryMethod::Sz,
        SymmetryMethod::Su2,
        SymmetryMethod::PointGroup,
    ]),
    experimental(&[
        SymmetryMethod::AutoPartition,
        SymmetryMethod::Su2,
        SymmetryMethod::PointGroup,
    ]),
];

/// A symmetry method: a way of cutting the Hilbert space into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SymmetryMethod {
    /// The particle numbers `N_up` and `N_down` fixed by Fock sectors.
    Numbers,

    /// The spin projection `Sz` fixed by Fock sectors.
    Sz,

    /// The automatic partition of the sectors by the Hamiltonian.
    AutoPartition,

    /// An involutive symmetry and its two eigenspaces.
    Involution,

    /// The total spin `S^2` resolved inside the sectors of a fixed
    /// `Sz`: listed without `Numbers` or `Sz` it takes the sectors of
    /// `Sz` itself.
    Su2,

    /// The momenta of a translation of the fermionic modes.
    Translation,

    /// The irreducible representations of a point group.
    PointGroup,
}

/// The verification status of a combination of methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombinationStatus {
    /// The union of the spectra of its blocks is the full spectrum, as
    /// a unit test checks on the 4-site Hubbard ring.
    Verified,

    /// Registered without a test: the automatic partition cuts the
    /// sectors that the point group and the SU(2) basis need whole, so
    /// `build_blocks` takes the automatic partition alone when it is
    /// listed and leaves the other methods of the entry out.
    Experimental,
}

/// A supported combination of symmetry methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportedCombination {
    /// The methods, ascending and without repetition.
    pub methods: &'static [SymmetryMethod],

    /// The verification status.
    pub status: CombinationStatus,
}

/// What the symmetry methods need on top of the Hamiltonian: the
/// symmetries of the space their blocks are built with.
#[derive(Clone, Default)]
pub struct Symmetries {
    /// The pair `(c_up, c_down)` of every site, for the total spin of
    /// `SymmetryMethod::Su2`.
    pub pairs: Vec<(FactorId, FactorId)>,

    /// The operators of the involutive symmetry for `SymmetryMethod::Involution`,
    /// as `Z2::new` takes them.
    pub involution: Vec<Expr>,

    /// The images of the modes under the translation by one lattice
    /// spacing, for `SymmetryMethod::Translation` and for the rotation of
    /// `SymmetryMethod::PointGroup`.
    pub rotation: Vec<FactorId>,

    /// The images of the modes under a reflection, for
    /// `SymmetryMethod::PointGroup`.
    pub reflection: Vec<FactorId>,
}

/// The entry of `SYMMETRY_COMBINATIONS` with the methods `methods`.
const fn entry(methods: &'static [SymmetryMethod]) -> SupportedCombination {
    listed(methods, CombinationStatus::Verified)
}

/// The experimental entry of `SYMMETRY_COMBINATIONS` with the methods `methods`.
const fn experimental(methods: &'static [SymmetryMethod]) -> SupportedCombination {
    listed(methods, CombinationStatus::Experimental)
}

/// The entry of `SYMMETRY_COMBINATIONS` with the methods `methods` and the `status`.
const fn listed(
    methods: &'static [SymmetryMethod],
    status: CombinationStatus,
) -> SupportedCombination {
    SupportedCombination { methods, status }
}

/// The entry of the table for the `methods`, whatever their order and
/// repetitions.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in the
/// table, naming the first of its largest supported parts in the table
/// as the fallback.
pub fn lookup_symmetry_combination(
    methods: &[SymmetryMethod],
) -> Result<&'static SupportedCombination, Error> {
    let wanted: Vec<SymmetryMethod> = methods
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(found) = SYMMETRY_COMBINATIONS
        .iter()
        .find(|entry| entry.methods == wanted.as_slice())
    {
        return Ok(found);
    }
    let fallback = SYMMETRY_COMBINATIONS
        .iter()
        .rev()
        .filter(|entry| entry.methods.iter().all(|method| wanted.contains(method)))
        .max_by_key(|entry| entry.methods.len());
    Err(Error::InvalidInput(format!(
        "the combination {wanted:?} is not supported; fall back to {:?}",
        fallback.map_or(&[][..], |entry| entry.methods)
    )))
}

/// The blocks of the `methods` on the `space` with the `symmetries`,
/// the pipeline the table is verified with: the Fock sectors of the
/// methods, cut by the spatial methods (`Translation`, `PointGroup`)
/// and then by the total spin (`Su2`) or the involution inside their
/// blocks; Fock sectors carrying the SU(2) basis, gathered by total
/// spin; Fock sectors projected onto the eigenspaces of the involution;
/// or cut by the automatic partition of the `hamiltonian`, which takes
/// the sectors whole and is applied alone whatever else is listed. A
/// sector a symmetry leaves stays whole.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in
/// `SYMMETRY_COMBINATIONS`, `lookup_symmetry_combination` naming the
/// fallback, and for a symmetry that does not fit its sector; and the
/// errors of `autopartition`, of the projections and of the
/// eigendecompositions.
pub fn build_blocks(
    space: &Space,
    hamiltonian: &Expr,
    symmetries: &Symmetries,
    methods: &[SymmetryMethod],
) -> Result<Vec<BlockBasis>, Error> {
    let methods = lookup_symmetry_combination(methods)?.methods;
    let sectors = fock_sectors(space, methods)?;
    if methods.contains(&SymmetryMethod::AutoPartition) {
        let partition = autopartition(space, &sectors, hamiltonian, &PartitionOpts::default())?;
        return Ok(partition.blocks().to_vec());
    }
    let spatial = methods.contains(&SymmetryMethod::Translation)
        || methods.contains(&SymmetryMethod::PointGroup);
    let mut out = Vec::new();
    for sector in &sectors {
        let mut blocks = spatial_blocks(space, sector, symmetries, methods)?;
        match (
            methods.contains(&SymmetryMethod::Su2),
            methods.contains(&SymmetryMethod::Involution),
        ) {
            // `S^2` diagonalized inside the spatial blocks
            (true, _) if spatial => {
                blocks = resolved_by_spin(space, &symmetries.pairs, &blocks)?;
            }
            // the coupled basis of the sector, by total spin
            (true, false) => {
                let coupled = Su2::new(space, std::slice::from_ref(sector), &symmetries.pairs)?;
                blocks = multiplets(&coupled, 0)?;
            }
            // the involution diagonalized inside the spatial blocks
            (false, true) if spatial => {
                blocks = resolved_by_involution(space, sector, &symmetries.involution, &blocks)?;
            }
            // the eigenspaces of the involution, a sector it leaves
            // staying whole; the refusals of `Z2::new` being all of the
            // invalid input, a factor that is no involution on the
            // sector leaves it whole too
            (false, true) => {
                blocks = match Z2::new(space, sector, &symmetries.involution) {
                    Ok(symmetry) => vec![
                        BlockBasis::Projected(symmetry.projection(Parity::Even)?),
                        BlockBasis::Projected(symmetry.projection(Parity::Odd)?),
                    ],
                    Err(_) => vec![BlockBasis::Fock(sector.clone())],
                };
            }
            _ => {}
        }
        out.extend(blocks);
    }
    Ok(out)
}

/// Check that the `hamiltonian` leaves every block of the `blocks`
/// alone: a Fock block is mapped onto its own sector, a projected one
/// onto itself, nothing of it outside the block, `(1 - T T^dag) H T`
/// vanishing within `tolerance` times one plus the largest magnitude
/// of the elements of `H`. Blocks of a symmetry the Hamiltonian does not
/// have give a wrong spectrum without a word otherwise.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `tolerance` that is not finite
/// and non-negative and for a block the Hamiltonian leaves, and the
/// errors of `Expr::transitions`, `Expr::assemble`,
/// `Expr::assemble_projected` and `Projection::materialize`.
pub fn check_block_invariance(
    space: &Space,
    hamiltonian: &Expr,
    blocks: &[BlockBasis],
    tolerance: f64,
) -> Result<(), Error> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidInput(
            "check_block_invariance: tolerance must be finite and non-negative".to_owned(),
        ));
    }
    // the Hamiltonian of a sector, assembled once for its blocks
    let mut assembled: Vec<(Sector, Matrix)> = Vec::new();
    for block in blocks {
        let sector = block.sector();
        // the terms map the states of a Fock block onto its sector
        hamiltonian.transitions(space, sector, sector, 0.0)?;
        let projection = match block {
            BlockBasis::Projected(projection) => projection,
            BlockBasis::Fock(_) => continue,
        };
        let position = match assembled.iter().position(|(done, _)| done == sector) {
            Some(position) => position,
            None => {
                let dense = hamiltonian.assemble(space, sector, sector, 0.0)?;
                assembled.push((sector.clone(), dense));
                assembled.len() - 1
            }
        };
        let dense = &assembled[position].1;
        let transform = projection.materialize()?;
        let image = dense.matmul(transform);
        let inside = transform.matmul(&transform.adjoint().matmul(&image));
        let largest = dense.raw().iter().map(|z| z.abs()).fold(0.0, f64::max);
        if image
            .raw()
            .iter()
            .zip(inside.raw())
            .any(|(a, b)| (*a - *b).abs() > tolerance * (1.0 + largest))
        {
            return Err(Error::InvalidInput(format!(
                "check_block_invariance: the Hamiltonian leaves the block of {} states of a sector of {}",
                transform.ncols(),
                sector.len()
            )));
        }
    }
    Ok(())
}

/// The Fock sectors of the `methods`: by the particle numbers, by `Sz`
/// (also for `Su2` alone), or the whole space.
///
/// # Errors
/// Returns the errors of `Sector::new`.
fn fock_sectors(space: &Space, methods: &[SymmetryMethod]) -> Result<Vec<Sector>, Error> {
    // the spin-up and the spin-down fermions, and the widest `Sz` the
    // factors carry
    let (mut up, mut down, mut wide) = (0usize, 0usize, 0usize);
    for k in 0..space.n_factors() {
        match space.factor(FactorId::new(k)) {
            Factor::Fermion { spin: Spin::Up, .. } => up += 1,
            Factor::Fermion {
                spin: Spin::Down, ..
            } => down += 1,
            Factor::Spin { s2, .. } => wide += s2,
            Factor::Boson { .. } => {}
        }
    }
    let mut sectors = Vec::new();
    if methods.contains(&SymmetryMethod::Numbers) {
        for a in 0..=up {
            for b in 0..=down {
                let sector = Sector::new(space, &[Charge::NUp(a), Charge::NDown(b)])?;
                if !sector.is_empty() {
                    sectors.push(sector);
                }
            }
        }
        return Ok(sectors);
    }
    if methods.contains(&SymmetryMethod::Sz) || methods.contains(&SymmetryMethod::Su2) {
        let bound = (up + down + wide) as isize;
        for sz in -bound..=bound {
            let sector = Sector::new(space, &[Charge::Sz2(sz)])?;
            if !sector.is_empty() {
                sectors.push(sector);
            }
        }
        return Ok(sectors);
    }
    sectors.push(Sector::new(space, &[])?);
    Ok(sectors)
}

/// The blocks the spatial methods cut of a Fock sector: the irreducible
/// representations of the point group, or the momenta; a sector the
/// symmetry leaves stays whole, and so does it without a spatial
/// method.
///
/// # Errors
/// Returns the errors of the projections.
fn spatial_blocks(
    space: &Space,
    sector: &Sector,
    symmetries: &Symmetries,
    methods: &[SymmetryMethod],
) -> Result<Vec<BlockBasis>, Error> {
    if methods.contains(&SymmetryMethod::PointGroup) {
        // a rotation or a reflection the sector is not closed under
        // leaves it whole, as does one that is no permutation of the
        // modes: `Translation::new` refuses both alike
        return match PointGroup::new(space, sector, &symmetries.rotation, &symmetries.reflection) {
            Ok(group) => {
                let mut blocks = Vec::new();
                for irrep in group.irreps() {
                    for projection in group.project(&irrep)? {
                        blocks.push(BlockBasis::Projected(projection));
                    }
                }
                Ok(blocks)
            }
            Err(_) => Ok(vec![BlockBasis::Fock(sector.clone())]),
        };
    }
    if methods.contains(&SymmetryMethod::Translation) {
        return match Translation::new(space, sector, &symmetries.rotation) {
            Ok(translation) => {
                let mut blocks = Vec::new();
                for momentum in 0..translation.order() {
                    let projection = translation.projection(momentum)?;
                    if !projection.is_empty() {
                        blocks.push(BlockBasis::Projected(projection));
                    }
                }
                Ok(blocks)
            }
            Err(_) => Ok(vec![BlockBasis::Fock(sector.clone())]),
        };
    }
    Ok(vec![BlockBasis::Fock(sector.clone())])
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
fn carried(basis: &Projection, vectors: &Matrix, a: Range<usize>) -> Result<BlockBasis, Error> {
    let mut pick = Matrix::zeros_shape(vectors.nrows(), a.len());
    for (column, a) in a.enumerate() {
        for row in 0..vectors.nrows() {
            pick.set(row, column, vectors.get(row, a));
        }
    }
    let transform = basis.materialize()?.matmul(&pick);
    Ok(BlockBasis::Projected(Projection::new(
        basis.from().clone(),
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
    vectors: &Matrix,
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

/// `S^2` of the fermion pairs: `sum_i s_i^2 + 2 sum_{i<j} s_i . s_j`
/// with `s_i^2 = 3 (n_up + n_down) / 4 - 3 n_up n_down / 2`, a doubly
/// occupied pair being a singlet, and
/// `s_i . s_j = Sz_i Sz_j + (S_i^+ S_j^- + S_i^- S_j^+) / 2`.
fn s_squared(pairs: &[(FactorId, FactorId)]) -> Expr {
    let half = Complex::from(0.5);
    let one = Complex::ONE;
    let mut terms = Vec::new();
    for (up, down) in pairs {
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(*up)]));
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(*down)]));
        terms.push(Term::new(
            Complex::from(-1.5),
            vec![Elem::Number(*up), Elem::Number(*down)],
        ));
    }
    for (i, (up_i, down_i)) in pairs.iter().enumerate() {
        for (up_j, down_j) in &pairs[i + 1..] {
            terms.push(Term::new(
                half,
                vec![Elem::Number(*up_i), Elem::Number(*up_j)],
            ));
            terms.push(Term::new(
                -half,
                vec![Elem::Number(*up_i), Elem::Number(*down_j)],
            ));
            terms.push(Term::new(
                -half,
                vec![Elem::Number(*down_i), Elem::Number(*up_j)],
            ));
            terms.push(Term::new(
                half,
                vec![Elem::Number(*down_i), Elem::Number(*down_j)],
            ));
            terms.push(Term::new(
                one,
                vec![
                    Elem::Create(*up_i),
                    Elem::Annihilate(*down_i),
                    Elem::Create(*down_j),
                    Elem::Annihilate(*up_j),
                ],
            ));
            terms.push(Term::new(
                one,
                vec![
                    Elem::Create(*down_i),
                    Elem::Annihilate(*up_i),
                    Elem::Create(*up_j),
                    Elem::Annihilate(*down_j),
                ],
            ));
        }
    }
    Expr::from_terms(terms)
}

/// The block of the columns `chosen` of the `basis`.
///
/// # Errors
/// Returns the errors of `Projection::materialize` and `Projection::new`.
fn selected(basis: &Projection, chosen: &[usize]) -> Result<BlockBasis, Error> {
    let mut pick = Matrix::zeros_shape(basis.len(), chosen.len());
    for (column, &a) in chosen.iter().enumerate() {
        pick.set(a, column, Complex::ONE);
    }
    let transform = basis.materialize()?.matmul(&pick);
    Ok(BlockBasis::Projected(Projection::new(
        basis.from().clone(),
        transform,
    )?))
}

/// The blocks of every total spin of the sector `k` of the coupled
/// basis: the columns of the coupled basis of each total spin, the
/// multiplicity of the spin being the dimension.
///
/// # Errors
/// Returns the errors of `selected`.
fn multiplets(coupled: &Su2, k: usize) -> Result<Vec<BlockBasis>, Error> {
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
/// `S (S + 1)` for a half-integer `S`: the pairs are not the spin pairs
/// of the block; and the errors of `Expr::assemble_projected`, `eigh`
/// and `eigenspaces`.
fn resolved_by_spin(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
    blocks: &[BlockBasis],
) -> Result<Vec<BlockBasis>, Error> {
    let s2 = s_squared(pairs);
    let mut out = Vec::new();
    for block in blocks {
        let basis = basis_of(block);
        let matrix = s2.assemble_projected(space, block, block, 0.0)?;
        let (values, vectors) = eigh(&matrix)?;
        for value in &values {
            let twice = (1.0 + 4.0 * value).sqrt() - 1.0;
            if (twice - twice.round()).abs() > 1e-8 {
                return Err(Error::InvalidInput(format!(
                    "build_blocks: S^2 = {value} on a block, the pairs are not its spin pairs"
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
fn resolved_by_involution(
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
        let mut image = Matrix::zeros_shape(transform.nrows(), transform.ncols());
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

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector, Spin};
    use crate::blocks::{BlockBasis, Kind};
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::models::Model;

    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_cluster;
    use crate::symmetry::{particle_hole, spin_inversion};

    /// A ring of `sites` Hubbard sites with the nearest-neighbour
    /// hopping `t`, the interaction `u` and the chemical potential
    /// `mu`; the spin-orbital `(i, sigma)` is the mode `2 i + sigma`.
    fn ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
        let eps = vec![0.0; sites];
        let interactions = vec![u; sites];
        let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
        hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
    }

    /// The symmetries of a Hubbard ring.
    fn symmetries_of(model: &Model) -> Symmetries {
        let sites = model.space.n_factors() / 2;
        let pairs: Vec<(FactorId, FactorId)> = (0..sites)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let rotation: Vec<FactorId> = (0..sites)
            .flat_map(|i| {
                let next = (i + 1) % sites;
                [2 * next, 2 * next + 1]
            })
            .map(FactorId::new)
            .collect();
        let reflection: Vec<FactorId> = (0..sites)
            .flat_map(|i| {
                let back = (sites - i) % sites;
                [2 * back, 2 * back + 1]
            })
            .map(FactorId::new)
            .collect();
        Symmetries {
            involution: spin_inversion(&pairs),
            pairs,
            rotation,
            reflection,
        }
    }

    /// The sorted eigenvalues of the Hamiltonian of the `model` on the
    /// `blocks`.
    fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// Every verified line of the table is checked on the 4-site
    /// Hubbard ring, whose translation, reflection, spin inversion and
    /// spin rotation symmetry the methods need: the union of the
    /// spectra of its blocks is the full spectrum of the 256 states.
    #[test]
    fn every_supported_combination_is_verified() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let whole = vec![BlockBasis::Fock(
            Sector::new(&model.space, &[]).expect("sector"),
        )];
        let full = spectrum(&model, &whole);
        assert_eq!(full.len(), 256);
        let mut verified = 0;
        for entry in SYMMETRY_COMBINATIONS {
            if entry.status == CombinationStatus::Experimental {
                continue;
            }
            verified += 1;
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, entry.methods)
                .expect("blocks");
            let joined = spectrum(&model, &blocks);
            assert_eq!(joined.len(), 256, "{:?}", entry.methods);
            for (a, b) in joined.iter().zip(&full) {
                assert!((a - b).abs() < 1e-12, "{:?}: {a} vs {b}", entry.methods);
            }
        }
        assert_eq!(verified + 1, SYMMETRY_COMBINATIONS.len());
    }

    /// `S^2` resolves the blocks of the point group on the half-filled
    /// 6-site ring: the union of the spectra of the blocks of every
    /// irreducible representation and total spin is the spectrum of the
    /// block of 400 states.
    #[test]
    fn spin_resolves_the_point_group_blocks_of_the_six_site_ring() {
        let model = ring(6, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        assert_eq!(sector.len(), 400);
        let methods = [
            SymmetryMethod::Numbers,
            SymmetryMethod::Su2,
            SymmetryMethod::PointGroup,
        ];
        let spatial =
            spatial_blocks(&model.space, &sector, &symmetries, &methods).expect("spatial");
        let resolved =
            resolved_by_spin(&model.space, &symmetries.pairs, &spatial).expect("resolved");
        let whole = spectrum(&model, &[BlockBasis::Fock(sector)]);
        let joined = spectrum(&model, &resolved);
        assert_eq!(joined.len(), 400);
        for (a, b) in joined.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// `build_blocks` refuses a combination that is not in the table,
    /// and the invariance check tells a Hamiltonian without the symmetry
    /// from one with it: the ring with one weaker bond has neither the
    /// rotation nor the reflection, and the blocks of the point group no
    /// longer carry its spectrum.
    #[test]
    fn the_executor_and_the_invariance_check() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let err = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[SymmetryMethod::Su2, SymmetryMethod::Involution],
        )
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Involution]"),
            "{err}"
        );
        let methods = [SymmetryMethod::Numbers, SymmetryMethod::PointGroup];
        let blocks =
            build_blocks(&model.space, &model.hamiltonian, &symmetries, &methods).expect("blocks");
        check_block_invariance(&model.space, &model.hamiltonian, &blocks, 1e-12)
            .expect("the ring has the point group");
        let eps = vec![0.0; 4];
        let interactions = vec![4.0; 4];
        let bonds = vec![(0, 1, 0.6), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];
        let broken = hubbard_cluster(4, &eps, &bonds, &interactions, 2.0).expect("cluster");
        let blocks = build_blocks(&broken.space, &broken.hamiltonian, &symmetries, &methods)
            .expect("blocks");
        let err = check_block_invariance(&broken.space, &broken.hamiltonian, &blocks, 1e-12)
            .expect_err("a broken symmetry");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let joined = spectrum(&broken, &blocks);
        let whole = spectrum(
            &broken,
            &[BlockBasis::Fock(
                Sector::new(&broken.space, &[]).expect("sector"),
            )],
        );
        assert_eq!(joined.len(), 256);
        let gap = joined
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(gap > 1e-6, "the blocks carry the spectrum: {gap}");
    }

    /// The entry of a combination is found whatever the order and the
    /// repetitions of its methods, the empty one included.
    #[test]
    fn lookup_ignores_order_and_repetition() {
        let found = lookup_symmetry_combination(&[
            SymmetryMethod::Sz,
            SymmetryMethod::Numbers,
            SymmetryMethod::Sz,
        ])
        .expect("entry");
        assert_eq!(
            found.methods,
            &[SymmetryMethod::Numbers, SymmetryMethod::Sz]
        );
        assert!(
            lookup_symmetry_combination(&[])
                .expect("entry")
                .methods
                .is_empty()
        );
        assert_eq!(SYMMETRY_COMBINATIONS.len(), 41);
    }

    /// A combination that is not in the table is rejected, naming the
    /// first of its largest supported parts in the table as the
    /// fallback.
    #[test]
    fn unsupported_combinations_name_the_fallback() {
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Numbers,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Involution,
        ])
        .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [Numbers, AutoPartition, Involution] is not supported; fall back to [Numbers, AutoPartition]"
        );
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Involution,
        ])
        .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [AutoPartition, Involution] is not supported; fall back to [AutoPartition]"
        );
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Sz,
            SymmetryMethod::Involution,
            SymmetryMethod::AutoPartition,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string()
                .ends_with("fall back to [Sz, AutoPartition]"),
            "{err}"
        );
    }

    /// The generic combination of the SU(2) basis, the point group and
    /// the automatic partition is registered as experimental. An
    /// involution does not combine with the SU(2) basis, nor do the
    /// momenta add anything to the point group that contains them.
    #[test]
    fn experimental_and_unsupported_combinations() {
        let found = lookup_symmetry_combination(&[
            SymmetryMethod::PointGroup,
            SymmetryMethod::AutoPartition,
            SymmetryMethod::Su2,
        ])
        .expect("entry");
        assert_eq!(
            found.methods,
            &[
                SymmetryMethod::AutoPartition,
                SymmetryMethod::Su2,
                SymmetryMethod::PointGroup
            ]
        );
        assert_eq!(found.status, CombinationStatus::Experimental);
        let err = lookup_symmetry_combination(&[SymmetryMethod::Su2, SymmetryMethod::Involution])
            .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Involution]"),
            "{err}"
        );
        let err = lookup_symmetry_combination(&[
            SymmetryMethod::Su2,
            SymmetryMethod::Translation,
            SymmetryMethod::PointGroup,
        ])
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Su2, Translation]"),
            "{err}"
        );
    }

    /// Over `SYMMETRY_COMBINATIONS`: the blocks of the momenta without a point group,
    /// `Su2` or an involution hold the orbits of the translation, the
    /// blocks of an involution alone hold the images of the symmetry (a
    /// sector it leaves stays a Fock block), and every other combination
    /// holds dense matrices.
    #[test]
    fn the_structured_projections_come_from_the_single_symmetries() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        for entry in SYMMETRY_COMBINATIONS {
            if entry.status == CombinationStatus::Experimental {
                continue;
            }
            let methods = entry.methods;
            let has = |method| methods.contains(&method);
            let orbits = has(SymmetryMethod::Translation)
                && !has(SymmetryMethod::PointGroup)
                && !has(SymmetryMethod::Su2)
                && !has(SymmetryMethod::Involution);
            let images = has(SymmetryMethod::Involution)
                && !has(SymmetryMethod::Translation)
                && !has(SymmetryMethod::PointGroup)
                && !has(SymmetryMethod::Su2);
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, methods)
                .expect("blocks");
            assert!(!blocks.is_empty(), "{methods:?}");
            for block in &blocks {
                // a sector a symmetry leaves stays a Fock block, whatever the methods
                let BlockBasis::Projected(projection) = block else {
                    continue;
                };
                let kind = match &projection.kind {
                    Kind::Dense(_) => 'd',
                    Kind::Orbits(_) => 'o',
                    Kind::Orbits2(_) => 't',
                    Kind::Images(_) => 'i',
                };
                assert_eq!(
                    kind,
                    if orbits {
                        'o'
                    } else if images {
                        'i'
                    } else {
                        'd'
                    },
                    "{methods:?}"
                );
            }
        }
    }

    /// `Numbers`, `Involution` and `Translation` with a particle-hole
    /// involution that leaves every sector but the half-filled one: the
    /// blocks of the other sectors keep their momenta as dense
    /// projections, and the spectra join into the full one.
    #[test]
    fn an_involution_leaving_the_sectors_keeps_dense_blocks() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let mut symmetries = symmetries_of(&model);
        let mut modes = Vec::new();
        for site in 0..4 {
            for spin in [Spin::Up, Spin::Down] {
                modes.push((
                    model.mode(site, spin),
                    if site.is_multiple_of(2) { 1.0 } else { -1.0 },
                ));
            }
        }
        symmetries.involution = particle_hole(&modes);
        let blocks = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[
                SymmetryMethod::Numbers,
                SymmetryMethod::Involution,
                SymmetryMethod::Translation,
            ],
        )
        .expect("blocks");
        assert!(blocks.iter().all(|block| matches!(
            block,
            BlockBasis::Projected(projection) if matches!(projection.kind, Kind::Dense(_))
        )));
        let whole = vec![BlockBasis::Fock(
            Sector::new(&model.space, &[]).expect("sector"),
        )];
        let joined = spectrum(&model, &blocks);
        let full = spectrum(&model, &whole);
        assert_eq!(joined.len(), 256);
        for (a, b) in joined.iter().zip(&full) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
}
