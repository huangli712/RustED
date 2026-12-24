//
// Project : RustED (风荷)
// File    : src/symmetry/combinations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the blocks of a supported combination of symmetry
//           methods, built by the pipeline the table is verified with
//

use std::collections::BTreeMap;
use std::ops::Range;

use fir::complex::Complex;

use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::blocks::{BlockBasis, Parity, Projection};
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};
use crate::symmetry::{DihedralGroup, PartitionOpts, Su2, SuN, Symmetries, SymmetryMethod};
use crate::symmetry::{TimeReversal, Translation, Translation2D, Z2};

use crate::dense::eigh;
use crate::symmetry::autopartition;
use crate::symmetry::lookup_symmetry_combination;

/// The tolerance of the check of the time reversal, `SymmetryMethod::TimeReversal`.
const REVERSAL_TOLERANCE: f64 = 1e-8;

/// The blocks of the `methods` on the `space` with the `symmetries`,
/// the pipeline the table is verified with. The Fock sectors of the
/// methods are cut by one of `Translation`, `DihedralGroup`,
/// `Translation2D` and `SuN`; the total spin and the involution then
/// resolve the blocks, the one after the other: inside them when
/// something cut the sector, on the whole sector otherwise, `Su2`
/// through its coupled basis and the involution through the eigenspaces
/// of its projection. The automatic partition of the `hamiltonian`
/// takes the sectors whole and the total spin alone resolves its blocks.
/// A sector a symmetry leaves or that does not fit it stays whole.
/// `TimeReversal` cuts nothing: on every Fock sector the reversal closes
/// the Hamiltonian is checked against `T H T^-1 = H`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in
/// `SYMMETRY_COMBINATIONS`, `lookup_symmetry_combination` naming the
/// fallback, for a Hamiltonian the time reversal does not leave invariant
/// on a sector it closes and for a reversal that closes no sector; and
/// the errors of `autopartition`, of the projections and of the
/// eigendecompositions, `Error::CapacityExceeded` when the dense matrices
/// of `SuN` do not fit `DENSE_BUDGET`.
pub fn build_blocks(
    space: &Space,
    hamiltonian: &Expr,
    symmetries: &Symmetries,
    methods: &[SymmetryMethod],
) -> Result<Vec<BlockBasis>, Error> {
    let methods = lookup_symmetry_combination(methods)?.methods;
    let sectors = fock_sectors(space, methods)?;
    let has = |method| methods.contains(&method);
    if has(SymmetryMethod::TimeReversal) {
        check_reversal(space, hamiltonian, symmetries, &sectors)?;
    }
    if has(SymmetryMethod::AutoPartition) {
        let partition = autopartition(space, &sectors, hamiltonian, &PartitionOpts::default())?;
        let mut blocks = partition.blocks();
        // its blocks are Fock blocks of subspaces, which `S^2` resolves as
        // an operator; an involution may map one subspace onto another and
        // is not listed beside the partition
        if has(SymmetryMethod::Su2) {
            blocks = resolved_by_spin(space, &symmetries.pairs, &blocks)?;
        }
        return Ok(blocks);
    }
    let cut = has(SymmetryMethod::Translation)
        || has(SymmetryMethod::DihedralGroup)
        || has(SymmetryMethod::Translation2D)
        || has(SymmetryMethod::SuN);
    let mut out = Vec::new();
    for sector in &sectors {
        let mut blocks = cut_blocks(space, sector, symmetries, methods)?;
        if has(SymmetryMethod::Su2) {
            blocks = if cut {
                // `S^2` diagonalized inside the blocks
                resolved_by_spin(space, &symmetries.pairs, &blocks)?
            } else {
                // the coupled basis of the sector, by total spin
                let coupled = Su2::new(space, std::slice::from_ref(sector), &symmetries.pairs)?;
                multiplets(&coupled, 0)?
            };
        }
        if has(SymmetryMethod::Involution) {
            blocks = if cut || has(SymmetryMethod::Su2) {
                // the involution diagonalized inside the blocks
                resolved_by_involution(space, sector, &symmetries.involution, &blocks)?
            } else {
                // the eigenspaces of the involution, a sector it leaves
                // staying whole; the refusals of `Z2::new` being all of
                // the invalid input, a factor that is no involution on the
                // sector leaves it whole too
                match Z2::new(space, sector, &symmetries.involution) {
                    Ok(symmetry) => {
                        // a parity without a state in the sector gives no block
                        let mut cut = Vec::with_capacity(2);
                        for parity in [Parity::Even, Parity::Odd] {
                            let projection = symmetry.projection(parity)?;
                            if !projection.is_empty() {
                                cut.push(BlockBasis::Projected(projection));
                            }
                        }
                        cut
                    }
                    Err(_) => vec![BlockBasis::Fock(sector.clone())],
                }
            };
        }
        out.extend(blocks);
    }
    Ok(out)
}

/// The check of the time reversal on every Fock sector it closes: the
/// Hamiltonian is left invariant within `REVERSAL_TOLERANCE`. A sector
/// the reversal maps onto another, `N_up` apart from `N_down` or `Sz`
/// apart from `0`, is passed over; that none is closed is refused.
///
/// # Errors
/// Returns `Error::InvalidInput` when no sector is closed, and the errors
/// of `TimeReversal::check`.
fn check_reversal(
    space: &Space,
    hamiltonian: &Expr,
    symmetries: &Symmetries,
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

/// The blocks the cutting methods cut of a Fock sector: the irreducible
/// representations of the point group, the momenta of a translation, the
/// momenta `(kx, ky)` of two translations, or the irreducible
/// representations of the orbital SU(N); a sector the symmetry leaves or
/// that does not fit it stays whole, and so does it without a cutting
/// method.
///
/// # Errors
/// Returns the errors of the projections, and `Error::CapacityExceeded`
/// when the dense matrices of `SuN` do not fit `DENSE_BUDGET`.
fn cut_blocks(
    space: &Space,
    sector: &Sector,
    symmetries: &Symmetries,
    methods: &[SymmetryMethod],
) -> Result<Vec<BlockBasis>, Error> {
    if methods.contains(&SymmetryMethod::DihedralGroup) {
        // a rotation or a reflection the sector is not closed under
        // leaves it whole, as does one that is no permutation of the
        // modes: `Translation::new` refuses both alike
        return match DihedralGroup::new(space, sector, &symmetries.rotation, &symmetries.reflection)
        {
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
    if methods.contains(&SymmetryMethod::Translation2D) {
        return match Translation2D::new(
            space,
            sector,
            &symmetries.translation_x,
            &symmetries.translation_y,
        ) {
            Ok(translations) => {
                let mut blocks = Vec::new();
                for kx in 0..translations.order_x() {
                    for ky in 0..translations.order_y() {
                        let projection = translations.projection(kx, ky)?;
                        if !projection.is_empty() {
                            blocks.push(BlockBasis::Projected(projection));
                        }
                    }
                }
                Ok(blocks)
            }
            // a translation the sector is not closed under, or none, leaves it whole
            Err(_) => Ok(vec![BlockBasis::Fock(sector.clone())]),
        };
    }
    if methods.contains(&SymmetryMethod::SuN) {
        let sun = match SuN::new(space, std::slice::from_ref(sector), &symmetries.orbitals) {
            Ok(sun) => sun,
            // the budget is not to be met by a block larger than the generators
            Err(found @ Error::CapacityExceeded { .. }) => return Err(found),
            // orbitals that do not fit the space or the sector leave it whole
            Err(_) => return Ok(vec![BlockBasis::Fock(sector.clone())]),
        };
        return sun
            .highest(0)
            .iter()
            .map(|lambda| Ok(BlockBasis::Projected(sun.projection(0, lambda)?)))
            .collect();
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

    use fir::complex::Complex;

    use crate::basis::{Charge, Sector, Spin};
    use crate::blocks::{BlockBasis, Kind};
    use crate::models::{KanamoriParams, Lattice, Model};
    use crate::symmetry::SuNOrbital;

    use crate::symmetry::SYMMETRY_COMBINATIONS;

    use crate::models::kanamori_cluster;
    use crate::symmetry::{particle_hole, spin_inversion};
    use crate::testing::{hubbard_ring, spectrum, square, symmetries_of, translations};

    /// The spectrum of the whole space of the `model`.
    fn whole_spectrum(model: &Model) -> Vec<f64> {
        let whole = vec![BlockBasis::Fock(
            Sector::new(&model.space, &[]).expect("sector"),
        )];
        spectrum(model, &whole)
    }

    /// The union of the spectra of the `blocks` of the `model` is the
    /// `full` spectrum of its whole space.
    fn carries_the_whole_spectrum(model: &Model, blocks: &[BlockBasis], full: &[f64]) {
        let joined = spectrum(model, blocks);
        assert_eq!(joined.len(), full.len());
        for (a, b) in joined.iter().zip(full) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// The `methods` without the time reversal.
    fn unchecked(methods: &[SymmetryMethod]) -> Vec<SymmetryMethod> {
        methods
            .iter()
            .copied()
            .filter(|&method| method != SymmetryMethod::TimeReversal)
            .collect()
    }

    /// The Hubbard model on the `2 x 2` torus and its symmetries: the
    /// spin pairs, their inversion and the translations by one cell along
    /// the two axes.
    fn torus() -> (Model, Symmetries) {
        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, _) = square(&lattice, 1, 0.0);
        let pairs: Vec<(FactorId, FactorId)> = (0..4)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let (translation_x, translation_y) = translations(&lattice);
        let symmetries = Symmetries {
            involution: spin_inversion(&pairs),
            pairs,
            translation_x,
            translation_y,
            ..Symmetries::default()
        };
        (model, symmetries)
    }

    /// The Kanamori atom of three orbitals at `U' = U` and `J = 0`,
    /// invariant under the orbital SU(3), and its symmetries: the spin
    /// pairs, their inversion and the orbitals.
    fn atom() -> (Model, Symmetries) {
        let model = kanamori_cluster(&KanamoriParams::uniform(3, 4.0, 4.0, 0.0)).expect("atom");
        let pairs: Vec<(FactorId, FactorId)> = (0..3)
            .map(|a| {
                (
                    model.mode_of(0, a, Spin::Up),
                    model.mode_of(0, a, Spin::Down),
                )
            })
            .collect();
        let orbitals: Vec<SuNOrbital> = pairs
            .iter()
            .map(|&(up, down)| SuNOrbital::Spinful(up, down))
            .collect();
        let symmetries = Symmetries {
            involution: spin_inversion(&pairs),
            pairs,
            orbitals,
            ..Symmetries::default()
        };
        (model, symmetries)
    }

    /// Every entry of the table on the 4-site Hubbard ring, whose
    /// translation, reflection, spin inversion and spin rotation symmetry
    /// the methods need: without the time reversal the union of the
    /// spectra of its blocks is the full spectrum of the 256 states; with
    /// it the blocks are those of the entry without it, the reversal being
    /// checked and cutting nothing.
    #[test]
    fn every_supported_combination_is_verified() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let full = whole_spectrum(&model);
        assert_eq!(full.len(), 256);
        let (mut plain, mut turned) = (0, 0);
        for entry in SYMMETRY_COMBINATIONS {
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, entry.methods)
                .expect("blocks");
            assert!(
                blocks.iter().all(|block| !block.is_empty()),
                "an empty block for {:?}",
                entry.methods
            );
            if entry.methods.contains(&SymmetryMethod::TimeReversal) {
                let base = unchecked(entry.methods);
                let found = build_blocks(&model.space, &model.hamiltonian, &symmetries, &base)
                    .expect("blocks");
                assert_eq!(blocks, found, "{:?}", entry.methods);
                turned += 1;
            } else {
                carries_the_whole_spectrum(&model, &blocks, &full);
                plain += 1;
            }
        }
        assert_eq!((plain, turned), (88, 66));
    }

    /// `S^2` resolves the blocks of the point group on the half-filled
    /// 6-site ring: the union of the spectra of the blocks of every
    /// irreducible representation and total spin is the spectrum of the
    /// block of 400 states.
    #[test]
    fn spin_resolves_the_point_group_blocks_of_the_six_site_ring() {
        let model = hubbard_ring(6, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        assert_eq!(sector.len(), 400);
        let methods = [
            SymmetryMethod::Numbers,
            SymmetryMethod::Su2,
            SymmetryMethod::DihedralGroup,
        ];
        let cut = cut_blocks(&model.space, &sector, &symmetries, &methods).expect("cut");
        let resolved = resolved_by_spin(&model.space, &symmetries.pairs, &cut).expect("resolved");
        let whole = spectrum(&model, &[BlockBasis::Fock(sector)]);
        let joined = spectrum(&model, &resolved);
        assert_eq!(joined.len(), 400);
        for (a, b) in joined.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// Over `SYMMETRY_COMBINATIONS`: the blocks of the momenta of one
    /// translation without a point group, `Su2` or an involution hold the
    /// orbits of the translation, those of two translations hold theirs,
    /// the blocks of an involution alone hold the images of the symmetry
    /// (a sector it leaves stays a Fock block), and every other
    /// combination holds dense matrices.
    #[test]
    fn the_structured_projections_come_from_the_single_symmetries() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        for entry in SYMMETRY_COMBINATIONS {
            let methods = unchecked(entry.methods);
            let has = |method| methods.contains(&method);
            let cut = has(SymmetryMethod::Translation)
                || has(SymmetryMethod::DihedralGroup)
                || has(SymmetryMethod::Translation2D)
                || has(SymmetryMethod::SuN)
                || has(SymmetryMethod::AutoPartition);
            let orbits = has(SymmetryMethod::Translation)
                && !has(SymmetryMethod::DihedralGroup)
                && !has(SymmetryMethod::Su2)
                && !has(SymmetryMethod::Involution);
            let orbits2 = has(SymmetryMethod::Translation2D)
                && !has(SymmetryMethod::Su2)
                && !has(SymmetryMethod::Involution);
            let images = has(SymmetryMethod::Involution) && !cut && !has(SymmetryMethod::Su2);
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, &methods)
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
                    Kind::Empty => panic!("an empty block came out of `build_blocks`"),
                };
                assert_eq!(
                    kind,
                    if orbits {
                        'o'
                    } else if orbits2 {
                        't'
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
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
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
        let full = whole_spectrum(&model);
        carries_the_whole_spectrum(&model, &blocks, &full);
    }

    /// `Su2` resolves the blocks of the automatic partition of the ring:
    /// it gives more blocks than the partition alone, none as large as
    /// its largest one.
    #[test]
    fn spin_resolves_the_automatic_partition() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let plain = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[SymmetryMethod::Numbers, SymmetryMethod::AutoPartition],
        )
        .expect("blocks");
        let resolved = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[
                SymmetryMethod::Numbers,
                SymmetryMethod::AutoPartition,
                SymmetryMethod::Su2,
            ],
        )
        .expect("blocks");
        assert!(resolved.len() >= plain.len());
        let largest = |blocks: &[BlockBasis]| blocks.iter().map(|block| block.len()).max();
        assert!(largest(&resolved) < largest(&plain));
    }

    /// Every entry with the two translations on the `2 x 2` torus: the
    /// union of the spectra of its blocks is the full spectrum of the 256
    /// states; without `Su2` and without an involution every block holds
    /// the orbits of the two translations; and with `Numbers` alone the
    /// blocks of the `(2, 2)` sector are the four momenta of the group
    /// `Z_2 x Z_2`, of the dimensions `Translation2D` counts.
    #[test]
    fn the_two_translations_cut_the_torus() {
        let (model, symmetries) = torus();
        let full = whole_spectrum(&model);
        assert_eq!(full.len(), 256);
        let mut checked = 0;
        for entry in SYMMETRY_COMBINATIONS {
            let methods = entry.methods;
            if !methods.contains(&SymmetryMethod::Translation2D) {
                continue;
            }
            checked += 1;
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, methods)
                .expect("blocks");
            carries_the_whole_spectrum(&model, &blocks, &full);
            if !methods.contains(&SymmetryMethod::Su2)
                && !methods.contains(&SymmetryMethod::Involution)
            {
                assert!(!blocks.is_empty(), "{methods:?}");
                for block in &blocks {
                    let BlockBasis::Projected(projection) = block else {
                        panic!("{methods:?}: a Fock block on the torus")
                    };
                    assert!(matches!(projection.kind, Kind::Orbits2(_)), "{methods:?}");
                }
            }
        }
        assert_eq!(checked, 28);

        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        let two = Translation2D::new(
            &model.space,
            &sector,
            &symmetries.translation_x,
            &symmetries.translation_y,
        )
        .expect("translations");
        let blocks = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[SymmetryMethod::Numbers, SymmetryMethod::Translation2D],
        )
        .expect("blocks");
        let found: Vec<usize> = blocks
            .iter()
            .filter(|block| block.sector() == &sector)
            .map(|block| block.len())
            .collect();
        let mut expected = Vec::new();
        for kx in 0..two.order_x() {
            for ky in 0..two.order_y() {
                let dimension = two.dimension(kx, ky);
                if dimension > 0 {
                    expected.push(dimension);
                }
            }
        }
        assert_eq!(found, expected);
    }

    /// Every entry with the orbital SU(N) on the Kanamori atom of three
    /// orbitals: the union of the spectra of its blocks is the full
    /// spectrum of the 64 states; with `Numbers` the blocks of the `(1, 1)`
    /// sector are one per highest weight, of the dimension of the formula
    /// of Weyl, and together the sector.
    #[test]
    fn the_orbital_su_n_resolves_the_atom() {
        let (model, symmetries) = atom();
        let full = whole_spectrum(&model);
        assert_eq!(full.len(), 64);
        let mut checked = 0;
        for entry in SYMMETRY_COMBINATIONS {
            let methods = entry.methods;
            if !methods.contains(&SymmetryMethod::SuN) {
                continue;
            }
            checked += 1;
            let blocks = build_blocks(&model.space, &model.hamiltonian, &symmetries, methods)
                .expect("blocks");
            carries_the_whole_spectrum(&model, &blocks, &full);
        }
        assert_eq!(checked, 28);

        let sector =
            Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let sun = SuN::new(
            &model.space,
            std::slice::from_ref(&sector),
            &symmetries.orbitals,
        )
        .expect("the bases");
        let blocks = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[SymmetryMethod::Numbers, SymmetryMethod::SuN],
        )
        .expect("blocks");
        let found: Vec<usize> = blocks
            .iter()
            .filter(|block| block.sector() == &sector)
            .map(|block| block.len())
            .collect();
        let expected: Vec<usize> = (0..sun.highest(0).len())
            .map(|basis| sun.dimension(0, basis))
            .collect();
        assert_eq!(found, expected);
        assert_eq!(found.iter().sum::<usize>(), sector.len());
    }

    /// The time reversal is checked on the sectors it closes and cuts
    /// nothing: a flux of `4 lambda` through the ring, the hopping
    /// `e^{i lambda}` from every site to the next, has every entry with
    /// the reversal refused (a Zeeman field along `z` vanishes on the
    /// sectors it closes and breaks nothing there), the same methods
    /// building without it; with no pair to exchange, no sector is closed
    /// and the reversal is refused too.
    #[test]
    fn the_time_reversal_is_checked_and_cuts_no_block() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let (flux, mut perturbation) = (0.3, Vec::new());
        for site in 0..4 {
            let next = (site + 1) % 4;
            for spin in [Spin::Up, Spin::Down] {
                let (here, there) = (model.mode(site, spin), model.mode(next, spin));
                perturbation.push(Term::new(
                    Complex::from_polar(1.0, flux) - Complex::ONE,
                    vec![Elem::Create(there), Elem::Annihilate(here)],
                ));
                perturbation.push(Term::new(
                    Complex::from_polar(1.0, -flux) - Complex::ONE,
                    vec![Elem::Create(here), Elem::Annihilate(there)],
                ));
            }
        }
        let broken = model.hamiltonian.clone() + Expr::from_terms(perturbation);
        let entries: [&[SymmetryMethod]; 3] = [
            &[SymmetryMethod::Numbers, SymmetryMethod::TimeReversal],
            &[SymmetryMethod::Sz, SymmetryMethod::TimeReversal],
            &[
                SymmetryMethod::Numbers,
                SymmetryMethod::Su2,
                SymmetryMethod::Translation2D,
                SymmetryMethod::TimeReversal,
            ],
        ];
        for methods in entries {
            let err = build_blocks(&model.space, &broken, &symmetries, methods)
                .expect_err("a broken reversal");
            assert!(
                matches!(&err, Error::InvalidInput(message) if message.starts_with("TimeReversal::check:")),
                "{err}"
            );
            let base = unchecked(methods);
            build_blocks(&model.space, &broken, &symmetries, &base)
                .expect("the same methods build without the reversal");
        }

        let mut none = symmetries_of(&model);
        none.pairs.clear();
        let err = build_blocks(
            &model.space,
            &model.hamiltonian,
            &none,
            &[SymmetryMethod::Numbers, SymmetryMethod::TimeReversal],
        )
        .expect_err("no pair");
        assert!(err.to_string().contains("closes no Fock sector"), "{err}");
    }
}
