//
// Project : RustED (风荷)
// File    : src/symmetry/combinations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the table of the supported combinations of symmetry
//           methods, with the fallback for the others
//

use std::collections::BTreeSet;

use crate::error::Error;

/// A symmetry method: a way of cutting the Hilbert space into blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Method {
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
pub enum Status {
    /// The union of the spectra of its blocks is the full spectrum, as
    /// a unit test checks on the 4-site Hubbard ring.
    Verified,

    /// Registered without a test: the automatic partition cuts the
    /// sectors that the point group and the SU(2) basis need whole, so
    /// the methods are applied one after the other and the blocks a
    /// symmetry leaves are kept unreduced.
    Experimental,
}

/// A supported combination of symmetry methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportedCombination {
    /// The methods, ascending and without repetition.
    pub methods: &'static [Method],

    /// The verification status.
    pub status: Status,
}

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
pub const TABLE: [SupportedCombination; 41] = [
    entry(&[]),
    entry(&[Method::Numbers]),
    entry(&[Method::Sz]),
    entry(&[Method::Numbers, Method::Sz]),
    entry(&[Method::AutoPartition]),
    entry(&[Method::Numbers, Method::AutoPartition]),
    entry(&[Method::Sz, Method::AutoPartition]),
    entry(&[Method::Numbers, Method::Sz, Method::AutoPartition]),
    entry(&[Method::Involution]),
    entry(&[Method::Numbers, Method::Involution]),
    entry(&[Method::Sz, Method::Involution]),
    entry(&[Method::Numbers, Method::Sz, Method::Involution]),
    // `S^2`
    entry(&[Method::Su2]),
    entry(&[Method::Numbers, Method::Su2]),
    entry(&[Method::Sz, Method::Su2]),
    entry(&[Method::Numbers, Method::Sz, Method::Su2]),
    // the momenta
    entry(&[Method::Translation]),
    entry(&[Method::Numbers, Method::Translation]),
    entry(&[Method::Sz, Method::Translation]),
    entry(&[Method::Numbers, Method::Sz, Method::Translation]),
    entry(&[Method::Involution, Method::Translation]),
    entry(&[Method::Numbers, Method::Involution, Method::Translation]),
    entry(&[Method::Sz, Method::Involution, Method::Translation]),
    entry(&[
        Method::Numbers,
        Method::Sz,
        Method::Involution,
        Method::Translation,
    ]),
    // the point group
    entry(&[Method::PointGroup]),
    entry(&[Method::Numbers, Method::PointGroup]),
    entry(&[Method::Sz, Method::PointGroup]),
    entry(&[Method::Numbers, Method::Sz, Method::PointGroup]),
    entry(&[Method::Involution, Method::PointGroup]),
    entry(&[Method::Numbers, Method::Involution, Method::PointGroup]),
    entry(&[Method::Sz, Method::Involution, Method::PointGroup]),
    entry(&[
        Method::Numbers,
        Method::Sz,
        Method::Involution,
        Method::PointGroup,
    ]),
    // `S^2` and the momenta
    entry(&[Method::Su2, Method::Translation]),
    entry(&[Method::Numbers, Method::Su2, Method::Translation]),
    entry(&[Method::Sz, Method::Su2, Method::Translation]),
    entry(&[
        Method::Numbers,
        Method::Sz,
        Method::Su2,
        Method::Translation,
    ]),
    // `S^2` and the point group
    entry(&[Method::Su2, Method::PointGroup]),
    entry(&[Method::Numbers, Method::Su2, Method::PointGroup]),
    entry(&[Method::Sz, Method::Su2, Method::PointGroup]),
    entry(&[Method::Numbers, Method::Sz, Method::Su2, Method::PointGroup]),
    experimental(&[Method::AutoPartition, Method::Su2, Method::PointGroup]),
];

/// The entry of `TABLE` with the methods `methods`.
const fn entry(methods: &'static [Method]) -> SupportedCombination {
    listed(methods, Status::Verified)
}

/// The experimental entry of `TABLE` with the methods `methods`.
const fn experimental(methods: &'static [Method]) -> SupportedCombination {
    listed(methods, Status::Experimental)
}

/// The entry of `TABLE` with the methods `methods` and the `status`.
const fn listed(methods: &'static [Method], status: Status) -> SupportedCombination {
    SupportedCombination { methods, status }
}

/// The entry of the table for the `methods`, whatever their order and
/// repetitions.
///
/// # Errors
/// Returns `Error::InvalidInput` for a combination that is not in the
/// table, naming the first of its largest supported parts in the table
/// as the fallback.
pub fn combination(methods: &[Method]) -> Result<&'static SupportedCombination, Error> {
    let wanted: Vec<Method> = methods
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if let Some(found) = TABLE
        .iter()
        .find(|entry| entry.methods == wanted.as_slice())
    {
        return Ok(found);
    }
    let fallback = TABLE
        .iter()
        .rev()
        .filter(|entry| entry.methods.iter().all(|method| wanted.contains(method)))
        .max_by_key(|entry| entry.methods.len());
    Err(Error::InvalidInput(format!(
        "the combination {wanted:?} is not supported; fall back to {:?}",
        fallback.map_or(&[][..], |entry| entry.methods)
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;
    use std::ops::Range;

    use crate::basis::{BlockBasis, Charge, FactorId, Projection, Sector, Space, Spin};
    use crate::complex::Complex;
    use crate::linalg::Matrix;
    use crate::models::Model;
    use crate::ops::{Elem, Expr, Term};
    use crate::spectrum::{DiagOpts, Diagonalized};
    use crate::symmetry::{Parity, PartitionOpts, PointGroup, Su2, Translation, Z2};

    use crate::linalg::eigh;
    use crate::models::hubbard_cluster;
    use crate::spectrum::diagonalize;
    use crate::symmetry::{autopartition, spin_inversion};

    /// A ring of `sites` Hubbard sites with the nearest-neighbour
    /// hopping `t`, the interaction `u` and the chemical potential
    /// `mu`; the spin-orbital `(i, sigma)` is the mode `2 i + sigma`.
    fn ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
        let eps = vec![0.0; sites];
        let interactions = vec![u; sites];
        let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
        hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
    }

    /// What the symmetry methods need besides the Hamiltonian of a
    /// ring: the pairs of the SU(2) basis, the spin inversion, the
    /// translation by one site and the reflection `i -> -i`.
    struct Symmetries {
        pairs: Vec<(FactorId, FactorId)>,
        inversion: Vec<Expr>,
        rotation: Vec<FactorId>,
        reflection: Vec<FactorId>,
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
            inversion: spin_inversion(&pairs),
            pairs,
            rotation,
            reflection,
        }
    }

    /// The Fock sectors of the methods: by particle numbers, by `Sz`
    /// (also for `Su2` alone), or the whole space.
    fn fock_sectors(space: &Space, sites: usize, methods: &[Method]) -> Vec<Sector> {
        if methods.contains(&Method::Numbers) {
            return (0..=sites)
                .flat_map(|up| (0..=sites).map(move |down| (up, down)))
                .filter_map(|(up, down)| {
                    let sector = Sector::new(space, &[Charge::NUp(up), Charge::NDown(down)])
                        .expect("sector");
                    (!sector.is_empty()).then_some(sector)
                })
                .collect();
        }
        if methods.contains(&Method::Sz) || methods.contains(&Method::Su2) {
            let bound = sites as isize;
            return (-bound..=bound)
                .filter_map(|sz| {
                    let sector = Sector::new(space, &[Charge::Sz(sz)]).expect("sector");
                    (!sector.is_empty()).then_some(sector)
                })
                .collect();
        }
        vec![Sector::new(space, &[]).expect("sector")]
    }

    /// The blocks the spatial methods cut of a Fock sector: the
    /// irreducible representations of the point group, or the momenta;
    /// a sector the symmetry leaves stays whole, and so does it without
    /// a spatial method.
    fn spatial_blocks(
        space: &Space,
        sector: &Sector,
        symmetries: &Symmetries,
        methods: &[Method],
    ) -> Vec<BlockBasis> {
        if methods.contains(&Method::PointGroup) {
            return match PointGroup::new(
                space,
                sector,
                &symmetries.rotation,
                &symmetries.reflection,
            ) {
                Ok(group) => group
                    .irreps()
                    .iter()
                    .flat_map(|irrep| group.project(irrep).expect("subspaces"))
                    .map(BlockBasis::Projected)
                    .collect(),
                Err(_) => vec![BlockBasis::Fock(sector.clone())],
            };
        }
        if methods.contains(&Method::Translation) {
            return match Translation::new(space, sector, &symmetries.rotation) {
                Ok(translation) => (0..translation.order())
                    .map(|momentum| translation.project(momentum).expect("projection"))
                    .filter(|projection| !projection.is_empty())
                    .map(BlockBasis::Projected)
                    .collect(),
                Err(_) => vec![BlockBasis::Fock(sector.clone())],
            };
        }
        vec![BlockBasis::Fock(sector.clone())]
    }

    /// The basis of the `block` as a projection, the identity for a
    /// Fock block.
    fn basis_of(block: &BlockBasis) -> Projection {
        match block {
            BlockBasis::Projected(projection) => projection.clone(),
            BlockBasis::Fock(sector) => Projection::identity(sector.clone()),
        }
    }

    /// The block of the `basis` carried onto the columns `a` of the
    /// `vectors`.
    fn carried(basis: &Projection, vectors: &Matrix, a: Range<usize>) -> BlockBasis {
        let mut pick = Matrix::zeros_shape(vectors.nrows(), a.len());
        for (column, a) in a.enumerate() {
            for row in 0..vectors.nrows() {
                pick.set(row, column, vectors.get(row, a));
            }
        }
        let transform = basis.transform().matmul(&pick);
        BlockBasis::Projected(Projection::new(basis.from().clone(), transform).expect("block"))
    }

    /// The blocks of the eigenspaces of a Hermitian operator inside the
    /// `basis`: its eigenvalues in ascending order with their
    /// eigenvectors, the eigenvalues closer than `tolerance` being
    /// taken as equal.
    fn eigenspaces(
        basis: &Projection,
        values: &[f64],
        vectors: &Matrix,
        tolerance: f64,
    ) -> Vec<BlockBasis> {
        let mut out = Vec::new();
        let mut start = 0;
        while start < values.len() {
            let mut end = start + 1;
            while end < values.len() && values[end] - values[start] < tolerance {
                end += 1;
            }
            out.push(carried(basis, vectors, start..end));
            start = end;
        }
        out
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
    fn selected(basis: &Projection, chosen: &[usize]) -> BlockBasis {
        let mut pick = Matrix::zeros_shape(basis.len(), chosen.len());
        for (column, &a) in chosen.iter().enumerate() {
            pick.set(a, column, Complex::ONE);
        }
        let transform = basis.transform().matmul(&pick);
        BlockBasis::Projected(Projection::new(basis.from().clone(), transform).expect("block"))
    }

    /// The blocks of every total spin of the sector `k` of the coupled
    /// basis: the columns of the coupled basis of each total spin, the
    /// multiplicity of the spin being the dimension.
    fn multiplets(coupled: &Su2, k: usize) -> Vec<BlockBasis> {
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
    fn resolved_by_spin(
        space: &Space,
        pairs: &[(FactorId, FactorId)],
        blocks: &[BlockBasis],
    ) -> Vec<BlockBasis> {
        let s2 = s_squared(pairs);
        let mut out = Vec::new();
        for block in blocks {
            let basis = basis_of(block);
            let matrix = s2
                .assemble_projected(space, block, block, 0.0)
                .expect("S^2");
            let (values, vectors) = eigh(&matrix).expect("eigenvalues");
            for value in &values {
                let spin = ((1.0 + 4.0 * value).sqrt() - 1.0) / 2.0;
                assert!(
                    (2.0 * spin - (2.0 * spin).round()).abs() < 1e-8,
                    "S^2 = {value}"
                );
            }
            out.extend(eigenspaces(&basis, &values, &vectors, 1e-8));
        }
        out
    }

    /// The blocks of the spatial methods split by the involution: it
    /// is diagonalized inside every block; a sector it leaves keeps its
    /// blocks.
    fn resolved_by_involution(
        space: &Space,
        sector: &Sector,
        inversion: &[Expr],
        blocks: &[BlockBasis],
    ) -> Vec<BlockBasis> {
        let Ok(symmetry) = Z2::new(space, sector, inversion) else {
            return blocks.to_vec();
        };
        let mut out = Vec::new();
        for block in blocks {
            let basis = basis_of(block);
            let transform = basis.transform();
            let mut image = Matrix::zeros_shape(transform.nrows(), transform.ncols());
            for row in 0..transform.nrows() {
                let (at, amplitude) = symmetry.image(row);
                for column in 0..transform.ncols() {
                    image.add_to(at, column, amplitude * transform.get(row, column));
                }
            }
            let restricted = transform.adjoint().matmul(&image);
            let (values, vectors) = eigh(&restricted).expect("eigenvalues");
            for value in &values {
                assert!((value.abs() - 1.0).abs() < 1e-10, "{value}");
            }
            out.extend(eigenspaces(&basis, &values, &vectors, 1e-8));
        }
        out
    }

    /// The blocks of the `methods` on a Hubbard ring, as a caller
    /// builds them: Fock sectors, cut by the spatial methods and then
    /// by the total spin or the involution inside their blocks;
    /// Fock sectors carrying the SU(2) basis, gathered by total spin;
    /// Fock sectors projected onto the eigenspaces of the involution
    /// when it is an involution on the sector; or cut by the automatic
    /// partition.
    fn blocks(model: &Model, symmetries: &Symmetries, methods: &[Method]) -> Vec<BlockBasis> {
        let space = &model.space;
        let sites = model.space.n_factors() / 2;
        let sectors = fock_sectors(space, sites, methods);
        if methods.contains(&Method::AutoPartition) {
            return autopartition(
                space,
                &sectors,
                &model.hamiltonian,
                &PartitionOpts::default(),
            )
            .expect("partition")
            .blocks();
        }
        let spatial =
            methods.contains(&Method::Translation) || methods.contains(&Method::PointGroup);
        let mut out = Vec::new();
        for sector in &sectors {
            let mut blocks = spatial_blocks(space, sector, symmetries, methods);
            match (
                methods.contains(&Method::Su2),
                methods.contains(&Method::Involution),
            ) {
                // `S^2` diagonalized inside the spatial blocks
                (true, _) if spatial => {
                    blocks = resolved_by_spin(space, &symmetries.pairs, &blocks);
                }
                // the coupled basis of the sector, by total spin
                (true, false) => {
                    let coupled = Su2::new(space, std::slice::from_ref(sector), &symmetries.pairs)
                        .expect("coupled basis");
                    blocks = multiplets(&coupled, 0);
                }
                // the involution diagonalized inside the spatial blocks
                (false, true) if spatial => {
                    blocks = resolved_by_involution(space, sector, &symmetries.inversion, &blocks);
                }
                // the eigenspaces of the involution, a sector it leaves
                // staying whole
                (false, true) => {
                    blocks = match Z2::new(space, sector, &symmetries.inversion) {
                        Ok(symmetry) => vec![
                            BlockBasis::Projected(symmetry.project(Parity::Even).expect("even")),
                            BlockBasis::Projected(symmetry.project(Parity::Odd).expect("odd")),
                        ],
                        Err(_) => vec![BlockBasis::Fock(sector.clone())],
                    }
                }
                _ => {}
            }
            out.extend(blocks);
        }
        out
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
            .blocks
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
        for entry in TABLE {
            if entry.status == Status::Experimental {
                continue;
            }
            verified += 1;
            let blocks = blocks(&model, &symmetries, entry.methods);
            let joined = spectrum(&model, &blocks);
            assert_eq!(joined.len(), 256, "{:?}", entry.methods);
            for (a, b) in joined.iter().zip(&full) {
                assert!((a - b).abs() < 1e-12, "{:?}: {a} vs {b}", entry.methods);
            }
        }
        assert_eq!(verified + 1, TABLE.len());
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
        let methods = [Method::Numbers, Method::Su2, Method::PointGroup];
        let spatial = spatial_blocks(&model.space, &sector, &symmetries, &methods);
        let resolved = resolved_by_spin(&model.space, &symmetries.pairs, &spatial);
        let whole = spectrum(&model, &[BlockBasis::Fock(sector)]);
        let joined = spectrum(&model, &resolved);
        assert_eq!(joined.len(), 400);
        for (a, b) in joined.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// The entry of a combination is found whatever the order and the
    /// repetitions of its methods, the empty one included.
    #[test]
    fn lookup_ignores_order_and_repetition() {
        let found = combination(&[Method::Sz, Method::Numbers, Method::Sz]).expect("entry");
        assert_eq!(found.methods, &[Method::Numbers, Method::Sz]);
        assert!(combination(&[]).expect("entry").methods.is_empty());
        assert_eq!(TABLE.len(), 41);
    }

    /// A combination that is not in the table is rejected, naming the
    /// first of its largest supported parts in the table as the
    /// fallback.
    #[test]
    fn unsupported_combinations_name_the_fallback() {
        let err = combination(&[Method::Numbers, Method::AutoPartition, Method::Involution])
            .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [Numbers, AutoPartition, Involution] is not supported; fall back to [Numbers, AutoPartition]"
        );
        let err = combination(&[Method::AutoPartition, Method::Involution])
            .expect_err("not in the table");
        assert_eq!(
            err.to_string(),
            "invalid input: the combination [AutoPartition, Involution] is not supported; fall back to [AutoPartition]"
        );
        let err = combination(&[Method::Sz, Method::Involution, Method::AutoPartition])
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
        let found =
            combination(&[Method::PointGroup, Method::AutoPartition, Method::Su2]).expect("entry");
        assert_eq!(
            found.methods,
            &[Method::AutoPartition, Method::Su2, Method::PointGroup]
        );
        assert_eq!(found.status, Status::Experimental);
        let err = combination(&[Method::Su2, Method::Involution]).expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Involution]"),
            "{err}"
        );
        let err = combination(&[Method::Su2, Method::Translation, Method::PointGroup])
            .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Su2, Translation]"),
            "{err}"
        );
    }
}
