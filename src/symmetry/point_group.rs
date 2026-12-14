//
// Project : RustED (风荷)
// File    : src/symmetry/point_group.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the irreducible representations of the dihedral group on a
//           Fock sector and their invariant subspaces
//

use std::f64::consts::FRAC_1_SQRT_2;

use crate::symmetry::Translation;

use fir::complex::Complex;

use crate::basis::{FactorId, Sector, Space};
use crate::blocks::Projection;
use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// An irreducible representation of the dihedral group `D_n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DihedralIrrep {
    /// A one-dimensional representation: the rotation acts by
    /// `e^{-i k}` with the wave number `k = 2 pi momentum / n` and the
    /// reflection by the `sign`. The momentum is `0` for `A1` and
    /// `A2`, `n / 2` for `B1` and `B2` (`n` even).
    One { momentum: usize, sign: i8 },

    /// The two-dimensional representation of the wave number
    /// `k = 2 pi momentum / n` with `0 < momentum < n / 2`.
    Two { momentum: usize },
}

/// The dihedral group `D_n` acting on a Fock sector through a rotation
/// and a reflection of the fermionic modes, and the invariant
/// subspaces of its irreducible representations: the eigenspaces of
/// the reflection inside the sectors of the momenta.
pub struct PointGroup {
    /// The rotation, the generator of the cyclic subgroup.
    rotation: Translation,

    /// The reflection, which inverts the rotation.
    reflection: Translation,
}

impl PointGroup {
    /// The group generated on the `sector` of the `space` by the
    /// `rotation` and the `reflection`, permutations of the fermionic
    /// modes as in `Translation::new`: the reflection must square to
    /// the identity and invert the rotation.
    ///
    /// The invariant subspace of a one-dimensional representation is
    /// the eigenspace of the reflection of its sign inside the sector
    /// of its momentum. The one of a two-dimensional representation is
    /// the pair of the sectors of the momenta `k` and `-k`, the two
    /// eigenspaces of the reflection inside it being spanned by the
    /// two sets of partner functions.
    ///
    /// # Errors
    /// Returns the errors of `Translation::new`, and
    /// `Error::InvalidInput` when the reflection does not square to the
    /// identity or does not invert the rotation.
    pub fn new(
        space: &Space,
        sector: &Sector,
        rotation: &[FactorId],
        reflection: &[FactorId],
    ) -> Result<PointGroup, Error> {
        let rotation = Translation::new(space, sector, rotation)?;
        let reflection = Translation::new(space, sector, reflection)?;
        let turn = rotation.target();
        let mirror = reflection.target();
        let mut inverse = vec![0; turn.len()];
        for (k, &at) in turn.iter().enumerate() {
            inverse[at] = k;
        }
        for k in 0..turn.len() {
            if mirror[mirror[k]] != k {
                return Err(Error::InvalidInput(
                    "PointGroup::new: the reflection does not square to the identity".to_owned(),
                ));
            }
            if mirror[turn[mirror[k]]] != inverse[k] {
                return Err(Error::InvalidInput(
                    "PointGroup::new: the reflection does not invert the rotation".to_owned(),
                ));
            }
        }
        Ok(PointGroup {
            rotation,
            reflection,
        })
    }

    /// The sector.
    pub fn sector(&self) -> &Sector {
        self.rotation.sector()
    }

    /// The order `n`: the number of rotations of the group.
    pub fn order(&self) -> usize {
        self.rotation.order()
    }

    /// The irreducible representations of the group: `A1` and `A2`,
    /// then `B1` and `B2` for an even `n`, then the two-dimensional
    /// ones by increasing wave number.
    pub fn irreps(&self) -> Vec<DihedralIrrep> {
        let n = self.order();
        let mut irreps = vec![
            DihedralIrrep::One {
                momentum: 0,
                sign: 1,
            },
            DihedralIrrep::One {
                momentum: 0,
                sign: -1,
            },
        ];
        if n.is_multiple_of(2) {
            irreps.extend([
                DihedralIrrep::One {
                    momentum: n / 2,
                    sign: 1,
                },
                DihedralIrrep::One {
                    momentum: n / 2,
                    sign: -1,
                },
            ]);
        }
        irreps.extend((1..n.div_ceil(2)).map(|momentum| DihedralIrrep::Two { momentum }));
        irreps
    }

    /// The dimension of the subspace transforming by the `irrep`,
    /// twice the multiplicity of a two-dimensional representation.
    ///
    /// # Errors
    /// Returns the errors of `Self::project`.
    pub fn dimension(&self, irrep: &DihedralIrrep) -> Result<usize, Error> {
        Ok(self.project(irrep)?.iter().map(Projection::len).sum())
    }

    /// The invariant subspaces of the `irrep` as projections: one for
    /// a one-dimensional representation, the two sets of partner
    /// functions for a two-dimensional one.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the irrep is not an
    /// irreducible representation of the group, and the errors of
    /// `Translation::dense_projection`, `eigh` and `Projection::new`.
    pub fn project(&self, irrep: &DihedralIrrep) -> Result<Vec<Projection>, Error> {
        let n = self.order();
        let valid = match *irrep {
            DihedralIrrep::One { momentum, .. } => momentum == 0 || 2 * momentum == n,
            DihedralIrrep::Two { momentum } => momentum > 0 && 2 * momentum < n,
        };
        if !valid {
            return Err(Error::InvalidInput(format!(
                "PointGroup::project: {irrep:?} is not an irreducible representation of D_{n}"
            )));
        }
        Ok(self
            .subspaces(irrep)?
            .into_iter()
            .filter(|projection| !projection.is_empty())
            .collect())
    }

    /// The invariant subspaces of the `irrep`, the eigenspaces of the
    /// reflection of the sign for a one-dimensional representation,
    /// those of both signs for a two-dimensional one; an empty
    /// eigenspace gives a projection without columns.
    ///
    /// # Errors
    /// Returns the errors of `Translation::dense_projection`,
    /// `Projection::materialize`, `eigh` and `Projection::new`.
    fn subspaces(&self, irrep: &DihedralIrrep) -> Result<Vec<Projection>, Error> {
        let momentum = match *irrep {
            DihedralIrrep::One { momentum, .. } | DihedralIrrep::Two { momentum } => momentum,
        };
        let forward = self.rotation.dense_projection(momentum)?;
        if forward.is_empty() {
            return Ok(Vec::new());
        }
        let transformed = self.reflected(forward.materialize()?);
        match *irrep {
            DihedralIrrep::One { sign, .. } => {
                // the reflection inside the sector of the momentum,
                // diagonalized
                let restricted = forward.materialize()?.adjoint().matmul(&transformed);
                let (values, vectors) = eigh(&restricted)?;
                let chosen: Vec<usize> = (0..values.len())
                    .filter(|&a| f64::from(sign) * values[a] > 0.5)
                    .collect();
                if chosen.is_empty() {
                    return Ok(Vec::new());
                }
                let mut pick = Matrix::zeros_shape(values.len(), chosen.len());
                for (column, &a) in chosen.iter().enumerate() {
                    pick.set(a, column, Complex::ONE);
                }
                Ok(vec![Projection::new(
                    self.sector().clone(),
                    forward.materialize()?.matmul(&vectors).matmul(&pick),
                )?])
            }
            DihedralIrrep::Two { .. } => {
                // the reflection maps the sector of the momentum `k`
                // onto the one of `-k`: the overlap is unitary and the
                // partner functions are its symmetric and
                // antisymmetric combinations with the images
                let backward = self.rotation.dense_projection(self.order() - momentum)?;
                let overlap = backward.materialize()?.adjoint().matmul(&transformed);
                let images = backward.materialize()?.matmul(&overlap);
                let mut partner = Matrix::zeros_shape(images.nrows(), images.ncols());
                let mut mirror = Matrix::zeros_shape(images.nrows(), images.ncols());
                for row in 0..images.nrows() {
                    for column in 0..images.ncols() {
                        partner.set(
                            row,
                            column,
                            forward.materialize()?.get(row, column) + images.get(row, column),
                        );
                        mirror.set(
                            row,
                            column,
                            forward.materialize()?.get(row, column) - images.get(row, column),
                        );
                    }
                }
                Ok(vec![
                    Projection::new(
                        self.sector().clone(),
                        partner.scale(Complex::from(FRAC_1_SQRT_2)),
                    )?,
                    Projection::new(
                        self.sector().clone(),
                        mirror.scale(Complex::from(FRAC_1_SQRT_2)),
                    )?,
                ])
            }
        }
    }

    /// The reflection applied to the columns of the `transform`.
    fn reflected(&self, transform: &Matrix) -> Matrix {
        let mut image = Matrix::zeros_shape(transform.nrows(), transform.ncols());
        for row in 0..transform.nrows() {
            let (at, amplitude) = self.reflection.image(row);
            for column in 0..transform.ncols() {
                image.add_to(at, column, amplitude * transform.get(row, column));
            }
        }
        image
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::{FRAC_1_SQRT_2, TAU};

    use crate::basis::{Charge, State};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::models::Model;

    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_cluster;

    /// A ring of `sites` Hubbard sites with the nearest-neighbour
    /// hopping `t`, the interaction `u` and the chemical potential
    /// `mu`; the spin-orbital `(i, sigma)` is the mode `2 i + sigma`.
    fn ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
        let eps = vec![0.0; sites];
        let interactions = vec![u; sites];
        let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
        hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
    }

    /// The rotation by one site of the modes of a ring of `sites`
    /// sites.
    fn rotation_of(sites: usize) -> Vec<FactorId> {
        (0..sites)
            .flat_map(|i| {
                let next = (i + 1) % sites;
                [2 * next, 2 * next + 1]
            })
            .map(FactorId::new)
            .collect()
    }

    /// The reflection `i -> -i` of the modes of a ring of `sites`
    /// sites.
    fn reflection_of(sites: usize) -> Vec<FactorId> {
        (0..sites)
            .flat_map(|i| {
                let back = (sites - i) % sites;
                [2 * back, 2 * back + 1]
            })
            .map(FactorId::new)
            .collect()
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
        let mut values: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        values.sort_by(f64::total_cmp);
        values
    }

    /// The projections with their columns side by side.
    fn stacked(projections: &[Projection]) -> Matrix {
        let rows = projections
            .first()
            .map_or(0, |projection| projection.from().len());
        let columns: usize = projections.iter().map(Projection::len).sum();
        let mut whole = Matrix::zeros_shape(rows, columns);
        let mut start = 0;
        for projection in projections {
            for column in 0..projection.len() {
                for row in 0..rows {
                    whole.set(row, start + column, projection.transform().get(row, column));
                }
            }
            start += projection.len();
        }
        whole
    }

    /// Whether the columns of the projections are orthonormal.
    fn unitary(projections: &[Projection], tolerance: f64) {
        let whole = stacked(projections);
        let product = whole.adjoint().matmul(&whole);
        for row in 0..product.nrows() {
            for column in 0..product.ncols() {
                let expected = f64::from(row == column);
                assert!((product.get(row, column) - Complex::from(expected)).abs() < tolerance);
            }
        }
    }

    /// Whether two sorted lists of eigenvalues agree value by value.
    fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
    }

    /// The sign of the permutation of the occupied modes `2 site`
    /// (one spin) of the `sites`, their images being `2 sites[site]`:
    /// the parity of the inversions of the images in the order of the
    /// modes.
    fn sign(sites: &[usize], occupied: &[usize]) -> i64 {
        let mut ordered = occupied.to_vec();
        ordered.sort_unstable();
        let mut inversions = 0;
        for (index, &site) in ordered.iter().enumerate() {
            inversions += ordered[index + 1..]
                .iter()
                .filter(|&&other| sites[site] > sites[other])
                .count();
        }
        if inversions.is_multiple_of(2) { 1 } else { -1 }
    }

    /// The trace of a permutation of the sites over the Fock states of
    /// `particles` fermions on the modes `2 site`: the sum over the
    /// states it maps onto themselves of the sign of the permutation
    /// of their occupied modes. Such a state occupies whole cycles of
    /// the permutation, which are enumerated without any state.
    fn spin_trace(sites: &[usize], particles: usize) -> i64 {
        // the cycles of the permutation of the sites
        let mut seen = vec![false; sites.len()];
        let mut cycles: Vec<Vec<usize>> = Vec::new();
        for first in 0..sites.len() {
            if seen[first] {
                continue;
            }
            let mut cycle = Vec::new();
            let mut at = first;
            while !seen[at] {
                seen[at] = true;
                cycle.push(at);
                at = sites[at];
            }
            cycles.push(cycle);
        }
        // the unions of cycles of the total length `particles`
        fn visit(
            sites: &[usize],
            cycles: &[Vec<usize>],
            next: usize,
            left: usize,
            occupied: &mut Vec<usize>,
            total: &mut i64,
        ) {
            if left == 0 {
                *total += sign(sites, occupied);
                return;
            }
            if next == cycles.len() {
                return;
            }
            visit(sites, cycles, next + 1, left, occupied, total);
            if cycles[next].len() <= left {
                let mark = occupied.len();
                occupied.extend(&cycles[next]);
                visit(
                    sites,
                    cycles,
                    next + 1,
                    left - cycles[next].len(),
                    occupied,
                    total,
                );
                occupied.truncate(mark);
            }
        }
        let mut total = 0;
        let mut occupied = Vec::new();
        visit(sites, &cycles, 0, particles, &mut occupied, &mut total);
        total
    }

    /// The trace of a permutation of the sites over the sector of
    /// `up` and `down` fermions.
    fn trace(sites: &[usize], up: usize, down: usize) -> i64 {
        spin_trace(sites, up) * spin_trace(sites, down)
    }

    /// The site `i` of a ring of `sites` sites after the rotation by
    /// `step` steps and, with `reflected`, the reflection `i -> -i`.
    fn ring_element(sites: usize, step: usize, reflected: bool) -> Vec<usize> {
        (0..sites)
            .map(|i| {
                if reflected {
                    (sites - ((i + step) % sites)) % sites
                } else {
                    (i + step) % sites
                }
            })
            .collect()
    }

    /// The dimensions of the irreducible representations of the
    /// dihedral group of a ring of `sites` sites on the sector of `up`
    /// and `down` fermions by Burnside's formula, from the traces of
    /// the `2 sites` operations alone: the trace of the projector onto
    /// the momentum `m` is `sum_j cos(2 pi m j / sites) trace(T^j)`,
    /// the reflection splits it in the two eigenspaces.
    fn burnside_ring(sites: usize, up: usize, down: usize) -> Vec<(DihedralIrrep, i64)> {
        let rotations: Vec<i64> = (0..sites)
            .map(|step| trace(&ring_element(sites, step, false), up, down))
            .collect();
        let reflections: Vec<i64> = (0..sites)
            .map(|step| trace(&ring_element(sites, step, true), up, down))
            .collect();
        let projector = |momentum: usize, traces: &[i64]| -> i64 {
            let sum: f64 = (0..sites)
                .map(|step| {
                    traces[step] as f64 * (TAU * (momentum * step) as f64 / sites as f64).cos()
                })
                .sum();
            let rounded = (sum / sites as f64).round();
            assert!((sum / sites as f64 - rounded).abs() < 1e-6);
            rounded as i64
        };
        let mut dimensions = Vec::new();
        for momentum in 0..=sites / 2 {
            let sector = projector(momentum, &rotations);
            if momentum > 0 && 2 * momentum < sites {
                dimensions.push((DihedralIrrep::Two { momentum }, 2 * sector));
            } else {
                let split = projector(momentum, &reflections);
                dimensions.push((
                    DihedralIrrep::One { momentum, sign: 1 },
                    (sector + split) / 2,
                ));
                dimensions.push((
                    DihedralIrrep::One { momentum, sign: -1 },
                    (sector - split) / 2,
                ));
            }
        }
        dimensions
    }

    /// A single particle of the 4-site ring: the momenta `0` and `pi`
    /// are the representations `A1` and `B1`, the momenta `pi/2` and
    /// `-pi/2` the two-dimensional representation, whose partner
    /// functions are the sine and cosine Bloch states.
    #[test]
    fn single_particles_are_split_by_the_reflection() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let sector = Sector::new(&model.space, &[Charge::NFermion(1)]).expect("sector");
        let group = PointGroup::new(&model.space, &sector, &rotation_of(4), &reflection_of(4))
            .expect("point group");
        assert_eq!(group.order(), 4);
        let irreps = group.irreps();
        assert_eq!(
            irreps,
            vec![
                DihedralIrrep::One {
                    momentum: 0,
                    sign: 1
                },
                DihedralIrrep::One {
                    momentum: 0,
                    sign: -1
                },
                DihedralIrrep::One {
                    momentum: 2,
                    sign: 1
                },
                DihedralIrrep::One {
                    momentum: 2,
                    sign: -1
                },
                DihedralIrrep::Two { momentum: 1 },
            ]
        );
        let dimensions: Vec<usize> = irreps
            .iter()
            .map(|irrep| group.dimension(irrep).expect("dimension"))
            .collect();
        assert_eq!(dimensions, vec![2, 0, 2, 0, 4]);
        // the reflection is `+1` on the Bloch states of the momenta 0 and pi
        assert!(group.project(&irreps[1]).expect("A2").is_empty());
        // the partner functions of `E`: `x = (|k> + R|k>) / sqrt 2` is
        // the cosine state, `y = (|k> - R|k>) / sqrt 2` the sine one
        let partners = group.project(&irreps[4]).expect("E");
        assert_eq!(partners.len(), 2);
        let (x, y) = (&partners[0], &partners[1]);
        let at =
            |projection: &Projection, state: State| projection.from().position(state).expect("row");
        for (state, expected) in [(0b0001, FRAC_1_SQRT_2), (0b01_0000, -FRAC_1_SQRT_2)] {
            let value = x.transform().get(at(x, state), 0);
            assert!((value - Complex::from(expected)).abs() < 1e-15, "{value:?}");
        }
        for (state, expected) in [(0b0100, -FRAC_1_SQRT_2), (0b0100_0000, FRAC_1_SQRT_2)] {
            let value = y.transform().get(at(y, state), 0);
            assert!(
                (value - Complex::new(0.0, expected)).abs() < 1e-15,
                "{value:?}"
            );
        }
        unitary(&partners, 1e-14);
        // the rotation by `pi / 2` turns `x` into `i y` and `y` into `i x`
        let rotation = Translation::new(&model.space, &sector, &rotation_of(4)).expect("rotation");
        for (source, target, phase) in [
            (x, y, Complex::new(0.0, 1.0)),
            (y, x, Complex::new(0.0, 1.0)),
        ] {
            for column in 0..source.len() {
                let mut turned = vec![Complex::ZERO; sector.len()];
                for row in 0..sector.len() {
                    let (at, amplitude) = rotation.image(row);
                    turned[at] += amplitude * source.transform().get(row, column);
                }
                for row in 0..sector.len() {
                    let expected = phase * target.transform().get(row, column);
                    assert!((turned[row] - expected).abs() < 1e-14, "{turned:?}");
                }
            }
        }
    }

    /// The dimensions of the projections agree with Burnside's formula
    /// on rings of even and odd numbers of sites, and add up to the
    /// dimension of the sector.
    #[test]
    fn dimensions_agree_with_burnside_formula() {
        for sites in [4usize, 5, 6] {
            let model = ring(sites, 1.0, 4.0, 2.0);
            for (up, down) in [(1, 1), (2, 1), (sites / 2, sites / 2)] {
                let sector = Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(down)])
                    .expect("sector");
                let group = PointGroup::new(
                    &model.space,
                    &sector,
                    &rotation_of(sites),
                    &reflection_of(sites),
                )
                .expect("point group");
                let counted = burnside_ring(sites, up, down);
                assert_eq!(counted.len(), group.irreps().len(), "{sites} sites");
                let mut total = 0;
                for (irrep, dimension) in &counted {
                    assert_eq!(
                        group.dimension(irrep).expect("dimension"),
                        *dimension as usize,
                        "{sites} sites, {up} up, {down} down, {irrep:?}"
                    );
                    total += dimension;
                }
                assert_eq!(total, sector.len() as i64, "{sites} sites");
            }
        }
    }

    /// The half-filled 6-site ring: the union of the spectra of the
    /// blocks of the irreducible representations of `D6` is the
    /// spectrum of the unreduced block of 400 states, and the two
    /// partner functions of a two-dimensional representation have the
    /// same spectrum.
    #[test]
    fn point_group_blocks_of_the_half_filled_six_site_ring() {
        let model = ring(6, 1.0, 4.0, 2.0);
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        assert_eq!(sector.len(), 400);
        let group = PointGroup::new(&model.space, &sector, &rotation_of(6), &reflection_of(6))
            .expect("point group");
        let mut projections: Vec<Projection> = Vec::new();
        let mut partners: Vec<(usize, usize)> = Vec::new();
        for irrep in group.irreps() {
            let subspaces = group.project(&irrep).expect("subspaces");
            if let DihedralIrrep::Two { .. } = irrep {
                assert_eq!(subspaces.len(), 2);
                let start = projections.len();
                partners.push((start, start + 1));
            }
            projections.extend(subspaces);
        }
        // `A1`, `A2`, `B1`, `B2`, then the two partner blocks of `E1`
        // and of `E2`
        assert_eq!(
            projections.iter().map(Projection::len).collect::<Vec<_>>(),
            vec![38, 30, 38, 30, 66, 66, 66, 66]
        );
        unitary(&projections, 1e-13);
        let blocks: Vec<BlockBasis> = projections
            .iter()
            .cloned()
            .map(BlockBasis::Projected)
            .collect();
        let whole = spectrum(&model, &[BlockBasis::Fock(sector.clone())]);
        let union = spectrum(&model, &blocks);
        assert!(agree(&whole, &union, 1e-12));
        for (first, second) in partners {
            let one = spectrum(&model, &[blocks[first].clone()]);
            let other = spectrum(&model, &[blocks[second].clone()]);
            assert!(agree(&one, &other, 1e-12));
        }
    }

    /// The `8 l^2` operations of the group of the `l` by `l` square
    /// lattice with periodic boundary conditions as permutations of
    /// the sites `l x + y`: for every translation `(tx, ty)` the eight
    /// point operations of `D4` about the origin, in the order `E`,
    /// `C4`, `C2`, `C4^3`, the reflections at the `x` and `y` axes and
    /// at the two diagonals.
    fn square_group(l: usize) -> Vec<Vec<usize>> {
        let point = |x: isize, y: isize| {
            [
                (x, y),
                (-y, x),
                (-x, -y),
                (y, -x),
                (x, -y),
                (-x, y),
                (y, x),
                (-y, -x),
            ]
        };
        let mut group = Vec::new();
        for tx in 0..l {
            for ty in 0..l {
                for operation in 0..8 {
                    let mut permutation = vec![0; l * l];
                    for x in 0..l {
                        for y in 0..l {
                            let (px, py) = point(x as isize, y as isize)[operation];
                            permutation[l * x + y] = l
                                * (px + tx as isize).rem_euclid(l as isize) as usize
                                + (py + ty as isize).rem_euclid(l as isize) as usize;
                        }
                    }
                    group.push(permutation);
                }
            }
        }
        group
    }

    /// The dimensions of the eight one-dimensional representations of
    /// the space group of the square lattice at the momenta `Gamma`
    /// and `M`, whose little group is the whole `D4`, by Burnside's
    /// formula `(1 / |G|) sum_g chi(g) trace(g)` over the operations of
    /// the group: the character is the one of `D4` times the phase of
    /// the translation.
    fn burnside_square(l: usize, particles: usize) -> Vec<i64> {
        // the characters of `A1`, `A2`, `B1`, `B2` in the order of the
        // point operations
        const CHARACTERS: [[i64; 8]; 4] = [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, -1, 1, -1, 1, 1, -1, -1],
            [1, -1, 1, -1, -1, -1, 1, 1],
        ];
        let group = square_group(l);
        let mut dimensions = Vec::new();
        for momentum in [0, l / 2] {
            for character in &CHARACTERS {
                let mut sum = 0.0;
                for (index, permutation) in group.iter().enumerate() {
                    let (tx, ty) = (index / 8 / l, index / 8 % l);
                    let phase = (TAU * (momentum * (tx + ty)) as f64 / l as f64).cos();
                    sum += character[index % 8] as f64
                        * phase
                        * trace(permutation, particles, particles) as f64;
                }
                let value = sum / group.len() as f64;
                assert!((value - value.round()).abs() < 1e-6);
                dimensions.push(value.round() as i64);
            }
        }
        dimensions
    }

    /// The sector of the ground state of the half-filled 4 by 4 square
    /// lattice: the dimension of its `(Gamma, A1)` sector is the
    /// 1,297,076 of the `jburgy/hubbard` reference, counted here from
    /// the traces of the 128 operations of the space group without any
    /// state. The four one-dimensional sectors of a momentum add up
    /// with its two-dimensional one to the dimension of the momentum.
    #[test]
    fn ground_state_sector_of_the_half_filled_square_lattice() {
        let l = 4;
        let particles = 8;
        // the sector has C(16, 8)^2 states, the trace of the identity
        let group = square_group(l);
        assert_eq!(trace(&group[0], particles, particles), 12_870 * 12_870);
        let dimensions = burnside_square(l, particles);
        // `A1`, `A2`, `B1`, `B2` at `Gamma`, then at `M`
        assert_eq!(dimensions[0], 1_297_076);
        assert_eq!(
            dimensions,
            vec![
                1_297_076, 1_292_680, 1_296_040, 1_293_680, 1_295_832, 1_292_672, 1_294_816,
                1_293_688
            ]
        );
        let phase = |momentum: usize, t: usize| -> f64 {
            (TAU * (momentum * (t / l + t % l)) as f64 / l as f64).cos()
        };
        for (slice, momentum) in [(0, 0), (4, l / 2)] {
            let mut sector = 0.0;
            let mut two = 0.0;
            for t in 0..l * l {
                let identity = trace(&group[8 * t], particles, particles) as f64;
                let rotation = trace(&group[8 * t + 2], particles, particles) as f64;
                sector += phase(momentum, t) * identity / (l * l) as f64;
                // the character of `E` is `2` on `E` and `-2` on `C2`
                two += phase(momentum, t) * (identity - rotation) / 32.0;
            }
            let one: i64 = dimensions[slice..slice + 4].iter().sum();
            assert_eq!(one + two.round() as i64, sector.round() as i64);
        }
    }

    /// A "reflection" that is not of order two, one that does not
    /// invert the rotation, and irreducible representations that do not
    /// belong to the group are rejected.
    #[test]
    fn rejects_invalid_groups_and_irreps() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let sector = Sector::new(&model.space, &[Charge::NUp(1)]).expect("sector");
        // the rotation is not a reflection
        assert!(matches!(
            PointGroup::new(&model.space, &sector, &rotation_of(4), &rotation_of(4)),
            Err(Error::InvalidInput(_))
        ));
        // a reflection of the spin-up modes only does not invert the
        // rotation
        let up_only: Vec<FactorId> = (0..4)
            .flat_map(|i| [2 * ((4 - i) % 4), 2 * i + 1])
            .map(FactorId::new)
            .collect();
        assert!(matches!(
            PointGroup::new(&model.space, &sector, &rotation_of(4), &up_only),
            Err(Error::InvalidInput(_))
        ));
        let group = PointGroup::new(&model.space, &sector, &rotation_of(4), &reflection_of(4))
            .expect("point group");
        for irrep in [
            DihedralIrrep::Two { momentum: 0 },
            DihedralIrrep::Two { momentum: 2 },
            DihedralIrrep::One {
                momentum: 1,
                sign: 1,
            },
        ] {
            assert!(
                matches!(group.project(&irrep), Err(Error::InvalidInput(_))),
                "{irrep:?}"
            );
            assert!(group.dimension(&irrep).is_err());
        }
        // an odd ring has no momentum `pi`
        let five = ring(5, 1.0, 4.0, 2.0);
        let sector = Sector::new(&five.space, &[Charge::NUp(1)]).expect("sector");
        let group = PointGroup::new(&five.space, &sector, &rotation_of(5), &reflection_of(5))
            .expect("point group");
        assert!(matches!(
            group.project(&DihedralIrrep::One {
                momentum: 2,
                sign: 1
            }),
            Err(Error::InvalidInput(_))
        ));
    }
}
