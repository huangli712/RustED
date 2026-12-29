//
// Project : RustED (风荷)
// File    : src/symmetry/translation_2d.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : two commuting translations of the fermionic modes of a Fock
//           sector, a symmetry of the Hamiltonian, and the projections
//           onto their momenta
//

use fir::complex::Complex;

use fir::combinatorics::lcm;

use crate::blocks::{Orbit2D, OrbitBasis2D, Projection, ProjectionRepr};
use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Sector, Space, State};

use crate::symmetry::translation::shift;

/// The translations of the fermionic modes on a Fock sector along two
/// axes: two permutations of the modes that commute and generate the
/// group `Z_lx x Z_ly`, and the projections of the sector onto the
/// momenta of that group.
pub struct Translation2D {
    /// The sector.
    sector: Sector,

    /// The order of the translation `x`: the number of translations that
    /// give back the identity.
    lx: usize,

    /// The order of the translation `y`.
    ly: usize,

    /// The orbits of the states of the sector, each by its lowest state.
    orbits: Vec<Orbit2D>,

    /// For every state of the sector, the position and the amplitude of
    /// its image under `x`, `x |s> = amplitude |image>`.
    x: Vec<(usize, Complex)>,

    /// The same under `y`.
    y: Vec<(usize, Complex)>,
}

impl Translation2D {
    /// The translations of the `sector` of the `space` that map the
    /// factor `k` onto the factor `x[k]` and onto the factor `y[k]`:
    /// permutations of the fermionic modes, the other factors staying,
    /// neither the identity, commuting as permutations of the modes and
    /// on every state of the sector, fermionic signs included. The orders
    /// of the translations are the orders of the permutations. The sector
    /// must be closed under both.
    ///
    /// The states of an orbit of the period `p` lie in the sector of the
    /// momentum `(kx, ky)` exactly when `e^{-i k . (a, b)}` is the sign
    /// of every `(a, b)` of its stabilizer.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `x` or `y` is not a permutation
    /// of the factors other than the identity that moves fermions only,
    /// when the two do not commute, and when a translation maps a state
    /// of the sector outside of it.
    pub fn new(
        space: &Space,
        sector: &Sector,
        x: &[FactorId],
        y: &[FactorId],
    ) -> Result<Translation2D, Error> {
        sector.check_space(space, "Translation2D::new")?;
        let count = space.n_factors();
        for (name, image) in [("x", x), ("y", y)] {
            if image.len() != count {
                return Err(Error::InvalidInput(format!(
                    "Translation2D::new: {} images for {count} factors in {name}",
                    image.len()
                )));
            }
        }
        // the image of every mode as a slot; only the fermions move
        let permutation = |name: &str, image: &[FactorId]| -> Result<Vec<usize>, Error> {
            let mut target = vec![0; count];
            let mut seen = vec![false; count];
            for (k, &id) in image.iter().enumerate() {
                if id.index() >= count {
                    return Err(Error::InvalidInput(format!(
                        "Translation2D::new: no factor {}, the space holding {count}, in {name}",
                        id.index()
                    )));
                }
                if id.index() != k
                    && !matches!(space.factor(FactorId::new(k)), Factor::Fermion { .. })
                {
                    return Err(Error::InvalidInput(format!(
                        "Translation2D::new: the factor {k} is not a fermion and does not move in \
                         {name}"
                    )));
                }
                target[k] = id.index();
                seen[id.index()] = true;
            }
            if seen.iter().any(|&s| !s) {
                return Err(Error::InvalidInput(format!(
                    "Translation2D::new: the images of {name} are not a permutation of the factors"
                )));
            }
            Ok(target)
        };
        let target_x = permutation("x", x)?;
        let target_y = permutation("y", y)?;
        // the order of a permutation: the least common multiple of the
        // lengths of its cycles
        let order = |target: &[usize]| -> usize {
            let mut order = 1;
            let mut visited = vec![false; count];
            for k in 0..count {
                if visited[k] || target[k] == k {
                    continue;
                }
                let (mut length, mut at) = (0, k);
                loop {
                    visited[at] = true;
                    length += 1;
                    at = target[at];
                    if at == k {
                        break;
                    }
                }
                order = lcm(order, length);
            }
            order
        };
        for (name, target) in [("x", &target_x), ("y", &target_y)] {
            if order(target) == 1 {
                return Err(Error::InvalidInput(format!(
                    "Translation2D::new: the translation {name} is the identity"
                )));
            }
        }
        if (0..count).any(|k| target_x[target_y[k]] != target_y[target_x[k]]) {
            return Err(Error::InvalidInput(
                "Translation2D::new: the translations x and y do not commute as permutations of \
                 the modes"
                    .to_owned(),
            ));
        }
        // the image of every state
        let states = sector.states();
        let images = |name: &str, target: &[usize]| -> Result<Vec<(usize, Complex)>, Error> {
            let mut shifted = Vec::with_capacity(states.len());
            for &state in states {
                let (next, sign) = shift(space, target, state);
                let position = sector.position(next).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Translation2D::new: the image of the state {state} under {name} lies \
                         outside the sector"
                    ))
                })?;
                shifted.push((position, sign));
            }
            Ok(shifted)
        };
        let (x, y) = (images("x", &target_x)?, images("y", &target_y)?);
        // the two translations commute on every state, signs included:
        // `x y |s>` and `y x |s>` are the same state with the same sign
        for (position, &(vy, ay)) in y.iter().enumerate() {
            let (vx, ax) = x[position];
            let ((xy, sxy), (yx, syx)) = (x[vy], y[vx]);
            if xy != yx || sxy * ay != syx * ax {
                return Err(Error::InvalidInput(format!(
                    "Translation2D::new: the translations x and y do not commute on the state {}",
                    sector.state(position)
                )));
            }
        }
        // the orbits, each from its lowest state; `x^a |s>` with its
        // amplitude, then `y^b` of it, the pairs `(a, b)` in their
        // lexicographic order
        let (lx, ly) = (order(&target_x), order(&target_y));
        let mut orbit = vec![usize::MAX; states.len()];
        let mut orbits = Vec::new();
        for first in 0..states.len() {
            if orbit[first] != usize::MAX {
                continue;
            }
            let mut path = Vec::new();
            let mut labels = Vec::new();
            let mut stabilizer = Vec::new();
            let (mut along, mut amplitude) = (first, Complex::ONE);
            for a in 0..lx {
                let (mut at, mut sign) = (along, amplitude);
                for b in 0..ly {
                    if at == first {
                        stabilizer.push((a as u32, b as u32, sign.re));
                    }
                    if orbit[at] == usize::MAX {
                        orbit[at] = orbits.len();
                        path.push((at, sign));
                        labels.push((a as u32, b as u32));
                    }
                    let (next, amp) = y[at];
                    at = next;
                    sign *= amp;
                }
                let (next, amp) = x[along];
                along = next;
                amplitude *= amp;
            }
            orbits.push(Orbit2D {
                path,
                labels,
                stabilizer,
            });
        }
        Ok(Translation2D {
            sector: sector.clone(),
            lx,
            ly,
            orbits,
            x,
            y,
        })
    }

    /// The sector.
    pub fn sector(&self) -> &Sector {
        &self.sector
    }

    /// The order of the translation `x`.
    pub fn order_x(&self) -> usize {
        self.lx
    }

    /// The order of the translation `y`.
    pub fn order_y(&self) -> usize {
        self.ly
    }

    /// The number of orbits of the states of the sector.
    pub fn orbits(&self) -> usize {
        self.orbits.len()
    }

    /// The lowest state of the orbit `a`.
    pub fn representative(&self, a: usize) -> State {
        self.sector.state(self.orbits[a].path[0].0)
    }

    /// The period of the orbit `a`: the number of its states.
    pub fn period(&self, a: usize) -> usize {
        self.orbits[a].path.len()
    }

    /// The stabilizer of the representative of the orbit `a`: the
    /// `(c, d, sign)` with `x^c y^d |s> = sign |s>`, `s` the
    /// representative.
    pub fn stabilizer(&self, a: usize) -> &[(u32, u32, f64)] {
        &self.orbits[a].stabilizer
    }

    /// Whether the orbit `a` lies in the sector of the momentum
    /// `(2 pi kx / lx, 2 pi ky / ly)`, false for a momentum index not
    /// below its order.
    pub fn holds(&self, a: usize, kx: usize, ky: usize) -> bool {
        kx < self.lx
            && ky < self.ly
            && OrbitBasis2D::holds(&self.orbits[a], self.lx, self.ly, kx, ky).unwrap_or(false)
    }

    /// The dimension of the sector of the momentum
    /// `(2 pi kx / lx, 2 pi ky / ly)`, zero for a momentum index not
    /// below its order.
    pub fn dimension(&self, kx: usize, ky: usize) -> usize {
        if kx >= self.lx || ky >= self.ly {
            return 0;
        }
        self.orbits
            .iter()
            .filter(|orbit| OrbitBasis2D::holds(orbit, self.lx, self.ly, kx, ky).unwrap_or(false))
            .count()
    }

    /// The image of the state at the `position` of the sector under `x`,
    /// `x |s> = amplitude |image>`: the position of the image and the
    /// amplitude.
    pub fn image_x(&self, position: usize) -> (usize, Complex) {
        self.x[position]
    }

    /// The image of the state at the `position` of the sector under `y`.
    pub fn image_y(&self, position: usize) -> (usize, Complex) {
        self.y[position]
    }

    /// The projection of the sector onto the momentum
    /// `(kx, ky) = (2 pi kx / lx, 2 pi ky / ly)`: the columns are the
    /// orthonormal states `|k, a> = p^(-1/2) sum_(a,b) e^{-i k . (a,b)}
    /// A_(a,b) |s_(a,b)>` of the orbits whose stabilizer the momentum
    /// holds. The projection holds these orbits, its dense matrix being
    /// generated the first time it is asked for. A momentum without an
    /// orbit gives the empty projection, `is_empty` telling.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a momentum index is not below
    /// the order of its translation, and the errors of `OrbitBasis2D::new`.
    pub fn projection(&self, kx: usize, ky: usize) -> Result<Projection, Error> {
        if kx >= self.lx || ky >= self.ly {
            return Err(Error::InvalidInput(format!(
                "Translation2D::projection: the momentum ({kx}, {ky}) is not below the orders ({}, \
                 {})",
                self.lx, self.ly
            )));
        }
        let orbits: Vec<Orbit2D> = self
            .orbits
            .iter()
            .filter(|orbit| OrbitBasis2D::holds(orbit, self.lx, self.ly, kx, ky).unwrap_or(false))
            .cloned()
            .collect();
        let basis = OrbitBasis2D::new(self.lx, self.ly, kx, ky, orbits, &self.sector)?;
        Ok(Projection::structured(
            self.sector.clone(),
            ProjectionRepr::Orbits2(Box::new(basis)),
        ))
    }

    /// The projection of the sector onto the momentum `(kx, ky)` as a
    /// dense projection: `projection` holding its matrix; none for a
    /// momentum without an orbit, whose projection has no transform.
    ///
    /// # Errors
    /// Returns the errors of `Translation2D::projection`,
    /// `Error::InvalidInput` when the momentum holds no orbit
    /// (`dimension` tells), and `Error::CapacityExceeded` when the dense
    /// transform exceeds the budget of 2 GiB.
    pub fn dense_projection(&self, kx: usize, ky: usize) -> Result<Projection, Error> {
        let projection = self.projection(kx, ky)?;
        if projection.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Translation2D::dense_projection: the momentum ({kx}, {ky}) holds no state"
            )));
        }
        projection.into_dense()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;
    use fir::rng::{Rng, Xorshift64};

    use fir::math::{max_abs_diff, max_abs_diff_real};

    use crate::assembly::Action;
    use crate::blocks::{BlockBasis, Transform};
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Spin};
    use crate::models::{Hopping, Lattice};

    use crate::dense::eigh;
    use crate::models::{hubbard_lattice, hubbard_peierls};
    use crate::testing::{square, translations};

    /// The largest distance of two matrices of the same shape.
    fn distance(a: &DenseMat, b: &DenseMat) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        max_abs_diff(a.as_slice(), b.as_slice())
    }

    /// The matrix of the `action` on its block, column by column.
    fn matrix_of(action: &Action<'_>) -> DenseMat {
        let n = action.dim();
        let mut matrix = DenseMat::zeros_shape(n, n);
        for c in 0..n {
            let mut x = vec![Complex::ZERO; n];
            x[c] = Complex::ONE;
            let column = action.apply(&x).expect("apply");
            for (r, &value) in column.iter().enumerate() {
                matrix.set(r, c, value);
            }
        }
        matrix
    }

    /// The nine momentum blocks of the `(2, 2)` sector of the `3 x 3`
    /// torus carry the whole sector: each holds `144` orbits, the nine
    /// add up to the `1296` states, every block is orthonormal, the union
    /// of their spectra is the spectrum of the sector, and the spectra
    /// at `(kx, ky)` and `(-kx, -ky)` are the same.
    #[test]
    fn the_momentum_blocks_of_the_torus_carry_the_whole_sector() {
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 2, 0.0);
        assert_eq!(sector.len(), 1296);
        let (x, y) = translations(&lattice);
        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        assert_eq!(
            (
                translation.order_x(),
                translation.order_y(),
                translation.orbits()
            ),
            (3, 3, 144)
        );
        let h = model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble");
        let whole = eigh(&h).expect("eigh").0;
        let mut spectra: Vec<Vec<f64>> = Vec::new();
        let mut held = 0;
        for kx in 0..3 {
            for ky in 0..3 {
                let projection = translation.projection(kx, ky).expect("projection");
                assert_eq!(projection.len(), 144);
                assert_eq!(translation.dimension(kx, ky), projection.len());
                held += projection.len();
                let transform = projection.transform();
                let gram = transform.adjoint().matmul(transform);
                assert!(
                    distance(&gram, &DenseMat::identity(144)) < 1e-13,
                    "({kx}, {ky})"
                );
                let basis = BlockBasis::Projected(projection);
                let action = Action::on_block_with_table(
                    &model.space,
                    &model.hamiltonian,
                    &basis,
                    true,
                    false,
                )
                .expect("action");
                assert_eq!((action.dim(), action.states()), (144, 1296));
                spectra.push(eigh(&matrix_of(&action)).expect("eigh").0);
            }
        }
        assert_eq!(held, 1296);
        let mut union: Vec<f64> = spectra.iter().flatten().copied().collect();
        union.sort_by(f64::total_cmp);
        assert_eq!(union.len(), whole.len());
        let largest = max_abs_diff_real(&union, &whole);
        assert!(largest < 1e-12, "{largest:e}");
        for (kx, ky) in [(1, 0), (2, 0), (1, 1), (1, 2), (2, 1)] {
            let opposite = 3 * ((3 - kx) % 3) + (3 - ky) % 3;
            let gap = max_abs_diff_real(&spectra[3 * kx + ky], &spectra[opposite]);
            assert!(gap < 1e-12, "({kx}, {ky}): {gap:e}");
        }
    }

    /// The dimensions of the sixteen momenta of the `(4, 4)` sector of
    /// the `4 x 4` torus, `3,312,400` states, are the numbers the
    /// reference script `ref_orbits2d.py` counts from the traces of the
    /// elements of the group, and the sector has the number of orbits it
    /// counts by Burnside's lemma; the numbers add up to the sector.
    #[test]
    fn the_dimensions_are_those_of_the_reference_count() {
        let lattice = Lattice::square(4, 4, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 4, 0.0);
        assert_eq!(sector.len(), 3_312_400);
        let (x, y) = translations(&lattice);
        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        assert_eq!((translation.order_x(), translation.order_y()), (4, 4));
        let reference = [
            [207_184, 206_976, 207_168, 206_976],
            [206_976, 206_976, 206_976, 206_976],
            [207_168, 206_976, 207_168, 206_976],
            [206_976, 206_976, 206_976, 206_976],
        ];
        for (kx, row) in reference.iter().enumerate() {
            for (ky, &expected) in row.iter().enumerate() {
                assert_eq!(translation.dimension(kx, ky), expected, "({kx}, {ky})");
            }
        }
        assert_eq!(translation.orbits(), 207_184);
        assert_eq!(reference.iter().flatten().sum::<usize>(), sector.len());
        // the orbits a momentum holds are as many
        for (kx, ky) in [(0, 0), (1, 0), (2, 2), (3, 1)] {
            let held = (0..translation.orbits())
                .filter(|&a| translation.holds(a, kx, ky))
                .count();
            assert_eq!(held, reference[kx][ky], "({kx}, {ky})");
        }
        assert_eq!(
            translation.projection(1, 1).expect("projection").len(),
            206_976
        );
    }

    /// On blocks of complex phases the operator acts as its compression
    /// `T^dag O T` by the structured path: the Hubbard Hamiltonian, and
    /// a hopping with the phase `e^{i theta}` on every `+x` bond and
    /// `e^{-i theta}` on every `-x` bond, `theta = 0.4`, whose imaginary
    /// matrix elements tell the conjugate of the diagonal from its
    /// transpose. The matrix is that of the explicit assembly, the
    /// diagonal is its diagonal, and a vector is lifted, acted on and
    /// restricted as the transform does it.
    #[test]
    fn the_structured_block_acts_as_the_compression() {
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let u = vec![4.0; lattice.sites()];
        let model = hubbard_lattice(&lattice, &hopping, &u, 0.5).expect("model");
        let phased = hubbard_peierls(&lattice, &hopping, &u, 0.5, 0, 0.4).expect("phased");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        let (x, y) = translations(&lattice);
        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        let mut rng = Xorshift64::new(2026_1209);
        for (index, expr) in [&model.hamiltonian, &phased.hamiltonian].iter().enumerate() {
            for (kx, ky) in [(1, 2), (2, 2), (0, 0)] {
                let projection = translation.projection(kx, ky).expect("projection");
                let basis = BlockBasis::Projected(projection.clone());
                let n = basis.len();
                let expected = expr
                    .assemble_projected(&model.space, &basis, &basis, 0.0)
                    .expect("compression");
                // the block is of complex phases, or the operator of
                // imaginary matrix elements: the compression is not its
                // own transpose, so that the conjugates are told apart
                let imaginary = (0..n)
                    .map(|a| {
                        (0..n)
                            .map(|b| expected.get(a, b).im.abs())
                            .fold(0.0, f64::max)
                    })
                    .fold(0.0, f64::max);
                if index == 1 || (kx, ky) != (0, 0) {
                    assert!(imaginary > 1e-2, "({kx}, {ky}): {imaginary:e}");
                }
                let action = Action::on_block_with_table(&model.space, expr, &basis, true, false)
                    .expect("action");
                assert!(
                    matches!(
                        action,
                        Action::Compressed {
                            transform: Transform::Orbits2(_, _),
                            ..
                        }
                    ),
                    "{action:?}"
                );
                assert_eq!((action.dim(), action.states()), (n, 1296));
                assert_eq!(action.lifted_bytes(), Some(1296 * 2 * size_of::<Complex>()));
                let found = matrix_of(&action);
                let error = distance(&found, &expected);
                assert!(error < 1e-13, "({kx}, {ky}): {error:e}");
                let diagonal = action.diagonal();
                assert_eq!(diagonal.len(), n);
                for (a, &value) in diagonal.iter().enumerate() {
                    assert!(
                        (value - expected.get(a, a).re).abs() < 1e-13,
                        "the diagonal {a}"
                    );
                }
                // one vector: lifted by the transform, acted on through
                // the dense matrix of the sector, restricted by its
                // adjoint
                let vector: Vec<Complex> = (0..n)
                    .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
                    .collect();
                let transform = projection.transform().clone();
                let dense = expr
                    .assemble(&model.space, &sector, &sector, 0.0)
                    .expect("assemble");
                let lifted = action.lift(&vector).expect("lift");
                for (r, &value) in lifted.iter().enumerate() {
                    let sum: Complex = (0..n).map(|a| transform.get(r, a) * vector[a]).sum();
                    assert!((value - sum).abs() < 1e-13, "the row {r}");
                }
                let image: Vec<Complex> = (0..1296)
                    .map(|r| (0..1296).map(|c| dense.get(r, c) * lifted[c]).sum())
                    .collect();
                let back = action.restrict(&image).expect("restrict");
                let product = action.apply(&vector).expect("apply");
                for a in 0..n {
                    let sum: Complex = (0..1296)
                        .map(|r| transform.get(r, a).conj() * image[r])
                        .sum();
                    assert!((back[a] - sum).abs() < 1e-13, "the column {a}");
                    assert!((product[a] - sum).abs() < 1e-13, "the column {a}");
                }
            }
        }
    }

    /// The sectors of the `2 x 2` torus have the orbits the reference
    /// script `ref_orbits2d.py` counts: `(1, 1)`, sixteen states, four
    /// orbits of the period `4` whose stabilizer is trivial, every
    /// momentum holding all four; `(2, 2)`, thirty-six states, twelve
    /// orbits, six of the period `2`, the momenta holding `12`, `8`, `8`
    /// and `8` of them. The period times the stabilizer is the order of
    /// the group, the labels rise from `(0, 0)`, a representative is the
    /// lowest state of its orbit, and the two translations commute on
    /// every state.
    #[test]
    fn the_orbits_of_the_small_torus_are_as_expected() {
        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (x, y) = translations(&lattice);
        for (n, states, orbits, dimensions, short) in [
            (1, 16, 4, [[4, 4], [4, 4]], 0),
            (2, 36, 12, [[12, 8], [8, 8]], 6),
        ] {
            let (model, sector) = square(&lattice, n, 0.0);
            let translation =
                Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
            assert_eq!(sector.len(), states, "n = {n}");
            assert_eq!(translation.sector(), &sector);
            assert_eq!(
                (
                    translation.order_x(),
                    translation.order_y(),
                    translation.orbits()
                ),
                (2, 2, orbits),
                "n = {n}"
            );
            let mut found = 0;
            for a in 0..orbits {
                let orbit = &translation.orbits[a];
                let period = translation.period(a);
                assert_eq!(period * translation.stabilizer(a).len(), 4, "the orbit {a}");
                assert_eq!(orbit.stabilizer[0], (0, 0, 1.0));
                assert_eq!(orbit.labels[0], (0, 0));
                assert!(
                    orbit.labels.windows(2).all(|pair| pair[0] < pair[1]),
                    "the orbit {a}"
                );
                let representative = translation.representative(a);
                assert_eq!(sector.position(representative), Some(orbit.path[0].0));
                assert_eq!(orbit.path[0].1, Complex::ONE);
                for &(position, amplitude) in &orbit.path {
                    assert!(sector.state(position) >= representative);
                    assert!(amplitude == Complex::ONE || amplitude == -Complex::ONE);
                }
                match period {
                    2 => {
                        found += 1;
                        assert_eq!(orbit.labels.len(), 2);
                        assert_ne!(orbit.labels[1], (0, 0));
                        // the element of the stabilizer is neither the
                        // identity nor of another sign than `+-1`
                        assert_ne!(orbit.stabilizer[1], (0, 0, 1.0));
                        assert!(orbit.stabilizer[1].2 == 1.0 || orbit.stabilizer[1].2 == -1.0);
                    }
                    4 => {
                        assert_eq!(orbit.stabilizer, vec![(0, 0, 1.0)]);
                        assert_eq!(orbit.labels, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
                    }
                    _ => panic!("the period {period}"),
                }
            }
            assert_eq!(found, short, "n = {n}");
            for (kx, ky) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                assert_eq!(translation.dimension(kx, ky), dimensions[kx][ky], "n = {n}");
                let held = (0..orbits)
                    .filter(|&a| translation.holds(a, kx, ky))
                    .count();
                assert_eq!(held, dimensions[kx][ky], "n = {n}, ({kx}, {ky})");
            }
            // two translations give back the state, the signs multiplied,
            // and the two translations commute in that sense
            for position in 0..sector.len() {
                let (first, ax) = translation.image_x(position);
                let (back, bx) = translation.image_x(first);
                assert_eq!((back, ax * bx), (position, Complex::ONE));
                let (second, ay) = translation.image_y(position);
                let (back, by) = translation.image_y(second);
                assert_eq!((back, ay * by), (position, Complex::ONE));
                let ((xy, sxy), (yx, syx)) =
                    (translation.image_x(second), translation.image_y(first));
                assert_eq!((xy, sxy * ay), (yx, syx * ax), "the state {position}");
            }
            if n == 1 {
                let projection = translation.projection(0, 0).expect("projection");
                assert!(
                    format!("{projection:?}")
                        .contains("orbits: 4 held at the momentum (0, 0) of the orders (2, 2)")
                );
            }
        }
    }

    /// What cannot serve is refused: a translation that moves a spin or
    /// is not a permutation of the factors or names a factor outside the
    /// space or is the identity, two translations that do not commute, and
    /// a momentum beyond the orders.
    #[test]
    fn what_cannot_serve_is_refused() {
        let refused = |found: Result<Translation2D, Error>, fragment: &str| match found {
            Err(Error::InvalidInput(message)) => {
                message.starts_with("Translation2D::new:") && message.contains(fragment)
            }
            _ => false,
        };
        // four fermionic modes and a spin
        let fermion = |site: usize, spin: Spin| Factor::Fermion {
            site,
            orbital: 0,
            spin,
        };
        let factors = vec![
            fermion(0, Spin::Up),
            fermion(0, Spin::Down),
            fermion(1, Spin::Up),
            fermion(1, Spin::Down),
            Factor::Spin { site: 0, s2: 1 },
        ];
        let space = Space::new(factors).expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let identity: Vec<FactorId> = (0..5).map(FactorId::new).collect();
        let moving: Vec<FactorId> = [4, 1, 2, 3, 0].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2D::new(&space, &sector, &identity, &moving),
            "the factor 4 is not a fermion and does not move in y"
        ));
        assert!(refused(
            Translation2D::new(&space, &sector, &moving, &identity),
            "the factor 4 is not a fermion and does not move in x"
        ));
        let twice: Vec<FactorId> = [0, 0, 2, 3, 4].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2D::new(&space, &sector, &twice, &moving),
            "the images of x are not a permutation of the factors"
        ));
        assert!(refused(
            Translation2D::new(&space, &sector, &identity[..4], &moving),
            "4 images for 5 factors in x"
        ));
        // an image outside the space
        let outside: Vec<FactorId> = [0, 1, 2, 3, 7].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2D::new(&space, &sector, &outside, &identity),
            "no factor 7, the space holding 5, in x"
        ));
        assert!(refused(
            Translation2D::new(&space, &sector, &identity, &outside),
            "no factor 7, the space holding 5, in y"
        ));

        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 1, 0.0);
        let (x, y) = translations(&lattice);
        let identity: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        assert!(refused(
            Translation2D::new(&model.space, &sector, &identity, &y),
            "the translation x is the identity"
        ));
        assert!(refused(
            Translation2D::new(&model.space, &sector, &x, &identity),
            "the translation y is the identity"
        ));
        // the translation along `x` and the transposition of the up spins
        // of the first two sites, the modes `0` and `2`
        let transposition: Vec<FactorId> = [2, 1, 0, 3, 4, 5, 6, 7].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2D::new(&model.space, &sector, &x, &transposition),
            "do not commute as permutations of the modes"
        ));

        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        for (kx, ky) in [(2, 0), (0, 2), (3, 1)] {
            assert!(
                matches!(
                    translation.projection(kx, ky),
                    Err(Error::InvalidInput(ref message))
                        if message.starts_with("Translation2D::projection:")
                ),
                "({kx}, {ky})"
            );
            assert_eq!(translation.dimension(kx, ky), 0);
            assert!(!translation.holds(0, kx, ky));
        }
    }

    /// A momentum without an orbit gives the empty projection, held
    /// without data: `is_empty` tells, no state is held and no dense form
    /// is built, `dense_projection` being refused naming the momentum;
    /// the vacuum of the `2 x 2` torus holds its one state at `(0, 0)`
    /// and nothing at the other three momenta.
    #[test]
    fn a_momentum_without_an_orbit_gives_the_empty_projection() {
        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, _) = square(&lattice, 1, 0.0);
        let sector = Sector::new(&model.space, &[Charge::NFermion(0)]).expect("the vacuum");
        assert_eq!(sector.len(), 1);
        let (x, y) = translations(&lattice);
        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        assert!(!translation.projection(0, 0).expect("(0, 0)").is_empty());
        for (kx, ky) in [(1, 0), (0, 1), (1, 1)] {
            let projection = translation.projection(kx, ky).expect("projection");
            assert!(matches!(projection.kind, ProjectionRepr::Empty));
            assert!(projection.is_empty());
            assert_eq!(projection.len(), translation.dimension(kx, ky));
            assert_eq!(projection.from(), &sector);
            assert!(projection.held_states().is_empty());
            let err = translation
                .dense_projection(kx, ky)
                .expect_err("no dense form");
            assert_eq!(
                err,
                Error::InvalidInput(format!(
                    "Translation2D::dense_projection: the momentum ({kx}, {ky}) holds no state"
                ))
            );
        }
    }
}
