//
// Project : RustED (风荷)
// File    : src/bath/bath_symmetry.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the symmetries of a star bath: the average over a symmetry
//           group and a field that breaks the symmetry
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

/// The largest group handled: the groups of signed permutations on `n`
/// orbitals grow as `2^n n!`.
const MAX_GROUP: usize = 100_000;

/// The generators of the symmetry group of a star bath. The orbitals of
/// the weights are the fermionic modes of the impurity, the spin-up
/// orbital `2 a` before the spin-down orbital `2 a + 1` of every site
/// `a`.
#[derive(Clone, Debug, PartialEq)]
pub enum BathGroupAction {
    /// Spin flip, a rotation by `pi` about `S^x`: the orbital `2 a` taken
    /// to the orbital `2 a + 1`, the orbital `2 a + 1` to `- (2 a)`, the
    /// energies unchanged.
    SpinFlip,

    /// Particle-hole about the chemical potential `mu`, in the
    /// representation of the permutation:
    /// `(eps, W) -> (2 mu - eps, P W^T P^dag)`, the plain particle-hole
    /// for the identity.
    ParticleHole {
        /// The chemical potential, the center of the energies.
        mu: f64,

        /// The orbitals the holes are taken from.
        orbitals: BathPermutation,
    },

    /// The orbitals permuted with signs, the energies unchanged:
    /// `(eps, W) -> (eps, P W P^dag)`.
    Orbitals(BathPermutation),

    /// The group the actions generate.
    Composite(Vec<BathGroupAction>),
}

/// The group generated on the orbitals.
struct Group {
    /// The elements, the identity first.
    elements: Vec<Element>,

    /// The chemical potential of the particle-hole elements.
    mu: Option<f64>,
}

/// A signed permutation of the orbitals: the orbital `i` is taken to
/// `signs[i]` times the orbital `targets[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct BathPermutation {
    /// The image of every orbital.
    pub targets: Vec<usize>,

    /// The sign of every orbital, `1` or `-1`.
    pub signs: Vec<f64>,
}

impl BathPermutation {
    /// The identity on `order` orbitals.
    pub fn identity(order: usize) -> Self {
        Self {
            targets: (0..order).collect(),
            signs: vec![1.0; order],
        }
    }

    /// The matrix `P`, `P[i, targets[i]] = signs[i]`.
    fn matrix(&self) -> Matrix {
        let mut p = Matrix::zeros(self.targets.len());
        for (i, (&target, &sign)) in self.targets.iter().zip(&self.signs).enumerate() {
            p.set(i, target, Complex::from(sign));
        }
        p
    }
}

/// An element of the symmetry group: a signed permutation, with the hole
/// conjugation for the particle-hole elements.
#[derive(Clone, Debug, PartialEq)]
struct Element {
    /// The matrix of the permutation.
    matrix: Matrix,

    /// Whether the element conjugates the holes: the transpose of the
    /// weights and the energies about the chemical potential.
    hole: bool,
}

impl Element {
    /// The element `self` after `next`: the image of a weight under
    /// `next`, then under `self`. The signed permutations being real and
    /// unitary, `Q^T = Q^dag` and `(Q^dag)^T = Q`, the composite of the
    /// two is the product `P Q` whoever of the two conjugates the holes:
    /// `P (Q W^T Q^dag)^T P^dag` and `P (Q^dag)^T W Q^T P^dag` are both
    /// `(P Q) W (P Q)^dag`.
    fn after(&self, next: &Element) -> Element {
        Element {
            matrix: self.matrix.matmul(&next.matrix),
            hole: self.hole ^ next.hole,
        }
    }

    /// The image `P W P^dag` of the weight under the element.
    fn image(&self, weight: &Matrix) -> Matrix {
        self.matrix.matmul(weight).matmul(&self.matrix.adjoint())
    }
}

/// The order of the square weights of the `levels`, once they are
/// usable: at least one level, finite energies and square weights of one
/// order, the weights Hermitian.
fn check(levels: &[(f64, Matrix)]) -> Result<usize, Error> {
    let Some((eps, first)) = levels.first() else {
        return Err(Error::InvalidInput(
            "bath_symmetry: a bath without a level".to_owned(),
        ));
    };
    let order = first.nrows();
    if order == 0 || first.ncols() != order || !eps.is_finite() {
        return Err(Error::InvalidInput(
            "bath_symmetry: finite energies and square weights of one order".to_owned(),
        ));
    }
    let largest = levels
        .iter()
        .flat_map(|(_, weight)| weight.raw().iter().map(|z| z.abs()))
        .fold(0.0f64, |high, value| high.max(value));
    for (eps, weight) in levels {
        if !eps.is_finite() || weight.nrows() != order || weight.ncols() != order {
            return Err(Error::InvalidInput(
                "bath_symmetry: finite energies and square weights of one order".to_owned(),
            ));
        }
        if weight.raw().iter().any(|z| !z.is_finite()) {
            return Err(Error::InvalidInput(
                "bath_symmetry: the elements of a weight are finite".to_owned(),
            ));
        }
        for a in 0..order {
            for b in 0..order {
                if (weight.get(a, b) - weight.get(b, a).conj()).abs() > 1e-12 * (1.0 + largest) {
                    return Err(Error::InvalidInput(
                        "bath_symmetry: the weights are Hermitian".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(order)
}

/// The matrix of a signed permutation on `order` orbitals, once it is
/// one.
fn signed(permutation: &BathPermutation, order: usize, what: &str) -> Result<Matrix, Error> {
    if permutation.targets.len() != order || permutation.signs.len() != order {
        return Err(Error::InvalidInput(format!(
            "bath_symmetry: the {what} is defined on the {order} orbitals, got {} targets and {} signs",
            permutation.targets.len(),
            permutation.signs.len()
        )));
    }
    let mut seen = vec![false; order];
    for (i, (&target, &sign)) in permutation
        .targets
        .iter()
        .zip(&permutation.signs)
        .enumerate()
    {
        if target >= order || seen[target] {
            return Err(Error::InvalidInput(format!(
                "bath_symmetry: the targets of the {what} are a permutation of the orbitals, the orbital {i} repeats {target}"
            )));
        }
        seen[target] = true;
        if !sign.is_finite() || (sign.abs() - 1.0).abs() > 1e-12 {
            return Err(Error::InvalidInput(format!(
                "bath_symmetry: the signs of the {what} are 1 or -1, got {sign}"
            )));
        }
    }
    Ok(permutation.matrix())
}

/// The generators of the `action` on `order` orbitals, with the chemical
/// potential of the particle-hole ones.
fn generators(
    action: &BathGroupAction,
    order: usize,
) -> Result<Vec<(Element, Option<f64>)>, Error> {
    match action {
        BathGroupAction::SpinFlip => {
            if !order.is_multiple_of(2) {
                return Err(Error::InvalidInput(format!(
                    "bath_symmetry: the spin flip pairs the orbitals, an even number is needed, got {order}"
                )));
            }
            let permutation = BathPermutation {
                targets: (0..order).map(|i| i ^ 1).collect(),
                signs: (0..order)
                    .map(|i| if i.is_multiple_of(2) { 1.0 } else { -1.0 })
                    .collect(),
            };
            Ok(vec![(
                Element {
                    matrix: signed(&permutation, order, "spin flip")?,
                    hole: false,
                },
                None,
            )])
        }
        BathGroupAction::ParticleHole { mu, orbitals } => {
            if !mu.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "bath_symmetry: a finite chemical potential, got {mu}"
                )));
            }
            Ok(vec![(
                Element {
                    matrix: signed(orbitals, order, "particle-hole")?,
                    hole: true,
                },
                Some(*mu),
            )])
        }
        BathGroupAction::Orbitals(permutation) => Ok(vec![(
            Element {
                matrix: signed(permutation, order, "permutation")?,
                hole: false,
            },
            None,
        )]),
        BathGroupAction::Composite(actions) => {
            if actions.is_empty() {
                return Err(Error::InvalidInput(
                    "bath_symmetry: a composite of no action".to_owned(),
                ));
            }
            let mut out = Vec::new();
            for action in actions {
                out.extend(generators(action, order)?);
            }
            Ok(out)
        }
    }
}

/// The group the `action` generates on `order` orbitals, by the closure
/// of its generators under the product.
fn group(action: &BathGroupAction, order: usize) -> Result<Group, Error> {
    let generators = generators(action, order)?;
    let mut mu = None;
    for (_, next) in &generators {
        if let Some(next) = next {
            match mu {
                None => mu = Some(*next),
                Some(first) if (first - next).abs() <= 1e-12 * (1.0 + first.abs()) => {}
                Some(first) => {
                    return Err(Error::InvalidInput(format!(
                        "bath_symmetry: one chemical potential for the particle-hole elements, got {first} and {next}"
                    )));
                }
            }
        }
    }
    let mut elements = vec![Element {
        matrix: Matrix::identity(order),
        hole: false,
    }];
    let mut next = 0;
    while next < elements.len() {
        for (generator, _) in &generators {
            let product = elements[next].after(generator);
            if !elements.contains(&product) {
                elements.push(product);
                if elements.len() > MAX_GROUP {
                    return Err(Error::InvalidInput(format!(
                        "bath_symmetry: the group has more than {MAX_GROUP} elements"
                    )));
                }
            }
        }
        next += 1;
    }
    Ok(Group { elements, mu })
}

/// Whether two energies are the same level.
fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()))
}

/// The star bath `levels` averaged over the symmetry group the `action`
/// generates, its whole finite group and not a generator alone: every
/// level is taken to its image under every element, a weight to
/// `P W P^dag`, a particle-hole element to `(2 mu - eps, P W^T P^dag)`,
/// and the images share the level they land on, `1 / |G|` each. A missing
/// particle-hole partner is a level of the output at the weight its
/// partner's image brings. The output is ascending in the energies, with
/// the levels of one energy merged; the weights stay Hermitian and
/// positive semidefinite.
///
/// # Errors
/// Returns `Error::InvalidInput` for a bath without a level, energies or
/// weights that are not finite, weights that are not square of one order
/// or not Hermitian, a permutation that is not a signed permutation of
/// the orbitals, the spin flip on an odd number of orbitals, a chemical
/// potential that is not finite or not unique in a composite, a composite
/// of no action and a group of more than `100000` elements.
pub fn symmetrize_bath(
    levels: &[(f64, Matrix)],
    action: &BathGroupAction,
) -> Result<Vec<(f64, Matrix)>, Error> {
    let order = check(levels)?;
    let group = group(action, order)?;
    let mut out: Vec<(f64, Matrix)> = Vec::new();
    let share = Complex::from(1.0 / group.elements.len() as f64);
    for &(eps, ref weight) in levels {
        for element in &group.elements {
            let (energy, image) = if element.hole {
                let mu = group
                    .mu
                    .expect("a hole element comes with a chemical potential");
                (2.0 * mu - eps, element.image(&weight.transpose()))
            } else {
                (eps, element.image(weight))
            };
            match out.iter_mut().find(|(found, _)| same(*found, energy)) {
                Some((_, found)) => {
                    for i in 0..order {
                        for j in 0..order {
                            found.set(i, j, found.get(i, j) + image.get(i, j) * share);
                        }
                    }
                }
                None => out.push((energy, image.scale(share))),
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

/// The star bath `levels` with the symmetry broken by a field: the
/// coupling weight of every level grows by `amplitude F F^dag`, `F` the
/// field matrix, the energies untouched. The weights stay positive
/// semidefinite and `amplitude = 0` is the identity. What is broken is
/// decided by the field alone: the symmetrization afterwards keeps the
/// symmetric part of the increment.
///
/// # Errors
/// Returns `Error::InvalidInput` for an amplitude that is not finite and
/// non-negative, a field that is not finite, of another number of rows
/// than the weights or without a column, and what `symmetrize_bath` refuses
/// in the levels.
pub fn break_bath_symmetry(
    levels: &[(f64, Matrix)],
    field: &Matrix,
    amplitude: f64,
) -> Result<Vec<(f64, Matrix)>, Error> {
    let order = check(levels)?;
    if !amplitude.is_finite() || amplitude < 0.0 {
        return Err(Error::InvalidInput(format!(
            "break_bath_symmetry: the amplitude must be finite and non-negative, got {amplitude}"
        )));
    }
    if field.nrows() != order || field.ncols() == 0 || field.raw().iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "break_bath_symmetry: a finite field with {order} rows and at least one column, got {} rows and {} columns",
            field.nrows(),
            field.ncols()
        )));
    }
    let extra = field.matmul(&field.adjoint());
    Ok(levels
        .iter()
        .map(|&(eps, ref weight)| {
            let mut broken = weight.clone();
            for i in 0..order {
                for j in 0..order {
                    broken.set(i, j, broken.get(i, j) + extra.get(i, j).scale(amplitude));
                }
            }
            (eps, broken)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::bath::MatrixBath;

    use crate::dense::eigh;

    /// A level of the energy `eps` with the weight of the `entries`, row
    /// after row.
    fn level(eps: f64, order: usize, entries: &[Complex]) -> (f64, Matrix) {
        (eps, Matrix::from_vec(order, order, entries.to_vec()))
    }

    /// The largest distance between two weights, relative to their
    /// largest entry.
    fn apart(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        let largest = a
            .raw()
            .iter()
            .chain(b.raw())
            .map(|z| z.abs())
            .fold(0.0f64, |high, value| high.max(value));
        a.raw()
            .iter()
            .zip(b.raw())
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f64, |high, value| high.max(value))
            / (1.0 + largest)
    }

    /// The largest distance between two star baths, the energies and the
    /// weights.
    fn baths_apart(a: &[(f64, Matrix)], b: &[(f64, Matrix)]) -> f64 {
        assert_eq!(a.len(), b.len(), "{} against {} levels", a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|((x, w), (y, v))| ((x - y).abs() / (1.0 + x.abs())).max(apart(w, v)))
            .fold(0.0f64, |high, value| high.max(value))
    }

    /// `Delta(z)` of the star bath `levels`.
    fn delta(levels: &[(f64, Matrix)], z: Complex) -> Matrix {
        MatrixBath::from_star(levels).expect("a bath").delta(z)
    }

    /// The star bath of one site, the orbitals up and down, three levels
    /// of Hermitian positive weights.
    fn site() -> Vec<(f64, Matrix)> {
        let i = Complex::new(0.0, 1.0);
        vec![
            level(
                -0.7,
                2,
                &[
                    Complex::from(1.0),
                    Complex::from(0.3) + i.scale(0.2),
                    Complex::from(0.3) - i.scale(0.2),
                    Complex::from(0.8),
                ],
            ),
            level(
                0.2,
                2,
                &[
                    Complex::from(0.5),
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from(0.6),
                ],
            ),
            level(
                0.9,
                2,
                &[
                    Complex::from(0.2),
                    -i.scale(0.1),
                    i.scale(0.1),
                    Complex::from(0.4),
                ],
            ),
        ]
    }

    /// The actions of one site: the spin flip, the particle-hole about
    /// `0.1`, the exchange of the orbitals and the spin flip with the
    /// particle-hole.
    fn actions() -> Vec<BathGroupAction> {
        let hole = || BathGroupAction::ParticleHole {
            mu: 0.1,
            orbitals: BathPermutation::identity(2),
        };
        vec![
            BathGroupAction::SpinFlip,
            hole(),
            BathGroupAction::Orbitals(BathPermutation {
                targets: vec![1, 0],
                signs: vec![1.0, 1.0],
            }),
            BathGroupAction::Composite(vec![BathGroupAction::SpinFlip, hole()]),
        ]
    }

    /// Symmetrizing twice is symmetrizing once.
    #[test]
    fn symmetrizing_twice_is_symmetrizing_once() {
        for action in actions() {
            let once = symmetrize_bath(&site(), &action).expect("symmetrize");
            let twice = symmetrize_bath(&once, &action).expect("symmetrize");
            let gap = baths_apart(&once, &twice);
            assert!(gap <= 1e-15, "{action:?}: {gap}");
        }
    }

    /// The symmetrized bath obeys every element of the group: the
    /// weights commute with the permutations, a particle-hole partner is
    /// the conjugated transpose.
    #[test]
    fn the_symmetrized_bath_obeys_the_group() {
        for action in actions() {
            let found = symmetrize_bath(&site(), &action).expect("symmetrize");
            let group = group(&action, 2).expect("group");
            for element in &group.elements {
                for (eps, weight) in &found {
                    if element.hole {
                        let mu = group.mu.expect("the chemical potential");
                        let partner = &found
                            .iter()
                            .find(|(other, _)| same(*other, 2.0 * mu - eps))
                            .expect("the partner level")
                            .1;
                        let gap = apart(partner, &element.image(&weight.transpose()));
                        assert!(gap <= 1e-14, "{action:?}: the partner of {eps}: {gap}");
                    } else {
                        let gap = apart(weight, &element.image(weight));
                        assert!(gap <= 1e-14, "{action:?}: {eps}: {gap}");
                    }
                }
            }
        }
    }

    /// The hybridization after the symmetrization is the average of the
    /// group over the one before: the change has no symmetric part, the
    /// permutations of the group average it to zero.
    #[test]
    fn the_change_of_the_hybridization_is_purely_breaking() {
        let levels = site();
        for action in actions() {
            let found = symmetrize_bath(&levels, &action).expect("symmetrize");
            let group = group(&action, 2).expect("group");
            let count = Complex::from(1.0 / group.elements.len() as f64);
            for z in [
                Complex::new(0.3, 0.7),
                Complex::new(-1.1, 2.0),
                Complex::new(0.1, 0.01),
            ] {
                // the images of the levels under the group
                let mut average = Matrix::zeros(2);
                for element in &group.elements {
                    let mut image = Matrix::zeros(2);
                    for &(eps, ref weight) in &levels {
                        let (energy, weight) = if element.hole {
                            (
                                2.0 * group.mu.expect("the chemical potential") - eps,
                                weight.transpose(),
                            )
                        } else {
                            (eps, weight.clone())
                        };
                        let factor = Complex::ONE / (z - Complex::from(energy));
                        let rotated = element.image(&weight);
                        for a in 0..2 {
                            for b in 0..2 {
                                image.set(a, b, image.get(a, b) + rotated.get(a, b) * factor);
                            }
                        }
                    }
                    for a in 0..2 {
                        for b in 0..2 {
                            average.set(a, b, average.get(a, b) + image.get(a, b) * count);
                        }
                    }
                }
                let after = delta(&found, z);
                let gap = apart(&after, &average);
                assert!(gap <= 1e-12, "{action:?}: {z}: {gap}");
                // the change has no symmetric part: its own group
                // average is zero, the particle-hole elements taken at
                // the mirrored `z`
                let before = delta(&levels, z);
                let mut change = Matrix::zeros(2);
                for a in 0..2 {
                    for b in 0..2 {
                        change.set(a, b, before.get(a, b) - after.get(a, b));
                    }
                }
                let mu = group.mu.unwrap_or(0.0);
                let mirror = Complex::new(2.0 * mu - z.re, -z.im);
                let before = delta(&levels, mirror);
                let after = delta(&found, mirror);
                let mut mirrored = Matrix::zeros(2);
                for a in 0..2 {
                    for b in 0..2 {
                        mirrored.set(a, b, before.get(a, b) - after.get(a, b));
                    }
                }
                let mut erased = Matrix::zeros(2);
                for element in &group.elements {
                    // a particle-hole element takes `d(z)` to
                    // `-P d(2 mu - z)^T P^dag`: the minus sign of the pole
                    let image = if element.hole {
                        element
                            .image(&mirrored.transpose())
                            .scale(Complex::from(-1.0))
                    } else {
                        element.image(&change)
                    };
                    for a in 0..2 {
                        for b in 0..2 {
                            erased.set(a, b, erased.get(a, b) + image.get(a, b));
                        }
                    }
                }
                let erased = erased.scale(count);
                let gap = apart(&erased, &Matrix::zeros(2));
                assert!(gap <= 1e-12, "{action:?}: {z}: the change {gap}");
            }
        }
    }

    /// The whole group is averaged, not a generator alone: a cyclic
    /// permutation of three orbitals, a group of three elements without
    /// an involution, gives the circulant of the cyclic diagonals; two
    /// transpositions generate the six permutations, whose average has one
    /// diagonal and one off-diagonal entry.
    #[test]
    fn the_whole_group_is_averaged() {
        let i = Complex::new(0.0, 1.0);
        let levels = vec![level(
            0.4,
            3,
            &[
                Complex::from(1.0),
                Complex::from(0.2) + i.scale(0.1),
                Complex::from(-0.1),
                Complex::from(0.2) - i.scale(0.1),
                Complex::from(0.7),
                Complex::from(0.05),
                Complex::from(-0.1),
                Complex::from(0.05),
                Complex::from(0.9),
            ],
        )];
        // the circulant of the three cyclic diagonals
        let mut circulant = Matrix::zeros(3);
        for a in 0..3 {
            for b in 0..3 {
                let mut sum = Complex::ZERO;
                for k in 0..3 {
                    sum += levels[0].1.get((a + k) % 3, (b + k) % 3);
                }
                circulant.set(a, b, sum.scale(1.0 / 3.0));
            }
        }
        // the three-cycle: `1`, `c` and `c^2`
        let cycle = BathGroupAction::Orbitals(BathPermutation {
            targets: vec![1, 2, 0],
            signs: vec![1.0; 3],
        });
        let found = symmetrize_bath(&levels, &cycle).expect("symmetrize");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0.4);
        let gap = apart(&found[0].1, &circulant);
        assert!(gap <= 1e-14, "{gap}");
        let rotation = group(&cycle, 3).expect("group").elements[1].clone();
        assert_eq!(group(&cycle, 3).expect("group").elements.len(), 3);
        // the generator alone leaves a weight the cycle does not leave
        // invariant
        let mut half = levels[0].1.clone();
        for a in 0..3 {
            for b in 0..3 {
                let sum = half.get(a, b) + rotation.image(&levels[0].1).get(a, b);
                half.set(a, b, sum.scale(0.5));
            }
        }
        let gap = apart(&rotation.image(&half), &half);
        assert!(gap > 1e-3, "{gap}");
        // two transpositions generate the six permutations
        let swap = |a: usize, b: usize| {
            let mut targets = vec![0, 1, 2];
            targets.swap(a, b);
            BathGroupAction::Orbitals(BathPermutation {
                targets,
                signs: vec![1.0; 3],
            })
        };
        let six = BathGroupAction::Composite(vec![swap(0, 1), swap(1, 2)]);
        assert_eq!(group(&six, 3).expect("group").elements.len(), 6);
        // one diagonal entry, the trace over three, and one off-diagonal
        // entry, the real part of their sum over three
        let (diagonal, off) = (Complex::from(2.6 / 3.0), Complex::from(0.05));
        let mut expected = Matrix::zeros(3);
        for a in 0..3 {
            for b in 0..3 {
                expected.set(a, b, if a == b { diagonal } else { off });
            }
        }
        let found = symmetrize_bath(&levels, &six).expect("symmetrize");
        let gap = apart(&found[0].1, &expected);
        assert!(gap <= 1e-14, "{gap}");
        // the first transposition alone leaves the second one broken
        let alone = symmetrize_bath(&levels, &swap(0, 1)).expect("symmetrize");
        let second = group(&swap(1, 2), 3).expect("group").elements[1].clone();
        let gap = apart(&second.image(&alone[0].1), &alone[0].1);
        assert!(gap > 1e-3, "{gap}");
    }

    /// A missing particle-hole partner is a level of the output at the
    /// weight the image of its partner brings.
    #[test]
    fn a_missing_partner_is_added() {
        let levels = vec![level(-0.4, 1, &[Complex::from(0.6)])];
        let found = symmetrize_bath(
            &levels,
            &BathGroupAction::ParticleHole {
                mu: 0.1,
                orbitals: BathPermutation::identity(1),
            },
        )
        .expect("symmetrize");
        assert_eq!(found.len(), 2);
        assert!((found[0].0 - (-0.4)).abs() <= 1e-15);
        // `2 * 0.1 - (-0.4)`
        assert!((found[1].0 - 0.6).abs() <= 1e-15);
        for (_, weight) in &found {
            assert!((weight.get(0, 0).re - 0.3).abs() <= 1e-15);
        }
    }

    /// A field that breaks the symmetry: after it the bath no longer
    /// commutes with the group, the symmetrization is the group average
    /// of the broken bath, which keeps the symmetric part of the
    /// increment and is not the original bath; the weights stay positive
    /// semidefinite.
    #[test]
    fn a_field_breaks_and_the_average_keeps_the_increment() {
        let original = symmetrize_bath(&site(), &BathGroupAction::SpinFlip).expect("symmetrize");
        // the field on the spin-up orbital
        let field = Matrix::from_vec(2, 1, vec![Complex::ONE, Complex::ZERO]);
        let broken = break_bath_symmetry(&original, &field, 0.3).expect("break");
        assert_eq!(broken.len(), original.len());
        let flip = group(&BathGroupAction::SpinFlip, 2)
            .expect("group")
            .elements[1]
            .clone();
        // no longer invariant under the flip
        for (eps, weight) in &broken {
            let gap = apart(&flip.image(weight), weight);
            assert!(gap > 1e-3, "{eps}: {gap}");
        }
        // the symmetrization is the group average of the broken bath
        let healed = symmetrize_bath(&broken, &BathGroupAction::SpinFlip).expect("symmetrize");
        for ((_, found), (_, weight)) in healed.iter().zip(&broken) {
            let mut expected = Matrix::zeros(2);
            for a in 0..2 {
                for b in 0..2 {
                    let sum = weight.get(a, b) + flip.image(weight).get(a, b);
                    expected.set(a, b, sum.scale(0.5));
                }
            }
            let gap = apart(found, &expected);
            assert!(gap <= 1e-14, "{gap}");
            let gap = apart(&flip.image(found), found);
            assert!(gap <= 1e-14, "{gap}");
        }
        // the symmetric part of the increment stays, `0.15` on every
        // diagonal entry, the original bath is not restored
        for ((_, found), (_, weight)) in healed.iter().zip(&original) {
            let mut expected = weight.clone();
            for a in 0..2 {
                expected.set(a, a, expected.get(a, a) + Complex::from(0.15));
            }
            let gap = apart(found, &expected);
            assert!(gap <= 1e-14, "{gap}");
            let gap = apart(found, weight);
            assert!(gap > 1e-3, "{gap}");
        }
        // the weights stay positive semidefinite, for a complex field of
        // two columns too
        let i = Complex::new(0.0, 1.0);
        let field = Matrix::from_vec(
            2,
            2,
            vec![Complex::ONE, i, i.scale(2.0), Complex::from(0.5)],
        );
        let broken = break_bath_symmetry(&original, &field, 1.7).expect("break");
        for (eps, weight) in &broken {
            let (values, _) = eigh(weight).expect("eigh");
            assert!(values[0] >= -1e-12, "{eps}: {}", values[0]);
        }
    }

    /// No amplitude is the identity, level by level.
    #[test]
    fn no_amplitude_is_the_identity() {
        let levels = site();
        let field = Matrix::from_vec(2, 3, vec![Complex::ONE; 6]);
        assert_eq!(
            break_bath_symmetry(&levels, &field, 0.0).expect("break"),
            levels
        );
    }

    /// The composite of a particle-hole element `Q` with a permutation
    /// `P` is the product `Q P`, whatever the order of the two: the
    /// transpose of the hole conjugation turns `P^dag` into `P` on the
    /// way. A cycle `P` of three orbitals is told apart from its adjoint
    /// by the exchange `Q` of two of them, `Q P` and `Q P^dag` being two
    /// permutations; the element the group closes on is the product.
    #[test]
    fn a_hole_element_composes_with_the_product_of_the_permutations() {
        let exchange = BathPermutation {
            targets: vec![1, 0, 2],
            signs: vec![1.0; 3],
        };
        let cycle = BathPermutation {
            targets: vec![1, 2, 0],
            signs: vec![1.0; 3],
        };
        let (q, p) = (exchange.matrix(), cycle.matrix());
        assert!(apart(&p, &p.adjoint()) > 1e-3, "the cycle is not symmetric");
        assert!(apart(&q.matmul(&p), &q.matmul(&p.adjoint())) > 1e-3);
        let hole = Element {
            matrix: q.clone(),
            hole: true,
        };
        let plain = Element {
            matrix: p.clone(),
            hole: false,
        };
        let composite = hole.after(&plain);
        assert!(composite.hole);
        let gap = apart(&composite.matrix, &q.matmul(&p));
        assert!(gap <= 1e-14, "{gap}");
        // the other way round, the hole conjugation in the second place
        let composite = plain.after(&hole);
        assert!(composite.hole);
        let gap = apart(&composite.matrix, &p.matmul(&q));
        assert!(gap <= 1e-14, "{gap}");
    }

    /// A negative or non-finite amplitude, a field of another shape, a
    /// bath that is not one, a permutation that is not a signed one, the
    /// spin flip on an odd number of orbitals, two chemical potentials in
    /// one composite and a composite of no action are refused.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let levels = site();
        let field = Matrix::from_vec(2, 1, vec![Complex::ONE, Complex::ZERO]);
        for amplitude in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(break_bath_symmetry(&levels, &field, amplitude).is_err());
        }
        assert!(break_bath_symmetry(&levels, &Matrix::identity(3), 0.1).is_err());
        assert!(break_bath_symmetry(&levels, &Matrix::zeros_shape(2, 0), 0.1).is_err());
        // the levels
        assert!(symmetrize_bath(&[], &BathGroupAction::SpinFlip).is_err());
        let mut skewed = levels.clone();
        skewed[0].1.set(0, 1, Complex::ONE);
        assert!(symmetrize_bath(&skewed, &BathGroupAction::SpinFlip).is_err());
        let mut mixed = levels.clone();
        mixed.push((0.5, Matrix::identity(3)));
        assert!(symmetrize_bath(&mixed, &BathGroupAction::SpinFlip).is_err());
        assert!(break_bath_symmetry(&mixed, &field, 0.1).is_err());
        // the permutations
        for bad in [
            BathPermutation {
                targets: vec![0, 0],
                signs: vec![1.0, 1.0],
            },
            BathPermutation {
                targets: vec![0, 1],
                signs: vec![1.0, 2.0],
            },
            BathPermutation {
                targets: vec![0, 1, 2],
                signs: vec![1.0; 3],
            },
            BathPermutation {
                targets: vec![0, 1],
                signs: vec![1.0],
            },
        ] {
            assert!(symmetrize_bath(&levels, &BathGroupAction::Orbitals(bad.clone())).is_err());
            assert!(
                symmetrize_bath(
                    &levels,
                    &BathGroupAction::ParticleHole {
                        mu: 0.0,
                        orbitals: bad,
                    }
                )
                .is_err()
            );
        }
        // the spin flip on an odd number of orbitals
        let odd = vec![level(
            0.3,
            3,
            &[
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::ZERO,
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::ZERO,
                Complex::ONE,
            ],
        )];
        assert!(symmetrize_bath(&odd, &BathGroupAction::SpinFlip).is_err());
        // two chemical potentials
        let hole = |mu: f64| BathGroupAction::ParticleHole {
            mu,
            orbitals: BathPermutation::identity(2),
        };
        assert!(
            symmetrize_bath(
                &levels,
                &BathGroupAction::Composite(vec![hole(0.1), hole(0.2)])
            )
            .is_err()
        );
        assert!(symmetrize_bath(&levels, &BathGroupAction::Composite(Vec::new())).is_err());
        assert!(symmetrize_bath(&levels, &hole(f64::NAN)).is_err());
    }
}
