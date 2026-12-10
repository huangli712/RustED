//
// Project : RustED (风荷)
// File    : src/symmetry/time_reversal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the time reversal of a Fock sector closed under it, the
//           check of an operator against it and the Kramers partners of
//           eigenvectors
//

use crate::basis::{BlockBasis, Factor, FactorId, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::spectrum::{BlockSpectrum, Diagonalized};

/// The time reversal `T = U K` of the states of a sector, `K` the complex
/// conjugation: on the fermions
/// `T c^dag_{j up} T^{-1} = c^dag_{j down}`,
/// `T c^dag_{j down} T^{-1} = - c^dag_{j up}` and `T |0> = |0>`, on a
/// spin factor of a half-integer spin `T |S, m> = (-1)^{S - m} |S, -m>`,
/// on a bosonic mode the identity. On a Fock state `|s>` of occupied
/// modes in their ascending order every occupied mode is replaced by its
/// image, every occupied down mode carrying a `-1`, and the modes are
/// brought back into their ascending order: the sign of that permutation
/// times the powers of `-1` is the amplitude, `T |s> = c |s'>` with `c`
/// exactly `+1` or `-1`.
///
/// `T^2` is `(-1)^{N_f} prod_j (-1)^{2 S_j}`, a constant on a sector
/// closed under `T`.
pub struct TimeReversal {
    /// The space.
    space: Space,

    /// The sector, closed under `T`.
    sector: Sector,

    /// For every state of the sector, the position of its image.
    image: Vec<usize>,

    /// For every state of the sector, the amplitude of its image.
    coefficient: Vec<Complex>,

    /// The eigenvalue of `T^2` on the sector, `+1` or `-1`.
    square: f64,
}

impl TimeReversal {
    /// The time reversal of the `sector` of the `space`: `pairs` names
    /// the modes `(up, down)` the reversal exchanges, every fermionic
    /// mode exactly once; `spins` names the spin factors, every one of a
    /// half-integer spin. The sector must be closed under the reversal,
    /// as a sector of a fixed total number of fermions or of equal
    /// numbers of spin up and spin down is, and `T^2` must be a constant
    /// on it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a pair or a spin names a
    /// factor that is not of the space or not of its kind, a mode lies in
    /// two pairs or in none, a spin is named twice or in none or is of
    /// an integer spin, the image of a state of the sector lies outside
    /// of it, or `T^2` is not a constant on the sector.
    pub fn new(
        space: &Space,
        sector: &Sector,
        pairs: &[(FactorId, FactorId)],
        spins: &[FactorId],
    ) -> Result<TimeReversal, Error> {
        let count = space.n_factors();
        // the image of every fermionic mode: the mode it becomes and the
        // power of `-1` it carries, `+1` from up to down, `-1` from down
        // to up; no other factor has one
        let mut image: Vec<Option<(usize, i32)>> = vec![None; count];
        for (p, &(up, down)) in pairs.iter().enumerate() {
            for (name, id) in [("up", up), ("down", down)] {
                if id.index() >= count || !matches!(space.factor(id), Factor::Fermion { .. }) {
                    return Err(Error::InvalidInput(format!(
                        "TimeReversal::new: the {name} mode of the pair {p} is not a fermionic \
                         mode of the space"
                    )));
                }
                if image[id.index()].is_some() {
                    return Err(Error::InvalidInput(format!(
                        "TimeReversal::new: the mode {} lies in two pairs",
                        id.index()
                    )));
                }
            }
            if up == down {
                return Err(Error::InvalidInput(format!(
                    "TimeReversal::new: the pair {p} names the mode {} twice",
                    up.index()
                )));
            }
            image[up.index()] = Some((down.index(), 1));
            image[down.index()] = Some((up.index(), -1));
        }
        for (k, slot) in image.iter().enumerate() {
            if slot.is_none() && matches!(space.factor(FactorId::new(k)), Factor::Fermion { .. }) {
                return Err(Error::InvalidInput(format!(
                    "TimeReversal::new: the mode {k} lies in no pair"
                )));
            }
        }
        // every spin factor is named once, and is of a half-integer spin
        let mut named = vec![false; count];
        for &id in spins {
            if id.index() >= count {
                return Err(Error::InvalidInput(format!(
                    "TimeReversal::new: the spin {} is not a factor of the space",
                    id.index()
                )));
            }
            match space.factor(id) {
                Factor::Spin { s2, .. } if s2 % 2 == 1 => {}
                Factor::Spin { s2, .. } => {
                    return Err(Error::InvalidInput(format!(
                        "TimeReversal::new: the spin {} of twice the spin {s2} is not of a \
                         half-integer spin",
                        id.index()
                    )));
                }
                _ => {
                    return Err(Error::InvalidInput(format!(
                        "TimeReversal::new: the factor {} of the spins is not a spin",
                        id.index()
                    )));
                }
            }
            if named[id.index()] {
                return Err(Error::InvalidInput(format!(
                    "TimeReversal::new: the spin {} is named twice",
                    id.index()
                )));
            }
            named[id.index()] = true;
        }
        for (k, &is_named) in named.iter().enumerate() {
            if !is_named && matches!(space.factor(FactorId::new(k)), Factor::Spin { .. }) {
                return Err(Error::InvalidInput(format!(
                    "TimeReversal::new: the spin {k} is named by no list"
                )));
            }
        }
        // the image of every state
        let mut images = Vec::with_capacity(sector.len());
        let mut coefficients = Vec::with_capacity(sector.len());
        for &state in sector.states() {
            // the image of every occupied mode, in the order of the
            // modes, and the power of `-1` met so far
            let mut moved: Vec<usize> = Vec::new();
            let mut sign = 1;
            let mut next: State = 0;
            for (k, slot) in image.iter().copied().enumerate() {
                let id = FactorId::new(k);
                let field = (state >> space.bit_offset(id)) & ((1 << space.bit_width(id)) - 1);
                let value = field as usize;
                match slot {
                    Some((mode, power)) => {
                        if value == 1 {
                            moved.push(mode);
                            sign *= power;
                        }
                    }
                    None => match space.factor(id) {
                        Factor::Spin { s2, .. } => {
                            // the level `v` is the projection `v - s2 / 2`:
                            // `T |S, m> = (-1)^{S - m} |S, -m>` takes it to
                            // `s2 - v` with the sign `(-1)^(s2 - v)`
                            let s2 = *s2;
                            if (s2 - value) % 2 == 1 {
                                sign = -sign;
                            }
                            next |= ((s2 - value) as State) << space.bit_offset(id);
                        }
                        _ => next |= field,
                    },
                }
            }
            // the modes back into their ascending order
            for (index, &mode) in moved.iter().enumerate() {
                let inversions = moved[..index].iter().filter(|&&seen| seen > mode).count();
                if inversions % 2 == 1 {
                    sign = -sign;
                }
                let id = FactorId::new(mode);
                next |= 1 << space.bit_offset(id);
            }
            let position = sector.position(next).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "TimeReversal::new: the image of the state {state} under the time reversal \
                     lies outside the sector"
                ))
            })?;
            images.push(position);
            coefficients.push(Complex::from(f64::from(sign)));
        }
        // `T^2` is a constant: the amplitude of a state times that of its
        // image
        let square = match (coefficients.first(), images.first()) {
            (Some(&coefficient), Some(&image)) => coefficient * coefficients[image],
            _ => Complex::ONE,
        };
        if coefficients
            .iter()
            .zip(&images)
            .any(|(&coefficient, &image)| coefficient * coefficients[image] != square)
        {
            return Err(Error::InvalidInput(
                "TimeReversal::new: the square of the time reversal is not a constant on the sector"
                    .to_owned(),
            ));
        }
        Ok(TimeReversal {
            space: space.clone(),
            sector: sector.clone(),
            image: images,
            coefficient: coefficients,
            square: square.re,
        })
    }

    /// The vector `T v` of the sector: the conjugate of every component
    /// carried to the image of its state with the amplitude of the
    /// reversal.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `v` has not one component per
    /// state of the sector.
    pub fn apply(&self, v: &[Complex]) -> Result<Vec<Complex>, Error> {
        if v.len() != self.sector.len() {
            return Err(Error::InvalidInput(format!(
                "TimeReversal::apply: the vector has {} components, the sector has {} states",
                v.len(),
                self.sector.len()
            )));
        }
        let mut turned = vec![Complex::ZERO; v.len()];
        for ((&image, &coefficient), &value) in self.image.iter().zip(&self.coefficient).zip(v) {
            turned[image] = coefficient * value.conj();
        }
        Ok(turned)
    }

    /// The eigenvalue of `T^2` on the sector, `+1` or `-1`.
    pub fn squares_to(&self) -> f64 {
        self.square
    }

    /// The largest deviation of `T H T^{-1} = H` on the sector, in
    /// absolute value: for every unit vector `e_i` of the sector the
    /// components of `T (H e_i)` and `H (T e_i)` are compared, the two
    /// sides of `T H = H T`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the `space` is not that of the
    /// reversal, the errors of `Action::on_block` for the operator on
    /// the sector, and `Error::InvalidInput` when the largest deviation
    /// is above the `tolerance`.
    pub fn check(&self, space: &Space, h: &Expr, tolerance: f64) -> Result<f64, Error> {
        if *space != self.space {
            return Err(Error::InvalidInput(
                "TimeReversal::check: the space is not that of the time reversal".to_owned(),
            ));
        }
        let basis = BlockBasis::Fock(self.sector.clone());
        let action = Action::on_block(space, h, &basis, true)?;
        let mut unit = vec![Complex::ZERO; self.sector.len()];
        let mut largest = 0.0f64;
        for (i, (&image, &coefficient)) in self.image.iter().zip(&self.coefficient).enumerate() {
            // `H e_i` and its image under the reversal
            unit[i] = Complex::ONE;
            let turned = self.apply(&action.apply(&unit)?)?;
            unit[i] = Complex::ZERO;
            // `T e_i` is `coefficient e_image`: `H (T e_i)`
            unit[image] = Complex::ONE;
            let acted = action.apply(&unit)?;
            unit[image] = Complex::ZERO;
            for (r, &value) in turned.iter().enumerate() {
                largest = largest.max((value - coefficient * acted[r]).abs());
            }
        }
        if largest > tolerance {
            return Err(Error::InvalidInput(format!(
                "TimeReversal::check: the operator is not invariant under the time reversal on the \
                 sector, the largest deviation {largest:e} is above the tolerance {tolerance:e}"
            )));
        }
        Ok(largest)
    }
}

/// The Kramers partners of the eigenvectors of a block: `T v` for every
/// eigenvector `v`, in the order of the eigenvalues.
#[derive(Clone, Debug, PartialEq)]
pub struct Kramers {
    /// The partners, one per eigenvector of the block, each a unit vector
    /// of the eigenvalue of its eigenvector and orthogonal to it when
    /// `T^2` is `-1`.
    pub partners: Vec<Vec<Complex>>,
}

/// The Kramers partners `T v` of the eigenvectors of the Fock block
/// `block` of `diagonalized`, the sector of the block being that of the
/// time reversal `tr`: every partner is checked to be a unit vector of
/// the eigenvalue of its eigenvector, `(H - E) T v` small, and
/// orthogonal to its eigenvector when `T^2` is `-1`.
///
/// # Errors
/// Returns `Error::InvalidInput` when there is no such block, the block
/// is not a Fock block or not on the sector of the reversal, the `space`
/// is not that of the reversal, a vector meets its partner or is no
/// eigenvector of its eigenvalue; the errors of `Action::on_block` and of
/// `TimeReversal::apply` otherwise.
pub fn kramers_partners(
    space: &Space,
    h: &Expr,
    diagonalized: &Diagonalized,
    block: usize,
    tr: &TimeReversal,
    tolerance: f64,
) -> Result<Kramers, Error> {
    let BlockSpectrum {
        basis,
        evals,
        evecs,
    } = diagonalized.blocks.get(block).ok_or_else(|| {
        Error::InvalidInput(format!(
            "kramers_partners: there is no block {block} among the {} diagonalized",
            diagonalized.blocks.len()
        ))
    })?;
    let BlockBasis::Fock(sector) = basis else {
        return Err(Error::InvalidInput(format!(
            "kramers_partners: the block {block} is not a Fock block"
        )));
    };
    if *sector != tr.sector {
        return Err(Error::InvalidInput(format!(
            "kramers_partners: the sector of the block {block} is not that of the time reversal"
        )));
    }
    if *space != tr.space {
        return Err(Error::InvalidInput(
            "kramers_partners: the space is not that of the time reversal".to_owned(),
        ));
    }
    let basis = BlockBasis::Fock(tr.sector.clone());
    let action = Action::on_block(space, h, &basis, true)?;
    let mut partners = Vec::with_capacity(evals.len());
    for (c, &energy) in evals.iter().enumerate() {
        // the eigenvector: the column `c`
        let vector: Vec<Complex> = evecs.raw()[c..]
            .iter()
            .step_by(evecs.ncols())
            .copied()
            .collect();
        let partner = tr.apply(&vector)?;
        // `<v | T v>`, zero when `T^2` is `-1`
        let overlap: Complex = vector
            .iter()
            .zip(&partner)
            .map(|(a, b)| a.conj() * *b)
            .sum();
        let meeting = overlap.abs();
        if tr.square < 0.0 && meeting > tolerance {
            return Err(Error::InvalidInput(format!(
                "kramers_partners: the eigenvector {c} of the eigenvalue {energy} meets its \
                 Kramers partner, the overlap {meeting:e} being above the tolerance {tolerance:e}"
            )));
        }
        // `<T v | T v>`
        let norm: Complex = partner.iter().map(|w| w.conj() * *w).sum();
        if (norm - Complex::ONE).abs() > 1e-12 {
            return Err(Error::InvalidInput(format!(
                "kramers_partners: the Kramers partner of the eigenvector {c} is not a unit \
                 vector, its squared norm being {norm}"
            )));
        }
        // `H T v` against `E T v`
        let image = action.apply(&partner)?;
        let residual = image
            .iter()
            .zip(&partner)
            .map(|(acted, w)| (*acted - Complex::from(energy) * *w).abs())
            .fold(0.0, f64::max);
        if residual > tolerance * (1.0 + energy.abs()) {
            return Err(Error::InvalidInput(format!(
                "kramers_partners: the Kramers partner of the eigenvector {c} is no vector of the \
                 eigenvalue {energy}, the residual {residual:e} being above the tolerance {:.3e}",
                tolerance * (1.0 + energy.abs())
            )));
        }
        partners.push(partner);
    }
    Ok(Kramers { partners })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Projection};
    use crate::linalg::Matrix;
    use crate::models::{Exchange, Hopping, Lattice, Model};
    use crate::ops::{Elem, Term};
    use crate::spectrum::DiagOpts;
    use crate::testing::Rng;

    use crate::models::{heisenberg_lattice, hubbard_lattice};
    use crate::spectrum::diagonalize;

    /// The pairs `(up, down)` of the `sites` sites of a lattice model,
    /// the spin `s` of the site `i` being the mode `2 i + s`.
    fn pairs(sites: usize) -> Vec<(FactorId, FactorId)> {
        (0..sites)
            .map(|site| (FactorId::new(2 * site), FactorId::new(2 * site + 1)))
            .collect()
    }

    /// The Hubbard ring of `sites` sites: the hopping `1` through the
    /// `flux` in units of `2 pi`, and `U = 4` on every site.
    fn ring(sites: usize, flux: f64) -> Model {
        let chain = Lattice::chain(sites, true).expect("chain");
        let hopping = Hopping { t: vec![1.0], flux };
        hubbard_lattice(&chain, &hopping, &vec![4.0; sites], 0.0).expect("model")
    }

    /// The sector of the `charges` of the space of the `model`.
    fn sector(model: &Model, charges: &[Charge]) -> Sector {
        Sector::new(&model.space, charges).expect("sector")
    }

    /// The time reversal of the `sector` of the fermions of a lattice
    /// model, every site one pair.
    fn reversal(model: &Model, sector: &Sector) -> TimeReversal {
        let pairs = pairs(model.space.n_factors() / 2);
        TimeReversal::new(&model.space, sector, &pairs, &[]).expect("time reversal")
    }

    /// Whether `found` is refused with an `InvalidInput` of the time
    /// reversal: the message starts with `start` and carries `fragment`.
    fn refused<T>(found: Result<T, Error>, start: &str, fragment: &str) -> bool {
        match found {
            Err(Error::InvalidInput(message)) => {
                message.starts_with(start) && message.contains(fragment)
            }
            _ => false,
        }
    }

    /// The hopping `lambda (c^dag_{i up} c_{j down} - c^dag_{i down}
    /// c_{j up}) + h.c.` on every bond of the first shell of the
    /// `lattice`, once: on the bond from the site `i` to the site `j` the
    /// amplitude `lambda` with `i` the site of the smaller index, and
    /// `-conj(lambda)` the other way, since
    /// `c^dag_{j up} c_{i down} - c^dag_{j down} c_{i up}` is the
    /// adjoint of the operator on `(i, j)` with the sign `-1`.
    fn spin_orbit(lattice: &Lattice, lam: Complex) -> Expr {
        let at = |site: usize, spin: usize| FactorId::new(2 * site + spin);
        let mut terms = Vec::new();
        for bond in lattice.neighbours(0).expect("bonds") {
            let (i, j) = (bond.from, bond.to);
            for (a, b, amplitude) in [(i, j, lam), (j, i, -lam.conj())] {
                terms.push(Term::new(
                    amplitude,
                    vec![Elem::Create(at(a, 0)), Elem::Annihilate(at(b, 1))],
                ));
                terms.push(Term::new(
                    -amplitude,
                    vec![Elem::Create(at(a, 1)), Elem::Annihilate(at(b, 0))],
                ));
            }
        }
        Expr::from_terms(terms)
    }

    /// The column `c` of the `matrix`.
    fn column(matrix: &Matrix, c: usize) -> Vec<Complex> {
        matrix.raw()[c..]
            .iter()
            .step_by(matrix.ncols())
            .copied()
            .collect()
    }

    /// Two vectors of the `n` states, of random components in `-1/2 ..
    /// 1/2`.
    fn random(n: usize, seed: u64) -> (Vec<Complex>, Vec<Complex>) {
        let mut rng = Rng(seed);
        let pick = |rng: &mut Rng| -> Vec<Complex> {
            (0..n)
                .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
                .collect()
        };
        let first = pick(&mut rng);
        (first, pick(&mut rng))
    }

    /// The square of the time reversal: `-1` on the sectors of one
    /// fermion and of three spins `1/2`, `+1` on the sectors of two
    /// fermions and of `(1, 1)` of the Hubbard ring of four sites. The
    /// reversal applied twice gives the square, it is antiunitary and
    /// carries a unit vector onto one. A sector of unequal numbers of
    /// spin up and spin down is not closed and is refused, as are the
    /// lists of pairs and of spins that do not name the modes and the
    /// spins once.
    #[test]
    fn the_square_of_the_time_reversal() {
        let model = ring(4, 0.0);
        for (charges, states, square) in [
            (vec![Charge::NFermion(1)], 8, -1.0),
            (vec![Charge::NFermion(2)], 28, 1.0),
            (vec![Charge::NUp(1), Charge::NDown(1)], 16, 1.0),
        ] {
            let sector = sector(&model, &charges);
            assert_eq!(sector.len(), states);
            let tr = reversal(&model, &sector);
            assert_eq!(tr.squares_to(), square);
            // twice: the square
            let (v, w) = random(states, 2026_1209 + states as u64);
            let twice = tr.apply(&tr.apply(&v).expect("T v")).expect("T T v");
            for r in 0..states {
                let expected = Complex::from(square) * v[r];
                assert!((twice[r] - expected).abs() < 1e-14, "the row {r}");
            }
            // antiunitary: `<T v | T w>` is the conjugate of `<v | w>`
            let (tv, tw) = (tr.apply(&v).expect("T v"), tr.apply(&w).expect("T w"));
            let left: Complex = tv.iter().zip(&tw).map(|(a, b)| a.conj() * *b).sum();
            let right: Complex = v.iter().zip(&w).map(|(a, b)| a.conj() * *b).sum();
            assert!((left - right.conj()).abs() < 1e-14);
            // a unit vector is carried onto one
            for i in 0..states {
                let mut unit = vec![Complex::ZERO; states];
                unit[i] = Complex::ONE;
                let carried = tr.apply(&unit).expect("T e");
                let nonzero: Vec<usize> = (0..states)
                    .filter(|&r| carried[r] != Complex::ZERO)
                    .collect();
                assert_eq!(nonzero.len(), 1, "the unit vector {i}");
                let value = carried[nonzero[0]];
                assert_eq!(value * value.conj(), Complex::ONE);
            }
        }
        // the sector `(1, 0)` is not closed
        let unequal = sector(&model, &[Charge::NUp(1), Charge::NDown(0)]);
        assert!(refused(
            TimeReversal::new(&model.space, &unequal, &pairs(4), &[]),
            "TimeReversal::new:",
            "lies outside the sector"
        ));

        // three spins `1/2`: `-1`, two: `+1`
        let chain = |sites: usize| -> Space {
            Space::new(
                (0..sites)
                    .map(|site| Factor::Spin { site, s2: 1 })
                    .collect(),
            )
            .expect("space")
        };
        for (sites, square) in [(3, -1.0), (2, 1.0)] {
            let space = chain(sites);
            let whole = Sector::new(&space, &[]).expect("sector");
            let spins: Vec<FactorId> = (0..sites).map(FactorId::new).collect();
            let tr = TimeReversal::new(&space, &whole, &[], &spins).expect("time reversal");
            assert_eq!(tr.squares_to(), square);
            // all up is the last state, all down the first:
            // `T |up up up> = |down down down>`,
            // `T |down down down> = - |up up up>` for three spins
            let last = whole.len() - 1;
            let mut unit = vec![Complex::ZERO; whole.len()];
            unit[last] = Complex::ONE;
            let carried = tr.apply(&unit).expect("T e");
            assert_eq!(carried[0], Complex::ONE);
            assert_eq!(
                carried[1..].iter().filter(|z| **z != Complex::ZERO).count(),
                0
            );
            let mut unit = vec![Complex::ZERO; whole.len()];
            unit[0] = Complex::ONE;
            let carried = tr.apply(&unit).expect("T e");
            assert_eq!(carried[last], Complex::from(square));
        }

        // what does not name the modes and the spins once
        let model = ring(2, 0.0);
        let whole = sector(&model, &[]);
        let new = |pairs: &[(FactorId, FactorId)], spins: &[FactorId]| {
            TimeReversal::new(&model.space, &whole, pairs, spins)
        };
        let four = pairs(2);
        assert!(refused(
            new(&four[..1], &[]),
            "TimeReversal::new:",
            "the mode 2 lies in no pair"
        ));
        let twice = [
            (FactorId::new(0), FactorId::new(1)),
            (FactorId::new(0), FactorId::new(3)),
        ];
        assert!(refused(
            new(&twice, &[]),
            "TimeReversal::new:",
            "the mode 0 lies in two pairs"
        ));
        let same = [(FactorId::new(0), FactorId::new(0))];
        assert!(refused(
            new(&same, &[]),
            "TimeReversal::new:",
            "names the mode 0 twice"
        ));
        let outside = [(FactorId::new(0), FactorId::new(9))];
        assert!(refused(
            new(&outside, &[]),
            "TimeReversal::new:",
            "is not a fermionic mode of the space"
        ));
        assert!(refused(
            new(&four, &[FactorId::new(0)]),
            "TimeReversal::new:",
            "the factor 0 of the spins is not a spin"
        ));
        assert!(refused(
            new(&four, &[FactorId::new(7)]),
            "TimeReversal::new:",
            "the spin 7 is not a factor of the space"
        ));
        let space = Space::new(vec![
            Factor::Spin { site: 0, s2: 1 },
            Factor::Spin { site: 1, s2: 1 },
            Factor::Spin { site: 2, s2: 2 },
        ])
        .expect("space");
        let whole = Sector::new(&space, &[]).expect("sector");
        let new = |spins: &[FactorId]| TimeReversal::new(&space, &whole, &[], spins);
        assert!(refused(
            new(&[FactorId::new(0)]),
            "TimeReversal::new:",
            "the spin 1 is named by no list"
        ));
        let twice = [FactorId::new(0), FactorId::new(1), FactorId::new(0)];
        assert!(refused(
            new(&twice),
            "TimeReversal::new:",
            "the spin 0 is named twice"
        ));
        let all = [FactorId::new(0), FactorId::new(1), FactorId::new(2)];
        assert!(refused(
            new(&all),
            "TimeReversal::new:",
            "the spin 2 of twice the spin 2 is not of a half-integer spin"
        ));

        // a vector of another length
        let model = ring(4, 0.0);
        let tr = reversal(&model, &sector(&model, &[Charge::NFermion(1)]));
        assert!(refused(
            tr.apply(&[Complex::ZERO; 7]),
            "TimeReversal::apply:",
            "7 components, the sector has 8 states"
        ));
    }

    /// The Hubbard ring of four sites through no flux and through half a
    /// flux quantum, the exchange and the Dzyaloshinskii-Moriya term of
    /// the Heisenberg chain are invariant under the time reversal, their
    /// largest deviation below `1e-12`; a flux of a quarter, a field
    /// along `S^z` and a space other than that of the reversal are
    /// refused.
    #[test]
    fn the_time_reversal_leaves_the_invariant_operators_alone() {
        for flux in [0.0, 0.5] {
            let model = ring(4, flux);
            for charges in [
                vec![Charge::NFermion(2)],
                vec![Charge::NUp(1), Charge::NDown(1)],
            ] {
                let tr = reversal(&model, &sector(&model, &charges));
                let deviation = tr
                    .check(&model.space, &model.hamiltonian, 1e-12)
                    .expect("invariant");
                assert!(deviation < 1e-12, "flux {flux}: {deviation:e}");
            }
        }
        // a quarter of a flux quantum: the phase of the hopping changes
        // sign under the reversal, the deviation of the size of the
        // hopping
        let model = ring(4, 0.25);
        let tr = reversal(&model, &sector(&model, &[Charge::NFermion(2)]));
        assert!(refused(
            tr.check(&model.space, &model.hamiltonian, 1e-3),
            "TimeReversal::check:",
            "largest deviation"
        ));
        let deviation = tr
            .check(&model.space, &model.hamiltonian, 10.0)
            .expect("tolerated");
        assert!(deviation > 1e-3, "{deviation:e}");
        // another space: two rings of the same sites have the same space,
        // the flux not being part of it
        let other = ring(5, 0.0);
        assert!(refused(
            tr.check(&other.space, &model.hamiltonian, 1.0),
            "TimeReversal::check:",
            "the space is not that of the time reversal"
        ));

        let chain = Lattice::chain(5, false).expect("chain");
        let spins: Vec<FactorId> = (0..5).map(FactorId::new).collect();
        for (dm, field, invariant) in [(0.0, 0.0, true), (0.3, 0.0, true), (0.0, 0.2, false)] {
            let exchange = Exchange {
                j: vec![1.0],
                delta: vec![0.0],
                dm: vec![dm],
                field,
            };
            let model = heisenberg_lattice(&chain, &exchange).expect("model");
            let tr = TimeReversal::new(&model.space, &sector(&model, &[]), &[], &spins)
                .expect("time reversal");
            assert_eq!(tr.squares_to(), -1.0);
            let found = tr.check(&model.space, &model.hamiltonian, 1e-12);
            assert_eq!(
                found.is_ok(),
                invariant,
                "dm {dm}, field {field}: {found:?}"
            );
        }
    }

    /// The Hubbard ring of four sites with the spin-orbit hopping
    /// `lambda (c^dag_{i up} c_{i+1 down} - c^dag_{i down} c_{i+1 up})`
    /// and its adjoint, `lambda = 0.3`, on every bond once, is invariant,
    /// the hopping of the amplitude `i lambda` is not. On the sector of
    /// three fermions, where `T^2` is `-1`, every eigenvalue is twofold,
    /// and `kramers_partners` gives for every eigenvector a unit vector
    /// of its eigenvalue, orthogonal to it.
    #[test]
    fn the_kramers_partners_of_the_spin_orbit_ring() {
        let lattice = Lattice::chain(4, true).expect("chain");
        let model = ring(4, 0.0);
        let lambda = Complex::from(0.3);
        for (amplitude, invariant) in [(lambda, true), (Complex::I * lambda, false)] {
            let h = model.hamiltonian.clone() + spin_orbit(&lattice, amplitude);
            let sector = sector(&model, &[Charge::NFermion(3)]);
            assert_eq!(sector.len(), 56);
            let tr = reversal(&model, &sector);
            assert_eq!(tr.squares_to(), -1.0);
            let found = tr.check(&model.space, &h, 1e-12);
            assert_eq!(found.is_ok(), invariant, "{amplitude}: {found:?}");
            if !invariant {
                continue;
            }

            // every eigenvalue is twofold, and the pairs are apart
            let block = BlockBasis::Fock(sector.clone());
            let diagonalized =
                diagonalize(&h, &model.space, &[block], &DiagOpts::default()).expect("diagonalize");
            let spectrum = &diagonalized.blocks[0];
            assert_eq!(spectrum.evals.len(), 56);
            for pair in 0..28 {
                assert!(
                    spectrum.evals[2 * pair + 1] - spectrum.evals[2 * pair] < 1e-10,
                    "the pair {pair}"
                );
            }
            for pair in 0..27 {
                let gap = spectrum.evals[2 * pair + 2] - spectrum.evals[2 * pair + 1];
                assert!(gap > 1e-4, "after the pair {pair}: {gap:e}");
            }

            let kramers =
                kramers_partners(&model.space, &h, &diagonalized, 0, &tr, 1e-10).expect("partners");
            assert_eq!(kramers.partners.len(), 56);
            // against the dense matrix of the operator: a unit vector
            // orthogonal to its eigenvector, of the eigenvalue of it
            let dense = h
                .assemble(&model.space, &sector, &sector, 0.0)
                .expect("assemble");
            for (c, partner) in kramers.partners.iter().enumerate() {
                let vector = column(&spectrum.evecs, c);
                let overlap: Complex = vector.iter().zip(partner).map(|(a, b)| a.conj() * *b).sum();
                assert!(overlap.abs() < 1e-10, "the eigenvector {c}: {overlap:?}");
                let norm: Complex = partner.iter().map(|w| w.conj() * *w).sum();
                assert!((norm - Complex::ONE).abs() < 1e-12);
                let energy = Complex::from(spectrum.evals[c]);
                for r in 0..56 {
                    let sum: Complex = (0..56).map(|k| dense.get(r, k) * partner[k]).sum();
                    let error = (sum - energy * partner[r]).abs();
                    assert!(
                        error < 1e-10 * (1.0 + spectrum.evals[c].abs()),
                        "the eigenvector {c}, the row {r}: {error:e}"
                    );
                }
            }
        }
    }

    /// Without the spin-orbit hopping the total spin projection is kept:
    /// on the `(1, 1)` sector of the Hubbard ring the Kramers partner
    /// `T v` is `v` with the sites of its two particles exchanged, the
    /// particle of spin down carrying `-1`, written here by hand.
    #[test]
    fn the_kramers_partners_swap_the_spins_when_the_spin_is_kept() {
        let model = ring(4, 0.0);
        let sector = sector(&model, &[Charge::NUp(1), Charge::NDown(1)]);
        assert_eq!(sector.len(), 16);
        let tr = reversal(&model, &sector);
        assert_eq!(tr.squares_to(), 1.0);
        let block = BlockBasis::Fock(sector.clone());
        let diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &[block],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let kramers = kramers_partners(
            &model.space,
            &model.hamiltonian,
            &diagonalized,
            0,
            &tr,
            1e-12,
        )
        .expect("partners");
        assert_eq!(kramers.partners.len(), 16);
        for (c, partner) in kramers.partners.iter().enumerate() {
            let vector = column(&diagonalized.blocks[0].evecs, c);
            let mut expected = vec![Complex::ZERO; sector.len()];
            for (i, &state) in sector.states().iter().enumerate() {
                let up = (0..4)
                    .find(|&site| ((state >> (2 * site)) & 1) == 1)
                    .expect("one particle of spin up");
                let down = (0..4)
                    .find(|&site| ((state >> (2 * site + 1)) & 1) == 1)
                    .expect("one particle of spin down");
                // the two creation operators in the order of the modes,
                // the mode of spin down marked: `T c^dag_up T^{-1}` is
                // `c^dag_down`, `T c^dag_down T^{-1}` is `- c^dag_up`
                let mut operators = vec![(2 * up, false), (2 * down + 1, true)];
                operators.sort();
                let mut sign = 1.0;
                let mut created = Vec::new();
                for (mode, is_down) in operators {
                    if is_down {
                        sign = -sign;
                    }
                    created.push(if is_down { mode - 1 } else { mode + 1 });
                }
                // back into the order of the modes
                if created[0] > created[1] {
                    sign = -sign;
                    created.swap(0, 1);
                }
                let image = (1 << created[0]) | (1 << created[1]);
                let position = sector.position(image).expect("in the sector");
                expected[position] = Complex::from(sign) * vector[i].conj();
            }
            for (r, &value) in partner.iter().enumerate() {
                assert!(
                    (value - expected[r]).abs() < 1e-12,
                    "the eigenvector {c}, the row {r}"
                );
            }
        }
    }

    /// `kramers_partners` refuses a block that is not there, a block
    /// that is not a Fock block or not on the sector of the reversal,
    /// another space, and eigenvectors whose Kramers partners are of
    /// another eigenvalue, as under a field along `S^z`.
    #[test]
    fn the_kramers_partners_are_refused() {
        let model = ring(4, 0.0);
        let one = sector(&model, &[Charge::NUp(1), Charge::NDown(1)]);
        let tr = reversal(&model, &one);
        let opts = DiagOpts::default();
        let block = BlockBasis::Fock(one.clone());
        let diagonalized =
            diagonalize(&model.hamiltonian, &model.space, &[block], &opts).expect("diagonalize");
        let partners = |diagonalized: &Diagonalized, block: usize, tr: &TimeReversal| {
            kramers_partners(
                &model.space,
                &model.hamiltonian,
                diagonalized,
                block,
                tr,
                1e-12,
            )
        };
        assert!(refused(
            partners(&diagonalized, 1, &tr),
            "kramers_partners:",
            "there is no block 1 among the 1 diagonalized"
        ));
        let identity = BlockBasis::Projected(Projection::identity(one.clone()));
        let projected =
            diagonalize(&model.hamiltonian, &model.space, &[identity], &opts).expect("diagonalize");
        assert!(refused(
            partners(&projected, 0, &tr),
            "kramers_partners:",
            "the block 0 is not a Fock block"
        ));
        let other = reversal(&model, &sector(&model, &[Charge::NFermion(2)]));
        assert!(refused(
            partners(&diagonalized, 0, &other),
            "kramers_partners:",
            "the sector of the block 0 is not that of the time reversal"
        ));
        let elsewhere = ring(5, 0.0);
        assert!(refused(
            kramers_partners(
                &elsewhere.space,
                &model.hamiltonian,
                &diagonalized,
                0,
                &tr,
                1e-12
            ),
            "kramers_partners:",
            "the space is not that of the time reversal"
        ));

        // under a field the Kramers partner of a state of a spin
        // projection other than zero is of another eigenvalue
        let chain = Lattice::chain(5, false).expect("chain");
        let spins: Vec<FactorId> = (0..5).map(FactorId::new).collect();
        let exchange = Exchange {
            j: vec![1.0],
            delta: vec![0.0],
            dm: vec![0.0],
            field: 0.2,
        };
        let heisenberg = heisenberg_lattice(&chain, &exchange).expect("model");
        let whole = sector(&heisenberg, &[]);
        let tr = TimeReversal::new(&heisenberg.space, &whole, &[], &spins).expect("time reversal");
        let block = BlockBasis::Fock(whole.clone());
        let diagonalized = diagonalize(&heisenberg.hamiltonian, &heisenberg.space, &[block], &opts)
            .expect("diagonalize");
        assert!(refused(
            kramers_partners(
                &heisenberg.space,
                &heisenberg.hamiltonian,
                &diagonalized,
                0,
                &tr,
                1e-12
            ),
            "kramers_partners:",
            "is no vector of the eigenvalue"
        ));
    }
}
