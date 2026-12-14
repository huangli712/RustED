//
// Project : RustED (风荷)
// File    : src/symmetry/kramers.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Kramers partners of eigenvectors under time reversal
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::diagonalization::{BlockSpectrum, Diagonalized};
use crate::error::Error;
use crate::ops::{Action, Expr};
use crate::symmetry::TimeReversal;

/// The Kramers partners of the eigenvectors of a block: `T v` for every
/// eigenvector `v`, in the order of the eigenvalues.
#[derive(Clone, Debug, PartialEq)]
pub struct KramersPartners {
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
/// Returns `Error::InvalidInput` for a tolerance that is not finite or
/// negative, when there is no such block, the block is not a Fock
/// block or not on the sector of the reversal, the `space` is not
/// that of the reversal, a vector meets its partner or is no
/// eigenvector of its eigenvalue; the errors of `Action::on_block` and
/// of `TimeReversal::apply` otherwise.
pub fn kramers_partners(
    space: &Space,
    h: &Expr,
    diagonalized: &Diagonalized,
    block: usize,
    tr: &TimeReversal,
    tolerance: f64,
) -> Result<KramersPartners, Error> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidInput(
            "kramers_partners: the tolerance must be finite and non-negative".to_owned(),
        ));
    }
    let BlockSpectrum {
        basis,
        evals,
        evecs,
    } = diagonalized.blocks().get(block).ok_or_else(|| {
        Error::InvalidInput(format!(
            "kramers_partners: there is no block {block} among the {} diagonalized",
            diagonalized.blocks().len()
        ))
    })?;
    let BlockBasis::Fock(sector) = basis else {
        return Err(Error::InvalidInput(format!(
            "kramers_partners: the block {block} is not a Fock block"
        )));
    };
    if sector != tr.sector() {
        return Err(Error::InvalidInput(format!(
            "kramers_partners: the sector of the block {block} is not that of the time reversal"
        )));
    }
    if space != tr.space() {
        return Err(Error::InvalidInput(
            "kramers_partners: the space is not that of the time reversal".to_owned(),
        ));
    }
    let basis = BlockBasis::Fock(tr.sector().clone());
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
        if tr.squares_to() < 0.0 && meeting > tolerance {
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
    Ok(KramersPartners { partners })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::blocks::Projection;
    use crate::dense::Matrix;
    use crate::diagonalization::DiagOpts;
    use crate::models::{Exchange, Hopping, Lattice, Model};
    use crate::ops::{Elem, Term};

    use crate::diagonalization::diagonalize;
    use crate::models::{heisenberg_lattice, hubbard_lattice};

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

    /// Whether `found` is refused with an `InvalidInput` whose message
    /// starts with `start` and carries `fragment`.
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
            let spectrum = &diagonalized.blocks()[0];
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
            let vector = column(&diagonalized.blocks()[0].evecs, c);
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
        // a tolerance that is not a number would let every check pass
        assert!(refused(
            kramers_partners(
                &model.space,
                &model.hamiltonian,
                &diagonalized,
                0,
                &tr,
                f64::NAN
            ),
            "kramers_partners:",
            "the tolerance must be finite and non-negative"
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
            delta: vec![1.0],
            dm: vec![0.0],
            field: -0.2,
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
