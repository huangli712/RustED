//
// Project : RustED (风荷)
// File    : src/entanglement/entropy.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the entanglement entropy of a set of modes
//

use fir::linalg::DenseMat;

use crate::error::Error;

use crate::dense::eigh;

/// Eigenvalues of a density matrix below this cutoff are taken as
/// zeros in the entropy.
const ENTROPY_CUTOFF: f64 = 1e-12;

/// The von Neumann entropy `- tr rho ln rho` of the Hermitian positive
/// matrix `rho`, the eigenvalues below `1e-12` being taken as zeros.
/// An eigenvalue that the eigendecomposition gives within about
/// `1e-14` of the cutoff may fall on either side of it: on a graded
/// spectrum, whose eigenvalues decay over many orders of magnitude, the
/// entropy is given to about `1e-10`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a matrix that is not square, and
/// the errors of `eigh`.
pub fn von_neumann_entropy(rho: &DenseMat) -> Result<f64, Error> {
    if rho.nrows() != rho.ncols() {
        return Err(Error::InvalidInput(format!(
            "von_neumann_entropy: the matrix must be square, it is {} x {}",
            rho.nrows(),
            rho.ncols()
        )));
    }
    let (values, _) = eigh(rho)?;
    Ok(values
        .iter()
        .filter(|&&value| value > ENTROPY_CUTOFF)
        .map(|&value| -value * value.ln())
        .sum())
}

/// The Rényi entropy `S_alpha = ln(sum_i lambda_i^alpha) / (1 - alpha)`
/// of the Hermitian positive matrix `rho`, the eigenvalues below
/// `1e-12` being taken as zeros. The order `alpha` infinite gives the
/// largest eigenvalue alone, `- ln lambda_max`. An eigenvalue that the
/// eigendecomposition gives within about `1e-14` of the cutoff may fall
/// on either side of it, and an order below `1` weighs the eigenvalues
/// near the cutoff the more: `lambda^alpha` is `1e-6` at the cutoff for
/// an `alpha` of one half, so a graded spectrum gives a result that
/// depends on the cutoff.
///
/// # Errors
/// Returns `Error::InvalidInput` for a matrix that is not square or
/// without an eigenvalue above the cutoff, for an `alpha` that is not
/// positive, is `1` (the von Neumann entropy, `von_neumann_entropy`)
/// or is not a number, and the errors of `eigh`.
pub fn renyi_entropy(rho: &DenseMat, alpha: f64) -> Result<f64, Error> {
    if rho.nrows() != rho.ncols() {
        return Err(Error::InvalidInput(format!(
            "renyi_entropy: the matrix must be square, it is {} x {}",
            rho.nrows(),
            rho.ncols()
        )));
    }
    if alpha.is_nan() || alpha <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "renyi_entropy: alpha must be positive, got {alpha}"
        )));
    }
    if alpha == 1.0 {
        return Err(Error::InvalidInput(
            "renyi_entropy: the order 1 is the von Neumann entropy, see von_neumann_entropy"
                .to_owned(),
        ));
    }
    let (values, _) = eigh(rho)?;
    let kept: Vec<f64> = values
        .iter()
        .copied()
        .filter(|&value| value > ENTROPY_CUTOFF)
        .collect();
    let Some(&largest) = kept.last() else {
        return Err(Error::InvalidInput(
            "renyi_entropy: the matrix has no eigenvalue above 1e-12".to_owned(),
        ));
    };
    if alpha.is_infinite() {
        return Ok(-largest.ln());
    }
    Ok(kept
        .iter()
        .map(|&value| value.powf(alpha))
        .sum::<f64>()
        .ln()
        / (1.0 - alpha))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use std::slice::from_ref;

    use fir::complex::Complex;

    use crate::blocks::BlockBasis;
    use crate::dense::MatrixExt;
    use crate::diagonalization::{BlockSpectrum, DiagonalizationOpts};
    use crate::hilbert::{Charge, FactorId, Sector, Spin};
    use crate::krylov::EigensolverOpts;
    use crate::models::{Lattice, ShellExchange};

    use crate::diagonalization::{diagonalize, diagonalize_lowest};
    use crate::entanglement::reduced::{reduced_ensemble, reduced_pure_state};
    use crate::models::{heisenberg_lattice, hubbard_dimer};
    use crate::testing::{column_matrix, matrices_close, modes};

    /// The position of the lowest eigenvalue of the `block`.
    fn ground(block: &BlockSpectrum) -> usize {
        (0..block.evals.len())
            .min_by(|&a, &b| block.evals[a].total_cmp(&block.evals[b]))
            .expect("a state")
    }

    /// The ground state of the Hubbard dimer is the superposition of
    /// the covalent singlet, of weight `(1 + u) / 2`, and of the ionic
    /// states, of weight `(1 - u) / 2`, `u = U / sqrt(U^2 + 16 t^2)`.
    /// The spectrum of one site is either weight split in two, and the
    /// entropy `- w_c ln(w_c / 2) - w_i ln(w_i / 2)`.
    #[test]
    fn hubbard_dimer_entropy_matches_the_closed_form() {
        for (t, u) in [(1.0, 0.0), (1.0, 1.0), (0.7, 4.0), (1.0, 40.0)] {
            let model = hubbard_dimer(t, u, 0.0).expect("model");
            let sector =
                Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
            let diagonalized = diagonalize(
                &model.hamiltonian,
                &model.space,
                &[BlockBasis::Fock(sector)],
                &DiagonalizationOpts::default(),
            )
            .expect("diagonalize");
            let block = &diagonalized.blocks()[0];
            let psi = column_matrix(&block.evecs, ground(block));
            let system = [model.mode(0, Spin::Up), model.mode(0, Spin::Down)];
            let rho = reduced_ensemble(&model.space, &system, &[(1.0, &block.basis, &psi)])
                .expect("reduction");
            assert!((rho.trace().re - 1.0).abs() < 1e-14);
            let ratio = u / (u * u + 16.0 * t * t).sqrt();
            let (covalent, ionic) = ((1.0 + ratio) / 2.0, (1.0 - ratio) / 2.0);
            let (mut values, _) = eigh(&rho).expect("eigh");
            values.sort_by(f64::total_cmp);
            let expected = [ionic / 2.0, ionic / 2.0, covalent / 2.0, covalent / 2.0];
            assert!(
                values
                    .iter()
                    .zip(expected)
                    .all(|(x, y)| (x - y).abs() < 1e-13),
                "{t} {u}: {values:?}"
            );
            let entropy = von_neumann_entropy(&rho).expect("entropy");
            let exact = -covalent * (covalent / 2.0).ln() - ionic * (ionic / 2.0).ln();
            assert!(
                (entropy - exact).abs() < 1e-12,
                "{t} {u}: {entropy} vs {exact}"
            );
        }
    }

    /// The Rényi entropies: a Bell state gives `ln 2` at every order, a
    /// pure state `0`, the maximally mixed state of `d` levels `ln d`, the
    /// ground state of the Hubbard dimer its closed form on the spectrum
    /// `(covalent / 2, covalent / 2, ionic / 2, ionic / 2)`; the entropy
    /// of a product of states adds, it does not grow with the order, the
    /// order `1 + 1e-7` is the von Neumann entropy within `1e-6`, the
    /// infinite order is `- ln lambda_max`, and an order that is not
    /// positive, is `1` or is not a number is refused.
    #[test]
    fn a_bell_state_gives_ln_2_at_every_order_of_the_renyi_entropy() {
        let orders = [0.25, 0.5, 0.9, 1.5, 2.0, 7.0];
        let close = |found: f64, expected: f64, what: &str| {
            assert!(
                (found - expected).abs() < 1e-13 * (1.0 + expected.abs()),
                "{what}: {found} vs {expected}"
            );
        };

        // the maximally mixed state of `d` levels and a pure state
        for d in [2usize, 3, 5] {
            let mut mixed = DenseMat::zeros_shape(d, d);
            for k in 0..d {
                mixed.set(k, k, Complex::from(1.0 / d as f64));
            }
            for &alpha in &orders {
                close(
                    renyi_entropy(&mixed, alpha).expect("entropy"),
                    (d as f64).ln(),
                    "mixed",
                );
            }
            close(
                renyi_entropy(&mixed, f64::INFINITY).expect("entropy"),
                (d as f64).ln(),
                "mixed, infinite",
            );
            let mut pure = DenseMat::zeros_shape(d, d);
            pure.set(0, 0, Complex::ONE);
            for &alpha in &orders {
                assert_eq!(renyi_entropy(&pure, alpha).expect("entropy"), 0.0);
            }
            assert_eq!(renyi_entropy(&pure, f64::INFINITY).expect("entropy"), 0.0);
        }

        // the spectrum `(p, 1 - p)` in closed form, and a product of two
        // such states
        let spectrum =
            |p: f64, alpha: f64| (p.powf(alpha) + (1.0 - p).powf(alpha)).ln() / (1.0 - alpha);
        let (p, q) = (0.7, 0.4);
        let mut a = DenseMat::zeros_shape(2, 2);
        a.set(0, 0, Complex::from(p));
        a.set(1, 1, Complex::from(1.0 - p));
        let mut b = DenseMat::zeros_shape(2, 2);
        b.set(0, 0, Complex::from(q));
        b.set(1, 1, Complex::from(1.0 - q));
        let mut product = DenseMat::zeros_shape(4, 4);
        for i in 0..2 {
            for j in 0..2 {
                product.set(2 * i + j, 2 * i + j, a.get(i, i) * b.get(j, j));
            }
        }
        for &alpha in &orders {
            let first = renyi_entropy(&a, alpha).expect("entropy");
            close(first, spectrum(p, alpha), "the closed form");
            let second = renyi_entropy(&b, alpha).expect("entropy");
            close(
                renyi_entropy(&product, alpha).expect("entropy"),
                first + second,
                "the product",
            );
        }

        // the Bell state
        let root = Complex::from(FRAC_1_SQRT_2);
        let space = modes(2).0;
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let mut psi = DenseMat::zeros_shape(space.dim(), 1);
        psi.set(1, 0, root);
        psi.set(2, 0, root);
        let bell = reduced_ensemble(&space, &[FactorId::new(0)], &[(1.0, &basis, &psi)])
            .expect("reduction");
        for &alpha in &orders {
            close(
                renyi_entropy(&bell, alpha).expect("entropy"),
                2.0f64.ln(),
                "the Bell state",
            );
        }
        close(
            renyi_entropy(&bell, f64::INFINITY).expect("entropy"),
            2.0f64.ln(),
            "the Bell state, infinite",
        );

        // the ground state of the Hubbard dimer
        let (t, u) = (0.7, 4.0);
        let model = hubbard_dimer(t, u, 0.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize");
        let block = &diagonalized.blocks()[0];
        let psi = column_matrix(&block.evecs, ground(block));
        let system = [model.mode(0, Spin::Up), model.mode(0, Spin::Down)];
        let rho = reduced_ensemble(&model.space, &system, &[(1.0, &block.basis, &psi)])
            .expect("reduction");
        let ratio = u / (u * u + 16.0 * t * t).sqrt();
        let (covalent, ionic) = ((1.0 + ratio) / 2.0, (1.0 - ratio) / 2.0);
        let closed = |alpha: f64| {
            (2.0 * (covalent / 2.0).powf(alpha) + 2.0 * (ionic / 2.0).powf(alpha)).ln()
                / (1.0 - alpha)
        };
        let mut previous = f64::INFINITY;
        for &alpha in &orders {
            let found = renyi_entropy(&rho, alpha).expect("entropy");
            close(found, closed(alpha), "the dimer");
            assert!(
                found <= previous + 1e-13,
                "the order {alpha}: {found} after {previous}"
            );
            previous = found;
        }
        let near = renyi_entropy(&rho, 1.0 + 1e-7).expect("entropy");
        let von_neumann = von_neumann_entropy(&rho).expect("entropy");
        assert!((near - von_neumann).abs() < 1e-6, "{near} vs {von_neumann}");
        close(
            renyi_entropy(&rho, f64::INFINITY).expect("entropy"),
            -(covalent / 2.0).ln(),
            "the dimer, infinite",
        );

        for alpha in [0.0, -1.0, 1.0, f64::NAN, f64::NEG_INFINITY] {
            assert!(
                matches!(renyi_entropy(&rho, alpha), Err(Error::InvalidInput(_))),
                "{alpha}"
            );
        }
        assert!(matches!(
            renyi_entropy(&DenseMat::zeros_shape(2, 3), 2.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            renyi_entropy(&DenseMat::zeros(3), 2.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// An entropy requires a square density matrix.
    #[test]
    fn invalid_requests_are_refused() {
        assert!(matches!(
            von_neumann_entropy(&DenseMat::zeros_shape(2, 3)),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The entropy of the left half chain of the ground state of the ring
    /// of sixteen spins: a `256 x 256` reduced density matrix whose
    /// eigenvalues run from `0.59` down to the rounding of one. The
    /// eigensolver takes an off-diagonal below the rounding of the matrix
    /// as negligible: against its two neighbours alone the ones among the
    /// smallest eigenvalues never fell below their threshold, and `eigh`
    /// did not converge. The half chain of the ring of fourteen keeps its
    /// smallest eigenvalue around `1e-13` and met nothing. The entropy is
    /// the one `eigh_jacobi` gives on the same matrix, within `1e-14`.
    #[test]
    fn the_entropy_of_half_the_ring_of_sixteen_spins() {
        let sites = 16;
        let lattice = Lattice::chain(sites, true).expect("the ring");
        let exchange = ShellExchange {
            j: vec![1.0],
            delta: vec![1.0],
            dm: vec![0.0],
            field: 0.0,
        };
        let model = heisenberg_lattice(&lattice, &exchange).expect("the model");
        let space = model.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("the sector"));
        let search = EigensolverOpts {
            tolerance: 1e-13,
            ..EigensolverOpts::default()
        };
        let lowest = diagonalize_lowest(&model.hamiltonian, &space, from_ref(&basis), &search)
            .expect("the lowest state");
        let left: Vec<FactorId> = (0..sites / 2).map(FactorId::new).collect();
        let rho = reduced_pure_state(&space, &left, &basis, &lowest.blocks[0].evecs[0])
            .expect("the reduced state");
        assert_eq!(rho.nrows(), 256);
        let (values, vectors) = eigh(&rho).expect("eigh");
        assert!(
            (values.iter().sum::<f64>() - 1.0).abs() < 1e-13,
            "the trace"
        );
        let mut d = DenseMat::zeros(256);
        for (i, value) in values.iter().enumerate() {
            d.set(i, i, Complex::from(*value));
        }
        let back = vectors.matmul(&d).matmul(&vectors.adjoint());
        assert!(
            matrices_close(&back, &rho, 1e-13),
            "the matrix is not rebuilt"
        );
        let found = von_neumann_entropy(&rho).expect("the entropy");
        assert!((found - 1.2796494536579166).abs() < 1e-12, "{found}");
    }
}
