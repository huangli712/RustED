//
// Project : RustED (风荷)
// File    : src/impurity/problem.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the space and Hamiltonian of the impurity and its discrete bath
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, Spin};
use crate::impurity::bath::ImpurityBath;
use crate::impurity::input::ImpurityInput;
use crate::operators::{Elem, Expr};

use crate::operators::constant;

/// The impurity and its discrete bath on their joint space.
#[derive(Clone)]
pub struct ImpurityProblem {
    /// The space of the impurity modes, of the interaction and of the
    /// bath: the factors of the impurity keep their indices, the bath
    /// follows.
    pub space: Space,

    /// The Hamiltonian `h_int - mu N + bath` of the impurity and of its
    /// bath.
    pub hamiltonian: Expr,

    /// The bath entering the Hamiltonian.
    pub bath: ImpurityBath,
}

/// The joint space and Hamiltonian `h_int - mu N + bath` of the impurity
/// and its chains or matrix star. The impurity factors keep their indices.
///
/// # Errors
/// Returns the errors of the input check, of the bath discretization and
/// of `Space::new`.
pub fn impurity_problem(input: &ImpurityInput) -> Result<ImpurityProblem, Error> {
    let bath = ImpurityBath::discretize(input)?;
    let mut factors: Vec<Factor> = (0..input.space.n_factors())
        .map(|k| *input.space.factor(FactorId::new(k)))
        .collect();
    let mut coupling_terms = constant(Complex::ZERO);
    match &bath {
        ImpurityBath::MatrixStar(star) => {
            // every level a fermion per column of its coupling to the
            // impurity, on the energy of the level
            for (&eps, coupling) in star.energies.iter().zip(&star.couplings()?) {
                for column in 0..coupling.ncols() {
                    let site = FactorId::new(factors.len());
                    let coupled: Vec<Spin> = input
                        .modes
                        .iter()
                        .enumerate()
                        .filter(|(a, _)| coupling.get(*a, column) != Complex::ZERO)
                        .map(|(_, &mode)| match *input.space.factor(mode) {
                            Factor::Fermion { spin, .. } => spin,
                            _ => Spin::Up,
                        })
                        .collect();
                    // a fermion coupled to modes of both spins has neither
                    let spin = match coupled.first() {
                        Some(spin) if coupled.iter().all(|found| found == spin) => *spin,
                        _ => Spin::Up,
                    };
                    factors.push(Factor::Fermion {
                        site: site.index(),
                        orbital: 0,
                        spin,
                    });
                    coupling_terms =
                        coupling_terms + Expr::new(Complex::from(eps), vec![Elem::Number(site)]);
                    for (a, &mode) in input.modes.iter().enumerate() {
                        // the rows of the coupling are the positions of the
                        // modes, not their identifiers
                        let hopping = coupling.get(a, column);
                        if hopping == Complex::ZERO {
                            continue;
                        }
                        coupling_terms = coupling_terms
                            + Expr::new(hopping, vec![Elem::Create(mode), Elem::Annihilate(site)])
                            + Expr::new(
                                hopping.conj(),
                                vec![Elem::Create(site), Elem::Annihilate(mode)],
                            );
                    }
                }
            }
        }
        ImpurityBath::Chains(chains) => {
            for (&mode, chain) in input.modes.iter().zip(chains) {
                let Some(found) = chain else { continue };
                let first = factors.len();
                // the chain carries the spin of the impurity mode it couples to,
                // so that the spin-resolved charges keep their meaning
                let spin = match *input.space.factor(mode) {
                    Factor::Fermion { spin, .. } => spin,
                    _ => Spin::Up,
                };
                for k in 0..found.energies.len() {
                    factors.push(Factor::Fermion {
                        site: first + k,
                        orbital: 0,
                        spin,
                    });
                }
                // the chain of the bath, its first site coupled to the impurity
                // mode by the square root of the weight
                for (k, &eps) in found.energies.iter().enumerate() {
                    let site = FactorId::new(first + k);
                    coupling_terms =
                        coupling_terms + Expr::new(Complex::from(eps), vec![Elem::Number(site)]);
                    let (previous, coupling) = if k == 0 {
                        (mode, found.total_weight.sqrt())
                    } else {
                        (FactorId::new(first + k - 1), found.hoppings[k - 1])
                    };
                    let coupling = Complex::from(coupling);
                    coupling_terms = coupling_terms
                        + Expr::new(
                            coupling,
                            vec![Elem::Create(previous), Elem::Annihilate(site)],
                        )
                        + Expr::new(
                            coupling,
                            vec![Elem::Create(site), Elem::Annihilate(previous)],
                        );
                }
            }
        }
    }
    let space = Space::new(factors)?;
    let mut hamiltonian = input.h_int.clone() + coupling_terms;
    for &mode in input.modes {
        hamiltonian = hamiltonian + Expr::new(Complex::from(-input.mu), vec![Elem::Number(mode)]);
    }
    Ok(ImpurityProblem {
        space,
        hamiltonian,
        bath,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use fir::math::linspace;

    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::Sector;
    use crate::impurity::BathMethod;

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::symmetry::conserved_blocks;
    use crate::testing::hubbard_site;

    /// Whether a mode has a bath is read off the data its bath is fitted
    /// to: on the imaginary-time axis a mode whose Matsubara data vanish
    /// while its imaginary-time data do not has a bath, a mode whose data
    /// vanish on both axes none.
    #[test]
    fn a_bath_is_read_off_the_axis_it_is_fitted_on() {
        let (space, modes) = hubbard_site();
        let (beta, n) = (10.0, 128usize);
        let zero = DenseMat::zeros(2);
        let delta_iw = vec![zero.clone(); 16];
        let empty = vec![zero.clone(); n];
        // the hybridization of a level of the energy `0.5` and of the
        // weight `0.8` in imaginary time,
        // `- w exp(-eps tau) / (1 + exp(-beta eps))`
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let given: Vec<DenseMat> = taus
            .iter()
            .map(|&tau| {
                let value = -0.8 * (-0.5 * tau).exp() / (1.0 + (-5.0f64).exp());
                let mut matrix = DenseMat::zeros(2);
                matrix.set(0, 0, Complex::from(value));
                matrix.set(1, 1, Complex::from(value));
                matrix
            })
            .collect();
        let grid = linspace(-1.0, 1.0, 21);
        let on_tau = ImpurityInput {
            space: &space,
            modes: &modes,
            delta_iw: &delta_iw,
            delta_tau: &given,
            taus: &taus,
            grid: &grid,
            beta,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.1,
        };
        let ImpurityBath::Chains(some) = impurity_problem(&on_tau).expect("the problem").bath
        else {
            panic!("expected chains");
        };
        let on_none = ImpurityInput {
            delta_tau: &empty,
            h_int: on_tau.h_int.clone(),
            ..on_tau
        };
        let ImpurityBath::Chains(none) = impurity_problem(&on_none).expect("the problem").bath
        else {
            panic!("expected chains");
        };
        assert!(none.iter().all(Option::is_none));
        assert!(
            some.iter().all(Option::is_some),
            "a mode without Matsubara data was left without a bath although its data in imaginary time do not vanish"
        );
    }

    /// The blocks of a Hamiltonian are the finest particle-number
    /// sectors its terms keep, and they cover the Fock space once: a
    /// Hubbard interaction keeps `N_up` and `N_down`, a spin flip on top
    /// only `N`, a pairing term only the fermion parity, a single
    /// creation nothing. An operator the space does not hold is left to
    /// the diagonalization: the whole space is returned.
    #[test]
    fn the_blocks_are_the_kept_particle_number_sectors() {
        let (space, ids) = hubbard_site();
        let (up, down) = (ids[0], ids[1]);
        let one = |ops: Vec<Elem>| Expr::new(Complex::ONE, ops);
        let hubbard = one(vec![Elem::Number(up), Elem::Number(down)]);
        let flip = one(vec![Elem::Create(up), Elem::Annihilate(down)])
            + one(vec![Elem::Create(down), Elem::Annihilate(up)]);
        let pair = one(vec![Elem::Create(up), Elem::Create(down)])
            + one(vec![Elem::Annihilate(down), Elem::Annihilate(up)]);
        let sizes = |h: &Expr| {
            conserved_blocks(&space, h)
                .expect("blocks")
                .iter()
                .map(|block| block.len())
                .collect::<Vec<_>>()
        };
        assert_eq!(sizes(&hubbard), [1, 1, 1, 1]);
        assert_eq!(sizes(&(hubbard.clone() + flip)), [1, 2, 1]);
        assert_eq!(sizes(&(hubbard + pair)), [2, 2]);
        assert_eq!(sizes(&one(vec![Elem::Create(up)])), [4]);
        assert_eq!(sizes(&one(vec![Elem::Create(FactorId::new(9))])), [4]);
    }

    /// The eigenvalues of the blocks are those of the whole Fock space:
    /// a Hamiltonian whose pairing term leaves only the fermion parity.
    #[test]
    fn the_blocks_give_the_spectrum_of_the_whole_space() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("space");
        let (up, down, site) = (FactorId::new(0), FactorId::new(1), FactorId::new(2));
        let h = Expr::new(
            Complex::from(4.0),
            vec![Elem::Number(up), Elem::Number(down)],
        ) + Expr::new(Complex::from(-0.7), vec![Elem::Number(site)])
            + Expr::new(Complex::ONE, vec![Elem::Create(site), Elem::Annihilate(up)])
            + Expr::new(Complex::ONE, vec![Elem::Create(up), Elem::Annihilate(site)])
            + Expr::new(
                Complex::from(0.3),
                vec![Elem::Create(up), Elem::Create(down)],
            )
            + Expr::new(
                Complex::from(0.3),
                vec![Elem::Annihilate(down), Elem::Annihilate(up)],
            );
        let blocks = conserved_blocks(&space, &h).expect("blocks");
        assert_eq!(
            blocks.iter().map(|block| block.len()).collect::<Vec<_>>(),
            [4, 4]
        );
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let mut found: Vec<f64> = diag
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        found.sort_by(f64::total_cmp);
        let all = Sector::new(&space, &[]).expect("sector");
        let dense = h.assemble(&space, &all, &all, 0.0).expect("dense");
        let (whole, _) = eigh(&dense).expect("eigh");
        for (mine, theirs) in found.iter().zip(&whole) {
            assert!((mine - theirs).abs() < 1e-12, "{mine} vs {theirs}");
        }
    }
}
