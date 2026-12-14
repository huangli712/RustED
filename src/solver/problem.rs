//
// Project : RustED (风荷)
// File    : src/solver/problem.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity problem: the check of its input, the Hamiltonian
//           with its bath, the blocks its terms keep and the seed of a
//           Lanczos search
//

use fir::complex::Complex;

use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::bath::{Bath, BathFitOpts, MatrixBath};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::solver::types::{BathMethod, ImpurityInput};

use crate::bath::{chain, fit_imtime, fit_matrix, fit_matsubara, fit_star};
use crate::ops::{apply_elem, constant};

/// The impurity with its bath: the space, the Hamiltonian, the chain of
/// every impurity mode and the star bath of a hybridization with
/// off-diagonal elements, if any.
pub(super) type Built = (Space, Expr, Vec<Option<Bath>>, Option<MatrixBath>);

/// Whether the input is complete and consistent: `Ok` tells whether the
/// hybridization data have an element off the diagonal.
pub(super) fn check(input: &ImpurityInput) -> Result<bool, Error> {
    let orbitals = input.modes.len();
    if !input.beta.is_finite() || input.beta <= 0.0 || !input.mu.is_finite() {
        return Err(Error::InvalidInput(
            "impurity solver: beta must be finite and positive, mu finite".to_owned(),
        ));
    }
    if orbitals == 0
        || (0..orbitals).any(|a| {
            input.modes[a].index() >= input.space.n_factors()
                || input.modes[..a].contains(&input.modes[a])
        })
    {
        return Err(Error::InvalidInput(
            "impurity solver: at least one mode, distinct and inside the space".to_owned(),
        ));
    }
    for &mode in input.modes {
        if !matches!(input.space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(
                "impurity solver: the impurity modes must be fermions".to_owned(),
            ));
        }
    }
    let shape = |matrix: &Matrix| matrix.nrows() == orbitals && matrix.ncols() == orbitals;
    if input.delta_iw.is_empty() || !input.delta_iw.iter().all(shape) {
        return Err(Error::InvalidInput(format!(
            "impurity solver: one {orbitals} x {orbitals} hybridization matrix per Matsubara index"
        )));
    }
    if !input.delta_iw.iter().all(Matrix::is_finite)
        || !input.delta_tau.iter().all(Matrix::is_finite)
    {
        return Err(Error::InvalidInput(
            "impurity solver: the hybridization function must be finite".to_owned(),
        ));
    }
    // a bath given directly does not read the data
    match &input.bath {
        BathMethod::Star(levels) => {
            if levels.len() != orbitals {
                return Err(Error::InvalidInput(format!(
                    "impurity solver: one list of star levels per impurity mode, {} lists for {orbitals} modes",
                    levels.len()
                )));
            }
        }
        BathMethod::Fitted(sites) if *sites == 0 => {
            return Err(Error::InvalidInput(
                "impurity solver: BathMethod::Fitted needs at least one level per mode".to_owned(),
            ));
        }
        BathMethod::Fitted(_) if !input.delta_tau.is_empty() => {
            return Err(Error::InvalidInput(
                "impurity solver: BathMethod::Fitted discretizes the Matsubara data only"
                    .to_owned(),
            ));
        }
        BathMethod::MatrixStar(_) if !input.delta_tau.is_empty() => {
            return Err(Error::InvalidInput(
                "impurity solver: BathMethod::MatrixStar does not read imaginary-time data"
                    .to_owned(),
            ));
        }
        _ => {}
    }
    // an element off the diagonal makes a matrix star bath of the data
    // on the Matsubara axis
    let largest = input
        .delta_iw
        .iter()
        .flat_map(|matrix| matrix.raw().iter())
        .fold(0.0f64, |high, z| high.max(z.abs()));
    let off_diagonal = !matches!(input.bath, BathMethod::Star(_) | BathMethod::MatrixStar(_))
        && input.delta_iw.iter().any(|matrix| {
            (0..orbitals).any(|a| {
                (0..orbitals)
                    .filter(|b| *b != a)
                    .any(|b| matrix.get(a, b).abs() > 1e-13 * (1.0 + largest))
            })
        });
    if off_diagonal && (!matches!(input.bath, BathMethod::Grid) || !input.delta_tau.is_empty()) {
        return Err(Error::InvalidInput(
            "impurity solver: an off-diagonal hybridization is discretized by BathMethod::Grid on the Matsubara axis or given by BathMethod::MatrixStar".to_owned(),
        ));
    }
    if (!input.delta_tau.is_empty() || !input.taus.is_empty())
        && (input.delta_tau.len() != input.taus.len()
            || !input.delta_tau.iter().all(shape)
            || input
                .taus
                .iter()
                .any(|&tau| !tau.is_finite() || !(tau > 0.0 && tau < input.beta)))
    {
        return Err(Error::InvalidInput(
            "impurity solver: one hybridization matrix per imaginary time, the times strictly inside (0, beta)".to_owned(),
        ));
    }
    if input.omega.iter().any(|&omega| !omega.is_finite())
        || (!input.omega.is_empty() && (!input.eta.is_finite() || input.eta <= 0.0))
    {
        return Err(Error::InvalidInput(
            "impurity solver: finite real frequencies and a finite positive broadening".to_owned(),
        ));
    }
    Ok(off_diagonal)
}

/// The impurity with its bath: the space of the bath, the Hamiltonian
/// `h_int - mu N + bath` on it, and the chain of every impurity mode,
/// `None` where its hybridization vanishes, or the star bath of a
/// hybridization with off-diagonal elements and no chain. The factors
/// of the impurity keep their indices, the bath follows.
///
/// # Errors
/// Returns the errors of the input check, of the bath discretization and
/// of `Space::new`.
pub(super) fn build(input: &ImpurityInput) -> Result<Built, Error> {
    let off_diagonal = check(input)?;
    let mut factors: Vec<Factor> = (0..input.space.n_factors())
        .map(|k| *input.space.factor(FactorId::new(k)))
        .collect();
    let matrix = match &input.bath {
        BathMethod::MatrixStar(levels) => Some(MatrixBath::from_star(levels)?),
        BathMethod::Grid if off_diagonal => {
            Some(fit_matrix(input.beta, input.delta_iw, input.grid)?)
        }
        _ => None,
    };
    let mut baths = Vec::with_capacity(input.modes.len());
    let mut bath = constant(Complex::ZERO);
    if let Some(star) = &matrix {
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
                bath = bath + Expr::new(Complex::from(eps), vec![Elem::Number(site)]);
                for (a, &mode) in input.modes.iter().enumerate() {
                    // the rows of the coupling are the positions of the
                    // modes, not their identifiers
                    let hopping = coupling.get(a, column);
                    if hopping == Complex::ZERO {
                        continue;
                    }
                    bath = bath
                        + Expr::new(hopping, vec![Elem::Create(mode), Elem::Annihilate(site)])
                        + Expr::new(
                            hopping.conj(),
                            vec![Elem::Create(site), Elem::Annihilate(mode)],
                        );
                }
            }
        }
    }
    for (a, &mode) in input.modes.iter().enumerate() {
        if matrix.is_some() {
            break;
        }
        let diagonal: Vec<Complex> = input.delta_iw.iter().map(|d| d.get(a, a)).collect();
        let found = match &input.bath {
            BathMethod::Star(levels) => {
                if levels[a].is_empty() {
                    baths.push(None);
                    continue;
                }
                Bath::from_star(&levels[a])?
            }
            method => {
                // whether the mode has a bath is read off the data its
                // bath is fitted to: the Matsubara diagonal, or in
                // imaginary time the real part of the diagonal there
                let vacant = if input.delta_tau.is_empty() {
                    diagonal.iter().all(|z| *z == Complex::ZERO)
                } else {
                    input
                        .delta_tau
                        .iter()
                        .all(|matrix| matrix.get(a, a).re == 0.0)
                };
                if vacant {
                    baths.push(None);
                    continue;
                }
                match method {
                    BathMethod::Fitted(sites) => {
                        let fit = fit_star(
                            input.beta,
                            &diagonal,
                            input.grid,
                            *sites,
                            &BathFitOpts::default(),
                        )?;
                        let levels: Vec<(f64, f64)> = fit
                            .energies
                            .iter()
                            .zip(&fit.weights)
                            .map(|(&eps, &w)| (eps, w))
                            .collect();
                        chain(&levels, fit.residual)?
                    }
                    _ if input.delta_tau.is_empty() => {
                        fit_matsubara(input.beta, &diagonal, input.grid)?
                    }
                    _ => {
                        let values: Vec<f64> = input
                            .delta_tau
                            .iter()
                            .map(|matrix| matrix.get(a, a).re)
                            .collect();
                        fit_imtime(input.beta, input.taus, &values, input.grid)?
                    }
                }
            }
        };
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
            bath = bath + Expr::new(Complex::from(eps), vec![Elem::Number(site)]);
            let (previous, coupling) = if k == 0 {
                (mode, found.weight.sqrt())
            } else {
                (FactorId::new(first + k - 1), found.hoppings[k - 1])
            };
            let coupling = Complex::from(coupling);
            bath =
                bath + Expr::new(
                    coupling,
                    vec![Elem::Create(previous), Elem::Annihilate(site)],
                ) + Expr::new(
                    coupling,
                    vec![Elem::Create(site), Elem::Annihilate(previous)],
                );
        }
        baths.push(Some(found));
    }
    let space = Space::new(factors)?;
    let mut hamiltonian = input.h_int.clone() + bath;
    for &mode in input.modes {
        hamiltonian = hamiltonian + Expr::new(Complex::from(-input.mu), vec![Elem::Number(mode)]);
    }
    Ok((space, hamiltonian, baths, matrix))
}

/// `c^dag_a |0>` or `c_a |0>`: the image of the ground `state` on the
/// sector `from` under the impurity `mode`, on the sector `to`.
pub(super) fn seed(
    space: &Space,
    mode: FactorId,
    add: bool,
    from: &Sector,
    to: &Sector,
    state: &[Complex],
) -> Vec<Complex> {
    let elem = if add {
        Elem::Create(mode)
    } else {
        Elem::Annihilate(mode)
    };
    let mut out = vec![Complex::ZERO; to.len()];
    for (col, &source) in from.states().iter().enumerate() {
        if state[col] == Complex::ZERO {
            continue;
        }
        let image = apply_elem(space, source, elem)
            .and_then(|(target, amplitude)| to.position(target).map(|row| (row, amplitude)));
        if let Some((row, amplitude)) = image {
            out[row] += state[col] * amplitude;
        }
    }
    out
}

/// The blocks of the Fock space of `space` the Hamiltonian
/// `hamiltonian` does not couple: the finest of the particle-number
/// sectors its terms keep, the sectors of `N_up` and `N_down` when every
/// term keeps both numbers, else those of `N`, else the two of the
/// fermion parity, else the whole space. An operator the space does not
/// hold is left to the diagonalization to report: the whole space is
/// returned.
///
/// # Errors
/// Returns the errors of `Sector::new` and `Sector::fermion_parity`.
pub(super) fn conserved_blocks(
    space: &Space,
    hamiltonian: &Expr,
) -> Result<Vec<BlockBasis>, Error> {
    // what the terms keep: the two spin-resolved numbers, the number and
    // its parity
    let (mut resolved, mut total, mut parity) = (true, true, true);
    for term in hamiltonian.terms().iter() {
        let (mut up, mut down) = (0isize, 0isize);
        for elem in &term.ops {
            let id = elem.factor();
            if id.index() >= space.n_factors() {
                return Ok(vec![BlockBasis::Fock(Sector::new(space, &[])?)]);
            }
            match (elem, space.factor(id)) {
                (Elem::Create(_), Factor::Fermion { spin: Spin::Up, .. }) => up += 1,
                (Elem::Annihilate(_), Factor::Fermion { spin: Spin::Up, .. }) => up -= 1,
                (
                    Elem::Create(_),
                    Factor::Fermion {
                        spin: Spin::Down, ..
                    },
                ) => down += 1,
                (
                    Elem::Annihilate(_),
                    Factor::Fermion {
                        spin: Spin::Down, ..
                    },
                ) => down -= 1,
                _ => {}
            }
        }
        resolved = resolved && up == 0 && down == 0;
        total = total && up + down == 0;
        parity = parity && (up + down) % 2 == 0;
    }
    // the fermions of the space, of the spin `of` or of any spin
    let fermions = |of: Option<Spin>| {
        (0..space.n_factors())
            .filter(|&k| {
                matches!(
                    space.factor(FactorId::new(k)),
                    Factor::Fermion { spin, .. } if of.is_none_or(|of| *spin == of)
                )
            })
            .count()
    };
    let mut sectors: Vec<Vec<Charge>> = Vec::new();
    if resolved {
        for up in 0..=fermions(Some(Spin::Up)) {
            for down in 0..=fermions(Some(Spin::Down)) {
                sectors.push(vec![Charge::NUp(up), Charge::NDown(down)]);
            }
        }
    } else if total {
        sectors = (0..=fermions(None))
            .map(|n| vec![Charge::NFermion(n)])
            .collect();
    } else if parity {
        let mut blocks = Vec::new();
        for even in [true, false] {
            let sector = Sector::fermion_parity(space, even)?;
            if !sector.is_empty() {
                blocks.push(BlockBasis::Fock(sector));
            }
        }
        return Ok(blocks);
    } else {
        sectors.push(Vec::new());
    }
    let mut blocks = Vec::new();
    for charges in &sectors {
        let sector = Sector::new(space, charges)?;
        if !sector.is_empty() {
            blocks.push(BlockBasis::Fock(sector));
        }
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dense::eigh;
    use crate::diagonalization::{DiagOpts, diagonalize};

    use crate::grid::uniform_grid;

    use crate::solver::types::SolverMode;

    /// The space of one Hubbard site, the modes `(up, down)`, and their
    /// ids.
    fn atom() -> (Space, Vec<FactorId>) {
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
        ])
        .expect("space");
        (space, vec![FactorId::new(0), FactorId::new(1)])
    }

    /// Whether a mode has a bath is read off the data its bath is fitted
    /// to: on the imaginary-time axis a mode whose Matsubara data vanish
    /// while its imaginary-time data do not has a bath, a mode whose data
    /// vanish on both axes none.
    #[test]
    fn a_bath_is_read_off_the_axis_it_is_fitted_on() {
        let (space, modes) = atom();
        let (beta, n) = (10.0, 128usize);
        let zero = Matrix::zeros(2);
        let delta_iw = vec![zero.clone(); 16];
        let empty = vec![zero.clone(); n];
        // the hybridization of a level of the energy `0.5` and of the
        // weight `0.8` in imaginary time,
        // `- w exp(-eps tau) / (1 + exp(-beta eps))`
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let given: Vec<Matrix> = taus
            .iter()
            .map(|&tau| {
                let value = -0.8 * (-0.5 * tau).exp() / (1.0 + (-5.0f64).exp());
                let mut matrix = Matrix::zeros(2);
                matrix.set(0, 0, Complex::from(value));
                matrix.set(1, 1, Complex::from(value));
                matrix
            })
            .collect();
        let grid = uniform_grid(-1.0, 1.0, 21).expect("grid");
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
            mode: SolverMode::Spectrum,
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.1,
        };
        let (_, _, some, _) = build(&on_tau).expect("built");
        let on_none = ImpurityInput {
            delta_tau: &empty,
            h_int: on_tau.h_int.clone(),
            ..on_tau
        };
        let (_, _, none, _) = build(&on_none).expect("built");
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
        let (space, ids) = atom();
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
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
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
