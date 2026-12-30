//
// Project : RustED (风荷)
// File    : src/testing/states.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the blocks, the eigenstates, the spectra and the thermal states
//           of the unit tests
//

use std::slice::from_ref;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::rng::{Rng, Xorshift64};
use fir::sparse::Csr;

use fir::combinatorics::binomial;
use fir::testing::is_close;

use crate::assembly::Action;
use crate::blocks::{BlockBasis, Projection, ProjectionRepr};
use crate::dense::MatrixExt;
use crate::diagonalization::{BlockSpectrum, DiagonalizationOpts, Diagonalized, ThermalSpectrum};
use crate::hilbert::{Charge, Sector, Space};
use crate::krylov::{Eigenpairs, Product};
use crate::models::Model;
use crate::operators::Expr;
use crate::thermal::ThermalState;

use crate::xray::{RixsOpts, SpectralCurve2D};

use crate::budget::DENSE_BUDGET;

use crate::dense::eigh;
use crate::diagonalization::diagonalize;
use crate::lineshape::profile;
use crate::testing::actions::action_within;
use crate::testing::close::assert_vectors_close;
use crate::testing::models::hubbard;
use crate::testing::operators::{applied, column, dense_block};
use crate::testing::reference::{hermitian, random};

/// The particle-number sectors of `space` as Fock blocks, the ones
/// that hold a state: a space holding another kind of factor has
/// fewer of them.
pub(crate) fn fock_blocks(space: &Space) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
        .filter(|block| !block.is_empty())
        .collect()
}

/// The particle-number sectors `0..=n` of a space as Fock blocks, the
/// empty ones included.
pub(crate) fn number_blocks(space: &Space, n: usize) -> Vec<BlockBasis> {
    (0..=n)
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
        .collect()
}

/// The particle-number sectors of `space` as blocks, the ones that
/// hold a state, the odd ones projected onto a subspace with a general
/// transform: the one-particle sector onto all of its states, the
/// others onto half of them.
pub(crate) fn mixed_blocks(space: &Space, rng: &mut Xorshift64) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .filter_map(|k| {
            let sector = Sector::new(space, &[Charge::NFermion(k)]).expect("sector");
            if sector.is_empty() {
                return None;
            }
            let states = sector.len();
            if k % 2 == 0 {
                return Some(BlockBasis::Fock(sector));
            }
            let cols = if k == 1 { states } else { states.div_ceil(2) };
            let transform = DenseMat::from_vec(
                states,
                cols,
                (0..states * cols)
                    .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
                    .collect(),
            );
            Some(BlockBasis::Projected(
                Projection::new(sector, transform).expect("projection"),
            ))
        })
        .collect()
}

/// The blocks `blocks` with zero eigenvalues and random eigenvectors
/// holding exact zeros.
pub(crate) fn random_eigenbases(
    space: &Space,
    blocks: Vec<BlockBasis>,
    rng: &mut Xorshift64,
) -> Diagonalized {
    let blocks: Vec<BlockSpectrum> = blocks
        .into_iter()
        .map(|basis| {
            let states = basis.len();
            let mut evecs = hermitian(states, false, rng);
            for k in 0..states {
                evecs.set(k, k, Complex::ZERO);
            }
            BlockSpectrum {
                basis,
                evals: vec![0.0; states],
                evecs,
            }
        })
        .collect();
    Diagonalized::from_blocks(space.clone(), blocks)
}

/// Diagonalize `h` on the particle-number blocks and thermalize it.
pub(crate) fn thermal(h: &Expr, space: &Space, beta: f64) -> ThermalState {
    let diag = diagonalize(
        h,
        space,
        &fock_blocks(space),
        &DiagonalizationOpts::default(),
    )
    .expect("diagonalize");
    ThermalState::new(diag, beta).expect("thermal state")
}

/// The dense eigenvalues of `h` on the whole `space` and, per
/// eigenstate, the diagonal element of the time-ordered product
/// `ops[0](times[0]) ... ops[k-1](times[k-1]) last` in the eigenbasis,
/// `ops[0]` sitting at the latest time:
/// `<m| ops[0](times[0]) ... last |m>`.
pub(crate) fn ordered_diagonal(
    space: &Space,
    h: &Expr,
    ops: &[&Expr],
    times: &[f64],
    last: &Expr,
) -> (Vec<f64>, Vec<Complex>) {
    let whole = Sector::new(space, &[]).expect("sector");
    let dense = |op: &Expr| op.assemble(space, &whole, &whole, 0.0).expect("block");
    let (evals, vectors) = eigh(&dense(h)).expect("eigh");
    let rotate = |op: &Expr| vectors.adjoint().matmul(&dense(op)).matmul(&vectors);
    let mut product = rotate(last);
    for (op, &tau) in ops.iter().zip(times).rev() {
        let mut evolved = rotate(op);
        for i in 0..evals.len() {
            for j in 0..evals.len() {
                let phase = (tau * (evals[i] - evals[j])).exp();
                evolved.set(i, j, evolved.get(i, j).scale(phase));
            }
        }
        product = evolved.matmul(&product);
    }
    let diagonal = (0..evals.len()).map(|m| product.get(m, m)).collect();
    (evals, diagonal)
}

/// Whether the `found` are as many as the `expected` and each one
/// within `tolerance` of that of its rank; `what` names the
/// comparison in the failure.
pub(crate) fn agree_within(what: &str, found: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(
        found.len(),
        expected.len(),
        "{what}: {found:?} against {expected:?}"
    );
    for (a, b) in found.iter().zip(expected) {
        assert!(
            is_close(*a, *b, tolerance, tolerance),
            "{what}: {a} against {b}, the whole lists {found:?} and {expected:?}"
        );
    }
}

/// The sectors of 1 to 4 particles of the 6-site Hubbard chain: the
/// blocks of 12, 66, 220 and 495 states.
pub(crate) fn sharded_chain() -> (Space, Expr, Vec<BlockBasis>) {
    let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
    let blocks: Vec<BlockBasis> = (1..=4)
        .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
        .collect();
    assert_eq!(
        blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
        [12, 66, 220, 495]
    );
    (space, h, blocks)
}

/// The positions of the blocks the shard `index` of `count` holds in
/// a list of `len` blocks.
pub(crate) fn held_of(len: usize, index: usize, count: usize) -> Vec<usize> {
    (0..len).filter(|b| b % count == index).collect()
}

/// The dense thermodynamics of the Fock `sector` at the inverse
/// temperature `beta`, by `eigh`: the energy, the entropy, the heat
/// capacity and `<O>` of every operator of `observables`.
pub(crate) fn dense(
    h: &Expr,
    observables: &[Expr],
    space: &Space,
    sector: &Sector,
    beta: f64,
) -> (f64, f64, f64, Vec<f64>) {
    let block = h.assemble(space, sector, sector, 0.0).expect("assemble");
    let (e, v) = eigh(&block).expect("eigh");
    let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
    let z: f64 = weights.iter().sum();
    let mean =
        |f: &dyn Fn(f64) -> f64| weights.iter().zip(&e).map(|(w, x)| w * f(*x)).sum::<f64>() / z;
    let energy = mean(&|x| x);
    let second = mean(&|x| x * x);
    let values = observables
        .iter()
        .map(|op| {
            let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
            let rotated = v.adjoint().matmul(&dense).matmul(&v);
            (0..e.len())
                .map(|n| weights[n] * rotated.get(n, n).re)
                .sum::<f64>()
                / z
        })
        .collect();
    (
        energy,
        z.ln() + beta * (energy - e[0]),
        beta * beta * (second - energy * energy),
        values,
    )
}

/// Every state of the Fock `sector` at the inverse temperature
/// `beta`, with the weight `e^{-beta (E - E_min)} / Z`.
pub(crate) fn thermal_states(
    h: &Expr,
    space: &Space,
    sector: &Sector,
    beta: f64,
) -> Vec<(Sector, Vec<Complex>, f64)> {
    let (energies, vectors) = eigen(h, space, sector);
    let weights: Vec<f64> = energies
        .iter()
        .map(|energy| (-beta * (energy - energies[0])).exp())
        .collect();
    let kept: f64 = weights.iter().sum();
    energies
        .iter()
        .zip(&weights)
        .enumerate()
        .map(|(n, (_, weight))| (sector.clone(), column(&vectors, n), weight / kept))
        .collect()
}

/// The states of the ground level of the Fock `sector`, each with
/// the weight `1 / g`.
pub(crate) fn ground_states(
    h: &Expr,
    space: &Space,
    sector: &Sector,
) -> Vec<(Sector, Vec<Complex>, f64)> {
    let (energies, vectors) = eigen(h, space, sector);
    let states: Vec<Vec<Complex>> = energies
        .iter()
        .enumerate()
        .filter(|(_, energy)| (**energy - energies[0]).abs() <= 1e-8)
        .map(|(k, _)| column(&vectors, k))
        .collect();
    let weight = 1.0 / states.len() as f64;
    states
        .into_iter()
        .map(|state| (sector.clone(), state, weight))
        .collect()
}

/// The sorted eigenvalues of the Hamiltonian of the `model` on the
/// `blocks`.
pub(crate) fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
    let diagonalized: Diagonalized = diagonalize(
        &model.hamiltonian,
        &model.space,
        blocks,
        &DiagonalizationOpts::default(),
    )
    .expect("diagonalize");
    let mut all: Vec<f64> = diagonalized
        .blocks()
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    all.sort_by(f64::total_cmp);
    all
}

/// The sorted eigenvalues of the Hamiltonian of the `model` on its
/// whole space, as one Fock block.
pub(crate) fn whole_spectrum(model: &Model) -> Vec<f64> {
    let sector = Sector::new(&model.space, &[]).expect("sector");
    spectrum(model, &[BlockBasis::Fock(sector)])
}

/// The weights `U diag(w) U^dag` of the `levels` `(eps, w)` in the
/// basis of the modes, `U` the rotation of the cosine `cos` and the
/// sine `sin`: not diagonal unless the weights of a level are equal.
pub(crate) fn rotated(levels: &[(f64, [f64; 2])], cos: f64, sin: f64) -> Vec<(f64, DenseMat)> {
    levels
        .iter()
        .map(|&(eps, w)| {
            let mut weight = DenseMat::zeros_shape(2, 2);
            weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
            weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
            weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
            weight.set(1, 0, weight.get(0, 1));
            (eps, weight)
        })
        .collect()
}

/// The sorted eigenvalues of the `expr` on the `blocks` of the
/// `space`.
pub(crate) fn block_spectrum(expr: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<f64> {
    let diagonalized: Diagonalized =
        diagonalize(expr, space, blocks, &DiagonalizationOpts::default()).expect("diagonalize");
    let mut values: Vec<f64> = diagonalized
        .blocks()
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// The dense Hamiltonian of the model on the sector of the charges.
pub(crate) fn hamiltonian_block(model: &Model, charges: &[Charge]) -> DenseMat {
    let sector = Sector::new(&model.space, charges).expect("sector");
    model
        .hamiltonian
        .assemble(&model.space, &sector, &sector, 0.0)
        .expect("assemble")
}

/// The sparse matrix of the Hamiltonian of the `model` on the `sector`.
pub(crate) fn sparse(model: &Model, sector: &Sector) -> Csr {
    model
        .hamiltonian
        .transitions(&model.space, sector, sector, 0.0)
        .expect("table")
        .to_csr(sector.len(), sector.len())
}

/// The eigenstates of the Hamiltonian on the Fock `sector`.
pub(crate) fn eigen(h: &Expr, space: &Space, sector: &Sector) -> (Vec<f64>, DenseMat) {
    let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
    let (energies, vectors) = eigh(&dense).expect("eigh");
    (energies, vectors)
}

/// The bytes of the sparse matrix of `expr` on the `sector`, built
/// with ample allowances.
pub(crate) fn table_bytes(expr: &Expr, space: &Space, sector: &Sector) -> usize {
    action_within(space, expr, sector, true, usize::MAX, usize::MAX, true)
        .expect("table")
        .bytes()
}

/// Both representations of the Hermitian `expr` on the `sector`
/// multiply a pseudo-random vector as the dense block does.
pub(crate) fn assert_agree(space: &Space, expr: &Expr, sector: &Sector, seed: u64) {
    let x = random(sector.len(), &mut Xorshift64::new(seed));
    let expected = applied(&dense_block(space, expr, sector), &x);
    for table in [true, false] {
        let action = action_within(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, table)
            .expect("action");
        assert_eq!(matches!(action, Action::Table { .. }), table);
        assert_vectors_close(&action.apply(&x).expect("apply"), &expected);
    }
}

/// The matrix of the expression on the whole `space`.
pub(crate) fn whole(space: &Space, expr: &Expr) -> DenseMat {
    let all = Sector::new(space, &[]).expect("sector");
    expr.assemble(space, &all, &all, 0.0).expect("assemble")
}

/// The dense spectrum of the `block` of `h`: the dense path on a
/// clone of the block, so that the dense form of the block itself is
/// never asked for.
pub(crate) fn dense_spectrum(h: &Expr, space: &Space, block: &BlockBasis) -> Diagonalized {
    let reference = block.clone();
    diagonalize(
        h,
        space,
        from_ref(&reference),
        &DiagonalizationOpts::default(),
    )
    .expect("dense")
}

/// Whether the eigenvalues `found` by a search are the lowest ones
/// of the ascending `evals` of the dense spectrum: a search gives
/// one Ritz vector per distinct eigenvalue at least, a degenerate
/// partner may come with it or from `ground_level`, so the distinct
/// values of `found` are the first of the distinct values of
/// `evals`; `what` names the comparison in the failure.
pub(crate) fn agree_lowest(what: &str, found: &[f64], evals: &[f64], tolerance: f64) {
    let found = distinct(found);
    let expected = distinct(evals);
    agree_within(what, &found, &expected[..found.len()], tolerance);
}

/// Assert the pairs found are the `expected` lowest dense ones within
/// `tol`, their residuals within `tol` and the true ones.
pub(crate) fn assert_lowest(found: &Eigenpairs, expected: &[f64], matvec: &Product, tol: f64) {
    assert_eq!(found.eigenvalues().len(), expected.len());
    for (i, (&theta, &expected)) in found.eigenvalues().iter().zip(expected).enumerate() {
        assert!(
            (theta - expected).abs() <= tol,
            "eigenvalue {i}: {theta} against {expected}"
        );
        assert!(
            found.residuals()[i] <= tol,
            "residual {i}: {}",
            found.residuals()[i]
        );
        let v = found.eigenvector(i);
        let hv = matvec(v).expect("matvec");
        assert_eq!(hv.len(), v.len());
        let residual = v
            .iter()
            .zip(&hv)
            .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(residual <= tol, "the true residual {i}: {residual}");
        assert!(
            (residual - found.residuals()[i]).abs() <= 1e-12,
            "the reported residual {i}: {} against {residual}",
            found.residuals()[i]
        );
    }
}

/// The values of the ascending `evals` that differ from the one kept
/// before, two within `1e-8` of each other counted once: what a
/// search from one start vector reports.
pub(crate) fn distinct(evals: &[f64]) -> Vec<f64> {
    let mut kept: Vec<f64> = Vec::new();
    for &e in evals {
        if kept
            .last()
            .is_none_or(|&last| (e - last).abs() > 1e-8 * (1.0 + e.abs()))
        {
            kept.push(e);
        }
    }
    kept
}

/// The block of the multiplets of total spin `spin` of the sector
/// `(n, n)` of a ring of `sites` sites among the `blocks` of
/// `[SymmetryMethod::Numbers, SymmetryMethod::Su2]`: a block that keeps its
/// transform in a dense form, told by its number of states, the
/// number of the states of `S_z = spin` less that of `S_z = spin + 1`
/// (the singlets are `C(s, n)^2 - C(s, n + 1) C(s, n - 1)`).
pub(crate) fn multiplets_of(
    sites: usize,
    n: usize,
    spin: usize,
    blocks: &[BlockBasis],
) -> BlockBasis {
    let count = |dz: usize| binomial(sites, n + dz) * binomial(sites, n - dz);
    let dimension = count(spin) - count(spin + 1);
    blocks
        .iter()
        .find(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if matches!(projection.kind(), ProjectionRepr::Dense(_))
                        && projection.from().len() == count(0)
                        && projection.len() == dimension
            )
        })
        .cloned()
        .unwrap_or_else(|| panic!("the block of S = {spin}, {dimension} states"))
}

/// Number of the states kept by the thermal enumeration `found`.
pub(crate) fn kept(found: &ThermalSpectrum) -> usize {
    found.blocks.iter().map(|block| block.evals.len()).sum()
}

/// The dense spectra of the `blocks`, ascending.
pub(crate) fn spectra(h: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<Vec<f64>> {
    blocks
        .iter()
        .map(|basis| {
            let sector = basis.sector();
            if sector.is_empty() {
                return Vec::new();
            }
            let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
            eigh(&dense).expect("eigh").0
        })
        .collect()
}

/// The Kramers-Heisenberg sum on dense matrices, independent of the
/// blocks and of the transition tables: the eigenbases of the two
/// sectors from the dense Hamiltonians, the absorption `d` between the
/// Fock states of the sectors without and with one core hole and its
/// adjoint back; the emission is the Hermitian conjugate of `d`. The
/// populations are the Boltzmann ones at the inverse temperature `beta`
/// over the states without a core hole.
pub(crate) fn dense_rixs(
    space: &Space,
    h: &Expr,
    d: &Expr,
    ground: &Sector,
    excited: &Sector,
    beta: f64,
    opts: &RixsOpts,
) -> SpectralCurve2D {
    let (hi, hh) = (
        h.assemble(space, ground, ground, 0.0).expect("assemble"),
        h.assemble(space, excited, excited, 0.0).expect("assemble"),
    );
    // the absorption lifts the states without a core hole into the
    // ones with one, the emission brings them back
    let absorb = d.assemble(space, ground, excited, 0.0).expect("assemble");
    let emit = d
        .dagger()
        .assemble(space, excited, ground, 0.0)
        .expect("assemble");
    let (ei, vi) = eigh(&hi).expect("eigh");
    let (eh, vh) = eigh(&hh).expect("eigh");
    // in the eigenbases: `V_g^dag D_out V_h` and `V_h^dag D_in V_g`
    let emit = vi.adjoint().matmul(&emit).matmul(&vh);
    let absorb = vh.adjoint().matmul(&absorb).matmul(&vi);
    let emin = ei.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = ei.iter().map(|e| (-beta * (e - emin)).exp()).collect();
    let z: f64 = weights.iter().sum();
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    for (i, &omega) in opts.omega_in.iter().enumerate() {
        for (m, &w) in weights.iter().enumerate() {
            for (f, &ef) in ei.iter().enumerate() {
                let mut amplitude = Complex::ZERO;
                for (n, &en) in eh.iter().enumerate() {
                    let denominator = Complex::new(omega - opts.edge - en + ei[m], opts.gamma_h);
                    amplitude += emit.get(f, n)
                        * absorb.get(n, m)
                        * denominator.conj()
                        * (1.0 / denominator.abs_sqr());
                }
                let loss = ef - ei[m];
                if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                    continue;
                }
                for (j, &ell) in opts.loss.iter().enumerate() {
                    intensity[i][j] +=
                        w / z * amplitude.abs_sqr() * profile(opts.broadening, ell - loss);
                }
            }
        }
    }
    SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    }
}
