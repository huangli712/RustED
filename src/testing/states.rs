//
// Project : RustED (风荷)
// File    : src/testing/states.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra, the eigenstates and the thermal states of the unit
//           tests
//

use std::slice::from_ref;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::rng::Xorshift64;
use fir::sparse::Csr;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::{BlockSpectrum, DiagonalizationOpts, Diagonalized, ThermalSpectrum};
use crate::hilbert::{Charge, Sector, Space};
use crate::models::Model;
use crate::operators::Expr;
use crate::thermal::ThermalState;

use crate::dense::eigh;
use crate::diagonalization::diagonalize;
use crate::testing::actions::action_within;
use crate::testing::blocks::{fock_blocks, whole_block};
use crate::testing::models::atom;
use crate::testing::operators::{column, eigen};
use crate::testing::reference::hermitian;
use crate::testing::space::whole_sector;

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

/// Diagonalize `h` on the Fock blocks by the number of fermions and
/// thermalize it.
pub(crate) fn thermal(h: &Expr, space: &Space, beta: f64) -> ThermalState {
    thermal_on(h, space, &fock_blocks(space), beta)
}

/// The thermal state of `h` on the `blocks` at the inverse temperature
/// `beta`.
pub(crate) fn thermal_on(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
) -> ThermalState {
    let diagonalized =
        diagonalize(h, space, blocks, &DiagonalizationOpts::default()).expect("diagonalized");
    ThermalState::new(diagonalized, beta).expect("thermal")
}

/// The positions of the blocks the shard `index` of `count` holds in
/// a list of `len` blocks.
pub(crate) fn held_of(len: usize, index: usize, count: usize) -> Vec<usize> {
    (0..len).filter(|b| b % count == index).collect()
}

/// The dense thermodynamics of the Fock `sector` at the inverse
/// temperature `beta`, by `eigh`: the energy, the entropy, the heat
/// capacity and `<O>` of every operator of `observables`.
pub(crate) fn thermodynamics(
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
    spectrum_of(&model.hamiltonian, &model.space, blocks)
}

/// The sorted eigenvalues of `h` on the `blocks`, the blocks without a
/// state left out.
pub(crate) fn spectrum_of(h: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<f64> {
    let held: Vec<BlockBasis> = blocks
        .iter()
        .filter(|block| !block.is_empty())
        .cloned()
        .collect();
    let diagonalized: Diagonalized =
        diagonalize(h, space, &held, &DiagonalizationOpts::default()).expect("diagonalize");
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
    spectrum(model, &whole_block(&model.space))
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

/// The bytes of the sparse matrix of `expr` on the `sector`, built
/// with ample allowances.
pub(crate) fn table_bytes(expr: &Expr, space: &Space, sector: &Sector) -> usize {
    action_within(space, expr, sector, true, usize::MAX, usize::MAX, true)
        .expect("table")
        .bytes()
}

/// The bytes of the compiled adjoint of `expr` on the `sector`: the
/// rows path with the table refused, the smallest representation.
pub(crate) fn rows_bytes(expr: &Expr, space: &Space, sector: &Sector) -> usize {
    action_within(space, expr, sector, false, usize::MAX, usize::MAX, false)
        .expect("rows")
        .bytes()
}

/// The matrix of the expression on the whole `space`.
pub(crate) fn whole_matrix(expr: &Expr, space: &Space) -> DenseMat {
    let all = whole_sector(space);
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

/// The Hubbard atom `(u, mu)` resolved into its Fock blocks by the
/// number of electrons, the three of its two spin orbitals.
pub(crate) fn atom_blocks(u: f64, mu: f64) -> Diagonalized {
    let (space, h, _, _) = atom(u, mu);
    let blocks = (0..=2)
        .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
        .collect::<Vec<_>>();
    diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalized")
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
