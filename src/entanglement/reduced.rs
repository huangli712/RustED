//
// Project : RustED (风荷)
// File    : src/entanglement/reduced.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : partial traces and the reduced density matrices of a set of modes
//

use std::borrow::Cow;

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::entanglement::bipartition::Bipartition;
use crate::error::Error;
use crate::hilbert::{FactorId, Sector, Space};
use crate::thermal::ThermalState;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::blocks::check_block;
use crate::budget::{dense_bytes, ensure};

/// The partial trace of the operator `op` on the whole space over the
/// modes outside the `system`: the matrix on the Fock space of the
/// `system` factors, in the order of their bits, `tr_B[op]`. The trace
/// carries the sign of the fermions: `tr[rho_A O]` returns the
/// expectation value in the whole space of any operator `O` on the
/// `system` factors, Jordan-Wigner strings included.
///
/// # Errors
/// Returns `Error::InvalidInput` for an operator that does not act on
/// the whole space and for an empty system or one outside the space, and
/// `Error::CapacityExceeded` when the table of the states of the space
/// and the reduced matrix exceed the budget of 2 GiB.
pub fn partial_trace(space: &Space, system: &[FactorId], op: &DenseMat) -> Result<DenseMat, Error> {
    let dim = space.dim();
    if op.nrows() != dim || op.ncols() != dim {
        return Err(Error::InvalidInput(format!(
            "partial_trace: the operator must act on the {dim} states of the whole space, it is a {} x {} matrix",
            op.nrows(),
            op.ncols()
        )));
    }
    let bipartition = Bipartition::new(space, system, "partial_trace")?;
    // the table of the whole space, an entry per state, and the reduced
    // matrix: billed before anything is allocated
    let bytes = dim
        .saturating_mul(size_of::<(usize, f64)>())
        .saturating_add(dense_bytes(
            bipartition.system_dim,
            bipartition.system_dim,
            1,
        ));
    ensure(bytes, DENSE_BUDGET)?;
    let table = bipartition.table(dim);
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for (row, states) in table.iter().enumerate() {
        for (column, others) in table.iter().enumerate() {
            let mut acc = Complex::ZERO;
            for (&(state, sign), &(other, other_sign)) in states.iter().zip(others) {
                acc += op.get(state, other).scale(sign * other_sign);
            }
            out.set(row, column, acc);
        }
    }
    Ok(out)
}

/// The states of a sector split by the index of the system: their
/// positions among the states of the sector and their signed amplitudes,
/// grouped by that index. Within a fixed system state, ascending packed
/// states also give ascending environment indices, including for
/// mixed-radix factors.
struct SplitSector {
    /// Per state of the sector, its system index, its position among
    /// the states of that index and the sign of the fermions.
    positions: Vec<(usize, usize, f64)>,

    /// Per system index, the environment indices of its states and
    /// their signed amplitudes.
    amplitudes: Vec<Vec<(usize, Complex)>>,
}

impl SplitSector {
    fn new(bipartition: &Bipartition, sector: &Sector) -> SplitSector {
        let mut amplitudes = vec![Vec::new(); bipartition.system_dim];
        let mut positions = Vec::with_capacity(sector.len());
        for &state in sector.states() {
            let (a, b, sign) = bipartition.split(state);
            positions.push((a, amplitudes[a].len(), sign));
            amplitudes[a].push((b, Complex::ZERO));
        }
        SplitSector {
            positions,
            amplitudes,
        }
    }

    /// Add the reduced density matrix of the state `x` on the states of
    /// the sector, weighted by `weight`, to `out`: `rho_A += weight m m^dag`,
    /// summing in environment order.
    fn accumulate(&mut self, out: &mut DenseMat, weight: f64, x: &[Complex]) {
        for (row, &(a, slot, sign)) in self.positions.iter().enumerate() {
            self.amplitudes[a][slot].1 = x[row].scale(sign);
        }
        for (a, row) in self.amplitudes.iter().enumerate() {
            for (c, other) in self.amplitudes.iter().enumerate() {
                let mut acc = Complex::ZERO;
                let mut j = 0;
                for &(b, value) in row {
                    while j < other.len() && other[j].0 < b {
                        j += 1;
                    }
                    if j == other.len() {
                        break;
                    }
                    if other[j].0 == b {
                        acc += value * other[j].1.conj();
                    }
                }
                out.add_to(a, c, acc.scale(weight));
            }
        }
    }
}

/// The amplitudes `x` on the states of the sector of the `basis`: those
/// of the block as they are on a Fock block, the block lifted to the
/// sector by `BlockBasis::lift` on a projected one, nothing dense being
/// built.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the lookup tables of the
/// projection exceed the budget of 2 GiB.
fn lifted<'a>(basis: &BlockBasis, x: &'a [Complex]) -> Result<Cow<'a, [Complex]>, Error> {
    match basis {
        BlockBasis::Fock(_) => Ok(Cow::Borrowed(x)),
        BlockBasis::Projected(_) => basis.lift(x).map(Cow::Owned),
    }
}

/// The bytes of the reduced matrix of the `bipartition` with the
/// workspace of its eigendecomposition, the matrix being taken for it,
/// and of the largest reduction of the `blocks`: the split of the states
/// of the sector of a block and, on a projected block, its lifted
/// column.
fn reduction_bytes<'a>(
    bipartition: &Bipartition,
    blocks: impl IntoIterator<Item = &'a BlockBasis>,
) -> usize {
    let split = size_of::<(usize, usize, f64)>() + size_of::<(usize, Complex)>();
    let scratch = blocks
        .into_iter()
        .map(|basis| {
            let lifted =
                usize::from(matches!(basis, BlockBasis::Projected(_))) * size_of::<Complex>();
            basis.sector().len().saturating_mul(split + lifted)
        })
        .max()
        .unwrap_or(0);
    dense_bytes(
        bipartition.system_dim,
        bipartition.system_dim,
        EIGH_COPIES + 1,
    )
    .saturating_add(scratch)
}

/// The reduced density matrix of the `system` factors in the state
/// `sum_k weight_k |psi_k><psi_k|`: every column of the `DenseMat` of
/// an entry is a pure state carrying the weight of the entry, its
/// amplitudes being given on its block.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state or from
/// another space, for amplitudes without one entry per state of their
/// block, for an empty system or one outside the space, and
/// `Error::CapacityExceeded` when the reduced matrix with the workspace
/// of its eigendecomposition, or the lookup tables of a projection,
/// exceeds the budget of 2 GiB.
pub fn reduced_ensemble(
    space: &Space,
    system: &[FactorId],
    states: &[(f64, &BlockBasis, &DenseMat)],
) -> Result<DenseMat, Error> {
    for &(_, basis, psi) in states {
        check_block(basis, "reduced_ensemble")?;
        basis.sector().check_space(space, "reduced_ensemble")?;
        if psi.nrows() != basis.len() {
            return Err(Error::InvalidInput(format!(
                "reduced_ensemble: one amplitude per state of the block, {} amplitudes for {} states",
                psi.nrows(),
                basis.len()
            )));
        }
    }
    let bipartition = Bipartition::new(space, system, "reduced_ensemble")?;
    // billed before anything is allocated
    let bytes = reduction_bytes(&bipartition, states.iter().map(|&(_, basis, _)| basis));
    ensure(bytes, DENSE_BUDGET)?;
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for &(weight, basis, psi) in states {
        let mut split = SplitSector::new(&bipartition, basis.sector());
        for column in 0..psi.ncols() {
            let x: Vec<Complex> = (0..psi.nrows()).map(|row| psi.get(row, column)).collect();
            let amplitudes = lifted(basis, &x)?;
            split.accumulate(&mut out, weight, &amplitudes);
        }
    }
    Ok(out)
}

/// The reduced density matrix of the `system` factors in the pure
/// state `psi`, its amplitudes being given on the block `basis`:
/// `tr_B |psi><psi|`, the matrix on the Fock space of the `system`
/// factors in the order of their bits, with the sign of the fermions of
/// `partial_trace`.
///
/// Only the states of the sector of the block are walked, never those
/// of the whole space. On a projected block the amplitudes are lifted
/// to the sector through the data of the projection, by `BlockBasis::lift`,
/// nothing dense being built; the states that share a configuration of
/// the environment are summed together.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state or from
/// another space, for amplitudes without one entry per state of their
/// block, for an empty system or one outside the space, and
/// `Error::CapacityExceeded` when the reduced matrix with the workspace
/// of its eigendecomposition, or the data of the projection on a
/// projected block, exceeds the budget of 2 GiB.
pub fn reduced_pure_state(
    space: &Space,
    system: &[FactorId],
    basis: &BlockBasis,
    psi: &[Complex],
) -> Result<DenseMat, Error> {
    check_block(basis, "reduced_pure_state")?;
    let sector = basis.sector();
    sector.check_space(space, "reduced_pure_state")?;
    if psi.len() != basis.len() {
        return Err(Error::InvalidInput(format!(
            "reduced_pure_state: one amplitude per state of the block, {} amplitudes for {} states",
            psi.len(),
            basis.len()
        )));
    }
    let bipartition = Bipartition::new(space, system, "reduced_pure_state")?;
    // the reduced matrix with the workspace of the eigendecomposition
    // it is taken for, and the split of the states of the sector: billed
    // before anything is allocated
    ensure(reduction_bytes(&bipartition, [basis]), DENSE_BUDGET)?;
    // the amplitudes on the states of the sector: those of the block on
    // a Fock block, the block lifted on a projected one
    let amplitudes = lifted(basis, psi)?;
    let mut split = SplitSector::new(&bipartition, sector);
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    split.accumulate(&mut out, 1.0, &amplitudes);
    Ok(out)
}

/// The reduced density matrix of the `system` factors in the thermal
/// `state`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty system or one outside the
/// space of the state, and `Error::CapacityExceeded` when the reduced
/// matrix with the workspace of its eigendecomposition, or the lookup
/// tables of a projection, exceeds the budget of 2 GiB.
pub fn reduced_thermal(system: &[FactorId], state: &ThermalState) -> Result<DenseMat, Error> {
    let diagonalized = state.diagonalized();
    for block in diagonalized.blocks() {
        block
            .basis
            .sector()
            .check_space(&diagonalized.space, "reduced_thermal")?;
    }
    let bipartition = Bipartition::new(&diagonalized.space, system, "reduced_thermal")?;
    // billed before anything is allocated
    let bytes = reduction_bytes(
        &bipartition,
        diagonalized.blocks().iter().map(|block| &block.basis),
    );
    ensure(bytes, DENSE_BUDGET)?;
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for (index, block) in diagonalized.blocks().iter().enumerate() {
        let mut split = SplitSector::new(&bipartition, block.basis.sector());
        for (k, &weight) in state.weights(index).iter().enumerate() {
            if weight != 0.0 {
                let x: Vec<Complex> = (0..block.evecs.nrows())
                    .map(|row| block.evecs.get(row, k))
                    .collect();
                let amplitudes = lifted(&block.basis, &x)?;
                split.accumulate(&mut out, weight, &amplitudes);
            }
        }
    }
    Ok(out.scaled(Complex::from(1.0 / state.shifted_partition_function())))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use std::slice::from_ref;

    use fir::rng::{Rng, Xorshift64};

    use fir::linalg::slice_norm;

    use crate::dense::MatrixExt;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, Factor, Sector, Spin, State};
    use crate::models::{Hopping, Lattice};
    use crate::operators::{Elem, Expr};
    use crate::symmetry::Translation;

    use crate::budget::DENSE_BUDGET;

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::entanglement::von_neumann_entropy;
    use crate::models::{hubbard_dimer, hubbard_lattice};
    use crate::operators::constant;
    use crate::testing::{
        column_matrix, fermions, fock_blocks, hubbard, matrices_close, modes, ring_translation,
    };

    /// A pseudo-random vector of the unit norm.
    fn drawn(n: usize, rng: &mut Xorshift64) -> Vec<Complex> {
        let mut v: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let factor = slice_norm(&v).recip();
        for z in v.iter_mut() {
            *z = z.scale(factor);
        }
        v
    }

    /// The Bell states `(|01> + |10>) / sqrt 2` of two modes and
    /// `(|010> + |101>) / sqrt 2` of three modes reduce one mode to a
    /// maximally mixed state, the spectrum `(1 / 2, 1 / 2)` and the
    /// entropy `ln 2`, whatever the position of the mode. The pair of
    /// the other two modes of the three-mode state keeps the spectrum
    /// `(1 / 2, 1 / 2)` on `|10>` and `|01>`, its partner being the
    /// first mode.
    #[test]
    fn bell_states_reduce_to_maximally_mixed_states() {
        let root = Complex::from(FRAC_1_SQRT_2);
        let space = modes(3).0;
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        // the states `1` and `2` of two modes, the states `2` and `5`
        // of three modes, with the spectrum of the reduction
        let cases: &[(&[usize], &[usize], &[f64])] = &[
            (&[1, 2], &[0], &[0.5, 0.5]),
            (&[1, 2], &[1], &[0.5, 0.5]),
            (&[2, 5], &[1], &[0.5, 0.5]),
            (&[2, 5], &[1, 2], &[0.0, 0.5, 0.5, 0.0]),
        ];
        for &(states, system, spectrum) in cases {
            let mut psi = DenseMat::zeros_shape(space.dim(), 1);
            for &state in states.iter() {
                psi.set(state, 0, root);
            }
            let system: Vec<FactorId> = system.iter().map(|&k| FactorId::new(k)).collect();
            let rho = reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]).expect("reduction");
            assert!((rho.trace().re - 1.0).abs() < 1e-14);
            let mut expected = DenseMat::zeros_shape(spectrum.len(), spectrum.len());
            for (a, &value) in spectrum.iter().enumerate() {
                expected.set(a, a, Complex::from(value));
            }
            assert!(
                matrices_close(&rho, &expected, 1e-14),
                "{states:?} {system:?}"
            );
            let entropy = von_neumann_entropy(&rho).expect("entropy");
            assert!((entropy - 2.0f64.ln()).abs() < 1e-14, "{entropy}");
        }
    }

    /// A spin 1 has three levels, so the packed states of two of them
    /// skip every fourth bit pattern: `(|00> + |22>) / sqrt 2` still
    /// reduces to the maximally mixed state of two of the three levels.
    #[test]
    fn three_level_factors_reduce_like_two_level_ones() {
        let space =
            Space::new((0..2).map(|site| Factor::Spin { site, s2: 2 }).collect()).expect("space");
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let mut psi = DenseMat::zeros_shape(space.dim(), 1);
        for packed in [0usize, 10usize] {
            let row = basis
                .sector()
                .position(packed as State)
                .expect("a state of the sector");
            psi.set(row, 0, Complex::from(FRAC_1_SQRT_2));
        }
        let system = [FactorId::new(0)];
        let rho = reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]).expect("reduction");
        let mut expected = DenseMat::zeros_shape(3, 3);
        for level in [0, 2] {
            expected.set(level, level, Complex::new(0.5, 0.0));
        }
        assert!(matrices_close(&rho, &expected, 1e-14));
        let entropy = von_neumann_entropy(&rho).expect("entropy");
        assert!((entropy - 2.0f64.ln()).abs() < 1e-14, "{entropy}");

        // the partial trace of the evolution `exp(-i t sum_k e_k m_k)`
        // is the environment trace times the evolution of the system
        let (epsilon, time) = ([0.3, -0.7], 0.9);
        let phase = |energy: f64| Complex::new((energy * time).cos(), -(energy * time).sin());
        let mut evolution = DenseMat::identity(space.dim());
        for a in 0..3 {
            for c in 0..3 {
                let position = basis
                    .sector()
                    .position((a + 4 * c) as State)
                    .expect("a state of the sector");
                evolution.set(
                    position,
                    position,
                    phase(epsilon[0] * a as f64 + epsilon[1] * c as f64),
                );
            }
        }
        let traced = partial_trace(&space, &system, &evolution).expect("partial trace");
        let environment = (0..3)
            .map(|c| phase(epsilon[1] * c as f64))
            .fold(Complex::ZERO, |acc, z| acc + z);
        let mut product = DenseMat::zeros_shape(3, 3);
        for a in 0..3 {
            product.set(a, a, environment * phase(epsilon[0] * a as f64));
        }
        assert!(matrices_close(&traced, &product, 1e-13));
    }

    /// Independent modes reduce to products: the thermal state of
    /// `sum_k e_k n_k` reduced to two of its modes is the product of
    /// their single-mode states, and the partial trace of the evolution
    /// is the product of the environment traces times the evolution of
    /// the system.
    #[test]
    fn independent_modes_reduce_to_products() {
        let epsilon = [0.3, -0.7, 1.1, 0.5];
        let (beta, time) = (1.7, 0.9);
        let space = modes(4).0;
        let mut h = constant(Complex::ZERO);
        for (k, &e) in epsilon.iter().enumerate() {
            h = h + Expr::new(Complex::from(e), vec![Elem::Number(FactorId::new(k))]);
        }
        let diagonalized = diagonalize(
            &h,
            &space,
            &[BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, beta).expect("thermal state");
        let system = [FactorId::new(1), FactorId::new(3)];
        let reduced = reduced_thermal(&system, &thermal).expect("reduction");
        let (z1, z3) = (
            1.0 + (-beta * epsilon[1]).exp(),
            1.0 + (-beta * epsilon[3]).exp(),
        );
        // the mode `1` is the low bit of the system
        for a in 0..2 {
            for c in 0..2 {
                let energy = a as f64 * epsilon[1] + c as f64 * epsilon[3];
                let weight = (-beta * energy).exp() / (z1 * z3);
                assert!((reduced.get(a + 2 * c, a + 2 * c).re - weight).abs() < 1e-13);
            }
        }
        assert!((reduced.trace().re - 1.0).abs() < 1e-13);
        for row in 0..4 {
            for col in 0..4 {
                if row != col {
                    assert!(reduced.get(row, col).abs() < 1e-13, "({row}, {col})");
                }
            }
        }
        // the evolution `exp(-i h t)` and its partial trace
        let phase: Vec<Complex> = epsilon
            .iter()
            .map(|&e| Complex::new((e * time).cos(), -(e * time).sin()))
            .collect();
        let mut evolution = DenseMat::identity(space.dim());
        for state in 0..space.dim() {
            let mut value = Complex::ONE;
            for (k, &p) in phase.iter().enumerate() {
                if (state >> k) & 1 == 1 {
                    value *= p;
                }
            }
            evolution.set(state, state, value);
        }
        let traced = partial_trace(&space, &system, &evolution).expect("trace");
        let environment = (Complex::ONE + phase[0]) * (Complex::ONE + phase[2]);
        let mut expected = DenseMat::zeros_shape(4, 4);
        for a in 0..2 {
            for c in 0..2 {
                expected.set(
                    a + 2 * c,
                    a + 2 * c,
                    environment
                        * if a == 1 { phase[1] } else { Complex::ONE }
                        * if c == 1 { phase[3] } else { Complex::ONE },
                );
            }
        }
        assert!(
            matrices_close(&traced, &expected, 1e-13),
            "{} entries",
            traced.nrows()
        );
    }

    /// Operators of the wrong shape, systems outside the space, blocks
    /// without a state and amplitudes without one entry per state are
    /// refused, the errors naming the entry point and those of the
    /// entries coming before those of the system.
    #[test]
    fn invalid_requests_are_refused() {
        let space = modes(2).0;
        let m0 = FactorId::new(0);
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let psi = DenseMat::zeros_shape(4, 1);
        let refused = |found: Result<DenseMat, Error>, message: &str| {
            assert!(
                matches!(found, Err(Error::InvalidInput(found)) if found.starts_with(message)),
                "{message}"
            );
        };
        // Equal dimensions do not identify the factors of the space.
        let other = fermions(2);
        refused(
            reduced_ensemble(&other, &[m0], &[(1.0, &basis, &psi)]),
            "reduced_ensemble:",
        );
        refused(
            reduced_pure_state(&other, &[m0], &basis, psi.as_slice()),
            "reduced_pure_state:",
        );
        refused(
            partial_trace(&space, &[m0], &DenseMat::identity(3)),
            "partial_trace:",
        );
        // the errors of the system name the entry point too
        refused(
            partial_trace(&space, &[], &DenseMat::identity(4)),
            "partial_trace: at least one factor",
        );
        refused(
            partial_trace(&space, &[FactorId::new(7)], &DenseMat::identity(4)),
            "partial_trace: a factor of the system",
        );
        refused(
            reduced_ensemble(&space, &[], &[(1.0, &basis, &psi)]),
            "reduced_ensemble: at least one factor",
        );
        refused(
            reduced_pure_state(&space, &[], &basis, psi.as_slice()),
            "reduced_pure_state: at least one factor",
        );
        // the entries are checked before the system
        refused(
            reduced_ensemble(&space, &[], &[(1.0, &basis, &DenseMat::zeros_shape(3, 1))]),
            "reduced_ensemble: one amplitude per state",
        );
        refused(
            reduced_ensemble(
                &space,
                &[m0],
                &[(1.0, &basis, &DenseMat::zeros_shape(3, 1))],
            ),
            "reduced_ensemble: one amplitude per state",
        );
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"));
        assert!(empty.is_empty());
        refused(
            reduced_ensemble(&space, &[m0], &[(1.0, &empty, &DenseMat::zeros(1))]),
            "reduced_ensemble: the block holds no state",
        );
    }

    /// A narrow sector in a large Hilbert space must not allocate the
    /// full environment. The two columns have different environment support.
    #[test]
    fn ensembles_and_thermal_states_only_visit_their_sector() {
        let space = modes(30).0;
        let basis =
            BlockBasis::Fock(Sector::from_states(&space, vec![1, 1 << 29]).expect("sector"));
        let system = [FactorId::new(0)];
        let vectors = DenseMat::from_real(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let expected = DenseMat::from_real(2, 2, &[0.5, 0.0, 0.0, 0.5]);
        let ensemble =
            reduced_ensemble(&space, &system, &[(0.5, &basis, &vectors)]).expect("ensemble");
        assert!(matrices_close(&ensemble, &expected, 1e-14));
        let spectrum = diagonalize(
            &Expr::default(),
            &space,
            &[basis],
            &DiagonalizationOpts::default(),
        )
        .expect("spectrum");
        let thermal = ThermalState::new(spectrum, 1.0).expect("thermal");
        assert!(matrices_close(
            &reduced_thermal(&system, &thermal).expect("reduced"),
            &expected,
            1e-14
        ));
    }

    /// A system whose reduced matrix, with the workspace of its
    /// eigendecomposition, exceeds the budget is refused before anything
    /// is allocated, by every entry point: the thirty modes of a space of
    /// which a sector holds two states, a reduced matrix of `2^30` rows.
    #[test]
    fn a_reduction_beyond_the_budget_is_refused() {
        let space = modes(30).0;
        let basis =
            BlockBasis::Fock(Sector::from_states(&space, vec![1, 1 << 29]).expect("sector"));
        let system: Vec<FactorId> = (0..30).map(FactorId::new).collect();
        let psi = DenseMat::from_real(2, 1, &[1.0, 0.0]);
        let spectrum = diagonalize(
            &Expr::default(),
            &space,
            from_ref(&basis),
            &DiagonalizationOpts::default(),
        )
        .expect("spectrum");
        let thermal = ThermalState::new(spectrum, 1.0).expect("thermal");
        let refused = |found: Result<DenseMat, Error>| {
            assert!(
                matches!(
                    found,
                    Err(Error::CapacityExceeded { requested, limit })
                        if requested > limit && limit == DENSE_BUDGET
                ),
                "{found:?}"
            );
        };
        refused(reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]));
        refused(reduced_pure_state(
            &space,
            &system,
            &basis,
            &[Complex::ONE, Complex::ZERO],
        ));
        refused(reduced_thermal(&system, &thermal));
    }

    /// The reduction of a thermal state agrees with the partial trace
    /// of its density matrix on the whole space, built by hand.
    #[test]
    fn the_thermal_reduction_matches_the_matrix_reduction() {
        let (t, u, beta) = (1.0, 2.0, 1.3);
        let model = hubbard_dimer(t, u, 0.0).expect("model");
        let mut blocks = Vec::new();
        for up in 0..=2 {
            for down in 0..=2 {
                let sector = Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(down)])
                    .expect("sector");
                blocks.push(BlockBasis::Fock(sector));
            }
        }
        let diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, beta).expect("thermal state");
        // the system in the reverse order of the bits: the order is
        // the one of the space whatever the caller lists
        let system = [model.mode(1, Spin::Down), model.mode(1, Spin::Up)];
        let reduced = reduced_thermal(&system, &thermal).expect("reduction");
        assert!((reduced.trace().re - 1.0).abs() < 1e-14);
        let mut rho = DenseMat::zeros_shape(model.space.dim(), model.space.dim());
        for (index, block) in thermal.diagonalized().blocks().iter().enumerate() {
            let states = block.basis.sector().states();
            for (k, &weight) in thermal.weights(index).iter().enumerate() {
                let psi = column_matrix(&block.evecs, k);
                for (r, &state) in states.iter().enumerate() {
                    for (c, &other) in states.iter().enumerate() {
                        let entry = psi.get(r, 0) * psi.get(c, 0).conj();
                        rho.add_to(
                            state as usize,
                            other as usize,
                            entry.scale(weight / thermal.shifted_partition_function()),
                        );
                    }
                }
            }
        }
        let traced = partial_trace(&model.space, &system, &rho).expect("partial trace");
        assert!(
            matrices_close(&reduced, &traced, 1e-13),
            "{} entries differ",
            reduced.nrows()
        );
    }

    /// The reduced density matrix returns the expectation values of
    /// the whole space: with the environment mode below the system
    /// mode, `<c>` of the system takes the Jordan-Wigner string through
    /// the environment, and the reduction carries the matching sign.
    #[test]
    fn the_sign_reproduces_the_whole_space_expectation() {
        let space = modes(2).0;
        let (m0, m1) = (FactorId::new(0), FactorId::new(1));
        let (e0, e1, d0, d1) = (0.7, -0.3, 0.5, 0.9);
        // `e0 n0 + e1 n1 + d0 (c0 + c0^dag) + d1 (c1 + c1^dag)`: the
        // ground state does not have a definite parity
        let mut h = constant(Complex::ZERO);
        for (mode, e, d) in [(m0, e0, d0), (m1, e1, d1)] {
            h = h
                + Expr::new(Complex::from(e), vec![Elem::Number(mode)])
                + Expr::new(Complex::from(d), vec![Elem::Annihilate(mode)])
                + Expr::new(Complex::from(d), vec![Elem::Create(mode)]);
        }
        let sector = Sector::new(&space, &[]).expect("sector");
        let (values, vectors) =
            eigh(&h.assemble(&space, &sector, &sector, 0.0).expect("matrix")).expect("eigh");
        let psi = column_matrix(
            &vectors,
            (0..values.len())
                .min_by(|&a, &b| values[a].total_cmp(&values[b]))
                .expect("a state"),
        );
        let c1 = Expr::new(Complex::ONE, vec![Elem::Annihilate(m1)])
            .assemble(&space, &sector, &sector, 0.0)
            .expect("matrix");
        let whole = psi.adjoint().matmul(&c1).matmul(&psi).get(0, 0).re;
        assert!(whole.abs() > 0.1, "{whole}");
        let rho = reduced_ensemble(&space, &[m1], &[(1.0, &BlockBasis::Fock(sector), &psi)])
            .expect("reduction");
        assert!(
            (rho.get(1, 0).re - whole).abs() < 1e-14,
            "{} vs {whole}",
            rho.get(1, 0).re
        );
        assert!(rho.get(1, 0).im.abs() < 1e-14);
    }

    /// A system mode above the environment modes crosses the occupied
    /// ones on its way to the low bits: one or three of them give the
    /// sign `-1`, two of them give `+1`. The superpositions
    /// `(|env, 0> + |env, 1>) / sqrt 2` of the modes `e0 e1 e2 s3`
    /// keep or lose their coherence accordingly.
    #[test]
    fn the_sign_counts_the_occupied_environment_modes_below() {
        let root = Complex::from(FRAC_1_SQRT_2);
        let space = modes(4).0;
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let system = [FactorId::new(3)];
        // the occupied environment modes and the sign of the reduction
        let cases: &[(&[usize], f64)] = &[
            (&[0], -1.0),
            (&[0, 1], 1.0),
            (&[1, 2], 1.0),
            (&[0, 1, 2], -1.0),
        ];
        for &(occupied, sign) in cases {
            let environment: usize = occupied.iter().map(|&k| 1 << k).sum();
            let mut psi = DenseMat::zeros_shape(space.dim(), 1);
            psi.set(environment, 0, root);
            psi.set(environment | 8, 0, root);
            let rho = reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]).expect("reduction");
            assert!(
                (rho.get(1, 0).re - sign / 2.0).abs() < 1e-14,
                "environment {occupied:?}: {} vs {}",
                rho.get(1, 0).re,
                sign / 2.0
            );
        }
    }

    /// `reduced_pure_state` on every Fock block of a chain of three sites is
    /// `reduced_ensemble` of the same state: the sectors of a particle
    /// number and the whole space; the mode 0, the mode 2 and the modes
    /// 1 and 3 with the mode 2 between them. The sign of the environment
    /// modes below the system cancels between the two amplitudes of a
    /// matrix element unless the block mixes particle numbers or an
    /// environment mode lies between the modes of the system.
    #[test]
    fn the_state_reduces_like_the_matrix_on_a_fock_block() {
        let (space, _) = hubbard(3, 1.0, 2.0, 0.0);
        let mut blocks = fock_blocks(&space);
        blocks.push(BlockBasis::Fock(
            Sector::new(&space, &[]).expect("the whole space"),
        ));
        assert_eq!(blocks.len(), 8);
        assert_eq!(blocks[7].len(), 64);
        let systems: [&[FactorId]; 3] = [
            &[FactorId::new(0)],
            &[FactorId::new(2)],
            &[FactorId::new(1), FactorId::new(3)],
        ];
        let mut rng = Xorshift64::new(41);
        for system in systems {
            for basis in &blocks {
                let psi = drawn(basis.len(), &mut rng);
                let expected = reduced_ensemble(
                    &space,
                    system,
                    &[(1.0, basis, &DenseMat::from_vec(basis.len(), 1, psi.clone()))],
                )
                .expect("reduced");
                let found = reduced_pure_state(&space, system, basis, &psi).expect("reduced");
                assert!(
                    matrices_close(&found, &expected, 1e-14),
                    "the system of {} modes, the block of {} states",
                    system.len(),
                    basis.len()
                );
            }
        }
    }

    /// `reduced_pure_state` on a projected block, for a system inside the
    /// ring, is `reduced_ensemble` of the state lifted to the sector.
    #[test]
    fn the_state_reduces_like_the_matrix_on_a_projected_block() {
        let lattice = Lattice::chain(4, true).expect("ring");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let model = hubbard_lattice(&lattice, &hopping, &[2.0; 4], 0.0).expect("model");
        let image = ring_translation(&model, 4);
        let space = model.space;
        let sector = Sector::new(&space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        assert_eq!(sector.len(), 36);
        let translation = Translation::new(&space, &sector, &image).expect("translation");
        // the mode 1, the modes 2 and 3, and the modes 1 and 3 with the
        // mode 2 between them
        let systems: [&[FactorId]; 3] = [
            &[FactorId::new(1)],
            &[FactorId::new(2), FactorId::new(3)],
            &[FactorId::new(1), FactorId::new(3)],
        ];
        let mut rng = Xorshift64::new(43);
        for system in systems {
            for momentum in 0..translation.order() {
                let projection = translation.projection(momentum).expect("projection");
                let reference = projection.clone();
                let basis = BlockBasis::Projected(projection);
                let psi = drawn(basis.len(), &mut rng);
                let expected = reduced_ensemble(
                    &space,
                    system,
                    &[(
                        1.0,
                        &basis,
                        &DenseMat::from_vec(basis.len(), 1, psi.clone()),
                    )],
                )
                .expect("reduced");
                let found = reduced_pure_state(&space, system, &basis, &psi).expect("reduced");
                assert!(matches!(&basis, BlockBasis::Projected(p) if p.dense.get().is_none()));
                // Compare with a separate, explicitly dense lift on the sector.
                let lifted = reference
                    .transform()
                    .matmul(&DenseMat::from_vec(basis.len(), 1, psi));
                let fock = BlockBasis::Fock(sector.clone());
                let dense =
                    reduced_ensemble(&space, system, &[(1.0, &fock, &lifted)]).expect("dense");
                assert!(matrices_close(&expected, &dense, 1e-14));
                assert!(
                    matrices_close(&found, &expected, 1e-14),
                    "the momentum {momentum}, {} modes of the system, {} states of the block",
                    system.len(),
                    basis.len()
                );
            }
        }
    }

    /// Amplitudes without one entry per state, a block without a state, an
    /// empty system and one outside the space are refused.
    #[test]
    fn the_state_reduction_is_refused_on_what_it_cannot_do() {
        let (space, _) = hubbard(2, 1.0, 2.0, 0.0);
        let basis = &fock_blocks(&space)[2];
        assert_eq!(basis.len(), 6);
        let psi = vec![Complex::ONE; basis.len()];
        assert!(matches!(
            reduced_pure_state(&space, &[FactorId::new(0)], basis, &psi[..1]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            reduced_pure_state(&space, &[], basis, &psi),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            reduced_pure_state(&space, &[FactorId::new(9)], basis, &psi),
            Err(Error::InvalidInput(_))
        ));
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(5)]).expect("sector"));
        assert!(empty.is_empty());
        assert!(matches!(
            reduced_pure_state(&space, &[FactorId::new(0)], &empty, &[]),
            Err(Error::InvalidInput(_))
        ));
    }
}
