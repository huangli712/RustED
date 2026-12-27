//
// Project : RustED (风荷)
// File    : src/entanglement/reduced.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : partial traces and the reduced density matrices of a set of modes
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, State};
use crate::thermal::ThermalState;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::blocks::check_block;
use crate::budget::{dense, ensure};
use crate::operators::constant;

/// The layout of one factor of the space: where its bits lie in a
/// state, how many levels it has, the side of the bipartition it
/// belongs to, and the environment modes below it for the sign of the
/// fermions.
#[derive(Clone, Copy)]
struct FactorLayout {
    /// Offset of the lowest bit of the factor.
    offset: u32,

    /// Mask of the bits of the factor.
    mask: u128,

    /// Number of levels of the factor.
    levels: usize,

    /// Whether the factor is a fermionic mode.
    fermion: bool,

    /// Whether the factor belongs to the system.
    system: bool,

    /// For a fermionic mode of the system: the environment modes
    /// below it.
    below: u128,
}

/// The factors of a space split into the system and the environment,
/// the factors of each side being taken in the order of their bits.
struct Bipartition {
    /// The factors in the order of their bits.
    factors: Vec<FactorLayout>,

    /// Dimension of the system.
    system_dim: usize,

    /// Dimension of the environment.
    environment_dim: usize,
}

impl Bipartition {
    /// The bipartition of the `space` by the `system` factors, taken in
    /// the order of their bits whatever the order of `system`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` without a factor in the system or
    /// with a factor outside the space.
    fn new(space: &Space, system: &[FactorId]) -> Result<Bipartition, Error> {
        if system.is_empty() {
            return Err(Error::InvalidInput(
                "partial trace: at least one factor in the system".to_owned(),
            ));
        }
        if system.iter().any(|id| id.index() >= space.n_factors()) {
            return Err(Error::InvalidInput(
                "partial trace: a factor of the system is outside the space".to_owned(),
            ));
        }
        let mut factors = Vec::with_capacity(space.n_factors());
        for index in 0..space.n_factors() {
            let id = FactorId::new(index);
            let (levels, fermion) = match space.factor(id) {
                Factor::Fermion { .. } => (2, true),
                Factor::Boson { n_max, .. } => (n_max + 1, false),
                Factor::Spin { s2, .. } => (s2 + 1, false),
            };
            factors.push(FactorLayout {
                offset: space.bit_offset(id),
                mask: (1u128 << space.bit_width(id)) - 1,
                levels,
                fermion,
                system: system.contains(&id),
                below: 0,
            });
        }
        factors.sort_by_key(|factor| factor.offset);
        // the sign of the fermions: a mode of the system moved to the
        // low bits crosses the environment modes below it
        let mut crossed = 0u128;
        for factor in &mut factors {
            if factor.fermion {
                if factor.system {
                    factor.below = crossed;
                } else {
                    crossed |= 1 << factor.offset;
                }
            }
        }
        let dimension = |system: bool| {
            factors
                .iter()
                .filter(|factor| factor.system == system)
                .map(|factor| factor.levels)
                .product::<usize>()
        };
        let system_dim = dimension(true);
        let environment_dim = dimension(false);
        Ok(Bipartition {
            factors,
            system_dim,
            environment_dim,
        })
    }

    /// The index in the system, the index in the environment and the
    /// sign of the `state` of the whole space: the state of the system
    /// and the environment modes taken side by side, the system first,
    /// differs from it by the sign of moving the occupied system modes
    /// across the environment modes below them.
    fn split(&self, state: State) -> (usize, usize, f64) {
        let (mut a, mut b) = (0, 0);
        let (mut stride_a, mut stride_b) = (1, 1);
        let mut parity = 0u32;
        for factor in &self.factors {
            let value = ((state >> factor.offset) & factor.mask) as usize;
            if factor.system {
                a += value * stride_a;
                stride_a *= factor.levels;
                if factor.fermion && value == 1 {
                    parity ^= (state & factor.below).count_ones() & 1;
                }
            } else {
                b += value * stride_b;
                stride_b *= factor.levels;
            }
        }
        (a, b, if parity == 0 { 1.0 } else { -1.0 })
    }

    /// The states of the whole space on the grid of the system and the
    /// environment indices: `table[a][b]` carries the packed state, its
    /// position among the states of the space and its sign. The states
    /// are counted in mixed radix over the levels of the factors, so the
    /// positions are dense also when a factor has a number of levels
    /// that is not a power of two.
    fn table(&self, dim: usize) -> Vec<Vec<(State, usize, f64)>> {
        let mut table = vec![vec![(0, 0usize, 0.0f64); self.environment_dim]; self.system_dim];
        // the digits of the packed state, by factor in the order of the bits
        let mut digits = vec![0usize; self.factors.len()];
        for position in 0..dim {
            let mut state: State = 0;
            for (factor, &value) in self.factors.iter().zip(&digits) {
                state |= (value as State) << factor.offset;
            }
            let (a, b, sign) = self.split(state);
            table[a][b] = (state, position, sign);
            for (factor, digit) in self.factors.iter().zip(&mut digits) {
                *digit += 1;
                if *digit < factor.levels {
                    break;
                }
                *digit = 0;
            }
        }
        table
    }
}

/// A block basis with the transform of its projection materialized: the
/// amplitudes given on the block are read on the states of the whole
/// space from it.
struct LiftedBasis<'a> {
    /// The basis.
    basis: &'a BlockBasis,

    /// The transform of a projected block, `None` for a Fock block.
    transform: Option<&'a DenseMat>,
}

impl<'a> LiftedBasis<'a> {
    /// The `basis` with the transform of its projection materialized.
    ///
    /// # Errors
    /// Returns the errors of `Projection::materialize`.
    fn new(basis: &'a BlockBasis) -> Result<LiftedBasis<'a>, Error> {
        let transform = match basis {
            BlockBasis::Fock(_) => None,
            BlockBasis::Projected(projection) => Some(projection.materialize()?),
        };
        Ok(LiftedBasis { basis, transform })
    }

    /// The amplitude of the column `column` of the state `psi`, given on
    /// the basis, on the `state` of the whole space.
    fn amplitude(&self, psi: &DenseMat, column: usize, state: State) -> Complex {
        let Some(row) = self.basis.sector().position(state) else {
            return Complex::ZERO;
        };
        match self.transform {
            None => psi.get(row, column),
            Some(transform) => (0..transform.ncols())
                .map(|k| transform.get(row, k) * psi.get(k, column))
                .fold(Complex::ZERO, |acc, z| acc + z),
        }
    }
}

/// The partial trace of the operator `op` on the whole space over the
/// modes outside the `system`: the matrix on the Fock space of the
/// `system` factors, in the order of their bits, `tr_B[op]`. The trace
/// carries the sign of the fermions: `tr[rho_A O]` returns the
/// expectation value in the whole space of any operator `O` on the
/// `system` factors, Jordan-Wigner strings included.
///
/// # Errors
/// Returns `Error::InvalidInput` for an operator that does not act on
/// the whole space and for an empty system or one outside the space.
pub fn partial_trace(space: &Space, system: &[FactorId], op: &DenseMat) -> Result<DenseMat, Error> {
    let dim = space.dim();
    if op.nrows() != dim || op.ncols() != dim {
        return Err(Error::InvalidInput(format!(
            "partial_trace: the operator must act on the {dim} states of the whole space, it is a {} x {} matrix",
            op.nrows(),
            op.ncols()
        )));
    }
    let bipartition = Bipartition::new(space, system)?;
    let table = bipartition.table(dim);
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for (row, states) in table.iter().enumerate() {
        for (column, others) in table.iter().enumerate() {
            let mut acc = Complex::ZERO;
            for (&(_, state, sign), &(_, other, other_sign)) in states.iter().zip(others) {
                acc += op.get(state, other).scale(sign * other_sign);
            }
            out.set(row, column, acc);
        }
    }
    Ok(out)
}

/// Add to `out` the reduced density matrix of the pure state, the
/// column `column` of `psi`, given on the lifted `basis`, weighted by
/// `weight`.
fn accumulate(
    bipartition: &Bipartition,
    table: &[Vec<(State, usize, f64)>],
    out: &mut DenseMat,
    weight: f64,
    basis: &LiftedBasis<'_>,
    psi: &DenseMat,
    column: usize,
) {
    // `m[a][b]`: the amplitude on the state of the system index `a` and
    // of the environment index `b`, signed
    let mut m = vec![vec![Complex::ZERO; bipartition.environment_dim]; bipartition.system_dim];
    for (a, row) in m.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            let (state, _, sign) = table[a][b];
            *slot = basis.amplitude(psi, column, state).scale(sign);
        }
    }
    // `rho_A += weight m m^dag`
    for a in 0..bipartition.system_dim {
        for c in 0..bipartition.system_dim {
            let mut acc = Complex::ZERO;
            for (x, y) in m[a].iter().zip(&m[c]) {
                acc += *x * y.conj();
            }
            out.add_to(a, c, acc.scale(weight));
        }
    }
}

/// The reduced density matrix of the `system` factors in the state
/// `sum_k weight_k |psi_k><psi_k|`: every column of the `DenseMat` of
/// an entry is a pure state carrying the weight of the entry, its
/// amplitudes being given on its block.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty system or one outside the
/// space, for a block without a state and for amplitudes without one
/// entry per state of their block, and `Error::CapacityExceeded` when the
/// dense form of a structured projection of a block exceeds the budget
/// of 2 GiB.
pub fn reduced_ensemble(
    space: &Space,
    system: &[FactorId],
    states: &[(f64, &BlockBasis, &DenseMat)],
) -> Result<DenseMat, Error> {
    let bipartition = Bipartition::new(space, system)?;
    let table = bipartition.table(space.dim());
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for &(weight, basis, psi) in states {
        check_block(basis, "reduced_ensemble")?;
        if psi.nrows() != basis.len() {
            return Err(Error::InvalidInput(format!(
                "reduced_ensemble: one amplitude per state of the block, {} amplitudes for {} states",
                psi.nrows(),
                basis.len()
            )));
        }
        let lifted = LiftedBasis::new(basis)?;
        for column in 0..psi.ncols() {
            accumulate(&bipartition, &table, &mut out, weight, &lifted, psi, column);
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
/// to the sector through the data of the projection, by `Action::lift`,
/// nothing dense being built; the states that share a configuration of
/// the environment are summed together.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for
/// amplitudes without one entry per state of their block, for an empty
/// system or one outside the space, and `Error::CapacityExceeded` when the
/// reduced matrix with the workspace of its eigendecomposition, or the
/// data of the projection on a projected block, exceeds the budget of
/// 2 GiB.
pub fn reduced_pure_state(
    space: &Space,
    system: &[FactorId],
    basis: &BlockBasis,
    psi: &[Complex],
) -> Result<DenseMat, Error> {
    check_block(basis, "reduced_pure_state")?;
    if psi.len() != basis.len() {
        return Err(Error::InvalidInput(format!(
            "reduced_pure_state: one amplitude per state of the block, {} amplitudes for {} states",
            psi.len(),
            basis.len()
        )));
    }
    let bipartition = Bipartition::new(space, system)?;
    let sector = basis.sector();
    // the reduced matrix with the workspace of the eigendecomposition
    // it is taken for, and the list of the states of the sector: billed
    // before anything is allocated
    let entry = sector
        .len()
        .saturating_mul(size_of::<(usize, usize, Complex)>());
    let bytes = dense(
        bipartition.system_dim,
        bipartition.system_dim,
        EIGH_COPIES + 1,
    )
    .saturating_add(entry);
    ensure(bytes, DENSE_BUDGET)?;
    // the amplitudes on the states of the sector: those of the block on
    // a Fock block, the block lifted on a projected one
    let lifted = match basis {
        BlockBasis::Fock(_) => None,
        BlockBasis::Projected(_) => {
            Some(Action::on_block(space, &constant(Complex::ONE), basis, false)?.lift(psi)?)
        }
    };
    // the environment index, the system index and the signed amplitude
    // of every state of the sector, in the order of the environment
    let mut listed: Vec<(usize, usize, Complex)> = sector
        .states()
        .iter()
        .enumerate()
        .map(|(position, &state)| {
            let (a, b, sign) = bipartition.split(state);
            let amplitude = match &lifted {
                None => psi[position],
                Some(amplitudes) => amplitudes[position],
            };
            (b, a, amplitude.scale(sign))
        })
        .collect();
    listed.sort_unstable_by_key(|&(b, _, _)| b);
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    // `rho_A += m m^dag` over the states of one configuration of the
    // environment
    for group in listed.chunk_by(|x, y| x.0 == y.0) {
        for &(_, a, x) in group {
            for &(_, c, y) in group {
                out.add_to(a, c, x * y.conj());
            }
        }
    }
    Ok(out)
}

/// The reduced density matrix of the `system` factors in the thermal
/// `state`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty system or one outside the
/// space of the state, and `Error::CapacityExceeded` when the dense form
/// of a structured projection of a block exceeds the budget of 2 GiB.
pub fn reduced_thermal(system: &[FactorId], state: &ThermalState) -> Result<DenseMat, Error> {
    let diagonalized = state.diagonalized();
    let bipartition = Bipartition::new(&diagonalized.space, system)?;
    let table = bipartition.table(diagonalized.space.dim());
    let mut out = DenseMat::zeros_shape(bipartition.system_dim, bipartition.system_dim);
    for (index, block) in diagonalized.blocks().iter().enumerate() {
        let lifted = LiftedBasis::new(&block.basis)?;
        for (k, &weight) in state.weights(index).iter().enumerate() {
            if weight != 0.0 {
                accumulate(
                    &bipartition,
                    &table,
                    &mut out,
                    weight,
                    &lifted,
                    &block.evecs,
                    k,
                );
            }
        }
    }
    Ok(out.scaled(Complex::from(1.0 / state.shifted_partition_function())))
}
