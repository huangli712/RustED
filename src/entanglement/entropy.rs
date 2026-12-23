//
// Project : RustED (风荷)
// File    : src/entanglement/entropy.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : partial traces, reduced density matrices and the
//           entanglement entropy of a set of modes
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space, State};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::diagonalization::ThermalState;
use crate::error::Error;
use crate::ops::Action;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::blocks::check_block;
use crate::budget::{dense, ensure};
use crate::dense::eigh;
use crate::ops::constant;

/// Eigenvalues of a density matrix below this cutoff are taken as
/// zeros in the entropy.
const ENTROPY_CUTOFF: f64 = 1e-12;

/// One factor of the space on its way from the states of the whole
/// space to the system and the environment.
#[derive(Clone, Copy)]
struct Piece {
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
struct Split {
    /// The factors in the order of their bits.
    pieces: Vec<Piece>,

    /// Dimension of the system.
    system: usize,

    /// Dimension of the environment.
    environment: usize,
}

impl Split {
    /// The split of the `space` by the `system` factors, taken in the
    /// order of their bits whatever the order of `system`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` without a factor in the system or
    /// with a factor outside the space.
    fn new(space: &Space, system: &[FactorId]) -> Result<Split, Error> {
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
        let mut pieces = Vec::with_capacity(space.n_factors());
        for index in 0..space.n_factors() {
            let id = FactorId::new(index);
            let (levels, fermion) = match space.factor(id) {
                Factor::Fermion { .. } => (2, true),
                Factor::Boson { n_max, .. } => (n_max + 1, false),
                Factor::Spin { s2, .. } => (s2 + 1, false),
            };
            pieces.push(Piece {
                offset: space.bit_offset(id),
                mask: (1u128 << space.bit_width(id)) - 1,
                levels,
                fermion,
                system: system.contains(&id),
                below: 0,
            });
        }
        pieces.sort_by_key(|piece| piece.offset);
        // the sign of the fermions: a mode of the system moved to the
        // low bits crosses the environment modes below it
        let mut crossed = 0u128;
        for piece in &mut pieces {
            if piece.fermion {
                if piece.system {
                    piece.below = crossed;
                } else {
                    crossed |= 1 << piece.offset;
                }
            }
        }
        let dimension = |system: bool| {
            pieces
                .iter()
                .filter(|piece| piece.system == system)
                .map(|piece| piece.levels)
                .product::<usize>()
        };
        let system = dimension(true);
        let environment = dimension(false);
        Ok(Split {
            pieces,
            system,
            environment,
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
        for piece in &self.pieces {
            let value = ((state >> piece.offset) & piece.mask) as usize;
            if piece.system {
                a += value * stride_a;
                stride_a *= piece.levels;
                if piece.fermion && value == 1 {
                    parity ^= (state & piece.below).count_ones() & 1;
                }
            } else {
                b += value * stride_b;
                stride_b *= piece.levels;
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
        let mut table = vec![vec![(0, 0usize, 0.0f64); self.environment]; self.system];
        // the digits of the packed state, by factor in the order of the bits
        let mut digits = vec![0usize; self.pieces.len()];
        for position in 0..dim {
            let mut state: State = 0;
            for (piece, &value) in self.pieces.iter().zip(&digits) {
                state |= (value as State) << piece.offset;
            }
            let (a, b, sign) = self.split(state);
            table[a][b] = (state, position, sign);
            for (piece, digit) in self.pieces.iter().zip(&mut digits) {
                *digit += 1;
                if *digit < piece.levels {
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
struct Lifted<'a> {
    /// The basis.
    basis: &'a BlockBasis,

    /// The transform of a projected block, `None` for a Fock block.
    transform: Option<&'a Matrix>,
}

impl<'a> Lifted<'a> {
    /// The `basis` with the transform of its projection materialized.
    ///
    /// # Errors
    /// Returns the errors of `Projection::materialize`.
    fn new(basis: &'a BlockBasis) -> Result<Lifted<'a>, Error> {
        let transform = match basis {
            BlockBasis::Fock(_) => None,
            BlockBasis::Projected(projection) => Some(projection.materialize()?),
        };
        Ok(Lifted { basis, transform })
    }

    /// The amplitude of the column `column` of the state `psi`, given on
    /// the basis, on the `state` of the whole space.
    fn amplitude(&self, psi: &Matrix, column: usize, state: State) -> Complex {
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
pub fn partial_trace(space: &Space, system: &[FactorId], op: &Matrix) -> Result<Matrix, Error> {
    let dim = space.dim();
    if op.nrows() != dim || op.ncols() != dim {
        return Err(Error::InvalidInput(format!(
            "partial_trace: the operator must act on the {dim} states of the whole space, it is a {} x {} matrix",
            op.nrows(),
            op.ncols()
        )));
    }
    let split = Split::new(space, system)?;
    let table = split.table(dim);
    let mut out = Matrix::zeros_shape(split.system, split.system);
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
    split: &Split,
    table: &[Vec<(State, usize, f64)>],
    out: &mut Matrix,
    weight: f64,
    basis: &Lifted<'_>,
    psi: &Matrix,
    column: usize,
) {
    // `m[a][b]`: the amplitude on the state of the system index `a` and
    // of the environment index `b`, signed
    let mut m = vec![vec![Complex::ZERO; split.environment]; split.system];
    for (a, row) in m.iter_mut().enumerate() {
        for (b, slot) in row.iter_mut().enumerate() {
            let (state, _, sign) = table[a][b];
            *slot = basis.amplitude(psi, column, state).scale(sign);
        }
    }
    // `rho_A += weight m m^dag`
    for a in 0..split.system {
        for c in 0..split.system {
            let mut acc = Complex::ZERO;
            for (x, y) in m[a].iter().zip(&m[c]) {
                acc += *x * y.conj();
            }
            out.add_to(a, c, acc.scale(weight));
        }
    }
}

/// The reduced density matrix of the `system` factors in the state
/// `sum_k weight_k |psi_k><psi_k|`: every column of the `Matrix` of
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
    states: &[(f64, &BlockBasis, &Matrix)],
) -> Result<Matrix, Error> {
    let split = Split::new(space, system)?;
    let table = split.table(space.dim());
    let mut out = Matrix::zeros_shape(split.system, split.system);
    for &(weight, basis, psi) in states {
        check_block(basis, "reduced_ensemble")?;
        if psi.nrows() != basis.len() {
            return Err(Error::InvalidInput(format!(
                "reduced_ensemble: one amplitude per state of the block, {} amplitudes for {} states",
                psi.nrows(),
                basis.len()
            )));
        }
        let lifted = Lifted::new(basis)?;
        for column in 0..psi.ncols() {
            accumulate(&split, &table, &mut out, weight, &lifted, psi, column);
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
) -> Result<Matrix, Error> {
    check_block(basis, "reduced_pure_state")?;
    if psi.len() != basis.len() {
        return Err(Error::InvalidInput(format!(
            "reduced_pure_state: one amplitude per state of the block, {} amplitudes for {} states",
            psi.len(),
            basis.len()
        )));
    }
    let split = Split::new(space, system)?;
    let sector = basis.sector();
    // the reduced matrix with the workspace of the eigendecomposition
    // it is taken for, and the list of the states of the sector: billed
    // before anything is allocated
    let entry = sector
        .len()
        .saturating_mul(size_of::<(usize, usize, Complex)>());
    let bytes = dense(split.system, split.system, EIGH_COPIES + 1).saturating_add(entry);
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
            let (a, b, sign) = split.split(state);
            let amplitude = match &lifted {
                None => psi[position],
                Some(amplitudes) => amplitudes[position],
            };
            (b, a, amplitude.scale(sign))
        })
        .collect();
    listed.sort_unstable_by_key(|&(b, _, _)| b);
    let mut out = Matrix::zeros_shape(split.system, split.system);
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
pub fn reduced_thermal(system: &[FactorId], state: &ThermalState) -> Result<Matrix, Error> {
    let diagonalized = state.diagonalized();
    let split = Split::new(&diagonalized.space, system)?;
    let table = split.table(diagonalized.space.dim());
    let mut out = Matrix::zeros_shape(split.system, split.system);
    for (index, block) in diagonalized.blocks().iter().enumerate() {
        let lifted = Lifted::new(&block.basis)?;
        for (k, &weight) in state.weights(index).iter().enumerate() {
            if weight != 0.0 {
                accumulate(&split, &table, &mut out, weight, &lifted, &block.evecs, k);
            }
        }
    }
    Ok(out.scale(Complex::from(1.0 / state.shifted_partition_function())))
}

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
pub fn von_neumann_entropy(rho: &Matrix) -> Result<f64, Error> {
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
pub fn renyi_entropy(rho: &Matrix, alpha: f64) -> Result<f64, Error> {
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

    use fir::rng::{Rng as _, Xorshift64};

    use fir::testing::is_close_complex_slices;

    use crate::basis::{Charge, Sector, Spin};
    use crate::diagonalization::{BlockSpectrum, DiagOpts};
    use crate::iterative::EigensolverOpts;
    use crate::models::{Exchange, Hopping, Lattice};
    use crate::ops::{Elem, Expr};
    use crate::symmetry::Translation;

    use crate::dense::eigh;
    use crate::diagonalization::{diagonalize, diagonalize_lowest};
    use crate::models::{heisenberg_lattice, hubbard_dimer, hubbard_lattice};
    use crate::ops::constant;
    use crate::testing::{fock_blocks, hubbard, ring_translation};
    use crate::vector::norm;

    /// A fermionic mode of the `site`.
    fn fermion(site: usize) -> Factor {
        Factor::Fermion {
            site,
            orbital: 0,
            spin: Spin::Up,
        }
    }

    /// The column `k` of the `matrix` as a matrix of one column.
    fn column(matrix: &Matrix, k: usize) -> Matrix {
        let mut out = Matrix::zeros_shape(matrix.nrows(), 1);
        for row in 0..matrix.nrows() {
            out.set(row, 0, matrix.get(row, k));
        }
        out
    }

    /// The position of the lowest eigenvalue of the `block`.
    fn ground(block: &BlockSpectrum) -> usize {
        (0..block.evals.len())
            .min_by(|&a, &b| block.evals[a].total_cmp(&block.evals[b]))
            .expect("a state")
    }

    /// Whether two matrices agree entry by entry.
    fn agree(a: &Matrix, b: &Matrix, tolerance: f64) -> bool {
        a.nrows() == b.nrows()
            && a.ncols() == b.ncols()
            && is_close_complex_slices(a.raw(), b.raw(), tolerance, 0.0)
    }

    /// A pseudo-random vector of the unit norm.
    fn drawn(n: usize, rng: &mut Xorshift64) -> Vec<Complex> {
        let mut v: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let factor = norm(&v).recip();
        for z in v.iter_mut() {
            *z = z.scale(factor);
        }
        v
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
                &DiagOpts::default(),
            )
            .expect("diagonalize");
            let block = &diagonalized.blocks()[0];
            let psi = column(&block.evecs, ground(block));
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
        let space = Space::new((0..3).map(fermion).collect()).expect("space");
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
            let mut psi = Matrix::zeros_shape(space.dim(), 1);
            for &state in states.iter() {
                psi.set(state, 0, root);
            }
            let system: Vec<FactorId> = system.iter().map(|&k| FactorId::new(k)).collect();
            let rho = reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]).expect("reduction");
            assert!((rho.trace().re - 1.0).abs() < 1e-14);
            let mut expected = Matrix::zeros_shape(spectrum.len(), spectrum.len());
            for (a, &value) in spectrum.iter().enumerate() {
                expected.set(a, a, Complex::from(value));
            }
            assert!(agree(&rho, &expected, 1e-14), "{states:?} {system:?}");
            let entropy = von_neumann_entropy(&rho).expect("entropy");
            assert!((entropy - 2.0f64.ln()).abs() < 1e-14, "{entropy}");
        }
    }

    /// The reduced density matrix returns the expectation values of
    /// the whole space: with the environment mode below the system
    /// mode, `<c>` of the system takes the Jordan-Wigner string through
    /// the environment, and the reduction carries the matching sign.
    #[test]
    fn the_sign_reproduces_the_whole_space_expectation() {
        let space = Space::new((0..2).map(fermion).collect()).expect("space");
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
        let psi = column(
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
        let space = Space::new((0..4).map(fermion).collect()).expect("space");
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
            let mut psi = Matrix::zeros_shape(space.dim(), 1);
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

    /// A spin 1 has three levels, so the packed states of two of them
    /// skip every fourth bit pattern: `(|00> + |22>) / sqrt 2` still
    /// reduces to the maximally mixed state of two of the three levels.
    #[test]
    fn three_level_factors_reduce_like_two_level_ones() {
        let space =
            Space::new((0..2).map(|site| Factor::Spin { site, s2: 2 }).collect()).expect("space");
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let mut psi = Matrix::zeros_shape(space.dim(), 1);
        for packed in [0usize, 10usize] {
            let row = basis
                .sector()
                .position(packed as State)
                .expect("a state of the sector");
            psi.set(row, 0, Complex::from(FRAC_1_SQRT_2));
        }
        let system = [FactorId::new(0)];
        let rho = reduced_ensemble(&space, &system, &[(1.0, &basis, &psi)]).expect("reduction");
        let mut expected = Matrix::zeros_shape(3, 3);
        for level in [0, 2] {
            expected.set(level, level, Complex::new(0.5, 0.0));
        }
        assert!(agree(&rho, &expected, 1e-14));
        let entropy = von_neumann_entropy(&rho).expect("entropy");
        assert!((entropy - 2.0f64.ln()).abs() < 1e-14, "{entropy}");

        // the partial trace of the evolution `exp(-i t sum_k e_k m_k)`
        // is the environment trace times the evolution of the system
        let (epsilon, time) = ([0.3, -0.7], 0.9);
        let phase = |energy: f64| Complex::new((energy * time).cos(), -(energy * time).sin());
        let mut evolution = Matrix::identity(space.dim());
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
        let mut product = Matrix::zeros_shape(3, 3);
        for a in 0..3 {
            product.set(a, a, environment * phase(epsilon[0] * a as f64));
        }
        assert!(agree(&traced, &product, 1e-13));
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
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, beta).expect("thermal state");
        // the system in the reverse order of the bits: the order is
        // the one of the space whatever the caller lists
        let system = [model.mode(1, Spin::Down), model.mode(1, Spin::Up)];
        let reduced = reduced_thermal(&system, &thermal).expect("reduction");
        assert!((reduced.trace().re - 1.0).abs() < 1e-14);
        let mut rho = Matrix::zeros_shape(model.space.dim(), model.space.dim());
        for (index, block) in thermal.diagonalized().blocks().iter().enumerate() {
            let states = block.basis.sector().states();
            for (k, &weight) in thermal.weights(index).iter().enumerate() {
                let psi = column(&block.evecs, k);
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
            agree(&reduced, &traced, 1e-13),
            "{} entries differ",
            reduced.nrows()
        );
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
        let space = Space::new((0..4).map(fermion).collect()).expect("space");
        let mut h = constant(Complex::ZERO);
        for (k, &e) in epsilon.iter().enumerate() {
            h = h + Expr::new(Complex::from(e), vec![Elem::Number(FactorId::new(k))]);
        }
        let diagonalized = diagonalize(
            &h,
            &space,
            &[BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))],
            &DiagOpts::default(),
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
        let mut evolution = Matrix::identity(space.dim());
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
        let mut expected = Matrix::zeros_shape(4, 4);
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
            agree(&traced, &expected, 1e-13),
            "{} entries",
            traced.nrows()
        );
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
    fn renyi_entropies() {
        let orders = [0.25, 0.5, 0.9, 1.5, 2.0, 7.0];
        let close = |found: f64, expected: f64, what: &str| {
            assert!(
                (found - expected).abs() < 1e-13 * (1.0 + expected.abs()),
                "{what}: {found} vs {expected}"
            );
        };

        // the maximally mixed state of `d` levels and a pure state
        for d in [2usize, 3, 5] {
            let mut mixed = Matrix::zeros_shape(d, d);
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
            let mut pure = Matrix::zeros_shape(d, d);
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
        let mut a = Matrix::zeros_shape(2, 2);
        a.set(0, 0, Complex::from(p));
        a.set(1, 1, Complex::from(1.0 - p));
        let mut b = Matrix::zeros_shape(2, 2);
        b.set(0, 0, Complex::from(q));
        b.set(1, 1, Complex::from(1.0 - q));
        let mut product = Matrix::zeros_shape(4, 4);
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
        let space = Space::new((0..2).map(fermion).collect()).expect("space");
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let mut psi = Matrix::zeros_shape(space.dim(), 1);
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
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let block = &diagonalized.blocks()[0];
        let psi = column(&block.evecs, ground(block));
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
            renyi_entropy(&Matrix::zeros_shape(2, 3), 2.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            renyi_entropy(&Matrix::zeros(3), 2.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Operators of the wrong shape, systems outside the space, blocks
    /// without a state and amplitudes without one entry per state are
    /// rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let space = Space::new((0..2).map(fermion).collect()).expect("space");
        let m0 = FactorId::new(0);
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let psi = Matrix::zeros_shape(4, 1);
        assert!(matches!(
            partial_trace(&space, &[m0], &Matrix::identity(3)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            partial_trace(&space, &[], &Matrix::identity(4)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            partial_trace(&space, &[FactorId::new(7)], &Matrix::identity(4)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            reduced_ensemble(&space, &[], &[(1.0, &basis, &psi)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            reduced_ensemble(&space, &[m0], &[(1.0, &basis, &Matrix::zeros_shape(3, 1))]),
            Err(Error::InvalidInput(_))
        ));
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"));
        assert!(empty.is_empty());
        assert!(matches!(
            reduced_ensemble(&space, &[m0], &[(1.0, &empty, &Matrix::zeros(1))]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            von_neumann_entropy(&Matrix::zeros_shape(2, 3)),
            Err(Error::InvalidInput(_))
        ));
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
                    &[(1.0, basis, &Matrix::from_vec(basis.len(), 1, psi.clone()))],
                )
                .expect("reduced");
                let found = reduced_pure_state(&space, system, basis, &psi).expect("reduced");
                assert!(
                    agree(&found, &expected, 1e-14),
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
                let basis =
                    BlockBasis::Projected(translation.projection(momentum).expect("projection"));
                let psi = drawn(basis.len(), &mut rng);
                let expected = reduced_ensemble(
                    &space,
                    system,
                    &[(1.0, &basis, &Matrix::from_vec(basis.len(), 1, psi.clone()))],
                )
                .expect("reduced");
                let found = reduced_pure_state(&space, system, &basis, &psi).expect("reduced");
                assert!(
                    agree(&found, &expected, 1e-14),
                    "the momentum {momentum}, {} modes of the system, {} states of the block",
                    system.len(),
                    basis.len()
                );
            }
        }
    }

    /// Amplitudes without one entry per state, a block without a state, an
    /// empty system and one outside the space are rejected.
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
        let exchange = Exchange {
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
        let mut d = Matrix::zeros(256);
        for (i, value) in values.iter().enumerate() {
            d.set(i, i, Complex::from(*value));
        }
        let back = vectors.matmul(&d).matmul(&vectors.adjoint());
        assert!(agree(&back, &rho, 1e-13), "the matrix is not rebuilt");
        let found = von_neumann_entropy(&rho).expect("the entropy");
        assert!((found - 1.2796494536579166).abs() < 1e-12, "{found}");
    }
}
