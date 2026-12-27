//
// Project : RustED
// File    : src/entanglement/bipartition.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : system and environment indices and the signs of fermionic states
//

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, State};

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
pub(super) struct Bipartition {
    /// The factors in the order of their bits.
    factors: Vec<FactorLayout>,

    /// Dimension of the system.
    pub(super) system_dim: usize,

    /// Dimension of the environment.
    pub(super) environment_dim: usize,
}

impl Bipartition {
    /// The bipartition of the `space` by the `system` factors, taken in
    /// the order of their bits whatever the order of `system`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` without a factor in the system or
    /// with a factor outside the space.
    pub(super) fn new(space: &Space, system: &[FactorId]) -> Result<Bipartition, Error> {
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
    pub(super) fn split(&self, state: State) -> (usize, usize, f64) {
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
    /// environment indices: `table[a][b]` carries the position among the
    /// states of the space and the sign of the state. The states
    /// are counted in mixed radix over the levels of the factors, so the
    /// positions are dense also when a factor has a number of levels
    /// that is not a power of two.
    pub(super) fn table(&self, dim: usize) -> Vec<Vec<(usize, f64)>> {
        let mut table = vec![vec![(0usize, 0.0f64); self.environment_dim]; self.system_dim];
        // the digits of the packed state, by factor in the order of the bits
        let mut digits = vec![0usize; self.factors.len()];
        for position in 0..dim {
            let mut state: State = 0;
            for (factor, &value) in self.factors.iter().zip(&digits) {
                state |= (value as State) << factor.offset;
            }
            let (a, b, sign) = self.split(state);
            table[a][b] = (position, sign);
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
