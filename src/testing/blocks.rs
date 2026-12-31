//
// Project : RustED (风荷)
// File    : src/testing/blocks.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the blocks of the unit tests: the particle-number sectors as Fock
//           blocks or as projected ones, the structured ones among them, the
//           blocks of a sharded chain and the block of a multiplet
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::rng::{Rng, Xorshift64};

use fir::combinatorics::binomial;

use crate::blocks::{BlockBasis, Projection, ProjectionRepr};
use crate::hilbert::{Charge, Sector, Space};
use crate::operators::Expr;

use crate::testing::models::hubbard;
use crate::testing::space::whole_sector;

/// The one block of the whole `space`.
pub(crate) fn whole_block(space: &Space) -> Vec<BlockBasis> {
    vec![BlockBasis::Fock(whole_sector(space))]
}

/// The Fock blocks of the `sectors`.
pub(crate) fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
    sectors.iter().cloned().map(BlockBasis::Fock).collect()
}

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

/// The blocks a symmetry holds as orbits or images, the ones that are
/// not empty.
pub(crate) fn structured(blocks: Vec<BlockBasis>) -> Vec<BlockBasis> {
    blocks
        .into_iter()
        .filter(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if !matches!(projection.kind(), ProjectionRepr::Dense(_)) && !projection.is_empty()
            )
        })
        .collect()
}

/// The sectors of 1 to `particles` particles of the Hubbard chain of
/// `sites` sites: the block of `n` particles holds the `C(2 sites, n)`
/// states.
pub(crate) fn sharded_chain(sites: usize, particles: usize) -> (Space, Expr, Vec<BlockBasis>) {
    let (space, h) = hubbard(sites, 1.0, 4.0, 2.0);
    let blocks: Vec<BlockBasis> = (1..=particles)
        .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
        .collect();
    let sizes: Vec<usize> = (1..=particles).map(|n| binomial(2 * sites, n)).collect();
    assert_eq!(
        blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
        sizes
    );
    (space, h, blocks)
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
                        && projection.sector().len() == count(0)
                        && projection.len() == dimension
            )
        })
        .cloned()
        .unwrap_or_else(|| panic!("the block of S = {spin}, {dimension} states"))
}
