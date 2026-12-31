//
// Project : RustED (风荷)
// File    : src/testing/symmetry.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the symmetries of the models of the unit tests: the spin inversion
//           and the translation of a Hubbard ring, its particle-hole
//           transformation, the translations of a lattice and the images of an
//           involution
//

use fir::complex::Complex;

use crate::blocks::{Parity, ParityBasis};
use crate::hilbert::{Charge, FactorId, Sector, Space, Spin};
use crate::models::{Lattice, Model};
use crate::operators::Expr;
use crate::symmetry::SymmetrySpec;

use crate::symmetry::{particle_hole, spin_inversion};

/// The spin-up and spin-down modes of every site of the `model` of
/// `sites` sites.
pub(crate) fn pairs_of(model: &Model, sites: usize) -> Vec<(FactorId, FactorId)> {
    (0..sites)
        .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
        .collect()
}

/// The symmetries of the Hubbard `model` of `sites` sites: the spin
/// inversion of its pairs, the pairs of `S^2`, the translation by one
/// site and the reflection.
pub(crate) fn ring_symmetries(model: &Model, sites: usize) -> SymmetrySpec {
    let pairs = pairs_of(model, sites);
    let rotation: Vec<FactorId> = (0..sites)
        .flat_map(|i| {
            let next = (i + 1) % sites;
            [model.mode(next, Spin::Up), model.mode(next, Spin::Down)]
        })
        .collect();
    let reflection: Vec<FactorId> = (0..sites)
        .flat_map(|i| {
            let back = (sites - i) % sites;
            [model.mode(back, Spin::Up), model.mode(back, Spin::Down)]
        })
        .collect();
    SymmetrySpec {
        involution: spin_inversion(&pairs),
        pairs,
        rotation,
        reflection,
        ..SymmetrySpec::default()
    }
}

/// The particle-hole transformation `c -> (-1)^site c^dag` of the modes
/// of the Hubbard `model` of `sites` sites: an involution on the
/// half-filled sectors that keeps the hopping of a bipartite ring.
pub(crate) fn ring_particle_hole(model: &Model, sites: usize) -> Vec<Expr> {
    let mut modes = Vec::new();
    for site in 0..sites {
        for spin in [Spin::Up, Spin::Down] {
            modes.push((
                model.mode(site, spin),
                if site.is_multiple_of(2) { 1.0 } else { -1.0 },
            ));
        }
    }
    particle_hole(&modes)
}

/// The translation by one site of the modes of the Hubbard `model` of
/// `sites` sites: `(i, sigma)` goes to `(i + 1, sigma)`.
pub(crate) fn ring_translation(model: &Model, sites: usize) -> Vec<FactorId> {
    (0..2 * sites)
        .map(|k| {
            model.mode_of(
                (k / 2 + 1) % sites,
                0,
                if k % 2 == 0 { Spin::Up } else { Spin::Down },
            )
        })
        .collect()
}

/// The translations of the modes by one cell along the two axes of
/// the `lattice`: the image of every factor, the spin `s` of a site
/// going to the spin `s` of its image.
pub(crate) fn translations(lattice: &Lattice) -> (Vec<FactorId>, Vec<FactorId>) {
    let along = |axis: usize| -> Vec<FactorId> {
        let shift = lattice.shift(axis).expect("shift");
        (0..lattice.sites())
            .flat_map(|site| [2 * shift[site], 2 * shift[site] + 1])
            .map(FactorId::new)
            .collect()
    };
    (along(0), along(1))
}

/// The images of an involution on the eight states of three fermions
/// for the eigenspace of the `parity`: the states `0` and `1`, `2`
/// and `3` exchanged, the others fixed; the phase `-1` on the second
/// pair and on the fixed states `5` and `7`.
pub(crate) fn images(sector: &Sector, parity: Parity) -> ParityBasis {
    ParityBasis::new(
        parity,
        vec![1, 0, 3, 2, 4, 5, 6, 7],
        vec![
            Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
            -Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
        ],
        sector,
    )
    .expect("images")
}

/// The sectors of the `space` of a fixed twice the `S^z`, the ones
/// without a state left out, ascending in the charge.
pub(crate) fn sectors_of_sz(space: &Space) -> Vec<Sector> {
    (-64..=64)
        .map(Charge::Sz2)
        .filter_map(|charge| Sector::new(space, &[charge]).ok())
        .filter(|sector| !sector.is_empty())
        .collect()
}
