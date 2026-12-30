//
// Project : RustED (风荷)
// File    : src/testing/space.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spaces and the sectors of the unit tests
//

use crate::hilbert::{Charge, Factor, FactorId, Sector, Space, Spin};

/// The space of one Hubbard site, the modes `(up, down)`, and their
/// ids.
pub(crate) fn hubbard_site() -> (Space, Vec<FactorId>) {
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

/// Two up and two down fermions, a boson with three levels and a
/// spin 1.
pub(crate) fn space() -> Space {
    Space::new(vec![
        Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        },
        Factor::Fermion {
            site: 1,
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
            spin: Spin::Down,
        },
        Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 2,
        },
        Factor::Spin { site: 0, s2: 2 },
    ])
    .expect("Space::new")
}

/// The space of `count` spinless fermionic modes and their ids.
pub(crate) fn modes(count: usize) -> (Space, Vec<FactorId>) {
    let space = Space::new(
        (0..count)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("space");
    let ids = (0..count).map(FactorId::new).collect();
    (space, ids)
}

/// A space of `n` fermionic modes on one site.
pub(crate) fn fermions(n: usize) -> Space {
    let factors = (0..n)
        .map(|a| Factor::Fermion {
            site: 0,
            orbital: a,
            spin: Spin::Up,
        })
        .collect();
    Space::new(factors).expect("Space::new")
}

/// Two fermions of opposite spins, a boson with at most one boson
/// and a spin `1/2`: the space and the identifiers of its factors.
pub(crate) fn mixed_with_boson() -> (Space, [FactorId; 4]) {
    let ids = [0, 1, 2, 3].map(FactorId::new);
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
        Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 1,
        },
        Factor::Spin { site: 0, s2: 1 },
    ])
    .expect("Space::new");
    (space, ids)
}

/// `ups` spin-up fermions, `downs` spin-down fermions and `spins`
/// spins `1/2`, in this order: the bit of a slot is its position.
pub(crate) fn mixed(ups: usize, downs: usize, spins: usize) -> Space {
    let ups = (0..ups).map(|site| Factor::Fermion {
        site,
        orbital: 0,
        spin: Spin::Up,
    });
    let downs = (0..downs).map(|site| Factor::Fermion {
        site,
        orbital: 0,
        spin: Spin::Down,
    });
    let spins = (0..spins).map(|site| Factor::Spin { site, s2: 1 });
    Space::new(ups.chain(downs).chain(spins).collect()).expect("Space::new")
}

/// The particle-number sector of two particles of the 4-site chain.
pub(crate) fn sector_of_two(space: &Space) -> Sector {
    Sector::new(space, &[Charge::NFermion(2)]).expect("sector")
}
