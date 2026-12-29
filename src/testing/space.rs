//
// Project : RustED (风荷)
// File    : src/testing/space.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spaces, the sectors and the blocks of the tests, and the
//           single-mode operators
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::models::Model;
use crate::operators::{Elem, Expr};

/// The product of the matrix `a` and the vector `x`.
pub(super) fn times(a: &DenseMat, x: &[Complex]) -> Result<Vec<Complex>, Error> {
    let mut y = vec![Complex::ZERO; a.nrows()];
    for (i, y_i) in y.iter_mut().enumerate() {
        for (j, &x_j) in x.iter().enumerate() {
            *y_i += a.get(i, j) * x_j;
        }
    }
    Ok(y)
}

/// The Fock blocks of the `sectors`.
pub(crate) fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
    sectors.iter().cloned().map(BlockBasis::Fock).collect()
}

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

/// A space of three spinless fermions.
pub(crate) fn three() -> Space {
    Space::new(
        (0..3)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("Space::new")
}

/// Space of `modes` spin-up fermions.
pub(crate) fn spin_up_fermions(modes: usize) -> Space {
    let factors: Vec<Factor> = (0..modes)
        .map(|site| Factor::Fermion {
            site,
            orbital: 0,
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

/// The annihilator of the mode.
pub(crate) fn c(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
}

/// The creation operator of the mode.
pub(crate) fn cd(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
}

/// The sector of the `charges` of the space of the `model`.
pub(crate) fn sector(model: &Model, charges: &[Charge]) -> Sector {
    Sector::new(&model.space, charges).expect("sector")
}

/// The particle-number sector of two particles of the 4-site chain.
pub(crate) fn sector_of_two(space: &Space) -> Sector {
    Sector::new(space, &[Charge::NFermion(2)]).expect("sector")
}
