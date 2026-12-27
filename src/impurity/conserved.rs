//
// Project : RustED (风荷)
// File    : src/impurity/conserved.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the blocks the impurity Hamiltonian keeps and the seed of a
//           Lanczos search
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::operators::{Elem, Expr};

use crate::assembly::apply_elem;

/// `c^dag_a |0>` or `c_a |0>`: the image of the ground `state` on the
/// sector `from` under the impurity `mode`, on the sector `to`.
pub(super) fn seed(
    space: &Space,
    mode: FactorId,
    add: bool,
    from: &Sector,
    to: &Sector,
    state: &[Complex],
) -> Vec<Complex> {
    let elem = if add {
        Elem::Create(mode)
    } else {
        Elem::Annihilate(mode)
    };
    let mut out = vec![Complex::ZERO; to.len()];
    for (col, &source) in from.states().iter().enumerate() {
        if state[col] == Complex::ZERO {
            continue;
        }
        let image = apply_elem(space, source, elem)
            .and_then(|(target, amplitude)| to.position(target).map(|row| (row, amplitude)));
        if let Some((row, amplitude)) = image {
            out[row] += state[col] * amplitude;
        }
    }
    out
}

/// The blocks of the Fock space of `space` the Hamiltonian
/// `hamiltonian` does not couple: the finest of the particle-number
/// sectors its terms keep, the sectors of `N_up` and `N_down` when every
/// term keeps both numbers, else those of `N`, else the two of the
/// fermion parity, else the whole space. An operator the space does not
/// hold is left to the diagonalization to report: the whole space is
/// returned.
///
/// # Errors
/// Returns the errors of `Sector::new` and `Sector::fermion_parity`.
pub(super) fn conserved_blocks(
    space: &Space,
    hamiltonian: &Expr,
) -> Result<Vec<BlockBasis>, Error> {
    // what the terms keep: the two spin-resolved numbers, the number and
    // its parity
    let (mut resolved, mut total, mut parity) = (true, true, true);
    for term in hamiltonian.terms().iter() {
        let (mut up, mut down) = (0isize, 0isize);
        for elem in &term.ops {
            let id = elem.factor();
            if id.index() >= space.n_factors() {
                return Ok(vec![BlockBasis::Fock(Sector::new(space, &[])?)]);
            }
            match (elem, space.factor(id)) {
                (Elem::Create(_), Factor::Fermion { spin: Spin::Up, .. }) => up += 1,
                (Elem::Annihilate(_), Factor::Fermion { spin: Spin::Up, .. }) => up -= 1,
                (
                    Elem::Create(_),
                    Factor::Fermion {
                        spin: Spin::Down, ..
                    },
                ) => down += 1,
                (
                    Elem::Annihilate(_),
                    Factor::Fermion {
                        spin: Spin::Down, ..
                    },
                ) => down -= 1,
                _ => {}
            }
        }
        resolved = resolved && up == 0 && down == 0;
        total = total && up + down == 0;
        parity = parity && (up + down) % 2 == 0;
    }
    // the fermions of the space, of the spin `of` or of any spin
    let fermions = |of: Option<Spin>| {
        (0..space.n_factors())
            .filter(|&k| {
                matches!(
                    space.factor(FactorId::new(k)),
                    Factor::Fermion { spin, .. } if of.is_none_or(|of| *spin == of)
                )
            })
            .count()
    };
    let mut sectors: Vec<Vec<Charge>> = Vec::new();
    if resolved {
        for up in 0..=fermions(Some(Spin::Up)) {
            for down in 0..=fermions(Some(Spin::Down)) {
                sectors.push(vec![Charge::NUp(up), Charge::NDown(down)]);
            }
        }
    } else if total {
        sectors = (0..=fermions(None))
            .map(|n| vec![Charge::NFermion(n)])
            .collect();
    } else if parity {
        let mut blocks = Vec::new();
        for even in [true, false] {
            let sector = Sector::fermion_parity(space, even)?;
            if !sector.is_empty() {
                blocks.push(BlockBasis::Fock(sector));
            }
        }
        return Ok(blocks);
    } else {
        sectors.push(Vec::new());
    }
    let mut blocks = Vec::new();
    for charges in &sectors {
        let sector = Sector::new(space, charges)?;
        if !sector.is_empty() {
            blocks.push(BlockBasis::Fock(sector));
        }
    }
    Ok(blocks)
}
