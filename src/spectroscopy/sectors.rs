//
// Project : RustED (风荷)
// File    : src/spectroscopy/sectors.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the sectors without and with a core hole of an X-ray
//           spectroscopy calculation
//

use crate::basis::{Factor, FactorId, Sector, Space, State};
use crate::error::Error;
use crate::ops::Expr;

use crate::spectroscopy::Transition;

/// The sectors of an X-ray spectroscopy calculation: those without a
/// core hole, the initial and final states, and those with one core
/// hole, the intermediate states. The core orbitals and the valence
/// orbitals are ordinary fermionic modes of the same `space`.
/// `valence_occupations` gives the numbers of valence electrons of the
/// initial states, group by group; the core shell is full there. The
/// absorption operator moves an electron from the core shell to the
/// valence orbitals, so an intermediate state has one valence electron
/// more: for every group that holds a valence orbital of the
/// `transition` and is not full, a sector with that group at one more
/// electron and the core shell at one less.
///
/// `h_initial` must close on the sector without a core hole and `h_hole`
/// on the sectors with one: a Hamiltonian that leaves them is refused.
/// The sectors with a core hole that `h_hole` couples are merged into
/// one closed block, the unit a diagonalization needs; the sectors
/// returned can be diagonalized on their own.
///
/// # Errors
/// Returns `Error::InvalidInput` for a transition naming a mode that is
/// not a fermion of `space`, a core orbital among the valence orbitals,
/// no valence group able to take the electron, a Hamiltonian that does
/// not close on its sectors (the errors of `Sector::from_occupations`
/// for valence groups that do not cover the modes with the core shell),
/// and the errors of `Sector::from_occupations` and of
/// `Expr::transitions`.
pub fn spectroscopy_sectors(
    space: &Space,
    h_initial: &Expr,
    h_hole: &Expr,
    transition: &Transition,
    valence_occupations: &[(&[FactorId], usize)],
) -> Result<(Vec<Sector>, Vec<Sector>), Error> {
    let n = space.n_factors();
    for id in transition.core.iter().chain(&transition.valence) {
        if id.index() >= n || !matches!(space.factor(*id), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "spectroscopy_sectors: the mode {} is not a fermion of the space",
                id.index()
            )));
        }
    }
    if transition
        .valence
        .iter()
        .any(|id| transition.core.contains(id))
    {
        return Err(Error::InvalidInput(
            "spectroscopy_sectors: a core orbital is among the valence orbitals".to_owned(),
        ));
    }
    // the sector without a core hole: the valence occupations and the
    // full core shell
    let mut groups: Vec<(&[FactorId], usize)> = valence_occupations.to_vec();
    groups.push((transition.core.as_slice(), transition.core.len()));
    let initial = Sector::from_occupations(space, &groups)?;
    let left = initial.leaking(space, std::slice::from_ref(h_initial))?;
    if left != 0 {
        return Err(Error::InvalidInput(format!(
            "spectroscopy_sectors: h_initial leaves the sector without a core hole, {left} pairs"
        )));
    }
    // the sectors with one core hole: one valence electron more in
    // every reachable group that is not full, one electron less in the
    // core shell
    let mut holes = Vec::new();
    for (reached, &(modes, k)) in valence_occupations.iter().enumerate() {
        if k == modes.len() || !modes.iter().any(|id| transition.valence.contains(id)) {
            continue;
        }
        let mut groups: Vec<(&[FactorId], usize)> = valence_occupations
            .iter()
            .enumerate()
            .map(|(g, &(modes, k))| (modes, if g == reached { k + 1 } else { k }))
            .collect();
        groups.push((transition.core.as_slice(), transition.core.len() - 1));
        holes.push(Sector::from_occupations(space, &groups)?);
    }
    if holes.is_empty() {
        return Err(Error::InvalidInput(
            "spectroscopy_sectors: no valence group of the initial states can take the electron"
                .to_owned(),
        ));
    }
    let mut union: Vec<State> = holes
        .iter()
        .flat_map(|sector| sector.states().iter().copied())
        .collect();
    union.sort_unstable();
    union.dedup();
    let union = Sector::from_sorted(union);
    let left = union.leaking(space, std::slice::from_ref(h_hole))?;
    if left != 0 {
        return Err(Error::InvalidInput(format!(
            "spectroscopy_sectors: h_hole leaves the sectors with one core hole, {left} pairs"
        )));
    }
    // the index of the sector with a core hole holding each state of the
    // union
    let owner: Vec<usize> = union
        .states()
        .iter()
        .map(|&state| {
            holes
                .iter()
                .position(|sector| sector.position(state).is_some())
                .expect("a state of one of the sectors")
        })
        .collect();
    // the sectors `h_hole` couples share a root
    let mut parent: Vec<usize> = (0..holes.len()).collect();
    for (i, sector) in holes.iter().enumerate() {
        let table = h_hole.transitions(space, sector, &union, 0.0)?;
        for entry in table.entries() {
            let (a, b) = (root(&mut parent, i), root(&mut parent, owner[entry.row]));
            parent[a] = b;
        }
    }
    let mut blocks: Vec<(usize, Vec<State>)> = Vec::new();
    for (i, sector) in holes.iter().enumerate() {
        let top = root(&mut parent, i);
        match blocks.iter_mut().find(|(r, _)| *r == top) {
            Some((_, states)) => states.extend_from_slice(sector.states()),
            None => blocks.push((top, sector.states().to_vec())),
        }
    }
    let holes = blocks
        .into_iter()
        .map(|(_, states)| Sector::from_sorted(states))
        .collect();
    Ok((vec![initial], holes))
}

/// The root of `i` in the union forest `parent`, the path compressed.
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::basis::Spin;
    use crate::dense::eigh;
    use crate::diagonalization::{DiagOpts, Diagonalized, diagonalize};
    use crate::ops::{Elem, Term};
    use crate::spectroscopy::TransitionKind;
    use crate::symmetry::BlockBasis;

    /// A space of `n` fermionic modes on one site, `orbital` the index.
    fn space(n: usize) -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..n).map(FactorId::new).collect();
        let factors = (0..n)
            .map(|orbital| Factor::Fermion {
                site: 0,
                orbital,
                spin: Spin::Up,
            })
            .collect();
        (Space::new(factors).expect("Space::new"), ids)
    }

    /// `coef` times the number operator of the mode `a`.
    fn number(coef: f64, a: usize) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            vec![Elem::Number(FactorId::new(a))],
        )])
    }

    /// `coef` times the product of the number operators of `a` and `b`.
    fn pair(coef: f64, a: usize, b: usize) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            vec![
                Elem::Number(FactorId::new(a)),
                Elem::Number(FactorId::new(b)),
            ],
        )])
    }

    /// `t c_a^dag c_b + t c_b^dag c_a`.
    fn hopping(t: f64, a: usize, b: usize) -> Expr {
        let term = |create: usize, annihilate: usize| {
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(FactorId::new(create)),
                    Elem::Annihilate(FactorId::new(annihilate)),
                ],
            )
        };
        Expr::from_terms(vec![term(a, b), term(b, a)])
    }

    /// The dipole transition of unit radial element between the core
    /// modes `core` and the valence modes `valence`.
    fn transition(core: &[usize], valence: &[usize]) -> Transition {
        Transition {
            core: core.iter().map(|&a| FactorId::new(a)).collect(),
            valence: valence.iter().map(|&a| FactorId::new(a)).collect(),
            kind: TransitionKind::Dipole { radial: 1.0 },
        }
    }

    /// The eigenvalues of the spectrum, all blocks together, ascending.
    fn levels(spectrum: &Diagonalized) -> Vec<f64> {
        let mut all: Vec<f64> = spectrum
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// A closed atomic Hamiltonian passes: one valence orbital with two
    /// spins over a core orbital with two spins, a core-valence Coulomb
    /// repulsion in the intermediate states.
    #[test]
    fn closed_atomic_hamiltonians_pass() {
        let (space, ids) = space(4);
        let h_initial =
            number(-1.0, 0) + number(-1.0, 1) + pair(4.0, 0, 1) + number(-5.0, 2) + number(-5.0, 3);
        let core_valence = pair(2.0, 0, 2) + pair(2.0, 0, 3) + pair(2.0, 1, 2) + pair(2.0, 1, 3);
        let h_hole = h_initial.clone() + core_valence;
        let t = transition(&[2, 3], &[0, 1]);
        let valence: [&[FactorId]; 1] = [&ids[..2]];
        let (initial, holes) =
            spectroscopy_sectors(&space, &h_initial, &h_hole, &t, &[(valence[0], 1)])
                .expect("sectors");
        assert_eq!(initial.len(), 1);
        // one valence electron over a full core shell of two
        assert_eq!(initial[0].len(), 2);
        // two valence electrons over a core hole
        assert_eq!(holes.len(), 1);
        assert_eq!(holes[0].len(), 2);
        for state in holes[0].states() {
            assert_eq!(state.count_ones(), 3);
        }
    }

    /// A core-valence hybridization leaves the sectors: refused for the
    /// initial states and for the intermediate ones.
    #[test]
    fn a_core_valence_hybridization_is_refused() {
        let (space, ids) = space(4);
        let atomic = number(-1.0, 0) + number(-1.0, 1) + number(-5.0, 2) + number(-5.0, 3);
        let t = transition(&[2, 3], &[0, 1]);
        let valence: [&[FactorId]; 1] = [&ids[..2]];
        let mixed_initial = atomic.clone() + hopping(0.3, 0, 2);
        let err = spectroscopy_sectors(&space, &mixed_initial, &atomic, &t, &[(valence[0], 1)])
            .expect_err("h_initial leaves");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let mixed_hole = atomic.clone() + hopping(0.3, 1, 3);
        let err = spectroscopy_sectors(&space, &atomic, &mixed_hole, &t, &[(valence[0], 1)])
            .expect_err("h_hole leaves");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let err = spectroscopy_sectors(&space, &atomic, &atomic, &t, &[(valence[0], 2)])
            .expect_err("a full valence shell");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The absorption operator maps an initial state entirely into the
    /// sectors with one core hole: the particle number is conserved and
    /// `Diagonalized::cross` does not refuse it.
    #[test]
    fn the_absorption_stays_inside_the_intermediate_states() {
        let (space, _) = space(2);
        let h = number(-1.0, 0) + number(-5.0, 1);
        let t = transition(&[1], &[0]);
        let empty: [&[FactorId]; 1] = [&[FactorId::new(0)]];
        let (initial, holes) =
            spectroscopy_sectors(&space, &h, &h, &t, &[(empty[0], 0)]).expect("sectors");
        assert_eq!(initial[0].states(), &[0b10]);
        assert_eq!(holes[0].states(), &[0b01]);
        let opts = DiagOpts::default();
        let first = diagonalize(&h, &space, &[BlockBasis::Fock(initial[0].clone())], &opts)
            .expect("initial spectrum");
        let second = diagonalize(&h, &space, &[BlockBasis::Fock(holes[0].clone())], &opts)
            .expect("intermediate spectrum");
        let d = Expr::from_terms(vec![Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        )]);
        let found = first.cross(&second, &d, 0, 0.0).expect("cross");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0);
        assert_eq!(found[0].1.nrows(), 1);
        assert_eq!(found[0].1.ncols(), 1);
        assert!((found[0].1.get(0, 0) - Complex::ONE).abs() <= 1e-13);
    }

    /// Two reachable valence groups whose intermediate sectors `h_hole`
    /// couples come back as one closed block: it diagonalizes on its
    /// own and its levels are those of the dense matrix on the union of
    /// the two sectors.
    #[test]
    fn coupled_intermediate_sectors_form_one_block() {
        let (space, ids) = space(6);
        // the valence groups `{0, 1}` and `{2, 3}`, the core shell `{4, 5}`,
        // both groups empty in the initial states: the hopping of the
        // one valence electron between the groups stays in the sectors
        // with a core hole
        let h_initial = number(-1.0, 0)
            + number(-1.0, 1)
            + number(-0.5, 2)
            + number(-0.5, 3)
            + number(-5.0, 4)
            + number(-5.0, 5);
        let t = transition(&[4, 5], &[0, 1, 2, 3]);
        let valence: [(&[FactorId], usize); 2] = [(&ids[..2], 0), (&ids[2..4], 0)];
        // without a coupling the two sectors stay apart
        let (initial, apart) =
            spectroscopy_sectors(&space, &h_initial, &h_initial, &t, &valence).expect("sectors");
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].len(), 1);
        assert_eq!(initial[0].state(0), 0b110000);
        assert_eq!(apart.len(), 2);
        assert_eq!((apart[0].len(), apart[1].len()), (4, 4));
        // a hopping between the groups couples them
        let h_hole = h_initial.clone() + hopping(0.7, 0, 2);
        let (_, joined) =
            spectroscopy_sectors(&space, &h_initial, &h_hole, &t, &valence).expect("sectors");
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].len(), 8);
        let opts = DiagOpts::default();
        let spectrum = diagonalize(
            &h_hole,
            &space,
            &[BlockBasis::Fock(joined[0].clone())],
            &opts,
        )
        .expect("spectrum");
        // the independent reference: the dense matrix on the union of the
        // two sectors built apart
        let mut union: Vec<State> = apart
            .iter()
            .flat_map(|sector| sector.states().iter().copied())
            .collect();
        union.sort_unstable();
        let union = Sector::from_sorted(union);
        assert_eq!(union.len(), 8);
        let dense = h_hole
            .assemble(&space, &union, &union, 0.0)
            .expect("assemble");
        let reference = eigh(&dense).expect("eigh").0;
        let found = levels(&spectrum);
        assert_eq!(found.len(), reference.len());
        for (x, y) in found.iter().zip(&reference) {
            assert!(
                (x - y).abs() <= 1e-12 * (1.0 + y.abs()),
                "{found:?} vs {reference:?}"
            );
        }
    }

    /// The charges of the sectors with a core hole are those of the
    /// absorption: one valence electron more, one core electron less.
    #[test]
    fn the_charges_follow_the_absorption() {
        let (space, ids) = space(6);
        let h = number(-1.0, 0)
            + number(-1.0, 1)
            + number(-0.5, 2)
            + number(-0.5, 3)
            + number(-5.0, 4)
            + number(-5.0, 5);
        let t = transition(&[4, 5], &[2, 3]);
        let valence: [(&[FactorId], usize); 2] = [(&ids[..2], 2), (&ids[2..4], 1)];
        let (initial, holes) = spectroscopy_sectors(&space, &h, &h, &t, &valence).expect("sectors");
        // the full first group cannot take the electron: one sector only
        assert_eq!(holes.len(), 1);
        assert_eq!(
            initial[0]
                .states()
                .iter()
                .filter(|s| s.count_ones() == 5)
                .count(),
            initial[0].len()
        );
        for state in holes[0].states() {
            let core = (0..2).filter(|k| state >> (4 + k) & 1 == 1).count();
            let second = (0..2).filter(|k| state >> (2 + k) & 1 == 1).count();
            assert_eq!((core, second), (1, 2));
        }
    }
}
