//
// Project : RustED (风荷)
// File    : src/xray/sectors.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the sectors without and with a core hole of an X-ray
//           spectroscopy calculation
//

use fir::combinatorics::DisjointSets;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Sector, Space, State};
use crate::operators::Expr;
use crate::xray::Transition;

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
/// electron and the core shell at one less. The factors of the `space`
/// that are no fermions, the bosons such as phonons, are free: every
/// level of theirs belongs to the sectors without and with a core
/// hole, their Hamiltonian being part of `h_initial` and of `h_hole`.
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
/// for valence groups that do not
/// cover the fermionic modes with the core shell),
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
    let union = Sector::from_sorted(space, union);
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
    let mut sets = DisjointSets::new(holes.len());
    for (i, sector) in holes.iter().enumerate() {
        let table = h_hole.transitions(space, sector, &union, 0.0)?;
        for entry in table.entries() {
            sets.union(i, owner[entry.row]);
        }
    }
    let mut blocks: Vec<(usize, Vec<State>)> = Vec::new();
    for (i, sector) in holes.iter().enumerate() {
        let top = sets.find(i);
        match blocks.iter_mut().find(|(r, _)| *r == top) {
            Some((_, states)) => states.extend_from_slice(sector.states()),
            None => blocks.push((top, sector.states().to_vec())),
        }
    }
    let holes = blocks
        .into_iter()
        .map(|(_, states)| Sector::from_sorted(space, states))
        .collect();
    Ok((vec![initial], holes))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use fir::math::{max_abs_diff_real, stepped_grid};

    use crate::blocks::BlockBasis;
    use crate::dense::MatrixExt;
    use crate::diagonalization::{DiagonalizationOpts, Diagonalized};
    use crate::hilbert::{Charge, Spin};
    use crate::krylov::ResolventOpts;
    use crate::lineshape::Broadening;
    use crate::operators::{Elem, Term};
    use crate::thermal::ThermalState;
    use crate::xray::{
        CoreHolePhonon, LineWidth, RixsOpts, SpectralCurve2D, TransientState, TransitionKind,
        ValenceShell, XasOpts,
    };

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::lineshape::profile;
    use crate::testing::{number_operator, pair};
    use crate::xray::{
        rixs, rixs_lanczos, rixs_transient, xas, xas_lanczos, xas_transient, xas_vibronic,
    };

    /// The inverse temperature of the ion in its lowest state with the
    /// phonon in its vacuum: the first phonon level lies `0.5` above it.
    const COLD: f64 = 80.0;

    /// The inverse temperature of the ion with its phonon excited: the
    /// first phonon level carries the weight `e^{-2.5}`.
    const WARM: f64 = 5.0;

    /// The frequency of the phonon.
    const OMEGA: f64 = 0.5;

    /// The coupling of the phonon to the number of core holes,
    /// `g = (M / OMEGA)^2 = 0.64`.
    const COUPLING: f64 = 0.4;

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
            valence_shell: ValenceShell::Complete,
        }
    }

    /// The eigenvalues of the spectrum, all blocks together, ascending.
    fn levels(spectrum: &Diagonalized) -> Vec<f64> {
        let mut all: Vec<f64> = spectrum
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// The four modes of the ion: a valence level and a core level, two
    /// spins each, on the site `0`.
    fn ion() -> Vec<Factor> {
        [
            (0, Spin::Up),
            (0, Spin::Down),
            (1, Spin::Up),
            (1, Spin::Down),
        ]
        .into_iter()
        .map(|(orbital, spin)| Factor::Fermion {
            site: 0,
            orbital,
            spin,
        })
        .collect()
    }

    /// The levels of the ion: the valence one at `1` and the core one at
    /// `-4`, `n_v - 4 n_c` on the modes `(0, 1)` and `(2, 3)`.
    fn levels_of_the_ion() -> Expr {
        let mut terms = Vec::new();
        for (id, level) in [(0, 1.0), (1, 1.0), (2, -4.0), (3, -4.0)] {
            terms.push(Term::new(
                Complex::from(level),
                vec![Elem::Number(FactorId::new(id))],
            ));
        }
        Expr::from_terms(terms)
    }

    /// The absorption of the valence level over the core level,
    /// `c_v^dag c_c` for each spin.
    fn absorption() -> Expr {
        Expr::from_terms(
            (0..2)
                .map(|s| {
                    Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(FactorId::new(s)),
                            Elem::Annihilate(FactorId::new(s + 2)),
                        ],
                    )
                })
                .collect(),
        )
    }

    /// The space of the ion with a boson of the occupations `0..=n_max`
    /// on the site `1`, the mode `4`, its Hamiltonian
    /// `n_v - 4 n_c + OMEGA b^dag b + M n_h (b^dag + b)`, `n_h` the number
    /// of core holes, and the transition of the absorption.
    fn phonon(n_max: usize, m: f64) -> (Space, Expr, Transition) {
        let mut factors = ion();
        factors.push(Factor::Boson {
            site: 1,
            orbital: 0,
            n_max,
        });
        let space = Space::new(factors).expect("Space::new");
        let boson = FactorId::new(4);
        let mut terms = vec![Term::new(Complex::from(OMEGA), vec![Elem::Number(boson)])];
        for b in [Elem::Annihilate(boson), Elem::Create(boson)] {
            // `M (2 - n_c up - n_c down) (b^dag + b)`
            terms.push(Term::new(Complex::from(2.0 * m), vec![b]));
            for core in [2, 3] {
                terms.push(Term::new(
                    Complex::from(-m),
                    vec![Elem::Number(FactorId::new(core)), b],
                ));
            }
        }
        let h = levels_of_the_ion() + Expr::from_terms(terms);
        let transition = Transition {
            core: vec![FactorId::new(2), FactorId::new(3)],
            valence: vec![FactorId::new(0), FactorId::new(1)],
            kind: TransitionKind::Dipole { radial: 1.0 },
            valence_shell: ValenceShell::Complete,
        };
        (space, h, transition)
    }

    /// The sectors `spectroscopy_sectors` gives for the ion with one
    /// valence electron: the Fock blocks of the states without and with
    /// a core hole, every occupation of the boson in each.
    fn blocks_of(
        space: &Space,
        h: &Expr,
        transition: &Transition,
    ) -> (Vec<BlockBasis>, Vec<BlockBasis>) {
        let (first, holes) = spectroscopy_sectors(
            space,
            h,
            h,
            transition,
            &[(transition.valence.as_slice(), 1)],
        )
        .expect("sectors");
        let blocks = |sectors: &[Sector]| -> Vec<BlockBasis> {
            sectors.iter().cloned().map(BlockBasis::Fock).collect()
        };
        (blocks(&first), blocks(&holes))
    }

    /// The three fermions of the ion split by the number of core holes:
    /// the states without one, one valence electron and the full core
    /// shell, and those with one, two valence electrons, every occupation
    /// of the boson in both.
    fn split(space: &Space) -> (Sector, Sector) {
        let all = Sector::new(space, &[Charge::NFermion(3)]).expect("sector");
        let (mut filled, mut one_hole) = (Vec::new(), Vec::new());
        for &state in all.states() {
            let holes = (2..4)
                .filter(|&id| state >> space.bit_offset(FactorId::new(id)) & 1 == 0)
                .count();
            match holes {
                0 => filled.push(state),
                1 => one_hole.push(state),
                _ => {}
            }
        }
        (
            Sector::from_sorted(space, filled),
            Sector::from_sorted(space, one_hole),
        )
    }

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// value of `expected`, pair by pair.
    fn close(found: impl Iterator<Item = f64>, expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        found
            .zip(expected)
            .all(|(a, &b)| (a - b).abs() <= tolerance * peak)
    }

    /// The thermal state of `h` on the `blocks` at the inverse
    /// temperature `beta`.
    fn thermal(h: &Expr, space: &Space, blocks: &[BlockBasis], beta: f64) -> ThermalState {
        ThermalState::new(
            diagonalize(h, space, blocks, &DiagonalizationOpts::default()).expect("diagonalized"),
            beta,
        )
        .expect("thermal")
    }

    /// The options of a RIXS spectrum of the ion: the incident energies
    /// about the absorption at `5`, the losses from `-1` to `2`.
    fn rixs_options() -> RixsOpts {
        RixsOpts {
            omega_in: stepped_grid(3.6, 0.05, 44),
            loss: stepped_grid(-1.0, 0.05, 61),
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.06),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        }
    }

    /// The Kramers-Heisenberg sum on dense matrices over the whole
    /// sectors, independent of the blocks and of the transition tables:
    /// the eigenbases of the two sectors from the dense Hamiltonians and
    /// the absorption between the Fock states.
    fn dense_rixs(
        space: &Space,
        h: &Expr,
        d: &Expr,
        ground: &Sector,
        excited: &Sector,
        beta: f64,
        opts: &RixsOpts,
    ) -> SpectralCurve2D {
        let (hi, hh) = (
            h.assemble(space, ground, ground, 0.0).expect("assemble"),
            h.assemble(space, excited, excited, 0.0).expect("assemble"),
        );
        // the absorption lifts the states without a core hole into the
        // ones with one, the emission brings them back
        let absorb = d.assemble(space, ground, excited, 0.0).expect("assemble");
        let emit = d
            .dagger()
            .assemble(space, excited, ground, 0.0)
            .expect("assemble");
        let (ei, vi) = eigh(&hi).expect("eigh");
        let (eh, vh) = eigh(&hh).expect("eigh");
        // in the eigenbases: `V_g^dag D_out V_h` and `V_h^dag D_in V_g`
        let emit = vi.adjoint().matmul(&emit).matmul(&vh);
        let absorb = vh.adjoint().matmul(&absorb).matmul(&vi);
        let emin = ei.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = ei.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            for (m, &w) in weights.iter().enumerate() {
                for (f, &ef) in ei.iter().enumerate() {
                    let mut amplitude = Complex::ZERO;
                    for (n, &en) in eh.iter().enumerate() {
                        let denominator =
                            Complex::new(omega - opts.edge - en + ei[m], opts.gamma_h);
                        amplitude += emit.get(f, n)
                            * absorb.get(n, m)
                            * denominator.conj()
                            * (1.0 / denominator.abs_sqr());
                    }
                    let loss = ef - ei[m];
                    if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                        continue;
                    }
                    for (j, &ell) in opts.loss.iter().enumerate() {
                        intensity[i][j] +=
                            w / z * amplitude.abs_sqr() * profile(opts.broadening, ell - loss);
                    }
                }
            }
        }
        SpectralCurve2D {
            omega_in: opts.omega_in.clone(),
            loss: opts.loss.clone(),
            intensity,
        }
    }

    /// A closed atomic Hamiltonian passes: one valence orbital with two
    /// spins over a core orbital with two spins, a core-valence Coulomb
    /// repulsion in the intermediate states.
    #[test]
    fn closed_atomic_hamiltonians_pass() {
        let (space, ids) = space(4);
        let h_initial = number_operator(-1.0, 0)
            + number_operator(-1.0, 1)
            + pair(4.0, 0, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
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
        let h_initial = number_operator(-1.0, 0)
            + number_operator(-1.0, 1)
            + number_operator(-0.5, 2)
            + number_operator(-0.5, 3)
            + number_operator(-5.0, 4)
            + number_operator(-5.0, 5);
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
        let opts = DiagonalizationOpts::default();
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
        let union = Sector::from_sorted(&space, union);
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

    /// A core-valence hybridization leaves the sectors: refused for the
    /// initial states and for the intermediate ones.
    #[test]
    fn a_core_valence_hybridization_is_refused() {
        let (space, ids) = space(4);
        let atomic = number_operator(-1.0, 0)
            + number_operator(-1.0, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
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

    /// A boson lies in no group: the sectors of `spectroscopy_sectors`
    /// hold every occupation of it, the states without a core hole and
    /// those with one being the states of the charges of the fermions
    /// split by the core shell, eight each for four occupations of the
    /// boson, and the Hamiltonian with the coupling to the core hole
    /// closes on both.
    #[test]
    fn a_boson_is_free_in_every_sector() {
        let (space, h, transition) = phonon(3, COUPLING);
        let (first, holes) = blocks_of(&space, &h, &transition);
        assert_eq!(first.len(), 1);
        assert_eq!(holes.len(), 1);
        let (filled, one_hole) = split(&space);
        assert_eq!(filled.len(), 2 * 4);
        assert_eq!(one_hole.len(), 2 * 4);
        let states = |block: &BlockBasis| match block {
            BlockBasis::Fock(sector) => sector.states().to_vec(),
            BlockBasis::Projected(_) => panic!("a Fock block"),
        };
        assert_eq!(states(&first[0]), filled.states());
        assert_eq!(states(&holes[0]), one_hole.states());
        let a =
            diagonalize(&h, &space, &first, &DiagonalizationOpts::default()).expect("diagonalized");
        let b =
            diagonalize(&h, &space, &holes, &DiagonalizationOpts::default()).expect("diagonalized");
        assert_eq!(levels(&a).len(), 8);
        assert_eq!(levels(&b).len(), 8);
    }

    /// The charges of the sectors with a core hole are those of the
    /// absorption: one valence electron more, one core electron less.
    #[test]
    fn the_charges_follow_the_absorption() {
        let (space, ids) = space(6);
        let h = number_operator(-1.0, 0)
            + number_operator(-1.0, 1)
            + number_operator(-0.5, 2)
            + number_operator(-0.5, 3)
            + number_operator(-5.0, 4)
            + number_operator(-5.0, 5);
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

    /// The absorption operator maps an initial state entirely into the
    /// sectors with one core hole: the particle number is conserved and
    /// `Diagonalized::cross` does not refuse it.
    #[test]
    fn the_absorption_stays_inside_the_intermediate_states() {
        let (space, _) = space(2);
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let t = transition(&[1], &[0]);
        let empty: [&[FactorId]; 1] = [&[FactorId::new(0)]];
        let (initial, holes) =
            spectroscopy_sectors(&space, &h, &h, &t, &[(empty[0], 0)]).expect("sectors");
        assert_eq!(initial[0].states(), &[0b10]);
        assert_eq!(holes[0].states(), &[0b01]);
        let opts = DiagonalizationOpts::default();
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

    /// The absorption of the ion with the phonon of the coupling
    /// `g = 0.4` to the core hole, on the sectors of
    /// `spectroscopy_sectors`, is the absorption on the states split
    /// by hand, within `1e-10`, and the Franck-Condon series of
    /// `xas_vibronic`, within `1e-6` of the truncation of the series at
    /// twelve occupations of the boson.
    #[test]
    fn the_absorption_with_the_phonon_is_the_franck_condon_series() {
        // the coupling of the plan, `g = 0.4`
        let m = 0.4_f64.sqrt() * OMEGA;
        let (space, h, transition) = phonon(12, m);
        let d = absorption();
        let (first, holes) = blocks_of(&space, &h, &transition);
        let initial = thermal(&h, &space, &first, COLD);
        let hole =
            diagonalize(&h, &space, &holes, &DiagonalizationOpts::default()).expect("diagonalized");
        let opts = XasOpts {
            omega: (0..401).map(|k| 3.5 + 0.01 * k as f64).collect(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
        };
        let found = xas(&initial, &hole, &d, &opts).expect("xas");
        // the states of three fermions split by the core shell
        let (filled, one_hole) = split(&space);
        let explicit = thermal(&h, &space, &[BlockBasis::Fock(filled)], COLD);
        let hole_explicit = diagonalize(
            &h,
            &space,
            &[BlockBasis::Fock(one_hole)],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalized");
        let expected = xas(&explicit, &hole_explicit, &d, &opts).expect("xas");
        let gap = max_abs_diff_real(&found.intensity, &expected.intensity);
        assert!(gap <= 1e-10, "the states split by hand: {gap:e}");
        // the series of the ion without the boson
        let bare = Space::new(ion()).expect("Space::new");
        let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
        let a = BlockBasis::Fock(
            Sector::from_occupations(&bare, &[(valence, 1), (core, 2)]).expect("sector"),
        );
        let b = BlockBasis::Fock(
            Sector::from_occupations(&bare, &[(valence, 2), (core, 1)]).expect("sector"),
        );
        let electronic = levels_of_the_ion();
        let ion = thermal(&electronic, &bare, &[a], COLD);
        let ion_hole = diagonalize(&electronic, &bare, &[b], &DiagonalizationOpts::default())
            .expect("diagonalized");
        let series = xas_vibronic(
            &ion,
            &ion_hole,
            &d,
            &CoreHolePhonon {
                omega0: OMEGA,
                coupling: m,
                n_max: 13,
            },
            &opts,
        )
        .expect("the series");
        let gap = max_abs_diff_real(&found.intensity, &series.intensity);
        assert!(gap <= 1e-6, "the Franck-Condon series: {gap:e}");
    }

    /// The RIXS of the ion with its phonon excited is the
    /// Kramers-Heisenberg sum on dense matrices over the whole sectors,
    /// within `1e-10` of the peak, and the phonon leaves its sidebands:
    /// where the elastic line is largest the loss of one phonon carries
    /// a tenth of it at least.
    #[test]
    fn the_ion_with_the_phonon_scatters_as_the_dense_sum() {
        let (space, h, transition) = phonon(6, COUPLING);
        let d = absorption();
        let (first, holes) = blocks_of(&space, &h, &transition);
        let initial = thermal(&h, &space, &first, WARM);
        let hole =
            diagonalize(&h, &space, &holes, &DiagonalizationOpts::default()).expect("diagonalized");
        let opts = rixs_options();
        let found = rixs(&initial, &hole, &d, &d.dagger(), &opts).expect("rixs");
        let (filled, one_hole) = split(&space);
        let expected = dense_rixs(&space, &h, &d, &filled, &one_hole, WARM, &opts);
        let flat: Vec<f64> = expected.intensity.iter().flatten().copied().collect();
        assert!(
            close(
                found.intensity.iter().flatten().copied(),
                flat.as_slice(),
                1e-10
            ),
            "the dense sum"
        );
        // the elastic line is the loss `0`, the first sideband the loss `OMEGA`
        let (elastic, sideband) = (20, 30);
        let at = (0..opts.omega_in.len())
            .max_by(|&i, &j| found.intensity[i][elastic].total_cmp(&found.intensity[j][elastic]))
            .expect("an incident energy");
        let (one, top) = (found.intensity[at][sideband], found.intensity[at][elastic]);
        assert!(top > 0.1, "the elastic line {top}");
        assert!(
            one > 0.1 * top,
            "the loss of one phonon {one} against the elastic line {top}"
        );
    }

    /// The Lanczos paths take the phonon: `xas_lanczos` and
    /// `rixs_lanczos` on the sectors with the boson are the spectra of
    /// the diagonalization, within `1e-9` of the peak.
    #[test]
    fn the_lanczos_paths_take_the_phonon() {
        let (space, h, transition) = phonon(6, COUPLING);
        let d = absorption();
        let (first, holes) = blocks_of(&space, &h, &transition);
        let initial = thermal(&h, &space, &first, WARM);
        let hole =
            diagonalize(&h, &space, &holes, &DiagonalizationOpts::default()).expect("diagonalized");
        let lanczos = ResolventOpts {
            tolerance: 1e-11,
            krylov: 14,
            ..ResolventOpts::default()
        };
        let xas_opts = XasOpts {
            omega: (0..301).map(|k| 3.5 + 0.01 * k as f64).collect(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.05),
            width: LineWidth::Constant,
        };
        let expected = xas(&initial, &hole, &d, &xas_opts).expect("xas");
        let found = xas_lanczos(&initial, &h, &space, &holes, &d, &xas_opts, &lanczos)
            .expect("the Lanczos path");
        assert!(
            close(found.intensity.iter().copied(), &expected.intensity, 1e-9),
            "the absorption"
        );
        let opts = rixs_options();
        let expected = rixs(&initial, &hole, &d, &d.dagger(), &opts).expect("rixs");
        let found = rixs_lanczos(
            &initial,
            &h,
            &space,
            &holes,
            &d,
            &d.dagger(),
            &opts,
            &lanczos,
        )
        .expect("the Lanczos path");
        let flat: Vec<f64> = expected.intensity.iter().flatten().copied().collect();
        assert!(
            close(
                found.intensity.iter().flatten().copied(),
                flat.as_slice(),
                1e-9
            ),
            "the scattering"
        );
    }

    /// The transient spectra take the phonon: for the density matrix of
    /// the eigenstates of the ion with their Boltzmann weights, a diagonal
    /// matrix, `xas_transient` and `rixs_transient` are the spectra of the
    /// thermal state without any state cut off, within `1e-10` of the
    /// peak.
    #[test]
    fn the_transient_spectra_take_the_phonon() {
        let (space, h, transition) = phonon(6, COUPLING);
        let d = absorption();
        let (first, holes) = blocks_of(&space, &h, &transition);
        let initial = thermal(&h, &space, &first, WARM);
        let hole =
            diagonalize(&h, &space, &holes, &DiagonalizationOpts::default()).expect("diagonalized");
        let z = initial.shifted_partition_function();
        let mut states = Vec::new();
        for (b, block) in initial.diagonalized().blocks().iter().enumerate() {
            for (m, &weight) in initial.weights(b).iter().enumerate() {
                let psi: Vec<Complex> = (0..block.evecs.nrows())
                    .map(|r| block.evecs.get(r, m))
                    .collect();
                states.push((weight / z, b, psi));
            }
        }
        let rho = TransientState::from_states(initial.diagonalized().clone(), states)
            .expect("the transient state");
        let xas_opts = XasOpts {
            omega: (0..301).map(|k| 3.5 + 0.01 * k as f64).collect(),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.05),
            width: LineWidth::Constant,
        };
        let found = xas_transient(&rho, &hole, &d, &xas_opts).expect("the transient");
        let expected = xas(&initial, &hole, &d, &xas_opts).expect("xas");
        assert!(
            close(found.intensity.iter().copied(), &expected.intensity, 1e-10),
            "the absorption"
        );
        let opts = rixs_options();
        let found = rixs_transient(&rho, &hole, &d, &d.dagger(), &opts).expect("the transient");
        let expected = rixs(&initial, &hole, &d, &d.dagger(), &opts).expect("rixs");
        let flat: Vec<f64> = expected.intensity.iter().flatten().copied().collect();
        assert!(
            close(
                found.intensity.iter().flatten().copied(),
                flat.as_slice(),
                1e-10
            ),
            "the scattering"
        );
    }
}
