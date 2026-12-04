//
// Project : RustED (风荷)
// File    : tests/seth2016_table1.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the number of subspaces of the automatic partition against
//           Table 1 of Seth et al. for rotationally invariant Slater
//           Hamiltonians
//

//! The reference `tests/fixtures/external/seth2016_slater.json` is
//! written by `tools/external/triqs/build.sh`: the interaction tensors
//! come from the unmodified `U_matrix` module of TRIQS, the numbers of
//! subspaces from Table 1 of Seth et al. (arXiv:1507.00175). The test
//! is skipped when the file is missing.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use rusted::Complex;
use rusted::Elem;
use rusted::Expr;
use rusted::Factor;
use rusted::FactorId;
use rusted::Partition;
use rusted::PartitionOpts;
use rusted::Sector;
use rusted::Space;
use rusted::Spin;
use rusted::State;
use rusted::Term;

use rusted::apply_term;
use rusted::autopartition;

/// The reference file: its metadata and its models.
#[derive(Deserialize)]
struct Fixture {
    /// The metadata of the reference.
    meta: Meta,

    /// The models of Table 1.
    models: Vec<Slater>,
}

/// The metadata of the reference.
#[derive(Deserialize)]
struct Meta {
    /// The code the tensors come from.
    tool: String,

    /// The pinned commit of that code.
    commit: String,
}

/// One line of Table 1: a Slater Hamiltonian and its numbers of subspaces.
#[derive(Deserialize)]
struct Slater {
    /// The name of the model.
    name: String,

    /// The orbital angular momentum of the shell.
    l: usize,

    /// The basis of the orbitals, `spherical` or `cubic`.
    basis: String,

    /// The interaction tensor `u[a1][a2][a3][a4]`.
    u: Vec<Vec<Vec<Vec<f64>>>>,

    /// The number of subspaces found with the quantum numbers `N` and
    /// `Sz`.
    qn: usize,

    /// The number of subspaces found by the automatic partition.
    subspaces: usize,
}

/// The reference file, `None` when it is missing.
fn reference() -> Option<Fixture> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external/seth2016_slater.json");
    let text = fs::read_to_string(path).ok()?;
    let fixture: Fixture = serde_json::from_str(&text).expect("parse the reference");
    println!("{} at {}", fixture.meta.tool, fixture.meta.commit);
    Some(fixture)
}

/// The rotationally invariant Slater Hamiltonian of the shell of the
/// `model` on `2 l + 1` orbitals and two spins, the orbital `a` of the
/// spin `s` being the mode `2 a + s`:
/// `1/2 sum_{s1 s2} sum U[a1][a2][a3][a4] c^dag_{a1 s1} c^dag_{a2 s2} c_{a4 s2} c_{a3 s1}`.
fn hamiltonian(model: &Slater) -> (Space, Expr) {
    let n = 2 * model.l + 1;
    let factors: Vec<Factor> = (0..n)
        .flat_map(|orbital| {
            [Spin::Up, Spin::Down].map(|spin| Factor::Fermion {
                site: 0,
                orbital,
                spin,
            })
        })
        .collect();
    let space = Space::new(factors).expect("Space::new");
    let mode = |a: usize, spin: Spin| FactorId::new(2 * a + usize::from(spin == Spin::Down));
    for a in 0..n {
        for spin in [Spin::Up, Spin::Down] {
            let id = mode(a, spin);
            assert_eq!(
                space.factor(id),
                &Factor::Fermion {
                    site: 0,
                    orbital: a,
                    spin
                },
                "the modes are in order"
            );
        }
    }
    let mut terms = Vec::new();
    for s1 in [Spin::Up, Spin::Down] {
        for s2 in [Spin::Up, Spin::Down] {
            for a1 in 0..n {
                for a2 in 0..n {
                    for a3 in 0..n {
                        for a4 in 0..n {
                            let u = model.u[a1][a2][a3][a4];
                            if u.abs() < 1e-12 {
                                continue;
                            }
                            terms.push(Term::new(
                                Complex::from(0.5 * u),
                                vec![
                                    Elem::Create(mode(a1, s1)),
                                    Elem::Create(mode(a2, s2)),
                                    Elem::Annihilate(mode(a4, s2)),
                                    Elem::Annihilate(mode(a3, s1)),
                                ],
                            ));
                        }
                    }
                }
            }
        }
    }
    (space, Expr::from_terms(terms))
}

/// The automatic partition of the whole space under the Hamiltonian `h`.
fn partition(space: &Space, h: &Expr) -> Partition {
    let whole = Sector::new(space, &[]).expect("sector");
    autopartition(space, &[whole], h, &PartitionOpts::default()).expect("partition")
}

/// Whether the Hamiltonian `h` maps every state of a subspace of the
/// `partition` into the same subspace: the condition (1) of Seth et al.
fn invariant(space: &Space, h: &Expr, partition: &Partition) -> bool {
    (0..partition.len()).all(|k| {
        partition.subspace(k).iter().all(|&state| {
            h.terms
                .iter()
                .all(|term| match apply_term(space, state, &term.ops) {
                    Some((next, amplitude)) => {
                        amplitude * term.coef.at(0.0) == Complex::ZERO
                            || partition.position(next) == Some(k)
                    }
                    None => true,
                })
        })
    })
}

/// Whether every ladder operator of the `space` maps a state of each
/// subspace of the `partition` into one and the same subspace, and
/// reaches each subspace from states of at most one subspace: the
/// condition (2) of Seth et al., enforced by their zigzag.
fn ladder_operators_connect_the_subspaces_one_to_one(space: &Space, partition: &Partition) -> bool {
    let whole = Sector::new(space, &[]).expect("sector");
    (0..space.n_factors()).all(|k| {
        let id = FactorId::new(k);
        [Elem::Annihilate(id), Elem::Create(id)]
            .into_iter()
            .all(|elem| {
                let mut targets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); partition.len()];
                let mut sources: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); partition.len()];
                for &state in whole.states() {
                    let Some(from) = partition.position(state) else {
                        continue;
                    };
                    let Some((next, _)) = apply_term(space, state, &[elem]) else {
                        continue;
                    };
                    if let Some(to) = partition.position(next) {
                        targets[from].insert(to);
                        sources[to].insert(from);
                    }
                }
                let one = |sets: &[BTreeSet<usize>]| sets.iter().all(|set| set.len() <= 1);
                one(&targets) && one(&sources)
            })
    })
}

/// The number of `(N_up, N_down, M_L)` classes of the states of the
/// shell of `l` orbitals, the orbital `a` carrying the projection
/// `a - l`, and whether every subspace of the `partition` lies in one
/// class.
fn azimuthal_classes(space: &Space, l: usize, partition: &Partition) -> (usize, bool) {
    let class = |state: State| {
        let (mut up, mut down, mut m) = (0usize, 0usize, 0isize);
        for a in 0..2 * l + 1 {
            for spin in [Spin::Up, Spin::Down] {
                let id = FactorId::new(2 * a + usize::from(spin == Spin::Down));
                if (state >> space.bit_offset(id)) & 1 == 1 {
                    if spin == Spin::Up {
                        up += 1;
                    } else {
                        down += 1;
                    }
                    m += a as isize - l as isize;
                }
            }
        }
        (up, down, m)
    };
    let whole = Sector::new(space, &[]).expect("sector");
    let classes: BTreeSet<(usize, usize, isize)> =
        whole.states().iter().map(|&s| class(s)).collect();
    let whole = (0..partition.len()).all(|k| {
        let first = class(partition.subspace(k)[0]);
        partition.subspace(k).iter().all(|&s| class(s) == first)
    });
    (classes.len(), whole)
}

/// The two 5-orbital Slater Hamiltonians of Table 1: the automatic
/// partition finds the numbers of subspaces of Seth et al. In the
/// spherical basis the subspaces are the `(N_up, N_down, M_L)` classes,
/// as the Hamiltonian conserves the projection of the orbital momentum.
#[test]
fn five_orbital_slater_hamiltonians() {
    let Some(fixture) = reference() else {
        return;
    };
    for model in fixture.models.iter().filter(|model| model.l == 2) {
        let (space, h) = hamiltonian(model);
        assert_eq!(model.qn, 36, "{}", model.name);
        let partition = partition(&space, &h);
        assert_eq!(partition.len(), model.subspaces, "{}", model.name);
        assert!(invariant(&space, &h, &partition), "{}", model.name);
        assert!(
            ladder_operators_connect_the_subspaces_one_to_one(&space, &partition),
            "{}",
            model.name
        );
        let (classes, whole) = azimuthal_classes(&space, model.l, &partition);
        if model.basis == "spherical" {
            assert_eq!(classes, partition.len(), "{}", model.name);
            assert!(whole, "{}", model.name);
        }
        println!("{}: {} subspaces", model.name, partition.len());
    }
}

/// The two 7-orbital Slater Hamiltonians of Table 1: 16384 states.
#[test]
fn seven_orbital_slater_hamiltonians() {
    let Some(fixture) = reference() else {
        return;
    };
    for model in fixture.models.iter().filter(|model| model.l == 3) {
        let (space, h) = hamiltonian(model);
        assert_eq!(model.qn, 64, "{}", model.name);
        let partition = partition(&space, &h);
        assert_eq!(partition.len(), model.subspaces, "{}", model.name);
        assert!(invariant(&space, &h, &partition), "{}", model.name);
        assert!(
            ladder_operators_connect_the_subspaces_one_to_one(&space, &partition),
            "{}",
            model.name
        );
        let (classes, whole) = azimuthal_classes(&space, model.l, &partition);
        println!(
            "{}: {} subspaces, {} azimuthal classes, whole {}",
            model.name,
            partition.len(),
            classes,
            whole
        );
    }
}
