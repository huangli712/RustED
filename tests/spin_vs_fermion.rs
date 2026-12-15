//
// Project : RustED (风荷)
// File    : tests/spin_vs_fermion.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spin-1/2 Heisenberg model on spin sites against its
//           image on fermionic spin orbitals by the Jordan-Wigner
//           mapping, and against the free fermions of the XX chain
//

use std::f64::consts::PI;

use fir::complex::Complex;
use rusted::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use rusted::blocks::{BlockBasis, Projection};
use rusted::dense::Matrix;
use rusted::diagonalization::{DiagOpts, Diagonalized};
use rusted::models::{Heisenberg, Model};
use rusted::ops::{Elem, Expr};

use rusted::diagonalization::diagonalize;
use rusted::models::heisenberg_model;
use rusted::ops::constant;

/// The bonds of the ring (`closed`) or of the open chain of `sites`
/// sites: `(i, i + 1, j_ex, delta)` on every nearest-neighbour pair.
fn chain_bonds(sites: usize, closed: bool, j_ex: f64, delta: f64) -> Vec<(usize, usize, f64, f64)> {
    let last = if closed { sites } else { sites - 1 };
    (0..last)
        .map(|i| (i, (i + 1) % sites, j_ex, delta))
        .collect()
}

/// The spin-1/2 Heisenberg model of the `bonds` on spin sites.
fn spin_model(sites: usize, bonds: &[(usize, usize, f64, f64)], field: f64) -> Model {
    heisenberg_model(&Heisenberg {
        sites: vec![1; sites],
        bonds: bonds.to_vec(),
        field,
    })
    .expect("model")
}

/// The fermionic space of the `sites` sites: the spin orbital
/// `(i, sigma)` is the mode `2 i + sigma`, `sigma` being `0` for up.
fn fermion_space(sites: usize) -> Space {
    let factors = (0..sites)
        .flat_map(|i| {
            [
                Factor::Fermion {
                    site: i,
                    orbital: 0,
                    spin: Spin::Up,
                },
                Factor::Fermion {
                    site: i,
                    orbital: 0,
                    spin: Spin::Down,
                },
            ]
        })
        .collect();
    Space::new(factors).expect("space")
}

/// The Heisenberg model of the `bonds` on the fermionic space by the
/// Jordan-Wigner mapping `S_i^z = n_{i up} - 1 / 2`,
/// `S_i^+ = c^dag_{i up} c_{i down}`. The occupations of the sites are
/// conserved, and the states with one fermion on every site carry the
/// spin model.
fn fermion_hamiltonian(sites: usize, bonds: &[(usize, usize, f64, f64)], field: f64) -> Expr {
    let up = |i: usize| FactorId::new(2 * i);
    let down = |i: usize| FactorId::new(2 * i + 1);
    let mut expr = constant(Complex::ZERO);
    for &(i, j, j_ex, delta) in bonds {
        let coupling = Complex::from(j_ex * delta);
        let exchange = Complex::from(j_ex / 2.0);
        expr = expr
            // `j_ex delta (n_iup - 1 / 2) (n_jup - 1 / 2)`
            + Expr::new(
                coupling,
                vec![Elem::Number(up(i)), Elem::Number(up(j))],
            )
            + Expr::new(coupling.scale(-0.5), vec![Elem::Number(up(i))])
            + Expr::new(coupling.scale(-0.5), vec![Elem::Number(up(j))])
            + constant(coupling.scale(0.25))
            // `j_ex / 2 (S_i^+ S_j^- + S_i^- S_j^+)`
            + Expr::new(
                exchange,
                vec![
                    Elem::Create(up(i)),
                    Elem::Annihilate(down(i)),
                    Elem::Create(down(j)),
                    Elem::Annihilate(up(j)),
                ],
            )
            + Expr::new(
                exchange,
                vec![
                    Elem::Create(down(i)),
                    Elem::Annihilate(up(i)),
                    Elem::Create(up(j)),
                    Elem::Annihilate(down(j)),
                ],
            );
    }
    if field != 0.0 {
        for i in 0..sites {
            expr = expr + Expr::new(Complex::from(field), vec![Elem::Number(up(i))]);
        }
        expr = expr + constant(Complex::from(-field * sites as f64 / 2.0));
    }
    expr
}

/// The binomial coefficient `n` over `k`.
fn binomial(n: usize, k: usize) -> usize {
    (1..=k).fold(1, |total, i| total * (n - k + i) / i)
}

/// The projection of the sector of `up` up and `sites - up` down
/// fermions onto its states with one fermion on every site, and, for
/// every column, the spin state it stands for: the bit `i` being set
/// for a spin up on the site `i`.
fn physical(space: &Space, sites: usize, up: usize) -> (Projection, Vec<u128>) {
    let sector = Sector::new(space, &[Charge::NUp(up), Charge::NDown(sites - up)]).expect("sector");
    let mut columns = Vec::new();
    for &state in sector.states() {
        let mut spin = 0u128;
        let mut kept = true;
        for i in 0..sites {
            match (state >> (2 * i)) & 0b11 {
                0b01 => spin |= 1 << i,
                0b10 => {}
                _ => {
                    kept = false;
                    break;
                }
            }
        }
        if kept {
            columns.push((state, spin));
        }
    }
    let mut transform = Matrix::zeros_shape(sector.len(), columns.len());
    for (column, &(state, _)) in columns.iter().enumerate() {
        let row = sector.position(state).expect("state of the sector");
        transform.set(row, column, Complex::ONE);
    }
    let spins = columns.iter().map(|&(_, spin)| spin).collect();
    (
        Projection::new(sector, transform).expect("projection"),
        spins,
    )
}

/// The sorted eigenvalues of the `expr` on the `blocks` of the
/// `space`.
fn spectrum(expr: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<f64> {
    let diagonalized: Diagonalized =
        diagonalize(expr, space, blocks, &DiagOpts::default()).expect("diagonalize");
    let mut values: Vec<f64> = diagonalized
        .blocks()
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// Whether two sorted lists of eigenvalues agree value by value.
fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
}

/// The spin model and its Jordan-Wigner image on the states with one
/// fermion on every site have the same spectrum, sector by sector of
/// `Sz`, on rings and open chains of 2 to 6 sites: the union of the
/// sectors is the spectrum of the `2^sites` states, and the
/// ground-state energies agree.
#[test]
fn the_spin_model_is_its_jordan_wigner_image() {
    for sites in [2usize, 3, 4, 5, 6] {
        for closed in [true, false] {
            for (j_ex, delta, field) in [
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.0),
                (-0.8, 0.5, 0.3),
                (1.2, 2.0, -0.4),
            ] {
                let bonds = chain_bonds(sites, closed, j_ex, delta);
                let spin = spin_model(sites, &bonds, field);
                let space = fermion_space(sites);
                let image = fermion_hamiltonian(sites, &bonds, field);
                let mut on_spins = Vec::new();
                let mut on_fermions = Vec::new();
                for up in 0..=sites {
                    let twice = 2 * up as isize - sites as isize;
                    let sector = Sector::new(&spin.space, &[Charge::Sz2(twice)]).expect("sector");
                    assert_eq!(sector.len(), binomial(sites, up));
                    on_spins.extend(spectrum(
                        &spin.hamiltonian,
                        &spin.space,
                        &[BlockBasis::Fock(sector)],
                    ));
                    let (projection, _) = physical(&space, sites, up);
                    on_fermions.extend(spectrum(
                        &image,
                        &space,
                        &[BlockBasis::Projected(projection)],
                    ));
                }
                on_spins.sort_by(f64::total_cmp);
                on_fermions.sort_by(f64::total_cmp);
                assert_eq!(on_spins.len(), 1 << sites);
                assert!(
                    agree(&on_spins, &on_fermions, 1e-12),
                    "{sites} sites, closed {closed}, {j_ex} {delta} {field}"
                );
                assert!((on_spins[0] - on_fermions[0]).abs() < 1e-12);
            }
        }
    }
}

/// On the 4-site ring the matrices of the two models agree element by
/// element in every sector of `Sz`, a spin state being paired with the
/// fermion state of the same spin configuration.
#[test]
fn the_matrices_agree_element_by_element() {
    let sites = 4;
    let bonds = chain_bonds(sites, true, 1.0, 0.7);
    let spin = spin_model(sites, &bonds, 0.3);
    let space = fermion_space(sites);
    let image = fermion_hamiltonian(sites, &bonds, 0.3);
    for up in 0..=sites {
        let twice = 2 * up as isize - sites as isize;
        let sector = Sector::new(&spin.space, &[Charge::Sz2(twice)]).expect("sector");
        let block = BlockBasis::Fock(sector.clone());
        let on_spins = spin
            .hamiltonian
            .assemble_projected(&spin.space, &block, &block, 0.0)
            .expect("matrix");
        let (projection, spins) = physical(&space, sites, up);
        let block = BlockBasis::Projected(projection);
        let on_fermions = image
            .assemble_projected(&space, &block, &block, 0.0)
            .expect("matrix");
        let rows: Vec<usize> = spins
            .iter()
            .map(|&state| sector.position(state).expect("spin state"))
            .collect();
        for a in 0..rows.len() {
            for b in 0..rows.len() {
                let difference = (on_fermions.get(a, b) - on_spins.get(rows[a], rows[b])).abs();
                assert!(difference < 1e-14, "{up} up, ({a}, {b}): {difference}");
            }
        }
    }
}

/// The open XX chain is a chain of free fermions by the Jordan-Wigner
/// mapping: its ground-state energy is the sum of the negative
/// single-particle energies `j_ex cos(k pi / (sites + 1)) + field`,
/// the field counting the down fermions.
#[test]
fn the_xx_chain_is_a_chain_of_free_fermions() {
    for sites in [2usize, 3, 4, 5, 6, 7] {
        for (j_ex, field) in [(1.0, 0.0), (-0.7, 0.0), (1.0, 0.4), (0.9, -0.25)] {
            let model = spin_model(sites, &chain_bonds(sites, false, j_ex, 0.0), field);
            let sector = Sector::new(&model.space, &[]).expect("sector");
            let ground = spectrum(
                &model.hamiltonian,
                &model.space,
                &[BlockBasis::Fock(sector)],
            )[0];
            let free: f64 = (1..=sites)
                .map(|k| (j_ex * (PI * k as f64 / (sites as f64 + 1.0)).cos() + field).min(0.0))
                .sum::<f64>()
                - field * sites as f64 / 2.0;
            assert!(
                (ground - free).abs() < 1e-12,
                "{sites} sites, {j_ex} {field}: {ground} vs {free}"
            );
        }
    }
}
