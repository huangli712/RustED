//
// Project : RustED (风荷)
// File    : tests/edrixs_fixtures.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the angular momentum, the crystal fields, the spin-orbit
//           coupling, the Coulomb interactions, the absorption and the
//           scattering against EDRIXS
//

#[allow(dead_code)]
mod common;

use std::path::Path;

use serde_json::Value;

use common::fixture::{Fixture, Meta};

use rusted::{
    Analysis, BlockBasis, Broadening, Charge, Complex, CoulombTensor, CrystalField, DiagOpts,
    Diagonalized, Elem, Expr, Factor, FactorId, Geometry, InterShell, Light, Matrix, RixsOpts,
    Sector, Shell, Shells, Space, Spin, State, Term, ThermalState, Transition, TransitionKind,
    XasOpts, angular_momentum, coulomb_expr, crystal_field, diagonalize, outgoing_operators, rixs,
    rixs_lanczos, spectroscopy_sectors, spin_orbit, to_dense, transition_operators, wigner_3j, xas,
    xas_lanczos,
};

/// The fixture `case` of EDRIXS.
fn fixture(case: &str) -> Fixture {
    let dir = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/edrixs"
    ))
    .join(case);
    Fixture::load(&dir).expect("fixture")
}

/// The matrix of the `rows`.
fn dense(rows: &[Vec<Complex>]) -> Matrix {
    let mut m = Matrix::zeros_shape(rows.len(), rows.first().map_or(0, |row| row.len()));
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            m.set(i, j, value);
        }
    }
    m
}

/// The orbital change of basis `t` of EDRIXS in the spin orbitals
/// `2 a + s`.
fn with_spin(t: &Matrix) -> Matrix {
    let n = t.nrows();
    let mut full = Matrix::zeros(2 * n);
    for a in 0..n {
        for b in 0..n {
            full.set(2 * a, 2 * b, t.get(a, b));
            full.set(2 * a + 1, 2 * b + 1, t.get(a, b));
        }
    }
    full
}

/// The direct sum of the changes of basis `blocks`, one per shell.
fn block_spin(blocks: &[Matrix]) -> Matrix {
    let n: usize = blocks.iter().map(Matrix::nrows).sum();
    let mut full = Matrix::zeros(n);
    let mut offset = 0;
    for block in blocks {
        for i in 0..block.nrows() {
            for j in 0..block.ncols() {
                full.set(offset + i, offset + j, block.get(i, j));
            }
        }
        offset += block.nrows();
    }
    full
}

/// The operator `m` of the complex spherical harmonics in the basis of
/// the real ones, the change of basis `t`.
fn to_real(m: &Matrix, t: &Matrix) -> Matrix {
    t.adjoint().matmul(m).matmul(t)
}

/// The largest amount by which the matrix `a` misses `b`,
/// `|a_ij - b_ij| - atol - rtol |b_ij|`: at most zero when they agree.
fn violation(a: &Matrix, b: &Matrix, meta: &Meta) -> f64 {
    let mut worst = f64::NEG_INFINITY;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let (x, y) = (a.get(i, j), b.get(i, j));
            worst = worst.max((x - y).abs() - meta.atol - meta.rtol * y.abs());
        }
    }
    worst
}

/// The space of the `order` spin orbitals `2 a + s` of one site and the
/// orbitals `a`, and their ids.
fn shell_space(order: usize) -> (Space, Vec<FactorId>) {
    let ids: Vec<FactorId> = (0..order).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .map(|id| Factor::Fermion {
                site: 0,
                orbital: id.index() / 2,
                spin: if id.index() % 2 == 0 {
                    Spin::Up
                } else {
                    Spin::Down
                },
            })
            .collect(),
    )
    .expect("Space::new");
    (space, ids)
}

/// The tensor on the spin orbitals `2 a + s` of the `orbitals` of the
/// tensor `full`.
fn project(full: &CoulombTensor, orbitals: &[usize]) -> CoulombTensor {
    let at = |order: usize, i: usize, j: usize, k: usize, l: usize| {
        ((i * order + j) * order + k) * order + l
    };
    let n = 2 * orbitals.len();
    let mut u = vec![Complex::ZERO; n.pow(4)];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let (a, b, c, d) = (
                        2 * orbitals[i / 2] + i % 2,
                        2 * orbitals[j / 2] + j % 2,
                        2 * orbitals[k / 2] + k % 2,
                        2 * orbitals[l / 2] + l % 2,
                    );
                    u[at(n, i, j, k, l)] = full.u[at(full.order, a, b, c, d)];
                }
            }
        }
    }
    CoulombTensor { order: n, u }
}

/// The Coulomb tensor of EDRIXS, the rows `[i, j, k, l, re, im]` of the
/// non-zero elements of `umat`, in the real spherical harmonics: the
/// matrix elements `<ij| V |kl> = 2 umat[i, j, l, k]` of the complex
/// ones, then each electron changed of basis with the spin-orbital
/// change of basis `t`.
fn real_tensor(umat: &[Vec<f64>], order: usize, t: &Matrix) -> Vec<Complex> {
    let at = |i: usize, j: usize, k: usize, l: usize| ((i * order + j) * order + k) * order + l;
    let mut u = vec![Complex::ZERO; order.pow(4)];
    for row in umat {
        let (i, j, k, l) = (
            row[0] as usize,
            row[1] as usize,
            row[2] as usize,
            row[3] as usize,
        );
        u[at(i, j, l, k)] = Complex::new(row[4], row[5]).scale(2.0);
    }
    // one pass per electron: the conjoint of `t` for the two of the
    // bra, `t` for the two of the ket
    for position in 0..4 {
        let mut next = vec![Complex::ZERO; order.pow(4)];
        for (index, &value) in u.iter().enumerate() {
            if value == Complex::ZERO {
                continue;
            }
            let mut indices = [0; 4];
            let mut rest = index;
            for slot in indices.iter_mut().rev() {
                *slot = rest % order;
                rest /= order;
            }
            let old = indices[position];
            for new in 0..order {
                let element = if position < 2 {
                    t.get(old, new).conj()
                } else {
                    t.get(old, new)
                };
                let mut changed = indices;
                changed[position] = new;
                next[at(changed[0], changed[1], changed[2], changed[3])] += value * element;
            }
        }
        u = next;
    }
    u
}

/// The largest amount by which the tensor `a` misses `b`.
fn tensor_violation(a: &CoulombTensor, b: &[Complex], meta: &Meta) -> f64 {
    let n = a.order;
    let mut worst = f64::NEG_INFINITY;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let x = a.get(i, j, k, l).expect("element");
                    let y = b[((i * n + j) * n + k) * n + l];
                    worst = worst.max((x - y).abs() - meta.atol - meta.rtol * y.abs());
                }
            }
        }
    }
    worst
}

/// The two-electron Hamiltonian of the expression `expr` on the `order`
/// spin orbitals, in the order of the `basis` states of EDRIXS, the
/// lists of the occupied spin orbitals.
fn two_electron(expr: &Expr, space: &Space, basis: &[Vec<f64>]) -> Matrix {
    let dim = basis.len();
    let sector = Sector::new(space, &[Charge::NFermion(2)]).expect("sector");
    let table = expr
        .transitions(space, &sector, &sector, 0.0)
        .expect("table");
    let full = to_dense(&table, dim, dim);
    let positions: Vec<usize> = basis
        .iter()
        .map(|state| {
            let value: State = state.iter().fold(0, |acc: State, &i| acc | 1 << i as usize);
            sector.position(value).expect("state of the sector")
        })
        .collect();
    let mut ordered = Matrix::zeros(dim);
    for (row, i) in positions.iter().enumerate() {
        for (col, j) in positions.iter().enumerate() {
            ordered.set(row, col, full.get(*i, *j));
        }
    }
    ordered
}

/// The two-electron Hamiltonian `h` of the complex spherical harmonics
/// in the real ones: `t` is the change of basis of the spin orbitals and
/// `basis` the two-electron states of EDRIXS, the lists of the occupied
/// spin orbitals in the order of the matrix.
fn two_electron_to_real(h: &Matrix, t: &Matrix, basis: &[Vec<f64>]) -> Matrix {
    let dim = basis.len();
    // the real two-electron states expanded in the complex ones,
    // `<mu nu | a b> = t[mu][a] t[nu][b] - t[nu][a] t[mu][b]`
    let mut c = Matrix::zeros(dim);
    for (row, ket) in basis.iter().enumerate() {
        let (mu, nu) = (ket[0] as usize, ket[1] as usize);
        for (col, bra) in basis.iter().enumerate() {
            let (a, b) = (bra[0] as usize, bra[1] as usize);
            c.set(
                row,
                col,
                t.get(mu, a) * t.get(nu, b) - t.get(nu, a) * t.get(mu, b),
            );
        }
    }
    c.adjoint().matmul(h).matmul(&c)
}

/// The angular momentum operators of the `p`, `d` and `f` shells are
/// those of EDRIXS in the basis of the real spherical harmonics.
#[test]
fn the_angular_momentum_agrees_with_edrixs() {
    let basis = fixture("basis_change");
    let data = fixture("angular_momentum");
    for (l, shell) in [(1, "p"), (2, "d"), (3, "f")] {
        let t = dense(
            &basis
                .complex_matrix(&format!("tmat_c2r_{shell}"))
                .expect("tmat"),
        );
        let (lz, ladd, lminus) = angular_momentum(l);
        for (ours, name) in [(lz, "lz"), (ladd, "ladd"), (lminus, "lminus")] {
            let rows = data.complex_matrix(&format!("{name}_{l}")).expect("matrix");
            let theirs = to_real(&dense(&rows), &t);
            let worst = violation(&ours, &theirs, &data.meta);
            assert!(worst <= 0.0, "{shell}: {name}, violation {worst}");
        }
    }
}

/// The cubic, tetragonal and square planar fields of a `d` shell and
/// the single-parameter trigonal field of the `t_2g` orbitals are those
/// of EDRIXS.
#[test]
fn the_crystal_fields_agree_with_edrixs() {
    let basis = fixture("basis_change");
    let data = fixture("crystal_field");
    let t = with_spin(&dense(&basis.complex_matrix("tmat_c2r_d").expect("tmat")));
    // `d1 = 0.7` and `d3 = -0.4` of EDRIXS
    let (d1, d3) = (0.7, -0.4);
    let cases = [
        (CrystalField::Cubic { ten_dq: 2.5 }, "cf_cubic_d"),
        (
            CrystalField::Tetragonal {
                ten_dq: 2.0,
                ds: (d1 + d3) / 7.0,
                dt: (3.0 * d3 - 4.0 * d1) / 35.0,
            },
            "cf_tetragonal_d",
        ),
        (
            CrystalField::SquarePlanar {
                ten_dq: 2.0,
                ds: 0.3,
            },
            "cf_square_planar_d",
        ),
    ];
    for (kind, name) in cases {
        let ours = with_spin(&crystal_field(kind).expect("crystal field"));
        let theirs = to_real(&dense(&data.complex_matrix(name).expect("matrix")), &t);
        let worst = violation(&ours, &theirs, &data.meta);
        assert!(worst <= 0.0, "{name}, violation {worst}");
    }
    // the `t_2g` block of the trigonal field at `Dsigma = -0.25` is
    // `cf_trigonal_t2g(0.25)`
    let t2g = with_spin(&dense(&basis.complex_matrix("tmat_c2r_t2g").expect("tmat")));
    let full = crystal_field(CrystalField::Trigonal {
        dq: 0.0,
        dsigma: -0.25,
        dtau: 0.0,
    })
    .expect("crystal field");
    let orbitals = [1, 2, 4];
    let mut block = Matrix::zeros(3);
    for (a, i) in orbitals.iter().enumerate() {
        for (b, j) in orbitals.iter().enumerate() {
            block.set(a, b, full.get(*i, *j));
        }
    }
    let ours = with_spin(&block);
    let theirs = to_real(
        &dense(&data.complex_matrix("cf_trigonal_t2g").expect("matrix")),
        &t2g,
    );
    let worst = violation(&ours, &theirs, &data.meta);
    assert!(worst <= 0.0, "cf_trigonal_t2g, violation {worst}");
}

/// The spin-orbit coupling of the `p`, `d` and `f` shells is that of
/// EDRIXS, and its projection onto the `t_2g` orbitals is the one of the
/// `t_2g` shell of EDRIXS.
#[test]
fn the_spin_orbit_coupling_agrees_with_edrixs() {
    let basis = fixture("basis_change");
    let data = fixture("spin_orbit");
    for (l, shell, zeta) in [(1, "p", 0.3), (2, "d", 0.15), (3, "f", 0.1)] {
        let t = with_spin(&dense(
            &basis
                .complex_matrix(&format!("tmat_c2r_{shell}"))
                .expect("tmat"),
        ));
        let ours = spin_orbit(l, zeta);
        let theirs = to_real(
            &dense(
                &data
                    .complex_matrix(&format!("hsoc_{shell}"))
                    .expect("matrix"),
            ),
            &t,
        );
        let worst = violation(&ours, &theirs, &data.meta);
        assert!(worst <= 0.0, "{shell}, violation {worst}");
    }
    let t2g = with_spin(&dense(&basis.complex_matrix("tmat_c2r_t2g").expect("tmat")));
    let full = spin_orbit(2, 0.2);
    let orbitals = [2, 3, 4, 5, 8, 9];
    let mut block = Matrix::zeros(6);
    for (a, i) in orbitals.iter().enumerate() {
        for (b, j) in orbitals.iter().enumerate() {
            block.set(a, b, full.get(*i, *j));
        }
    }
    let theirs = to_real(
        &dense(&data.complex_matrix("hsoc_t2g").expect("matrix")),
        &t2g,
    );
    let worst = violation(&block, &theirs, &data.meta);
    assert!(worst <= 0.0, "t2g, violation {worst}");
}

/// The Slater tensors of the `d` shell, of its `t_2g` orbitals and of a
/// `d` shell with a `p` shell, and the two-electron Hamiltonians of the
/// four tensors, the Kanamori one included, are those of EDRIXS.
#[test]
fn the_coulomb_tensors_agree_with_edrixs() {
    let basis = fixture("basis_change");
    let t_d = with_spin(&dense(&basis.complex_matrix("tmat_c2r_d").expect("tmat")));
    let t_p = with_spin(&dense(&basis.complex_matrix("tmat_c2r_p").expect("tmat")));
    let t_t2g = with_spin(&dense(&basis.complex_matrix("tmat_c2r_t2g").expect("tmat")));
    let d = Shells {
        shells: vec![Shell {
            l: 2,
            f: vec![5.0, 4.0, 2.0],
        }],
        inter: vec![],
    };
    let dp = Shells {
        shells: vec![
            Shell {
                l: 2,
                f: vec![5.0, 4.0, 2.0],
            },
            Shell {
                l: 1,
                f: vec![2.0, 1.0],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![4.0, 2.0],
            g: vec![2.0, 1.0],
        }],
    };
    let sp = Shells {
        shells: vec![
            Shell { l: 0, f: vec![3.0] },
            Shell {
                l: 1,
                f: vec![4.0, 2.0],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![1.5],
            g: vec![0.8],
        }],
    };
    let dps = Shells {
        shells: vec![
            Shell {
                l: 2,
                f: vec![6.0, 5.0, 3.5],
            },
            Shell {
                l: 1,
                f: vec![4.0, 2.0],
            },
            Shell { l: 0, f: vec![3.0] },
        ],
        inter: vec![
            InterShell {
                a: 0,
                b: 1,
                f: vec![4.0, 2.0],
                g: vec![2.0, 1.0],
            },
            InterShell {
                a: 0,
                b: 2,
                f: vec![1.0],
                g: vec![1.0],
            },
            InterShell {
                a: 1,
                b: 2,
                f: vec![1.0],
                g: vec![0.5],
            },
        ],
    };
    let t_s = Matrix::identity(2);
    let sp_change = block_spin(&[t_s.clone(), t_p.clone()]);
    let dps_change = block_spin(&[t_d.clone(), t_p.clone(), t_s.clone()]);
    let full = CoulombTensor::from_shells(&d).expect("tensor");
    let dp_change = block_spin(&[t_d.clone(), t_p.clone()]);
    let kanamori_change = Matrix::identity(6);
    // the tensor, the fixture, the change of basis and whether the
    // elements can be compared one by one: the Kanamori tensor of
    // EDRIXS fills the ordered index pairs only
    let cases: Vec<(CoulombTensor, &str, &Matrix, bool)> = vec![
        (full.clone(), "umat_slater_d", &t_d, true),
        (project(&full, &[1, 2, 4]), "umat_slater_t2g", &t_t2g, true),
        (
            CoulombTensor::from_shells(&dp).expect("tensor"),
            "umat_slater_dp",
            &dp_change,
            true,
        ),
        (
            CoulombTensor::from_shells(&sp).expect("tensor"),
            "umat_slater_sp",
            &sp_change,
            true,
        ),
        (
            CoulombTensor::from_shells(&dps).expect("tensor"),
            "umat_slater_dps",
            &dps_change,
            true,
        ),
        (
            CoulombTensor::kanamori(3, 4.0, 4.0 - 2.0 * 0.5, 0.5).expect("tensor"),
            "umat_kanamori",
            &kanamori_change,
            false,
        ),
    ];
    for (ours, case, t, elements) in cases {
        let data = fixture(case);
        let order = data.real("order").expect("order")[0] as usize;
        assert_eq!(ours.order, order, "{case}");
        if elements {
            let umat = data.matrix("umat").expect("umat");
            let theirs = real_tensor(&umat, order, t);
            let worst = tensor_violation(&ours, &theirs, &data.meta);
            assert!(worst <= 0.0, "{case}, violation {worst}");
        }
        let (space, ids) = shell_space(order);
        let expr = coulomb_expr(&space, &ours, &ids).expect("expression");
        let states = data.matrix("basis").expect("basis");
        let h = two_electron(&expr, &space, &states);
        let reference = data
            .sparse_complex_matrix("hamiltonian", states.len())
            .expect("hamiltonian");
        let theirs = two_electron_to_real(&dense(&reference), t, &states);
        let worst = violation(&h, &theirs, &data.meta);
        assert!(worst <= 0.0, "{case}: Hamiltonian, violation {worst}");
    }
}

/// A space holding a valence shell of the angular momentum `lv` and a
/// core shell of `lc`, and the transition between them: the spin
/// orbitals `2 a + s` of the valence shell, then those of the core shell.
fn transition_model(lv: usize, lc: usize, kind: TransitionKind) -> (Space, Transition) {
    let valence: Vec<FactorId> = (0..4 * lv + 2).map(FactorId::new).collect();
    let core: Vec<FactorId> = (4 * lv + 2..4 * lv + 4 * lc + 4)
        .map(FactorId::new)
        .collect();
    let factors = (0..4 * lv + 4 * lc + 4)
        .map(|a| Factor::Fermion {
            site: 0,
            orbital: a,
            spin: Spin::Up,
        })
        .collect();
    let space = Space::new(factors).expect("Space::new");
    let transition = Transition {
        core,
        valence,
        kind,
    };
    (space, transition)
}

/// The matrix `<valence| D |core>` of the absorption operator `d`
/// between the one-electron states of the two shells.
fn single_particle(space: &Space, transition: &Transition, d: &Expr) -> Matrix {
    let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
    let rows = Sector::from_occupations(space, &[(valence, 1), (core, 0)]).expect("rows");
    let columns = Sector::from_occupations(space, &[(valence, 0), (core, 1)]).expect("columns");
    d.assemble(space, &columns, &rows, 0.0).expect("assemble")
}

/// `sqrt((2 l_c + 1) / (2 l_v + 1)) C(l_c 0 k 0 | l_v 0)`, the factor
/// between the normalized spherical tensor of RustED and the
/// Clebsch-Gordan operator of EDRIXS, by
/// `C(j1 0 j2 0 | J 0) = (-1)^(j1 - j2) sqrt(2 J + 1) (j1 j2 J; 0 0 0)`.
fn normalization(k: usize, lc: usize, lv: usize) -> f64 {
    let sign = if (lc + k).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    let clebsch = sign
        * ((2 * lv + 1) as f64).sqrt()
        * wigner_3j(2 * lc as i64, 0, 2 * k as i64, 0, 2 * lv as i64, 0);
    ((2 * lc + 1) as f64 / (2 * lv + 1) as f64).sqrt() * clebsch
}

/// The transition operators are those of EDRIXS in the real spherical
/// harmonics, up to the normalization of the reduced matrix element
/// that the fixture records: the dipole `x`, `y`, `z` for a `p` to `d`,
/// an `s` to `p` and a `p` to `f` transition, the quadrupole for an `s`
/// to `d` and a `p` to `f` one under two geometries.
#[test]
fn the_transition_operators_agree_with_edrixs() {
    let basis = fixture("basis_change");
    let data = fixture("transitions");
    // the change of basis of the shell `l` with the spin, none for `s`
    let change = |l: usize| -> Matrix {
        let name = match l {
            1 => "p",
            2 => "d",
            _ => "f",
        };
        with_spin(&dense(
            &basis
                .complex_matrix(&format!("tmat_c2r_{name}"))
                .expect("tmat"),
        ))
    };
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (lv, lc, name) in [(2, 1, "dp"), (1, 0, "ps"), (3, 1, "fp")] {
        let (space, transition) = transition_model(lv, lc, TransitionKind::Dipole { radial: 1.0 });
        let (tv, tc) = (
            change(lv),
            if lc == 0 {
                Matrix::identity(2)
            } else {
                change(lc)
            },
        );
        for (pol, i) in [("x", 0), ("y", 1), ("z", 2)] {
            let found = transition_operators(
                &space,
                &transition,
                &Light::Linear { epsilon: axes[i] },
                None,
            )
            .expect("operators")
            .remove(0);
            let ours = single_particle(&space, &transition, &found);
            let theirs = dense(
                &data
                    .complex_matrix(&format!("dipole_{name}_{pol}"))
                    .expect("matrix"),
            );
            let expected = tv
                .adjoint()
                .matmul(&theirs)
                .matmul(&tc)
                .scale(Complex::from(normalization(1, lc, lv)));
            let worst = violation(&ours, &expected, &data.meta);
            assert!(worst <= 0.0, "dipole {name} {pol}: {worst}");
        }
    }
    let half = 0.5_f64.sqrt();
    for (lv, lc, name, tag, epsilon, k) in [
        (2, 0, "ds", "xz", axes[0], axes[2]),
        (3, 1, "fp", "xz", axes[0], axes[2]),
        (3, 1, "fp", "diag", [half, -half, 0.0], [half, half, 0.0]),
    ] {
        let (space, transition) =
            transition_model(lv, lc, TransitionKind::Quadrupole { radial: 1.0 });
        let (tv, tc) = (
            change(lv),
            if lc == 0 {
                Matrix::identity(2)
            } else {
                change(lc)
            },
        );
        let found = transition_operators(&space, &transition, &Light::Linear { epsilon }, Some(k))
            .expect("operators")
            .remove(0);
        let ours = single_particle(&space, &transition, &found);
        // the operator of the polarization tensor of EDRIXS
        let tensor = data
            .complex(&format!("quadrupole_polvec_{tag}"))
            .expect("polvec");
        let mut theirs = Matrix::zeros_shape(2 * (2 * lv + 1), 2 * (2 * lc + 1));
        for (i, weight) in tensor.iter().enumerate() {
            let component = dense(
                &data
                    .complex_matrix(&format!("quadrupole_{name}_{i}"))
                    .expect("matrix"),
            );
            for r in 0..component.nrows() {
                for c in 0..component.ncols() {
                    theirs.add_to(r, c, component.get(r, c) * *weight);
                }
            }
        }
        let expected = tv
            .adjoint()
            .matmul(&theirs)
            .matmul(&tc)
            .scale(Complex::from(2.0 / 3.0 * normalization(2, lc, lv)));
        let worst = violation(&ours, &expected, &data.meta);
        assert!(worst <= 0.0, "quadrupole {name} {tag}: {worst}");
    }
}

//
// the spectra
//

/// The direction of the incident photon of the spectra of EDRIXS at
/// `thin = pi/2`.
const K_IN: [f64; 3] = [0.0, 0.0, -1.0];

/// The Fock blocks of the `sectors`.
fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
    sectors.iter().cloned().map(BlockBasis::Fock).collect()
}

/// The numbers of the array `value`.
fn vector(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|entry| entry.as_f64().expect("a number"))
        .collect()
}

/// The rows of numbers of the array of arrays `value`.
fn table(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(vector)
        .collect()
}

/// The number `value`.
fn number(value: &Value) -> f64 {
    value.as_f64().expect("a number")
}

/// The largest amount by which `found` misses `expected`, in units of
/// `relative` times the peak `peak` floored at `floor`: a channel
/// without a peak is rounding within `1e-12`. At most 1 when they agree.
fn miss(found: &[f64], expected: &[f64], peak: f64, floor: f64, relative: f64) -> f64 {
    let scale = if peak > 1e-12 {
        relative * peak.max(floor)
    } else {
        1e-12
    };
    found
        .iter()
        .zip(expected)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / scale
}

/// The radial matrix element that gives the transition operator of
/// EDRIXS itself: the operator of RustED is `normalization` times that
/// of EDRIXS, and the intensities go with its square.
fn edrixs_radial(k: usize, lc: usize, lv: usize) -> f64 {
    1.0 / normalization(k, lc, lv)
}

/// The light of the polarization channel `name` of EDRIXS: `e_x = (-1, 0, 0)`
/// the pi polarization, `e_y = (0, 1, 0)` the sigma one, `(e_x, e_y, k)`
/// a right-handed frame, the left circular polarization of handedness 1.
fn light(name: &str) -> Light {
    match name {
        "pi" => Light::Linear {
            epsilon: [-1.0, 0.0, 0.0],
        },
        "sigma" => Light::Linear {
            epsilon: [0.0, 1.0, 0.0],
        },
        "left" => Light::Circular {
            handedness: 1,
            axis: K_IN,
        },
        "right" => Light::Circular {
            handedness: -1,
            axis: K_IN,
        },
        "isotropic" => Light::Isotropic,
        _ => panic!("no channel {name}"),
    }
}

/// `level` times the number operator of every mode of `modes`.
fn levels(level: f64, modes: &[FactorId]) -> Expr {
    Expr::from_terms(
        modes
            .iter()
            .map(|id| Term::new(Complex::from(level), vec![Elem::Number(*id)]))
            .collect(),
    )
}

/// The Zeeman term `b_z 2 S_z` over the spin orbitals `2 a + s` of
/// `modes`.
fn zeeman(bz: f64, modes: &[FactorId]) -> Expr {
    Expr::from_terms(
        modes
            .chunks(2)
            .flat_map(|pair| {
                [
                    Term::new(Complex::from(bz), vec![Elem::Number(pair[0])]),
                    Term::new(Complex::from(-bz), vec![Elem::Number(pair[1])]),
                ]
            })
            .collect(),
    )
}

/// The one-body Hamiltonian of the matrix `h` on the `modes`.
fn one_body(space: &Space, modes: &[FactorId], h: &Matrix) -> Expr {
    Expr::from_one_body(space, modes, h).expect("one-body Hamiltonian")
}

/// What the spectra of a model are computed from: the model, its
/// diagonalizations and the Fock blocks of the states with a core hole
/// for the Lanczos path.
struct Model<'a> {
    space: &'a Space,
    h: &'a Expr,
    transition: &'a Transition,
    initial: &'a ThermalState,
    hole: &'a Diagonalized,
    hole_blocks: Vec<BlockBasis>,
}

/// The absorption of the `light`, its polarization channels averaged, by
/// the diagonalization and by the Lanczos path.
fn absorption(model: &Model, light: &Light, opts: &XasOpts) -> (Vec<f64>, Vec<f64>) {
    let direction = if matches!(light, Light::Isotropic) {
        None
    } else {
        Some(K_IN)
    };
    let operators =
        transition_operators(model.space, model.transition, light, direction).expect("operators");
    let mut spectra = (vec![0.0; opts.omega.len()], vec![0.0; opts.omega.len()]);
    for d in &operators {
        let found = xas(model.initial, model.hole, d, opts).expect("absorption");
        let solved = xas_lanczos(
            model.initial,
            model.h,
            model.space,
            &model.hole_blocks,
            d,
            opts,
        )
        .expect("absorption by Lanczos");
        for k in 0..spectra.0.len() {
            spectra.0[k] += found.intensity[k] / operators.len() as f64;
            spectra.1[k] += solved.intensity[k] / operators.len() as f64;
        }
    }
    spectra
}

/// The scattering of the incoming `light` counted in the polarization of
/// the `geometry`, the rows the incident energies, by the diagonalization
/// and by the Lanczos path.
fn scattering(
    model: &Model,
    light: Light,
    geometry: Geometry,
    opts: &RixsOpts,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let d_in = transition_operators(model.space, model.transition, &light, Some(K_IN))
        .expect("operators")
        .remove(0);
    let d_out = outgoing_operators(model.space, model.transition, &light, geometry)
        .expect("emission")
        .remove(0);
    let found = rixs(model.initial, model.hole, &d_in, &d_out, opts).expect("scattering");
    let solved = rixs_lanczos(
        model.initial,
        model.h,
        model.space,
        &model.hole_blocks,
        &d_in,
        &d_out,
        opts,
    )
    .expect("scattering by Lanczos");
    (found.intensity, solved.intensity)
}

/// The spectra of the model `h` against the fixture `case`: every
/// polarization channel of the absorption and every channel and incident
/// energy of the scattering, by the diagonalization within `1e-8` of the
/// peak and by the Lanczos path within `1e-6`; the states of a Boltzmann
/// weight at most `1e-12` are left out.
fn compare(
    case: &str,
    space: &Space,
    h: &Expr,
    transition: &Transition,
    valence: &[(&[FactorId], usize)],
) {
    let data = fixture(case);
    let (first, holes) = spectroscopy_sectors(space, h, h, transition, valence).expect("sectors");
    let opts = DiagOpts::default();
    let beta = number(&data.data["beta"]);
    let first = diagonalize(h, space, &blocks(&first), &opts).expect("initial states");
    let hole = diagonalize(h, space, &blocks(&holes), &opts).expect("intermediate states");
    // the eigenvalues first, both relative to the initial ground state
    // and where both sides hold the same states: the Hamiltonians agree
    // before any transition is taken
    let ground = first
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .fold(f64::INFINITY, f64::min);
    for (name, ours) in [("initial", &first), ("intermediate", &hole)] {
        let expected = vector(&data.data[&format!("energies_{name}")]);
        let found: Vec<f64> = ours
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        if found.len() == expected.len() {
            let worst = found
                .iter()
                .map(|energy| energy - ground)
                .zip(&expected)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(
                worst <= 1e-9,
                "{case}, the {name} eigenvalues miss the fixture by {worst}"
            );
        }
    }
    let initial = ThermalState::new(first, beta).expect("thermal state");
    let krylov = hole
        .blocks
        .iter()
        .map(|block| block.evals.len())
        .sum::<usize>();
    let model = Model {
        space,
        h,
        transition,
        initial: &initial,
        hole: &hole,
        hole_blocks: blocks(&holes),
    };
    let gamma_c = number(&data.data["gamma_c"]);
    let gamma_f = number(&data.data["gamma_f"]);
    let xas_opts = XasOpts {
        omega: vector(&data.data["ominc"]),
        edge: 0.0,
        cutoff: 1e-12,
        broadening: Broadening::Lorentzian(gamma_c),
        tolerance: 1e-8,
        krylov,
    };
    for channel in ["pi", "sigma", "left", "right", "isotropic"] {
        let expected = vector(&data.data["xas"][channel]);
        let peak = number(&data.data["xas_peak"][channel]);
        let (found, solved) = absorption(&model, &light(channel), &xas_opts);
        let missed = miss(&found, &expected, peak, peak, 1e-8);
        assert!(
            missed <= 1.0,
            "{case}, the {channel} absorption misses the fixture by {missed} tolerances"
        );
        let missed = miss(&solved, &expected, peak, peak, 1e-6);
        assert!(
            missed <= 1.0,
            "{case}, the {channel} absorption by Lanczos misses the fixture by {missed} tolerances"
        );
    }
    let thin = number(&data.data["thin"]);
    let thout = number(&data.data["thout"]);
    let rixs_opts = RixsOpts {
        omega_in: vector(&data.data["inc"]),
        loss: vector(&data.data["eloss"]),
        edge: 0.0,
        gamma_h: gamma_c,
        cutoff: 1e-12,
        broadening: Broadening::Lorentzian(gamma_f),
        elastic: true,
        elastic_tolerance: 0.0,
        tolerance: 1e-8,
        krylov,
    };
    for (channel, name, analysis) in [
        ("pi_pi", "pi", Analysis::Pi),
        ("pi_sigma", "pi", Analysis::Sigma),
        ("left_pi", "left", Analysis::Pi),
        ("left_sigma", "left", Analysis::Sigma),
    ] {
        let geometry = Geometry {
            incoming: K_IN,
            angle: thin + thout,
            azimuth: 0.0,
            analysis,
        };
        let expected = table(&data.data["rixs"][channel]);
        let peaks = vector(&data.data["rixs_peak"][channel]);
        // a weak incident energy is held to its channel
        let floor = 1e-6 * peaks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (found, solved) = scattering(&model, light(name), geometry, &rixs_opts);
        for k in 0..expected.len() {
            let missed = miss(&found[k], &expected[k], peaks[k], floor, 1e-8);
            assert!(
                missed <= 1.0,
                "{case}, the {channel} scattering at incident energy {k} misses the fixture by {missed} tolerances"
            );
            let missed = miss(&solved[k], &expected[k], peaks[k], floor, 1e-6);
            assert!(
                missed <= 1.0,
                "{case}, the {channel} scattering at incident energy {k} by Lanczos misses the fixture by {missed} tolerances"
            );
        }
    }
}

/// The absorption and the scattering of one valence orbital holding one
/// electron over a full `p` core shell agree with EDRIXS: the impurity
/// level `0.5`, the core level `-16`, the spin-orbit coupling `0.5` of
/// the core shell and the Slater integrals `F0_ss = 3`, `F0_sp = 1.5`,
/// `G1_sp = 0.8`, `F0_pp = 4`, `F2_pp = 2`.
#[test]
fn the_spectra_of_the_impurity_agree_with_edrixs() {
    let (space, ids) = shell_space(8);
    let (valence, core) = (&ids[..2], &ids[2..]);
    let shells = Shells {
        shells: vec![
            Shell { l: 0, f: vec![3.0] },
            Shell {
                l: 1,
                f: vec![4.0, 2.0],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![1.5],
            g: vec![0.8],
        }],
    };
    let h = coulomb_expr(
        &space,
        &CoulombTensor::from_shells(&shells).expect("tensor"),
        &ids,
    )
    .expect("Coulomb")
        + levels(0.5, valence)
        + levels(-16.0, core)
        + one_body(&space, core, &spin_orbit(1, 0.5));
    let transition = Transition {
        core: core.to_vec(),
        valence: valence.to_vec(),
        kind: TransitionKind::Dipole {
            radial: edrixs_radial(1, 1, 0),
        },
    };
    compare("spectra_siam", &space, &h, &transition, &[(valence, 1)]);
}

/// The absorption and the scattering of a `d^8` ion over a full `p` core
/// shell agree with EDRIXS: the Slater integrals of `d` and of `p`, those
/// between them, the spin-orbit coupling `0.08` of the valence shell and
/// `0.6` of the core one, the cubic crystal field `10 Dq = 1.5` and the
/// Zeeman field `0.02` along `z`, which tells the left from the right
/// circular polarization.
#[test]
fn the_spectra_of_the_d_ion_agree_with_edrixs() {
    let (space, ids) = shell_space(16);
    let (valence, core) = (&ids[..10], &ids[10..]);
    let shells = Shells {
        shells: vec![
            Shell {
                l: 2,
                f: vec![6.0, 5.0, 3.5],
            },
            Shell {
                l: 1,
                f: vec![6.0, 3.0],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![4.0, 2.0],
            g: vec![2.0, 1.0],
        }],
    };
    let field =
        with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("crystal field"));
    let h = coulomb_expr(
        &space,
        &CoulombTensor::from_shells(&shells).expect("tensor"),
        &ids,
    )
    .expect("Coulomb")
        + levels(-7.0, core)
        + one_body(&space, valence, &spin_orbit(2, 0.08))
        + one_body(&space, core, &spin_orbit(1, 0.6))
        + one_body(&space, valence, &field)
        + zeeman(0.02, valence);
    let transition = Transition {
        core: core.to_vec(),
        valence: valence.to_vec(),
        kind: TransitionKind::Dipole {
            radial: edrixs_radial(1, 1, 2),
        },
    };
    compare("spectra_1v1c", &space, &h, &transition, &[(valence, 8)]);
}

/// The absorption and the scattering of a `d` valence shell holding one
/// electron and an empty `p` one over a full `s` core shell agree with
/// EDRIXS: the absorption reaches the `p` shell alone, in the dipole
/// approximation of a zero momentum transfer. The Slater integrals
/// within and between every pair of shells, the spin-orbit coupling
/// `0.08` of `d` and `0.1` of `p`, the levels `0`, `2.5` and `-7` of the
/// three shells and the cubic crystal field `10 Dq = 1.5` of `d`.
#[test]
fn the_spectra_of_two_valence_shells_agree_with_edrixs() {
    let (space, ids) = shell_space(18);
    let (d, p, core) = (&ids[..10], &ids[10..16], &ids[16..]);
    let shells = Shells {
        shells: vec![
            Shell {
                l: 2,
                f: vec![6.0, 5.0, 3.5],
            },
            Shell {
                l: 1,
                f: vec![4.0, 2.0],
            },
            Shell { l: 0, f: vec![3.0] },
        ],
        inter: vec![
            InterShell {
                a: 0,
                b: 1,
                f: vec![4.0, 2.0],
                g: vec![2.0, 1.0],
            },
            InterShell {
                a: 0,
                b: 2,
                f: vec![1.0],
                g: vec![1.0],
            },
            InterShell {
                a: 1,
                b: 2,
                f: vec![1.0],
                g: vec![0.5],
            },
        ],
    };
    let field =
        with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("crystal field"));
    let h = coulomb_expr(
        &space,
        &CoulombTensor::from_shells(&shells).expect("tensor"),
        &ids,
    )
    .expect("Coulomb")
        + levels(2.5, p)
        + levels(-7.0, core)
        + one_body(&space, d, &spin_orbit(2, 0.08))
        + one_body(&space, p, &spin_orbit(1, 0.1))
        + one_body(&space, d, &field);
    let transition = Transition {
        core: core.to_vec(),
        valence: p.to_vec(),
        kind: TransitionKind::Dipole {
            radial: edrixs_radial(1, 0, 1),
        },
    };
    compare("spectra_2v1c", &space, &h, &transition, &[(d, 1), (p, 0)]);
}
