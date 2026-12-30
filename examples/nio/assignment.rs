//
// Project : RustED (风荷)
// File    : examples/nio/assignment.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the character of the eigenstates: their configurations, the
//           terms at vanishing spin-orbit coupling and their parentage
//

//! The character of the eigenstates of the ion: the probabilities of the
//! configurations from the Fock states, the spin and the cubic irrep of
//! a level at vanishing spin-orbit coupling, and the parentage of the
//! physical eigenstates, followed as the coupling is turned on in
//! steps.

use rusted::dense::MatrixExt;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::Range;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::atomic::AngularMomentum;
use rusted::diagonalization::{DiagonalizationOpts, Diagonalized};
use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::operators::Expr;

use crate::model::{Field, Ion, Parameters};

use crate::model::rebuilt;

use rusted::atomic::angular_momentum;
use rusted::dense::{eigh, with_spin};
use rusted::diagonalization::diagonalize;

/// The shell counts, the `3d` orbital occupations and the spin
/// projection of a Fock state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Counts {
    /// The `3d` electrons.
    pub n_d: usize,

    /// The ligand electrons.
    pub n_l: usize,

    /// The `2p` electrons.
    pub n_p: usize,

    /// The electrons of the `3d` orbital `a`, in the order of the shell.
    pub d: [usize; 5],

    /// `S_z` of the twenty valence spin orbitals.
    pub sz: f64,
}

/// The character of an eigenstate.
#[derive(Clone, Debug)]
pub struct Character {
    /// The mean `3d` count.
    pub n_d: f64,

    /// The mean ligand count.
    pub n_l: f64,

    /// The mean `2p` count.
    pub n_p: f64,

    /// `<S_z^2>` of the valence electrons.
    pub sz2: f64,

    /// The weight on a configuration, by the counts of its states.
    pub configurations: BTreeMap<(usize, usize, usize), f64>,
}

impl Character {
    /// The weight on the configuration `2p^{n_p} 3d^{n_d} L^{n_l}`.
    pub fn weight(&self, n_d: usize, n_l: usize, n_p: usize) -> f64 {
        self.configurations
            .get(&(n_d, n_l, n_p))
            .copied()
            .unwrap_or(0.0)
    }
}

/// The counts of the Fock states of the `sector`.
pub fn counts(space: &Space, sector: &Sector) -> Vec<Counts> {
    let offsets: Vec<u32> = (0..26)
        .map(|k| space.bit_offset(FactorId::new(k)))
        .collect();
    sector
        .states()
        .iter()
        .map(|&state| {
            let occupied = |k: usize| ((state >> offsets[k]) & 1) == 1;
            let mut d = [0; 5];
            for (a, count) in d.iter_mut().enumerate() {
                *count = usize::from(occupied(2 * a)) + usize::from(occupied(2 * a + 1));
            }
            let mut sz = 0.0;
            for k in 0..20 {
                if occupied(k) {
                    sz += if k % 2 == 0 { 0.5 } else { -0.5 };
                }
            }
            Counts {
                n_d: d.iter().sum(),
                n_l: (10..20).filter(|&k| occupied(k)).count(),
                n_p: (20..26).filter(|&k| occupied(k)).count(),
                d,
                sz,
            }
        })
        .collect()
}

/// The character of the eigenstates of every block of the `spectrum`.
pub fn characters(space: &Space, spectrum: &Diagonalized) -> Vec<Vec<Character>> {
    spectrum
        .blocks()
        .iter()
        .map(|block| {
            let states = counts(space, block.basis.sector());
            (0..block.evals.len())
                .map(|m| {
                    let mut c = Character {
                        n_d: 0.0,
                        n_l: 0.0,
                        n_p: 0.0,
                        sz2: 0.0,
                        configurations: BTreeMap::new(),
                    };
                    for (s, k) in states.iter().enumerate() {
                        let w = block.evecs.get(s, m).abs_sqr();
                        c.n_d += w * k.n_d as f64;
                        c.n_l += w * k.n_l as f64;
                        c.n_p += w * k.n_p as f64;
                        c.sz2 += w * k.sz * k.sz;
                        *c.configurations.entry((k.n_d, k.n_l, k.n_p)).or_insert(0.0) += w;
                    }
                    c
                })
                .collect()
        })
        .collect()
}

/// The levels of the ascending `evals`: the ranges of the eigenvalues
/// lying within `tol` of their neighbours.
pub fn levels(evals: &[f64], tol: f64) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    for m in 1..=evals.len() {
        if m == evals.len() || evals[m] - evals[m - 1] > tol {
            out.push(start..m);
            start = m;
        }
    }
    out
}

/// The rotations of the cubic group whose characters tell its irreps
/// apart: the name, the axis and the angle of the orbital rotation,
/// `C_3` about `[111]`, `C_2` about `[001]` and `C_2` about `[110]`.
pub fn rotations() -> Vec<(&'static str, [f64; 3], f64)> {
    vec![
        ("C3 about [111]", [1.0, 1.0, 1.0], 2.0 * PI / 3.0),
        ("C2 about [001]", [0.0, 0.0, 1.0], PI),
        ("C2 about [110]", [1.0, 1.0, 0.0], PI),
    ]
}

/// The generator `n . L` of the orbital rotation about the unit vector
/// along the `axis`, on the ten valence orbitals, the `d` shell and the
/// ligand shell of the `d` symmetries, lifted to the twenty valence
/// spin orbitals.
///
/// # Errors
/// Returns the errors of `Expr::from_one_body`.
pub fn generator(space: &Space, valence: &[FactorId], axis: [f64; 3]) -> Result<Expr, Error> {
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let AngularMomentum {
        z: lz,
        plus: ladd,
        minus: lminus,
    } = angular_momentum(2);
    let mut shell = DenseMat::zeros(5);
    for i in 0..5 {
        for j in 0..5 {
            // `L_x = (L_+ + L_-) / 2` and `L_y = (L_+ - L_-) / 2 i`
            let (plus, minus) = (ladd.get(i, j), lminus.get(i, j));
            let lx = (plus + minus).scale(0.5);
            let ly = (plus - minus) * Complex::new(0.0, -0.5);
            shell.set(
                i,
                j,
                lz.get(i, j).scale(axis[2]) + lx.scale(axis[0]) + ly.scale(axis[1]),
            );
        }
    }
    let mut both = DenseMat::zeros(10);
    for i in 0..5 {
        for j in 0..5 {
            both.set(i, j, shell.get(i, j).scale(1.0 / norm));
            both.set(5 + i, 5 + j, shell.get(i, j).scale(1.0 / norm));
        }
    }
    Expr::from_one_body(space, valence, &with_spin(&both))
}

/// The rotation of the valence electrons about the `axis` by the
/// `angle`, on the Fock states of the `sector`: `exp(-i angle G)` with
/// `G` the generator lifted, which is the lift of the orbital rotation
/// to the many-electron states.
///
/// # Errors
/// Returns the errors of `generator`, `Expr::assemble` and `eigh`.
pub fn rotation(
    space: &Space,
    valence: &[FactorId],
    sector: &Sector,
    axis: [f64; 3],
    angle: f64,
) -> Result<DenseMat, Error> {
    let g = generator(space, valence, axis)?.assemble(space, sector, sector, 0.0)?;
    let (values, vectors) = eigh(&g)?;
    let n = g.nrows();
    let mut phased = DenseMat::zeros_shape(n, n);
    for (k, &value) in values.iter().enumerate() {
        let (s, c) = (-angle * value).sin_cos();
        phased.set(k, k, Complex::new(c, s));
    }
    Ok(vectors.matmul(&phased).matmul(&vectors.adjoint()))
}

/// The characters of the irreps under the rotations of `rotations`, in
/// their order.
const CHARACTERS: [(Term, [f64; 3]); 5] = [
    (Term::A1, [1.0, 1.0, 1.0]),
    (Term::A2, [1.0, 1.0, -1.0]),
    (Term::E, [-1.0, 2.0, 0.0]),
    (Term::T1, [0.0, -1.0, -1.0]),
    (Term::T2, [0.0, -1.0, 1.0]),
];

/// For each rotation of `rotations`, its largest departure from a
/// unitary matrix on the Fock states of the `sector` and the largest
/// element of its commutator with the block of `h` there, at the
/// largest element of that block.
///
/// # Errors
/// Returns the errors of `Expr::assemble` and `rotation`.
pub fn symmetry(
    space: &Space,
    valence: &[FactorId],
    h: &Expr,
    sector: &Sector,
) -> Result<Vec<(f64, f64)>, Error> {
    let block = h.assemble(space, sector, sector, 0.0)?;
    let top = block.as_slice().iter().map(|z| z.abs()).fold(0.0, f64::max);
    rotations()
        .iter()
        .map(|&(_, axis, angle)| {
            let r = rotation(space, valence, sector, axis, angle)?;
            let (product, right, left) =
                (r.adjoint().matmul(&r), r.matmul(&block), block.matmul(&r));
            let n = block.nrows();
            let mut unitarity: f64 = 0.0;
            let mut commutator: f64 = 0.0;
            for i in 0..n {
                for j in 0..n {
                    let e = if i == j { Complex::ONE } else { Complex::ZERO };
                    unitarity = unitarity.max((product.get(i, j) - e).abs());
                    commutator = commutator.max((right.get(i, j) - left.get(i, j)).abs());
                }
            }
            Ok((unitarity, commutator / top))
        })
        .collect()
}

/// The cubic irreps of the orbital part of a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    /// `A_1g`.
    A1,

    /// `A_2g`.
    A2,

    /// `E_g`.
    E,

    /// `T_1g`.
    T1,

    /// `T_2g`.
    T2,
}

impl Term {
    /// The name in the tables.
    pub fn name(self) -> &'static str {
        match self {
            Term::A1 => "A1g",
            Term::A2 => "A2g",
            Term::E => "Eg",
            Term::T1 => "T1g",
            Term::T2 => "T2g",
        }
    }
}

/// A level at vanishing spin-orbit coupling.
pub struct Level {
    /// Its eigenstates, in the block diagonalized.
    pub states: Range<usize>,

    /// Its energy.
    pub energy: f64,

    /// `S (S + 1)`, from the trace of `S_z^2` over the level.
    pub s2: f64,

    /// The characters of its orbital part, in the order of `rotations`.
    pub found: [f64; 3],

    /// Its cubic irrep, `None` when the characters match none.
    pub term: Option<Term>,
}

impl Level {
    /// `2 S + 1` of the level.
    pub fn spin_degeneracy(&self) -> f64 {
        (1.0 + 4.0 * self.s2).sqrt()
    }
}

/// The levels of the valence electrons of the `spectrum`, one block, at
/// vanishing spin-orbit coupling, with their spin and their irrep; the
/// `character` holds the character of its eigenstates.
///
/// # Errors
/// Returns the errors of `rotation` and `Expr::assemble`.
pub fn terms(
    space: &Space,
    valence: &[FactorId],
    spectrum: &Diagonalized,
    character: &[Character],
) -> Result<Vec<Level>, Error> {
    let block = &spectrum.blocks()[0];
    let basis = &block.basis;
    let n = block.evals.len();
    // the rotations carried into the eigenbasis of the block
    let lifted = rotations()
        .iter()
        .map(|&(_, axis, angle)| {
            rotation(space, valence, basis.sector(), axis, angle).map(|r| r.matmul(&block.evecs))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let mut out = Vec::new();
    for states in levels(&block.evals, 1e-7) {
        let size = states.len() as f64;
        let s2 = 3.0 * states.clone().map(|m| character[m].sz2).sum::<f64>() / size;
        let spin = (1.0 + 4.0 * s2).sqrt();
        let mut found = [0.0; 3];
        for (k, carried) in lifted.iter().enumerate() {
            found[k] = states
                .clone()
                .map(|m| {
                    (0..n)
                        .map(|r| (block.evecs.get(r, m).conj() * carried.get(r, m)).re)
                        .sum::<f64>()
                })
                .sum::<f64>()
                / spin;
        }
        let term = CHARACTERS
            .iter()
            .find(|(_, chi)| (0..3).all(|k| (chi[k] - found[k]).abs() <= 1e-6))
            .map(|&(term, _)| term);
        let energy = block.evals[states.start];
        out.push(Level {
            states,
            energy,
            s2,
            found,
            term,
        });
    }
    Ok(out)
}

/// The parentage of a level as the spin-orbit coupling is turned on.
pub struct Tracking {
    /// The smallest matched squared overlap met on the way.
    pub smallest: f64,

    /// The steps taken, the halvings included.
    pub steps: usize,

    /// The weight of each eigenstate of the valence electrons on the
    /// followed subspace, in the order of ascending energy.
    pub weights: Vec<f64>,
}

/// Follow the eigenstates `states` of the `spectrum`, the valence
/// electrons of the `ion` without spin-orbit coupling, as the coupling
/// of the `parameters` rises from zero to its value: `steps` steps at
/// first, a step halved as long as the smallest matched squared overlap
/// stays below `0.90`.
///
/// # Errors
/// Returns the errors of `rebuilt`, `diagonalize` and `eigh`, and
/// `Error::InvalidInput` for a step that would become smaller than
/// `1e-9`.
pub fn track(
    ion: &Ion,
    p: &Parameters,
    spectrum: &Diagonalized,
    states: &Range<usize>,
    steps: usize,
) -> Result<Tracking, Error> {
    let block = &spectrum.blocks()[0];
    let n = block.evals.len();
    let d = states.len();
    let mut basis = DenseMat::zeros_shape(n, d);
    for (j, m) in states.clone().enumerate() {
        for s in 0..n {
            basis.set(s, j, block.evecs.get(s, m));
        }
    }
    let target = p.zeta_d;
    let mut zeta = 0.0;
    let mut step = target / steps as f64;
    let mut smallest: f64 = 1.0;
    let mut taken = 0;
    let mut eigenvectors = block.evecs.clone();
    while zeta < target {
        let next = (zeta + step).min(target);
        let raised = rebuilt(ion, &Parameters { zeta_d: next, ..*p }, Field::NONE)?;
        let raised_spectrum = diagonalize(
            &raised.h_initial,
            &ion.space,
            &ion.initial,
            &DiagonalizationOpts::default(),
        )?;
        let (followed, overlap) = project(&basis, &raised_spectrum.blocks()[0].evecs)?;
        if overlap < 0.90 {
            step *= 0.5;
            if step < 1e-9 {
                return Err(Error::InvalidInput(format!(
                    "track: the step fell below 1e-9 at zeta_3d = {zeta}"
                )));
            }
            continue;
        }
        zeta = next;
        basis = followed;
        eigenvectors = raised_spectrum.blocks()[0].evecs.clone();
        smallest = smallest.min(overlap);
        taken += 1;
    }
    // the followed subspace in the eigenbasis of the last spectrum: the
    // weight of an eigenstate is the squared norm of its row
    let carried = eigenvectors.adjoint().matmul(&basis);
    let weights = (0..n)
        .map(|m| (0..d).map(|j| carried.get(m, j).abs_sqr()).sum())
        .collect();
    Ok(Tracking {
        smallest,
        steps: taken,
        weights,
    })
}

/// The subspace of the eigenbasis `v` that best carries the `basis` and
/// the smallest squared overlap of a vector of the latter with it: the
/// dominant `d`-dimensional spectral subspace of the projection of the
/// `basis`, `d` the number of its columns.
fn project(basis: &DenseMat, v: &DenseMat) -> Result<(DenseMat, f64), Error> {
    let (n, d) = (v.nrows(), basis.ncols());
    let overlap = basis.adjoint().matmul(v);
    let (values, vectors) = eigh(&overlap.adjoint().matmul(&overlap))?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut w = DenseMat::zeros_shape(n, d);
    for (j, &k) in order.iter().take(d).enumerate() {
        for s in 0..n {
            w.set(s, j, vectors.get(s, k));
        }
    }
    Ok((v.matmul(&w), values[order[d - 1]].max(0.0)))
}
