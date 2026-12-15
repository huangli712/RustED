//
// Project : RustED (风荷)
// File    : src/solver/nambu.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Nambu assembly of the superconducting impurity solver:
//           the pairing, the star levels and the output in the Nambu
//           spinor
//
use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::Elem;

use crate::bath::MERGE;

use crate::bath::delta as delta_nambu;
use crate::greens::iomega;
use crate::solver::dyson::spectral;

use crate::solver::types::{ImpurityInput, ImpurityOutput, ScImpurityOutput};

/// The superconducting solution from the upper blocks of the Nambu
/// Green's function: `G_ab(i omega_n)` and `F_ab(i omega_n)`, one
/// `orbitals x orbitals` matrix per Matsubara index, the retarded
/// `G^R_ab(omega + i eta)` and the occupations of the modes. The Nambu
/// matrix is `[[G, F], [-F*, -G*]]`, its self-energy
/// `Sigma_N = i omega_n + mu tau_z - Delta_N - G_N^{-1}` is taken with
/// the bath `levels` actually used, and the normal component carries the
/// particle blocks. The full spectrum and the Lanczos solver end here.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Nambu Green's function.
pub(super) fn nambu_output(
    normal: &ImpurityInput,
    levels: &[(f64, Matrix)],
    bath_residual: f64,
    g_blocks: &[Matrix],
    f_blocks: &[Matrix],
    ret: Vec<Matrix>,
    occupations: Vec<f64>,
) -> Result<ScImpurityOutput, Error> {
    let orbitals = normal.modes.len();
    let size = 2 * orbitals;
    let count = normal.delta_iw.len();
    let mut g = vec![Matrix::zeros_shape(size, size); count];
    for n in 0..count {
        for a in 0..orbitals {
            for b in 0..orbitals {
                let g_ab = g_blocks[n].get(a, b);
                let f_ab = f_blocks[n].get(a, b);
                // `G~ = -G^*` and `F^dag = -F^*`
                g[n].set(a, b, g_ab);
                g[n].set(a, orbitals + b, f_ab);
                g[n].set(orbitals + a, b, -f_ab.conj());
                g[n].set(orbitals + a, orbitals + b, -g_ab.conj());
            }
        }
    }
    // `Sigma_N = i omega + mu tau_z - Delta_N - G_N^{-1}` with the bath
    // actually used
    let mut sigma = Vec::with_capacity(count);
    for (n, green) in g.iter().enumerate() {
        let w = iomega(normal.beta, n as i64);
        let mut g0 = delta_nambu(levels, size, Complex::new(0.0, w)).scale(Complex::from(-1.0));
        for i in 0..size {
            let mu = if i < orbitals { normal.mu } else { -normal.mu };
            g0.add_to(i, i, Complex::new(mu, w));
        }
        sigma.push(g0.sub(&green.invert()?));
    }
    // the normal component: the particle blocks
    let mut g_normal = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    let mut s_normal = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    for n in 0..count {
        for i in 0..orbitals {
            for j in 0..orbitals {
                g_normal[n].set(i, j, g[n].get(i, j));
                s_normal[n].set(i, j, sigma[n].get(i, j));
            }
        }
    }
    let a_omega = spectral(&ret);
    Ok(ScImpurityOutput {
        normal: ImpurityOutput {
            g_iw: g_normal,
            sigma_iw: s_normal,
            occupations,
            baths: Vec::new(),
            matrix_bath: None,
            g_omega: ret,
            a_omega,
            sigma_omega: Vec::new(),
        },
        g_nambu_iw: g,
        sigma_nambu_iw: sigma,
        bath: levels.to_vec(),
        bath_residual,
    })
}

/// The static pairing `Delta` of the Hamiltonian of the impurity, `H`
/// holding `1/2 sum_ij Delta_ij c^dag_i c^dag_j` and its conjugate for
/// the impurity modes: a term of the Hamiltonian that changes the fermion
/// number must be such a pairing or its conjugate.
///
/// # Errors
/// Returns `Error::InvalidInput` for a term that changes the fermion
/// number otherwise.
pub(super) fn pairing(normal: &ImpurityInput) -> Result<Matrix, Error> {
    let orbitals = normal.modes.len();
    let mut out = Matrix::zeros_shape(orbitals, orbitals);
    for term in normal.h_int.terms().iter() {
        let change: isize = term
            .ops
            .iter()
            .map(|elem| match elem {
                Elem::Create(_) => 1,
                Elem::Annihilate(_) => -1,
                _ => 0,
            })
            .sum();
        if change == 0 {
            continue;
        }
        // the impurity mode of every operation, `None` for an operation
        // that is neither a creation nor an annihilation
        let modes: Vec<Option<usize>> = term
            .ops
            .iter()
            .map(|elem| match elem {
                Elem::Create(id) | Elem::Annihilate(id) => {
                    normal.modes.iter().position(|mode| mode == id)
                }
                _ => None,
            })
            .collect();
        // the pairing creates two impurity fermions, its conjugate
        // annihilates them
        let pair = modes.len() == 2 && modes.iter().all(Option::is_some) && change.abs() == 2;
        if !pair {
            return Err(Error::InvalidInput(
                "a superconducting impurity problem: a term of the Hamiltonian that changes the fermion number must be the pairing of two impurity modes"
                    .to_owned(),
            ));
        }
        if change == 2 {
            let (i, j) = (modes[0].expect("a mode"), modes[1].expect("a mode"));
            if i != j {
                out.add_to(i, j, term.coef.at(0.0));
                out.add_to(j, i, -term.coef.at(0.0));
            }
        }
    }
    Ok(out)
}

/// The star bath of the normal path in place of the Nambu star bath
/// `levels`: the particles of a residue are a level on its energy, its
/// holes one on the opposite energy; `None` when a residue couples the
/// particles and the holes.
pub(super) fn star_levels(levels: &[(f64, Matrix)], orbitals: usize) -> Option<Vec<(f64, Matrix)>> {
    let mut out = Vec::new();
    for (eps, residue) in levels {
        let mut particles = Matrix::zeros_shape(orbitals, orbitals);
        let mut holes = Matrix::zeros_shape(orbitals, orbitals);
        for i in 0..orbitals {
            for j in 0..orbitals {
                if residue.get(i, orbitals + j) != Complex::ZERO
                    || residue.get(orbitals + i, j) != Complex::ZERO
                {
                    return None;
                }
                particles.set(i, j, residue.get(i, j));
                holes.set(i, j, residue.get(orbitals + i, orbitals + j));
            }
        }
        let empty = |matrix: &Matrix| matrix.raw().iter().all(|z| *z == Complex::ZERO);
        let holes = holes.transpose();
        if *eps == 0.0 {
            // the two poles of the level are one
            let both = particles.add(&holes);
            if !empty(&both) {
                out.push((0.0, both));
            }
        } else {
            if !empty(&particles) {
                out.push((*eps, particles));
            }
            if !empty(&holes) {
                out.push((-*eps, holes));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(out)
}

/// The Nambu star bath of the bath the impurity saw on the normal path:
/// a level of the weight `W` on the energy `eps` is the residue
/// `diag(W, 0)` on `eps` when `eps > 0`, `diag(0, W^T)` on `-eps` when
/// `eps < 0` and `diag(W, W^T) / 2` on `0` otherwise; the levels of one
/// energy are merged.
pub(super) fn nambu_levels(output: &ImpurityOutput, orbitals: usize) -> Vec<(f64, Matrix)> {
    let size = 2 * orbitals;
    // the weight of the particles and of the holes of every level
    let mut parts: Vec<(f64, Matrix, Matrix)> = Vec::new();
    let mut put = |eps: f64, weight: &Matrix| {
        let embed = |offset: usize, scale: f64| -> Matrix {
            let mut out = Matrix::zeros_shape(size, size);
            for i in 0..orbitals {
                for j in 0..orbitals {
                    out.set(offset + i, offset + j, weight.get(i, j).scale(scale));
                }
            }
            out
        };
        let none = Matrix::zeros_shape(size, size);
        let (eps, particles, holes) = if eps > 0.0 {
            (eps, embed(0, 1.0), none)
        } else if eps < 0.0 {
            (-eps, none, embed(orbitals, 1.0).transpose())
        } else {
            (eps, embed(0, 0.5), embed(orbitals, 0.5).transpose())
        };
        parts.push((eps, particles, holes));
    };
    if let Some(star) = &output.matrix_bath {
        for (eps, weight) in star.energies.iter().zip(&star.weights) {
            put(*eps, weight);
        }
    } else {
        for (a, bath) in output.baths.iter().enumerate() {
            if let Some(bath) = bath {
                for (eps, w) in bath.grid.iter().zip(&bath.weights) {
                    if *w == 0.0 {
                        continue;
                    }
                    let mut weight = Matrix::zeros_shape(orbitals, orbitals);
                    weight.set(a, a, Complex::from(*w));
                    put(*eps, &weight);
                }
            }
        }
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, Matrix)> = Vec::new();
    for (eps, particles, holes) in parts {
        let residue = {
            let mut residue = particles;
            for i in 0..size {
                for j in 0..size {
                    residue.add_to(i, j, holes.get(i, j));
                }
            }
            residue
        };
        match out.last_mut() {
            Some((last, sum)) if eps - *last <= MERGE * (1.0 + eps.abs()) => {
                for i in 0..size {
                    for j in 0..size {
                        sum.add_to(i, j, residue.get(i, j));
                    }
                }
            }
            _ => out.push((eps, residue)),
        }
    }
    out
}

/// The solution of the normal path: the Nambu functions are those of a
/// hybridization without an anomalous part, `[[G, 0], [0, -G^*]]`.
pub(super) fn wrap(
    output: ImpurityOutput,
    bath: Vec<(f64, Matrix)>,
    bath_residual: f64,
) -> ScImpurityOutput {
    /// The matrix in the Nambu spinor of the normal path.
    fn nambu(matrix: &Matrix) -> Matrix {
        let orbitals = matrix.nrows();
        let mut out = Matrix::zeros_shape(2 * orbitals, 2 * orbitals);
        for i in 0..orbitals {
            for j in 0..orbitals {
                out.set(i, j, matrix.get(i, j));
                out.set(orbitals + i, orbitals + j, -matrix.get(i, j).conj());
            }
        }
        out
    }
    ScImpurityOutput {
        g_nambu_iw: output.g_iw.iter().map(nambu).collect(),
        sigma_nambu_iw: output.sigma_iw.iter().map(nambu).collect(),
        normal: output,
        bath,
        bath_residual,
    }
}
