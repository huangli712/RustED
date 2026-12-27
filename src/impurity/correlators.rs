//
// Project : RustED (风荷)
// File    : src/impurity/correlators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the correlators of the impurity on the lowest eigenpairs of its
//           blocks: G on the Matsubara points and on the real axis, the
//           occupations and the report of the searches
//

use std::cell::Cell;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::{slice_dotc, slice_norm};

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{FactorId, Sector, Space};
use crate::impurity::lanczos_types::{LanczosReport, LanczosSolver};
use crate::krylov::ArnoldiOpts;
use crate::operators::{Elem, Expr};

use crate::assembly::apply_elem;
use crate::diagonalization::enumerate_by_weight;
use crate::impurity::starts::operator_start;
use crate::krylov::arnoldi_resolvent;

/// What `correlators` returns: `G` on the Matsubara points, `G` on the
/// points of the real axis, the occupations of the modes and the report
/// of the searches.
type Correlators = (Vec<DenseMat>, Vec<DenseMat>, Vec<f64>, LanczosReport);

/// The block holding the images of the states of the sector `from`
/// under the operator `elem`: the block of the image of the first state
/// that has one, `None` when no state has. The conserved blocks are the
/// sectors of charges the creation and the annihilation of a mode shift
/// alike on every state, so the images of a sector lie in one block.
fn target(space: &Space, blocks: &[&BlockBasis], from: &Sector, elem: Elem) -> Option<usize> {
    for &state in from.states() {
        if let Some((image, _)) = apply_elem(space, state, elem) {
            return blocks
                .iter()
                .position(|block| block.sector().position(image).is_some());
        }
    }
    None
}

/// The single-particle Green's function of the Hamiltonian on its kept
/// lowest eigenpairs, the states `|n>` of the energies `E_n = E_ref + e_n`
/// and the shifted Boltzmann weights `w_n`, `Z = sum_n w_n` their sum over
/// the kept states. With the starts `u^+_p = c^dag_p |n>` and
/// `u^-_p = c_p |n>` and `q^{ss'}_{ab}(zeta) = <u^s_a | (zeta - H)^-1 |
/// u^{s'}_b>`, the shifted energies folded into the shifts:
///
/// * `G_ab(z) = (1 / Z) sum_n w_n [q^{++}_{ab}(E_n + z) - q^{--}_{ba}(E_n - z)]`
///
/// the conventions of `lehmann_single`. The points are `z = i omega_n` in
/// `zs` and `z = omega + i eta` on the real axis.
///
/// The figure `G_ba(conj z)` is accumulated as well, from the resolvents
/// of the other start of each pair: its distance to `G` is the
/// `asymmetry` of the report.
///
/// # Errors
///
/// Returns the errors of `enumerate_by_weight`, of `Action::on_block` and of
/// `arnoldi_resolvent`.
#[allow(clippy::too_many_arguments)]
pub(super) fn correlators(
    space: &Space,
    hamiltonian: &Expr,
    blocks: &[BlockBasis],
    modes: &[FactorId],
    beta: f64,
    zs: &[Complex],
    omega: &[f64],
    eta: f64,
    solver: &LanczosSolver,
) -> Result<Correlators, Error> {
    let kept = enumerate_by_weight(
        hamiltonian,
        space,
        blocks,
        beta,
        solver.cutoff,
        solver.max_states,
        &solver.eigensolver,
    )?;
    let orbitals = modes.len();
    let count = zs.len();
    let points = omega.len();
    // The shifts of a state of the energy `e`: `e + z` and `e - z` on the
    // Matsubara points, then `e + r`, `e - r`, `e + r*` and `e - r*` on
    // the points `r = omega + i eta` of the real axis, the last two for
    // `G_ba(r*)`.
    let shift = |k: usize, e: f64| {
        let e = Complex::from(e);
        if k < count {
            e + zs[k]
        } else if k < 2 * count {
            e - zs[k - count]
        } else {
            let (band, k) = ((k - 2 * count) / points, (k - 2 * count) % points);
            let r = Complex::new(omega[k], eta);
            match band {
                0 => e + r,
                1 => e - r,
                2 => e + r.conj(),
                _ => e - r.conj(),
            }
        }
    };
    // Of a point `w`, `z_k` or `r_k`, the index of the shift `e + w`, of
    // `e - w`, and of the two of `conj w`: on the Matsubara axis `conj z`
    // is `-z`, the conjugate shifts are the other two.
    let indices = |k: usize| {
        if k < count {
            (k, count + k, count + k, k)
        } else {
            let k = k - count;
            (
                2 * count + k,
                2 * count + points + k,
                2 * count + 2 * points + k,
                2 * count + 3 * points + k,
            )
        }
    };
    let blank = || vec![DenseMat::zeros_shape(orbitals, orbitals); count + points];
    // `G` over the Matsubara points then the real points, and
    // `conj(G_ba(conj z))` beside it
    let (mut g, mut mirrored) = (blank(), blank());
    let mut report = LanczosReport {
        kept: kept.blocks.iter().map(|block| block.evals.len()).sum(),
        omitted: kept.bound,
        capped: kept.capped,
        max_residual: 0.0,
        asymmetry: 0.0,
        products: 0,
    };
    // The occupations `<n_p> = (1 / Z) sum_n w_n <n | N_p | n>`.
    let mut occupations = vec![0.0f64; orbitals];
    for block in &kept.blocks {
        for (&energy, state) in block.evals.iter().zip(&block.evecs) {
            let weight = (-beta * (energy - kept.emin)).exp();
            for (a, &mode) in modes.iter().enumerate() {
                let found: f64 = block
                    .basis
                    .sector()
                    .states()
                    .iter()
                    .zip(state)
                    .filter(|(basis, _)| {
                        apply_elem(space, **basis, Elem::Annihilate(mode)).is_some()
                    })
                    .map(|(_, amplitude)| amplitude.abs_sqr())
                    .sum();
                occupations[a] += weight * found;
            }
        }
    }
    for occupation in &mut occupations {
        *occupation /= kept.z_kept;
    }
    // The block every (source block, mode, creation and annihilation)
    // ends in: `[0]` the creation, `[1]` the annihilation.
    let bases: Vec<&BlockBasis> = kept.blocks.iter().map(|block| &block.basis).collect();
    let mut targets: Vec<Vec<[Option<usize>; 2]>> = Vec::new();
    for block in &kept.blocks {
        let from = block.basis.sector();
        targets.push(
            modes
                .iter()
                .map(|&mode| {
                    [
                        target(space, &bases, from, Elem::Create(mode)),
                        target(space, &bases, from, Elem::Annihilate(mode)),
                    ]
                })
                .collect(),
        );
    }
    let opts = ArnoldiOpts {
        krylov: solver.krylov,
        tolerance: solver.tolerance,
        budget: solver.budget,
    };
    // One product with the Hamiltonian of a target block serves all the
    // starts that end in it.
    for (t, block) in kept.blocks.iter().enumerate() {
        let to = block.basis.sector();
        let ends_in = |j: usize, add: bool| {
            targets[j]
                .iter()
                .any(|pair| pair[usize::from(!add)] == Some(t))
        };
        let pairs: Vec<(usize, bool)> = (0..kept.blocks.len())
            .flat_map(|j| [(j, true), (j, false)])
            .filter(|(j, add)| ends_in(*j, *add))
            .collect();
        if pairs.is_empty() {
            continue;
        }
        let action = Action::on_block(space, hamiltonian, &block.basis, true)?;
        let products = Cell::new(0usize);
        let matvec = |x: &[Complex]| {
            products.set(products.get() + 1);
            action.apply(x)
        };
        for (j, add) in pairs {
            let from = kept.blocks[j].basis.sector();
            for (&energy, state) in kept.blocks[j].evals.iter().zip(&kept.blocks[j].evecs) {
                // The starts of the sign on the block `t`, the zero ones
                // dropped, as `(mode, vector)`; `add` is a creation.
                let starts = |add: bool| -> Vec<(usize, Vec<Complex>)> {
                    (0..orbitals)
                        .filter(|a| targets[j][*a][usize::from(!add)] == Some(t))
                        .filter_map(|a| {
                            let start = operator_start(space, modes[a], add, from, to, state);
                            (slice_norm(&start) > 0.0).then_some((a, start))
                        })
                        .collect()
                };
                let own = starts(add);
                if own.is_empty() {
                    continue;
                }
                let shifts: Vec<Complex> = (0..2 * count + 4 * points)
                    .map(|k| shift(k, energy))
                    .collect();
                let weight = Complex::from((-beta * (energy - kept.emin)).exp() / kept.z_kept);
                for (s, start) in &own {
                    let found = arnoldi_resolvent(to.len(), matvec, start, &shifts, &opts)?;
                    report.products += products.replace(0);
                    let size = slice_norm(start);
                    for residual in &found.residuals {
                        report.max_residual = report.max_residual.max(residual / size);
                    }
                    // `q(zeta) = <partner | x(zeta)>` from the start `s`
                    for (a, partner) in &own {
                        let q: Vec<Complex> = found
                            .solutions
                            .iter()
                            .map(|x| slice_dotc(partner, x))
                            .collect();
                        for k in 0..count + points {
                            let (plus, minus, conjugate, anticonjugate) = indices(k);
                            if add {
                                // `G_as += w q^{++}_{as}(E + w)`,
                                // `mirrored_sa += w q^{++}_{as}(E + w*)`
                                g[k].add_to(*a, *s, weight * q[plus]);
                                mirrored[k].add_to(*s, *a, weight * q[conjugate].conj());
                            } else {
                                // `G_sa -= w q^{--}_{as}(E - w)`,
                                // `mirrored_as -= w q^{--}_{as}(E - w*)`
                                g[k].add_to(*s, *a, -(weight * q[minus]));
                                mirrored[k].add_to(*a, *s, -(weight * q[anticonjugate].conj()));
                            }
                        }
                    }
                }
            }
        }
    }
    for k in 0..count + points {
        for a in 0..orbitals {
            for b in 0..orbitals {
                report.asymmetry = report
                    .asymmetry
                    .max((g[k].get(a, b) - mirrored[k].get(a, b)).abs());
            }
        }
    }
    let ret = g.split_off(count);
    Ok((g, ret, occupations, report))
}
