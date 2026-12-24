//
// Project : RustED (风荷)
// File    : src/xray/rixs_transient.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : RIXS out of a transient state
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::ops::Expr;
use crate::xray::rixs::SpectralCurve2D;
use crate::xray::transient::TransientState;
use crate::xray::types::RixsOpts;

use crate::lineshape::line;
use crate::xray::rixs::check;
use crate::xray::transient::coherence;

/// The transient RIXS spectrum of the density matrix `rho`: the
/// amplitudes of `rixs` between every initial eigenstate `m` and every
/// final eigenstate `f`, `C_fm(omega_in) = sum_n <f| D_out |n> <n| D_in
/// |m> / (omega_in - edge - E_n + E_m + i gamma_h)`, are carried by the
/// whole density matrix and not by populations alone, and the lifetime
/// of the final states enters as the real amplitude `g_f = sqrt(L)` on
/// the path `(m, f)`,
/// `I = sum_f sum_{m m'} rho_{m m'} C_fm C_fm'^* g_f(l - E_f + E_m) g_f(l
/// - E_f + E_m')`: the paths towards one final state interfere. The
/// phases the equilibrium line shape leaves open are fixed by this
/// model. A path of an excitation energy of at most
/// `opts.elastic_tolerance` has the amplitude zero unless
/// `opts.elastic`. For a diagonal `rho` this is the Kramers-Heisenberg
/// sum of `rixs` without any cutoff.
///
/// # Errors
/// Returns the errors of `rixs` about the options, `Error::InvalidInput`
/// for a `hole` of another space than the spectrum of `rho`, and the
/// errors of `Diagonalized::cross` for an operator that maps a state
/// outside the blocks of the other spectrum.
pub fn rixs_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "rixs_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    // the emission `V_r^dag D_out V_q` from every block of the states
    // with one core hole
    let emission: Vec<Vec<(usize, Matrix)>> = (0..hole.blocks().len())
        .map(|q| hole.cross(first, d_out, q, 0.0))
        .collect::<Result<_, _>>()?;
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    // per block of the absorption, the amplitude of every intermediate
    // state towards every initial eigenstate at one incident energy
    let mut propagated: Vec<Vec<Vec<Complex>>> = Vec::new();
    // the amplitudes of one final state on its paths towards every
    // initial eigenstate, at one energy loss
    let mut paths = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = rho.rho(p).expect("a block of the spectrum");
        let absorption = first.cross(hole, d_in, p, 0.0)?;
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            // `R_nm = <n| D_in |m> / (omega_in - edge - (E_n - E_m) + i gamma_h)`
            propagated.clear();
            for (q, matrix) in &absorption {
                let target = &hole.blocks()[*q];
                propagated.push(
                    target
                        .evals
                        .iter()
                        .enumerate()
                        .map(|(n, &energy)| {
                            block
                                .evals
                                .iter()
                                .enumerate()
                                .map(|(m, &initial)| {
                                    let denominator = Complex::new(
                                        omega - opts.edge - energy + initial,
                                        opts.gamma_h,
                                    );
                                    matrix.get(n, m)
                                        * denominator.conj()
                                        * (1.0 / denominator.abs_sqr())
                                })
                                .collect::<Vec<Complex>>()
                        })
                        .collect::<Vec<Vec<Complex>>>(),
                );
            }
            // `C_fm = sum_n <f| D_out |n> R_nm`, the sum over the
            // intermediate states of every block: the paths towards one
            // final state through different blocks interfere too
            for r in 0..first.blocks().len() {
                let final_block = &first.blocks()[r];
                for (f, &final_energy) in final_block.evals.iter().enumerate() {
                    let mut amplitudes = vec![Complex::ZERO; block.evals.len()];
                    for (s, (q, _)) in absorption.iter().enumerate() {
                        let Some((_, emitted)) =
                            emission[*q].iter().find(|(target, _)| *target == r)
                        else {
                            continue;
                        };
                        for (n, row) in propagated[s].iter().enumerate() {
                            for (m, &value) in row.iter().enumerate() {
                                amplitudes[m] += emitted.get(f, n) * value;
                            }
                        }
                    }
                    for (j, &ell) in opts.loss.iter().enumerate() {
                        paths.clear();
                        for (m, &c) in amplitudes.iter().enumerate() {
                            let loss = final_energy - block.evals[m];
                            let shape = opts.width.at(opts.broadening, loss);
                            if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                                paths.push(Complex::ZERO);
                            } else {
                                paths.push(c.scale(line(shape, ell - loss).sqrt()));
                            }
                        }
                        intensity[i][j] += coherence(density, &paths);
                    }
                }
            }
        }
    }
    Ok(SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}
