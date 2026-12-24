//
// Project : RustED (风荷)
// File    : src/xray/xas_transient.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption out of a transient state
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::{Broadening, LineWidth};
use crate::ops::Expr;
use crate::xray::common::SpectralCurve;
use crate::xray::xas::XasOpts;

use crate::xray::common::{check_common, check_grid};

use crate::xray::transient::TransientState;

use crate::xray::transient::coherence;

/// The transient X-ray absorption spectrum of the density matrix `rho`
/// under the absorption operator `d`, per polarization channel: the
/// populations of `xas` give way to the whole density matrix,
/// `I(omega) = (gamma / pi) sum_n sum_{m m'} <n| D |m> rho_{m m'}
/// conj(<n| D |m'>) / [(omega - edge - E_n + E_m + i gamma) (omega -
/// edge - E_n + E_m' - i gamma)]`: the amplitude of every intermediate
/// state `n` is the resolvent at the complex energy `omega + i gamma`,
/// and the amplitudes towards the eigenstates `m` of one block
/// interfere through their coherences. The line is the Lorentzian of the
/// broadening; for a diagonal `rho` this is `xas` without any cutoff.
/// The `cutoff` is not applied: a coherence carries the weight of both
/// of its states.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options, for a broadening that is not Lorentzian or a table of
/// widths, for a `hole` of
/// another space than the spectrum of `rho`, and the errors of
/// `Diagonalized::cross` for an operator that maps a state outside the
/// blocks of `hole`.
pub fn xas_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d: &Expr,
    opts: &XasOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    let Broadening::Lorentzian(gamma) = opts.broadening else {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum broadens Lorentzian, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    };
    if matches!(opts.width, LineWidth::Table(_)) {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum takes the width of the broadening, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    }
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "xas_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    let mut intensity = vec![0.0; opts.omega.len()];
    // the amplitude of one intermediate state towards every initial
    // eigenstate, at one energy
    let mut row = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = rho.rho(p).expect("a block of the spectrum");
        for (q, matrix) in first.cross(hole, d, p, 0.0)? {
            let target = &hole.blocks()[q];
            for (n, &energy) in target.evals.iter().enumerate() {
                for (i, &omega) in opts.omega.iter().enumerate() {
                    row.clear();
                    for (m, &initial) in block.evals.iter().enumerate() {
                        // `1 / (omega - edge - (E_n - E_m) + i gamma)`
                        let denominator = Complex::new(omega - opts.edge - energy + initial, gamma);
                        row.push(
                            matrix.get(n, m) * denominator.conj() * (1.0 / denominator.abs_sqr()),
                        );
                    }
                    intensity[i] += gamma / PI * coherence(density, &row);
                }
            }
        }
    }
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}
