//
// Project : RustED (风荷)
// File    : src/spectral/lines.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thermal transition intensities and the broadening of spectral lines
//

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::thermal::ThermalState;

use crate::lineshape::profile;

/// The lines of the transitions from the `initial` thermal state under
/// the `operator` to the eigenstates of `final_spectrum`: their position
/// `edge + E_f - E_m` on the energy axis and their integrated intensity
/// `p_m |<f| D |m>|^2`, in the order of the initial blocks, the target
/// blocks, the initial states and the final states. The populations are
/// those of the `ThermalState`: a masked state weighs nothing, a state
/// of a population below `cutoff` is left out, and a line of zero
/// intensity is not a line.
///
/// # Errors
/// Returns the errors of `Diagonalized::cross` for an operator that maps
/// an initial state outside the blocks of `final_spectrum`.
pub(crate) fn collect(
    initial: &ThermalState,
    final_spectrum: &Diagonalized,
    operator: &Expr,
    edge: f64,
    cutoff: f64,
) -> Result<Vec<(f64, f64)>, Error> {
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut lines = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        for (q, matrix) in first.cross(final_spectrum, operator, p, 0.0)? {
            let target = &final_spectrum.blocks()[q];
            for (m, &weight) in initial.weights(p).iter().enumerate() {
                let population = weight / z;
                if population < cutoff {
                    continue;
                }
                for (n, &energy) in target.evals.iter().enumerate() {
                    let intensity = matrix.get(n, m).abs_sqr() * population;
                    if intensity == 0.0 {
                        continue;
                    }
                    lines.push((edge + energy - block.evals[m], intensity));
                }
            }
        }
    }
    Ok(lines)
}

/// The intensity at every energy of the `omega` grid: the `lines`, by
/// their position, their integrated intensity and their line shape,
/// summed with their line shapes.
pub(crate) fn broaden(omega: &[f64], lines: &[(f64, f64, Broadening)]) -> Vec<f64> {
    omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(position, intensity, shape)| intensity * profile(shape, omega - position))
                .sum()
        })
        .collect()
}
