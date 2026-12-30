//
// Project : RustED (风荷)
// File    : src/xray/lines.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal lines of a core-level transition and their
//           broadening
//

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::thermal::ThermalState;

use crate::lineshape::profile;

/// One line of a spectrum: its position on the energy axis and its
/// integrated intensity.
#[derive(Clone, Copy, Debug)]
pub(super) struct Line {
    /// The position on the energy axis.
    pub(super) position: f64,

    /// The integrated intensity.
    pub(super) intensity: f64,
}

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
pub(super) fn thermal_lines(
    initial: &ThermalState,
    final_spectrum: &Diagonalized,
    operator: &Expr,
    edge: f64,
    cutoff: f64,
) -> Result<Vec<Line>, Error> {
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
                    lines.push(Line {
                        position: edge + energy - block.evals[m],
                        intensity,
                    });
                }
            }
        }
    }
    Ok(lines)
}

/// The intensity at every energy of the `omega` grid: every line weighs
/// in with its integrated intensity times the line shape `shape` gives
/// it, taken at the distance of the energy from the position of the
/// line; the lines are summed.
pub(super) fn broaden(
    omega: &[f64],
    lines: &[Line],
    shape: impl Fn(&Line) -> Broadening,
) -> Vec<f64> {
    let shapes: Vec<_> = lines.iter().map(&shape).collect();
    omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .zip(&shapes)
                .map(|(line, &shape)| line.intensity * profile(shape, omega - line.position))
                .sum()
        })
        .collect()
}
