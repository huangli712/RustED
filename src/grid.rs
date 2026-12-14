//
// Project : RustED (风荷)
// File    : src/grid.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the uniform grids of the axes of the spectra and of the baths
//

use crate::error::Error;

/// The uniform grid of `points` energies from `low` to `high`, ends
/// included.
///
/// # Errors
/// Returns `Error::InvalidInput` for less than two points or a bound
/// that is not finite.
pub fn uniform_grid(low: f64, high: f64, points: usize) -> Result<Vec<f64>, Error> {
    if points < 2 || !low.is_finite() || !high.is_finite() {
        return Err(Error::InvalidInput(
            "uniform_grid: at least two points between finite bounds".to_owned(),
        ));
    }
    Ok((0..points)
        .map(|k| low + (high - low) * k as f64 / (points - 1) as f64)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid holds its two ends, its points one step apart.
    #[test]
    fn the_grid_holds_its_ends() {
        let grid = uniform_grid(-2.0, 2.0, 5).expect("grid");
        assert_eq!(grid, vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
        let two = uniform_grid(0.5, 3.5, 2).expect("grid");
        assert_eq!(two, vec![0.5, 3.5]);
    }

    /// Fewer than two points, or a bound that is not finite, is refused.
    #[test]
    fn what_cannot_be_a_grid_is_refused() {
        for (low, high, points) in [
            (0.0, 1.0, 1usize),
            (0.0, 1.0, 0),
            (f64::NAN, 1.0, 3),
            (0.0, f64::INFINITY, 3),
        ] {
            assert!(matches!(
                uniform_grid(low, high, points),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
