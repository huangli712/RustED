//
// Project : RustED
// File    : src/diagonalization/ground.rs
// Purpose : ground level of a single sparse Hermitian operator
//

use fir::complex::Complex;
use fir::rng::{Lcg, Rng};
use fir::sparse::Csr;

use crate::error::Error;
use crate::krylov::EigensolverOpts;

use crate::diagonalization::search::SEED;

use crate::diagonalization::search::level_partner;
use crate::krylov::lanczos;
use crate::vector::orthogonalize;

/// The Ritz residual asked of the ground state.
const GROUND_TOL: f64 = 1e-12;

/// The ground level of the Hermitian `h`: its energy and an orthonormal
/// basis of its states. Unlike `complete_level`, this search projects
/// only the starts and accepted partners, not the Lanczos recurrence.
/// The first fallback to a known state ends the search.
///
/// # Errors
/// Returns the errors of `lanczos` and `Error::NotConverged` for a start
/// in the span of the states found.
pub(crate) fn ground_level(
    h: &Csr,
    search: usize,
    degeneracy: f64,
) -> Result<(f64, Vec<Vec<Complex>>), Error> {
    let dim = h.nrows();
    let matvec = |x: &[Complex]| Ok(h.mat_vec(x));
    let opts = EigensolverOpts {
        max_basis: search,
        tolerance: GROUND_TOL,
        ..EigensolverOpts::default()
    };
    let first = lanczos(dim, matvec, &opts)?;
    let energy = first.eigenvalues()[0];
    let width = degeneracy * (1.0 + energy.abs());
    let mut states = vec![first.eigenvector(0).to_vec()];
    let opts = EigensolverOpts {
        tolerance: 1e-10,
        ..opts
    };
    // One draw per component, not the two draws of `rand_complex`.
    let mut generator = Lcg::new(SEED);
    let mut noise = move || {
        let state = generator.next_u64();
        Complex::new(
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
            ((state >> 24) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0,
        )
    };
    while states.len() < dim {
        let mut start: Vec<Complex> = (0..dim).map(|_| noise()).collect();
        let norm = orthogonalize(&mut start, &states);
        if norm <= 1e-8 {
            return Err(Error::NotConverged {
                iterations: states.len(),
                residual: norm,
            });
        }
        for s in start.iter_mut() {
            *s = s.scale(norm.recip());
        }
        let Some(mut partner) = level_partner(start, matvec, None, &opts, &[], energy, width)?
        else {
            break;
        };
        let shared = states
            .iter()
            .map(|state| {
                state
                    .iter()
                    .zip(&partner)
                    .map(|(v, p)| v.conj() * *p)
                    .sum::<Complex>()
            })
            .map(|overlap| overlap.abs_sqr())
            .fold(0.0, f64::max);
        if shared >= 0.5 {
            break;
        }
        let norm = orthogonalize(&mut partner, &states);
        for p in partner.iter_mut() {
            *p = p.scale(norm.recip());
        }
        states.push(partner);
    }
    Ok((energy, states))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::{slice_dotc, slice_normalize};

    /// On the zero matrix every start is an eigenvector. The first
    /// partner is the projected one-draw LCG vector, up to a phase.
    #[test]
    fn a_flat_level_keeps_the_projected_start() {
        let h = Csr::from_entries(3, 3, Vec::new());
        let (energy, states) = ground_level(&h, 3, 1e-9).expect("flat level");
        assert_eq!(energy, 0.0);
        assert_eq!(states.len(), 3);
        let mut draw = [
            Complex::new(-0.05576735211595896, -0.9998847372256001),
            Complex::new(-0.5672101946539723, -0.9999471692132147),
            Complex::new(0.7619762102028718, -0.999784915013403),
        ];
        let projection = slice_dotc(&states[0], &draw);
        for (x, &v) in draw.iter_mut().zip(&states[0]) {
            *x -= projection * v;
        }
        slice_normalize(&mut draw);
        assert!((slice_dotc(&states[1], &draw).abs() - 1.0).abs() < 1e-13);
        for (i, state) in states.iter().enumerate() {
            for other in &states[..i] {
                assert!(slice_dotc(state, other).abs() < 1e-13);
            }
        }
    }

    /// Even when both eigenvalues lie inside the width, a search that
    /// falls back onto the known ground state ends the enumeration.
    #[test]
    fn a_known_state_ends_the_sparse_search() {
        let hop = Complex::new(0.0, 1.0);
        let h = Csr::from_entries(2, 2, vec![(0, 1, hop), (1, 0, hop.conj())]);
        let (energy, states) = ground_level(&h, 2, 2.0).expect("ground level");
        assert!((energy + 1.0).abs() < 1e-13);
        assert_eq!(states.len(), 1);
    }
}
