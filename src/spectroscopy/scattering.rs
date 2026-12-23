//
// Project : RustED (风荷)
// File    : src/spectroscopy/scattering.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the emission from the core-hole blocks into the final blocks through
//           the Lanczos path, and the RIXS spectrum built through it
//

use fir::complex::Complex;

use crate::basis::{Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::diagonalization::ThermalState;
use crate::error::Error;
use crate::iterative::ResolventOpts;
use crate::ops::Expr;
use crate::sparse::Csr;
use crate::spectroscopy::absorption::Path;
use crate::spectroscopy::rixs::{RixsOpts, SpectralCurve2D};

use crate::blocks::check_blocks;
use crate::lineshape::line;
use crate::spectroscopy::absorption::positions;
use crate::spectroscopy::rixs::check;

/// A final block on the way back: the positions of the states of its
/// sector in the union of the final blocks, and its eigenvectors over
/// those states.
struct Final {
    /// The positions of the states of the sector in the union of the
    /// final blocks.
    places: Vec<usize>,

    /// The number of eigenstates.
    count: usize,

    /// `vectors[a][f]`: the component on the state `a` of the sector of
    /// the eigenstate `f`, the transform of a projected block applied.
    vectors: Vec<Vec<Complex>>,
}

/// The emission from the hole blocks into the final blocks.
struct Emission {
    /// The emission operator from the union of the hole blocks to the
    /// union of the final blocks, sparse.
    operator: Csr,

    /// The final blocks.
    finals: Vec<Final>,
}

impl Emission {
    /// The emission `d_out` from the union of the hole blocks of the
    /// `path` into the final blocks.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for final blocks sharing a state,
    /// the errors of `Expr::transitions` for an operator that maps a
    /// state of the hole blocks outside the final blocks, and of
    /// `Projection::materialize`.
    fn new(path: &Path, d_out: &Expr) -> Result<Emission, Error> {
        let first = path.first;
        let union = Sector::from_sorted(
            first
                .blocks()
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        );
        let count: usize = first
            .blocks()
            .iter()
            .map(|block| block.basis.sector().len())
            .sum();
        if union.len() != count {
            return Err(Error::InvalidInput(
                "the final blocks share a state".to_owned(),
            ));
        }
        let operator = d_out
            .transitions(path.space, &path.union, &union, 0.0)?
            .to_csr(union.len(), path.union.len())?;
        let mut finals = Vec::with_capacity(first.blocks().len());
        // the transforms of the final blocks, materialized once
        let transforms: Vec<Option<&Matrix>> = first
            .blocks()
            .iter()
            .map(|block| match &block.basis {
                BlockBasis::Fock(_) => Ok(None),
                BlockBasis::Projected(projection) => Ok(Some(projection.materialize()?)),
            })
            .collect::<Result<_, Error>>()?;
        for (block, transform) in first.blocks().iter().zip(&transforms) {
            let sector = block.basis.sector();
            // the eigenvectors over the states of the sector, the
            // transform of a projected block applied
            let vectors: Vec<Vec<Complex>> = (0..sector.len())
                .map(|a| {
                    (0..block.evals.len())
                        .map(|f| match transform {
                            None => block.evecs.get(a, f),
                            Some(transform) => (0..transform.ncols())
                                .map(|r| transform.get(a, r) * block.evecs.get(r, f))
                                .sum(),
                        })
                        .collect()
                })
                .collect();
            finals.push(Final {
                places: positions(sector, &union)?,
                count: block.evals.len(),
                vectors,
            });
        }
        Ok(Emission { operator, finals })
    }

    /// `D_out |x>` over the union of the final blocks.
    ///
    /// # Errors
    /// Returns the errors of `Csr::matvec`.
    fn back(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.operator.matvec(x)
    }

    /// `<f| D_out |x>` for every final eigenstate `f` of the final block
    /// `r`, `back` being `D_out |x>`.
    fn amplitudes(&self, r: usize, back: &[Complex]) -> Vec<Complex> {
        let block = &self.finals[r];
        (0..block.count)
            .map(|f| {
                block
                    .places
                    .iter()
                    .zip(&block.vectors)
                    .map(|(&u, row)| row[f].conj() * back[u])
                    .sum()
            })
            .collect()
    }
}

/// The RIXS spectrum of the `initial` thermal state, the one-core-hole
/// Hamiltonian `h_hole` resolved by the Lanczos tridiagonalization
/// instead of the diagonalization: for every initial state `m` and
/// incident energy the vector `(z_m - H_h)^-1 D_in|m>` is solved and
/// carried back by the emission `d_out` into the final eigenstates; the
/// amplitudes, the energy losses and the line of the final states are
/// those of `rixs`. The hole blocks are Fock blocks, the blocks of the
/// `initial` spectrum may be projected. The options are those of `rixs`;
/// `lanczos` certifies the solutions of the resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for a hole block without a state, the
/// errors of `rixs` about the options, the errors of the Lanczos path
/// about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `lanczos.krylov`
/// vectors, and the errors of `Expr::transitions`.
#[allow(clippy::too_many_arguments)]
pub fn rixs_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
    lanczos: &ResolventOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    check_blocks(hole_blocks, "rixs_lanczos")?;
    let path = Path::new(initial, h_hole, space, hole_blocks, opts.edge, *lanczos)?;
    let emission = Emission::new(&path, d_out)?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    for (p, block) in first.blocks().iter().enumerate() {
        let absorption = path.absorption(d_in, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            let shifts = path.shifts(&opts.omega_in, energy, opts.gamma_h);
            let (_, solutions) =
                path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
            for (i, x) in solutions.iter().enumerate() {
                let back = emission.back(x)?;
                for (r, final_block) in first.blocks().iter().enumerate() {
                    for (scattered, &final_energy) in emission
                        .amplitudes(r, &back)
                        .into_iter()
                        .zip(&final_block.evals)
                    {
                        if scattered == Complex::ZERO {
                            continue;
                        }
                        // the energy loss is the excitation energy of the
                        // final state
                        let loss = final_energy - energy;
                        if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                            continue;
                        }
                        let strength = population * scattered.abs_sqr();
                        let shape = opts.width.at(opts.broadening, loss);
                        for (j, &ell) in opts.loss.iter().enumerate() {
                            intensity[i][j] += strength * line(shape, ell - loss);
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::math::stepped_grid;
    use fir::testing::is_close_slices;

    use crate::basis::Charge;
    use crate::diagonalization::DiagOpts;
    use crate::lineshape::{Broadening, LineWidth};
    use crate::spectroscopy::XasOpts;
    use crate::spectroscopy::{IncidentLight, ScatteringGeometry};

    use crate::diagonalization::diagonalize;
    use crate::spectroscopy::absorption::xas_lanczos;
    use crate::spectroscopy::{incoming_operators, outgoing_operators, spectroscopy_sectors};
    use crate::spectroscopy::{rixs, xas};

    use crate::testing::{blocks, ion};

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// expected value.
    fn agree(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        is_close_slices(found, expected, tolerance * peak, 0.0)
    }

    /// The spectra of the Lanczos path are those of the diagonalization:
    /// a `d` ion with one electron over a `p` core shell, `270` states
    /// with one core hole, absorption and scattering; a hole block
    /// without a state is refused.
    #[test]
    fn the_lanczos_spectra_are_the_diagonalized_ones() {
        let (space, h, transition) = ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        assert_eq!(first.iter().map(Sector::len).sum::<usize>(), 10);
        assert_eq!(holes.iter().map(Sector::len).sum::<usize>(), 270);
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let hole = diagonalize(&h, &space, &blocks(&holes), &opts).expect("hole");
        let light = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let d_in = incoming_operators(&space, &transition, &light, None)
            .expect("operators")
            .remove(0);
        let d_out = outgoing_operators(
            &space,
            &transition,
            &light,
            ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("emission")
        .remove(0);

        let xas_opts = XasOpts {
            omega: stepped_grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
        };
        let expected = xas(&initial, &hole, &d_in, &xas_opts).expect("xas");
        let found = xas_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &xas_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect("xas_lanczos");
        assert!(expected.intensity.iter().all(|i| i.is_finite()));
        assert!(expected.intensity.iter().fold(0.0_f64, |p, &x| p.max(x)) > 0.1);
        assert!(agree(&found.intensity, &expected.intensity, 1e-10));

        let rixs_opts = RixsOpts {
            omega_in: stepped_grid(9.0, 0.4, 15),
            loss: stepped_grid(-0.5, 0.1, 61),
            edge: 0.0,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
            elastic: false,
            elastic_tolerance: 0.05,
        };
        let expected = rixs(&initial, &hole, &d_in, &d_out, &rixs_opts).expect("rixs");
        let found = rixs_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &d_out,
            &rixs_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect("rixs_lanczos");
        let peak = expected
            .intensity
            .iter()
            .flatten()
            .fold(0.0_f64, |p, &x| p.max(x));
        assert!(peak > 1e-3);
        for (a, b) in found.intensity.iter().zip(&expected.intensity) {
            assert!(agree(a, b, 1e-10));
        }
        // a hole block without a state
        let void = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(void.is_empty());
        let err = rixs_lanczos(
            &initial,
            &h,
            &space,
            std::slice::from_ref(&void),
            &d_in,
            &d_out,
            &rixs_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect_err("an empty hole block");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "rixs_lanczos: the block 0 holds no state"),
            "{err:?}"
        );
    }
}
