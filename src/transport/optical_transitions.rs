//
// Project : RustED
// File    : src/transport/optical_transitions.rs
// Purpose : optical transitions within and outside the retained states
//

use std::f64::consts::PI;

use std::mem::size_of;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{Action, BlockHamiltonian};
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::transport::drude::DrudeSums;
use crate::transport::optical::ConductivityOpts;

use crate::budget::EIGH_COPIES;

use crate::budget::{dense, uncountable};
use crate::krylov::{admitted, tridiagonalize_deflated};
use crate::lineshape::profile;

/// The bytes one line of the regular conductivity keeps.
const LINE: usize = size_of::<(f64, f64)>();

/// The largest squared norm of the image of the current off the states
/// kept, against the squared norm of the image, below which the
/// transitions to the states left out are taken as none.
const NEGLIGIBLE: f64 = 1e-24;

/// The least squared norm of the image of the current off the states
/// kept, against the largest one the images of the basis vectors probed
/// have, below which it is that of an image that vanishes: what the
/// rounding leaves of such an image lies far below.
const VANISHING: f64 = 1e-20;

/// The basis vectors, spread over a block, the images of which give the
/// scale of the current on it.
const PROBES: usize = 8;

/// The orthonormal states kept in one block, in ascending energy order.
#[derive(Default)]
pub(super) struct KeptStates {
    pub(super) energies: Vec<f64>,
    pub(super) states: Vec<Vec<Complex>>,
    /// Populations normalized over the kept states of all blocks.
    pub(super) weights: Vec<f64>,
}

/// One block of the optical trace.
pub(super) struct OpticalBlock<'a> {
    pub(super) block: &'a BlockHamiltonian<'a>,
    pub(super) kept: &'a KeptStates,
    pub(super) opts: &'a ConductivityOpts,
    pub(super) volume: f64,
    pub(super) limits: MemoryLimits,
}

impl OpticalBlock<'_> {
    /// Trace the kinetic energy and both parts of the current image.
    pub(super) fn accumulate(
        &self,
        current: &Action<'_>,
        kinetic: &Action<'_>,
        held: &mut MemoryUsage,
        sums: &mut DrudeSums,
        lines: &mut Vec<(f64, f64)>,
    ) -> Result<(), Error> {
        held.admit(0, self.vectors(2)?, self.limits)?;
        let scale = current_scale(current)?;
        for (n, state) in self.kept.states.iter().enumerate() {
            let image = current.apply(state)?;
            let bond = kinetic.apply(state)?;
            sums.kinetic += self.kept.weights[n] * slice_dotc(state, &bond).re;

            let found = self.to_kept(n, &image, sums);
            held.admit(LINE * found.len(), self.vectors(4)?, self.limits)?;
            held.kept += LINE * found.len();
            lines.extend(found);

            let found = self.to_omitted(n, image, scale, held, sums)?;
            held.kept += LINE * found.len();
            lines.extend(found);
        }
        Ok(())
    }

    /// Each kept pair contributes one direction here and the reverse
    /// direction from the other state. Degenerate pairs give no line.
    fn to_kept(&self, n: usize, image: &[Complex], sums: &mut DrudeSums) -> Vec<(f64, f64)> {
        let (energy, weight) = (self.kept.energies[n], self.kept.weights[n]);
        let mut within = 0.0;
        let mut found = Vec::new();
        for (m, other) in self.kept.states.iter().enumerate() {
            let element = slice_dotc(other, image);
            let gap = self.kept.energies[m] - energy;
            if gap.abs() > self.opts.degeneracy {
                let strength = element.abs_sqr();
                sums.inverse_gap += weight * strength / gap;
                if strength > 0.0 {
                    found.push((
                        gap,
                        PI * (weight - self.kept.weights[m]) * strength / (self.volume * gap),
                    ));
                }
            } else {
                // The projection includes the initial state itself.
                within += element.abs_sqr();
            }
        }
        sums.level += weight * within;
        found
    }

    /// The spectral measure of the current image projected twice off
    /// the kept states supplies both directions of each omitted pair.
    fn to_omitted(
        &self,
        n: usize,
        mut image: Vec<Complex>,
        scale: f64,
        held: &MemoryUsage,
        sums: &mut DrudeSums,
    ) -> Result<Vec<(f64, f64)>, Error> {
        let whole = slice_dotc(&image, &image).re;
        for _ in 0..2 {
            for other in &self.kept.states {
                let overlap = slice_dotc(other, &image);
                for (x, &y) in image.iter_mut().zip(other) {
                    *x -= overlap * y;
                }
            }
        }
        let strength = slice_dotc(&image, &image).re;
        if strength <= NEGLIGIBLE * whole || strength <= VANISHING * scale {
            return Ok(Vec::new());
        }

        // Admit the Krylov basis and dense problem before building them.
        let dim = self.block.basis.len();
        let krylov = self.opts.krylov.min(dim);
        let peak = admitted(
            self.opts.budget,
            self.limits.total,
            &[(krylov, dim)],
            dense(krylov, krylov, EIGH_COPIES + 1),
            self.vectors(self.kept.states.len())?,
        )?;
        held.admit(LINE * 2 * krylov, peak, self.limits)?;
        let matvec = |x: &[Complex]| self.block.hamiltonian.apply(x);
        let measure = tridiagonalize_deflated(dim, &matvec, &image, krylov, &self.kept.states)?;
        let (theta, masses) = measure.spectral_measure()?;
        let (energy, weight) = (self.kept.energies[n], self.kept.weights[n]);
        let mut found = Vec::new();
        for (&theta, &mass) in theta.iter().zip(&masses) {
            let gap = theta - energy;
            if mass > 0.0 && gap.abs() > self.opts.degeneracy {
                sums.inverse_gap += weight * mass / gap;
                let amount = PI * weight * mass / (self.volume * gap);
                found.push((gap, amount));
                found.push((-gap, amount));
            }
        }
        Ok(found)
    }

    /// Storage of `count` complex vectors on this block.
    fn vectors(&self, count: usize) -> Result<usize, Error> {
        count
            .checked_mul(self.block.basis.len())
            .and_then(|n| n.checked_mul(size_of::<Complex>()))
            .ok_or(uncountable(self.limits.total))
    }
}

/// The largest squared norm of the current on a few basis vectors
/// spread over the block.
fn current_scale(current: &Action<'_>) -> Result<f64, Error> {
    let dim = current.dim();
    let probes = dim.min(PROBES);
    let mut scale = 0.0f64;
    for k in 0..probes {
        let mut probe = vec![Complex::ZERO; dim];
        probe[k * dim / probes] = Complex::ONE;
        let image = current.apply(&probe)?;
        scale = scale.max(slice_dotc(&image, &image).re);
    }
    Ok(scale)
}

/// The Lorentzian sum of the regular lines, in sorted order.
pub(super) fn regular(omega: &[f64], lines: &[(f64, f64)], broadening: f64) -> Vec<f64> {
    let lorentz = |x: f64| profile(Broadening::Lorentzian(broadening), x);
    omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(at, weight)| weight * lorentz(omega - at))
                .sum()
        })
        .collect()
}
