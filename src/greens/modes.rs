//
// Project : RustED (风荷)
// File    : src/greens/modes.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : period-averaged energies, degenerate multiplets and the
//           dominant Fourier components of the Floquet modes
//

use std::ops::Range;

use std::f64::consts::TAU;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::realtime::{FloquetPeriod, FloquetSpectrum};

use crate::realtime::folded;

/// The entry point named in the errors of the Floquet modes.
const CALLER: &str = "floquet_green";

/// The Floquet states of equal quasi-energy, `|eps_A - eps_B|` below
/// `DEGENERACY Omega`, form one multiplet: they share their
/// representative `eps~`, and the state prepared before the drive keeps
/// its coherences within the multiplet, which the stroboscopic evolution
/// does not average away.
const DEGENERACY: f64 = 1e-8;

/// The Floquet modes in order of quasi-energy, with one representative
/// energy per multiplet and a common grid of photon indices.
pub(super) struct FloquetModes {
    /// The period-averaged energy of every Floquet state, in the order of
    /// the quasi-energies.
    pub(super) averages: Vec<f64>,

    /// The quasi-energy of every Floquet state unfolded onto the dominant
    /// Fourier component of its multiplet, `eps~_A`.
    pub(super) energies: Vec<f64>,

    /// The multiplet of every Floquet state.
    pub(super) multiplets: Vec<usize>,

    /// The drive frequency `Omega = 2 pi / T`.
    pub(super) ohm: f64,

    /// The photon indices resolved, `-(photons as i64)..=(photons as i64)`.
    pub(super) indices: Vec<i64>,

    /// The first state of every multiplet.
    heads: Vec<usize>,
}

impl FloquetModes {
    /// The modes of the Floquet `found` states of the `drive`, their
    /// quasi-energies unfolded with `photons` indices on either side.
    ///
    /// # Errors
    /// Returns the errors of the walk of the period and
    /// `Error::InvalidInput` when the dominant Fourier component of a
    /// multiplet lies at the edge of the photons resolved.
    pub(super) fn resolve(
        drive: &FloquetPeriod<'_>,
        found: &FloquetSpectrum,
        photons: usize,
    ) -> Result<Self, Error> {
        let dim = found.states.nrows();
        let ohm = TAU / found.period;
        let indices = (-(photons as i64)..=(photons as i64)).collect();
        let averages = averages(drive, &found.states)?;
        // Start the search at the representative closest to the period-averaged
        // energy. All states of a multiplet start from the same point.
        let mut energies: Vec<f64> = found
            .energies
            .iter()
            .zip(&averages)
            .map(|(&eps, &average)| average + folded(eps - average, ohm))
            .collect();
        let mut multiplets = vec![0_usize; dim];
        for a in 1..dim {
            multiplets[a] = if found.energies[a] - found.energies[a - 1] <= DEGENERACY * ohm {
                multiplets[a - 1]
            } else {
                multiplets[a - 1] + 1
            };
        }
        let mut heads = Vec::new();
        for (a, &multiplet) in multiplets.iter().enumerate() {
            if heads.len() == multiplet {
                heads.push(a);
            }
            energies[a] = energies[heads[multiplet]];
        }
        let mut modes = Self {
            averages,
            energies,
            multiplets,
            heads,
            ohm,
            indices,
        };
        modes.unfold(drive, found)?;
        Ok(modes)
    }

    /// The contiguous states of one multiplet in the sorted spectrum.
    pub(super) fn members(&self, multiplet: usize) -> Range<usize> {
        let end = self
            .heads
            .get(multiplet + 1)
            .copied()
            .unwrap_or(self.energies.len());
        self.heads[multiplet]..end
    }

    /// The phases `e^{i eps_A t}` and `e^{i n Omega t}` on the photon grid.
    pub(super) fn phases(&self, t: f64) -> (Vec<Complex>, Vec<Complex>) {
        let phase = self
            .energies
            .iter()
            .map(|&e| Complex::from_polar(1.0, e * t))
            .collect();
        let factors = self
            .indices
            .iter()
            .map(|&n| Complex::from_polar(1.0, n as f64 * self.ohm * t))
            .collect();
        (phase, factors)
    }

    /// Put the strongest Fourier component of each multiplet at order zero.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the strongest component of a
    /// multiplet lies at the edge of the photons resolved, more than one
    /// photon on either side, and the errors of the walk of the period.
    fn unfold(&mut self, drive: &FloquetPeriod<'_>, found: &FloquetSpectrum) -> Result<(), Error> {
        let dim = found.states.nrows();
        let count = self.indices.len();
        let mut components: Vec<DenseMat> = (0..count).map(|_| DenseMat::zeros(dim)).collect();
        drive.walk(&found.states, |k, x, _| {
            let (phase, factors) = self.phases(k as f64 * found.dt);
            for (b, &phase) in phase.iter().enumerate() {
                for a in 0..dim {
                    let z = phase * x.get(a, b);
                    for (slot, &factor) in factors.iter().enumerate() {
                        let held = components[slot].get(a, b);
                        components[slot].set(a, b, held + factor * z);
                    }
                }
            }
        })?;
        let mut norms: Vec<Vec<f64>> = vec![vec![0.0_f64; dim]; count];
        for (slot, matrix) in components.iter().enumerate() {
            for (b, norm) in norms[slot].iter_mut().enumerate() {
                *norm = (0..dim).map(|a| matrix.get(a, b).abs_sqr()).sum();
            }
        }
        for (m, &head) in self.heads.iter().enumerate() {
            let members = self.members(m);
            let mut best = (0usize, -1.0_f64);
            for (slot, norm) in norms.iter().enumerate() {
                let total: f64 = norm[members.clone()].iter().sum();
                if total > best.1 {
                    best = (slot, total);
                }
            }
            if count >= 3 && (best.0 == 0 || best.0 + 1 == count) {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the dominant Fourier component of the Floquet states of the quasi-energy {} lies at the edge of the {} photons resolved: enlarge them",
                    found.energies[head],
                    count / 2
                )));
            }
            let energy = self.energies[head] + self.indices[best.0] as f64 * self.ohm;
            self.energies[members].fill(energy);
        }
        Ok(())
    }
}

/// The period-averaged energy of every Floquet state.
///
/// # Errors
/// Returns the errors of the walk of the period.
fn averages(drive: &FloquetPeriod<'_>, states: &DenseMat) -> Result<Vec<f64>, Error> {
    let dim = states.nrows();
    let steps = drive.n_steps();
    let mut averages = vec![0.0_f64; dim];
    drive.walk(states, |_, x, m| {
        let y = m.matmul(x);
        for (a, average) in averages.iter_mut().enumerate() {
            let mut sum = Complex::ZERO;
            for i in 0..dim {
                sum += x.get(i, a).conj() * y.get(i, a);
            }
            *average += sum.re / steps as f64;
        }
    })?;
    Ok(averages)
}
