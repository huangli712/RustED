//
// Project : RustED (风荷)
// File    : src/greens/lehmann.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation: its construction
//           from the thermal state, its channels, thermal weights and
//           evaluations in time and frequency
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices};

use crate::error::Error;
use crate::greens::terms::{LehmannTerms, PoleReductionOpts};
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr};
use crate::spectral::Forward;
use crate::thermal::ThermalState;

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense_bytes, ensure};
use crate::greens::terms::{build, row};
use crate::spectral::{
    accumulate_tau, check_retarded_grid, leading, masked_weights, shifted_energies,
};

/// Distinct modes and the requested channels as pairs of indices into them.
type IndexedChannels = (Vec<FactorId>, Vec<(usize, usize)>);

/// The Lehmann terms of one pair of connected blocks with its
/// energies and its kernels, `None` for a channel without one.
#[derive(Clone, Debug)]
pub(super) struct BlockPairTerms {
    /// Shifted energies `E_m - E_min` of the target eigenstates (rows).
    pub(super) rows: Vec<f64>,

    /// Shifted energies `E_n - E_min` of the source eigenstates (columns).
    pub(super) cols: Vec<f64>,

    /// Per target eigenstate, whether its thermal weight is masked: it
    /// is then no origin of a trace and has the weight zero.
    pub(super) row_masked: Vec<bool>,

    /// Per source eigenstate, whether its thermal weight is masked.
    pub(super) col_masked: Vec<bool>,

    /// Per channel, the kernel `<m|F_a|n><n|F_b|m>` of the Lehmann sum:
    /// `None` for a channel the pair does not both link or whose kernel
    /// vanishes on it, no element being kept for it.
    pub(super) kernels: Vec<Option<DenseMat>>,
}

/// Options of the single-particle Lehmann representation.
#[derive(Clone, Debug)]
pub struct LehmannOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// Maximal memory of the kernels of the channels and of the links
    /// of one block they are built from, in bytes. A kernel holds the
    /// exact poles of a channel, one complex number per pair of
    /// eigenstates of two connected blocks.
    pub budget: usize,
}

impl Default for LehmannOpts {
    /// No channel, the default budget `DENSE_BUDGET`.
    fn default() -> LehmannOpts {
        LehmannOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The single-particle Lehmann representation of the chosen channels
/// and its pairs: distinct modes, channels indexing them and, on every
/// pair, one kernel per channel. Its evaluations do not depend on a
/// space.
#[derive(Clone, Debug)]
pub struct SingleParticleGreen {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The modes of the channels, in order of first appearance.
    pub(super) modes: Vec<FactorId>,

    /// The channels, as pairs of indices into `modes`.
    pub(super) channels: Vec<(usize, usize)>,

    /// The connected pairs of blocks.
    pub(super) pairs: Vec<BlockPairTerms>,
}

impl SingleParticleGreen {
    /// The index of the channel `(a, b)`, `a` and `b` being indices
    /// into `SingleParticleGreen::modes`; the `caller` names the function asking for
    /// it in the error.
    pub(super) fn channel(&self, a: usize, b: usize, caller: &str) -> Result<usize, Error> {
        self.channels
            .iter()
            .position(|(x, y)| *x == a && *y == b)
            .ok_or_else(|| {
                Error::InvalidInput(format!("{caller}: the channel ({a}, {b}) was not computed"))
            })
    }

    /// The Boltzmann weights `e^{-beta E}` of the rows and of the
    /// columns of every pair of blocks, taken once for a grid; a masked
    /// state has the weight zero.
    fn weights(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        self.pairs
            .iter()
            .map(|pair| {
                (
                    masked_weights(self.beta, &pair.rows, &pair.row_masked),
                    masked_weights(self.beta, &pair.cols, &pair.col_masked),
                )
            })
            .collect()
    }

    /// The modes of the channels, in order of first appearance.
    pub fn modes(&self) -> &[FactorId] {
        &self.modes
    }

    /// `G_ab(tau)` on the `grid` for the channel `(modes[a], modes[b])`.
    ///
    /// The values of the grid are independent Lehmann sums: with the
    /// feature `parallel` they are evaluated at the same time, every
    /// value being that of the sum done alone.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a `tau` outside `[0, beta]`.
    pub fn tau(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        self.tau_with_table(a, b, grid, "SingleParticleGreen::tau")
    }

    /// `Self::tau` with the errors of the `caller`, which names it.
    pub(super) fn tau_with_table(
        &self,
        a: usize,
        b: usize,
        grid: &[f64],
        caller: &str,
    ) -> Result<Vec<Complex>, Error> {
        let channel = self.channel(a, b, caller)?;
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "{caller}: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = map_indices(available_threads(), grid.len(), |k| {
            self.value(channel, grid[k])
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid.iter().map(|&tau| self.value(channel, tau)).collect();
        Ok(out)
    }

    /// `G_ab(tau)` at one `tau`: the Lehmann sum over the pairs of
    /// connected blocks, the factors of the columns taken once per pair.
    fn value(&self, channel: usize, tau: f64) -> Complex {
        let mut sum = Complex::ZERO;
        for pair in &self.pairs {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            accumulate_tau(
                &mut sum,
                kernel,
                &pair.rows,
                &pair.cols,
                &pair.row_masked,
                self.beta,
                tau,
            );
        }
        sum.scale(-1.0 / self.z_shift)
    }

    /// The thermal anticommutator `<{c_a, c^dag_b}>`: the Lehmann
    /// coefficients of the channel weighted by `w_m + w_n`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed.
    pub fn anticommutator(&self, a: usize, b: usize) -> Result<Complex, Error> {
        let channel = self.channel(a, b, "SingleParticleGreen::anticommutator")?;
        let weights = self.weights();
        let mut sum = Complex::ZERO;
        for (pair, (rows, cols)) in self.pairs.iter().zip(&weights) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            for (m, _) in pair.rows.iter().enumerate() {
                for (n, _) in pair.cols.iter().enumerate() {
                    sum += kernel.get(m, n).scale(rows[m] + cols[n]);
                }
            }
        }
        Ok(sum.scale(1.0 / self.z_shift))
    }

    /// The density matrix `rho_ab = <c^dag_b c_a>` of the modes, in the
    /// order of `SingleParticleGreen::modes` and row-major with `a` the row and `b`
    /// the column: the kernel of the channel `(a, b)` summed over the
    /// weights of its source eigenstates,
    /// `(1/Z_shift) sum_{mn} w_n <m|c_a|n><n|c^dag_b|m>`, a masked state
    /// counting with the weight zero. A pair of modes whose channel was
    /// not computed gives zero.
    pub fn density_matrix(&self) -> Vec<Complex> {
        let k = self.modes.len();
        let weights = self.weights();
        let mut rho = vec![Complex::ZERO; k * k];
        for (channel, &(a, b)) in self.channels.iter().enumerate() {
            rho[a * k + b] = self.occupied(channel, &weights);
        }
        rho.iter().map(|z| z.scale(1.0 / self.z_shift)).collect()
    }

    /// The occupation `<n_mode>`: the diagonal element of the density
    /// matrix of the channel `(mode, mode)`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not among the
    /// modes of the representation or without its computed channel.
    pub fn occupation(&self, mode: FactorId) -> Result<f64, Error> {
        let a = self.modes.iter().position(|&m| m == mode).ok_or_else(|| {
            Error::InvalidInput(format!(
                "SingleParticleGreen::n: the mode {} is not among the modes of the representation",
                mode.index()
            ))
        })?;
        let channel = self.channel(a, a, "SingleParticleGreen::n")?;
        Ok(self
            .occupied(channel, &self.weights())
            .scale(1.0 / self.z_shift)
            .re)
    }

    /// The sum of the kernel of the `channel` over the weights of the
    /// source eigenstates of every pair, `sum_{mn} w_n K_mn`, a masked
    /// state counting with the weight zero.
    fn occupied(&self, channel: usize, weights: &[(Vec<f64>, Vec<f64>)]) -> Complex {
        let mut sum = Complex::ZERO;
        for (pair, (_, cols)) in self.pairs.iter().zip(weights) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            let width = cols.len();
            for line in kernel.as_slice().chunks_exact(width) {
                let mut acc = Complex::ZERO;
                for (z, &w) in line.iter().zip(cols) {
                    // a masked state has the weight zero
                    if w != 0.0 {
                        acc += z.scale(w);
                    }
                }
                sum += acc;
            }
        }
        sum
    }

    /// `G^>(t) = -i <c_a(t) c^dag_b(0)>` on the `grid`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a non-finite time.
    pub fn greens_gtr(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        Ok(self.realtime(a, b, grid)?.iter().map(|g| g[0]).collect())
    }

    /// `G^<(t) = +i <c^dag_b(0) c_a(t)>` on the `grid`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a non-finite time.
    pub fn greens_les(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        Ok(self.realtime(a, b, grid)?.iter().map(|g| g[1]).collect())
    }

    /// `G^R(t) = -i <{c_a(t), c^dag_b(0)}>` on the `grid`: the
    /// anticommutator without the theta function, `G^R = G^> - G^<`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a non-finite time.
    pub fn greens_ret(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        Ok(self.realtime(a, b, grid)?.iter().map(|g| g[2]).collect())
    }

    /// `(G^>, G^<, G^R)` of the channel `(a, b)` on the `grid`:
    /// `G^>(t) = -i (1/Z_shift) sum_{mn} w_m K_mn e^{i (E_m - E_n) t}`,
    /// `G^<(t) = +i (1/Z_shift) sum_{mn} w_n K_mn e^{i (E_m - E_n) t}`
    /// with `K_mn = <m|c_a|n> conj(<m|c_b|n>)`.
    fn realtime(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<[Complex; 3]>, Error> {
        let channel = self.channel(a, b, "SingleParticleGreen::realtime")?;
        for &t in grid {
            if !t.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "SingleParticleGreen::realtime: the time {t} is not finite"
                )));
            }
        }
        let weights = self.weights();
        #[cfg(feature = "parallel")]
        let out: Vec<[Complex; 3]> = map_indices(available_threads(), grid.len(), |k| {
            self.real(channel, &weights, grid[k])
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<[Complex; 3]> = grid
            .iter()
            .map(|&t| self.real(channel, &weights, t))
            .collect();
        Ok(out)
    }

    /// `(G^>, G^<, G^R)` at one time, the sums of the channel over the
    /// pairs of blocks.
    fn real(&self, channel: usize, weights: &[(Vec<f64>, Vec<f64>)], t: f64) -> [Complex; 3] {
        let (mut gtr, mut les) = (Complex::ZERO, Complex::ZERO);
        for (pair, (rows, cols)) in self.pairs.iter().zip(weights) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            for (m, em) in pair.rows.iter().enumerate() {
                for (n, en) in pair.cols.iter().enumerate() {
                    let k = kernel.get(m, n);
                    if k == Complex::ZERO {
                        continue;
                    }
                    let phase = Complex::from_polar(1.0, (em - en) * t);
                    gtr += k.scale(rows[m]) * phase;
                    les += k.scale(cols[n]) * phase;
                }
            }
        }
        let gtr = gtr * Complex::new(0.0, -1.0 / self.z_shift);
        let les = les * Complex::new(0.0, 1.0 / self.z_shift);
        [gtr, les, gtr - les]
    }

    /// The real part of the Hermitian spectral matrix element `A_ab` on
    /// the `grid`, with a Lorentzian of half width `eta`:
    /// `Re A_ab = (1/pi Z_shift) sum_{mn} (w_m + w_n) Re K_mn eta / ((omega + E_m - E_n)^2 + eta^2)`.
    ///
    /// The full element is `A_ab = i (G^R_ab - conj(G^R_ba)) / (2 pi)`.
    /// On the diagonal this reduces to `-Im G^R_aa / pi`. For complex
    /// off-diagonal channels, `-Im G^R_ab / pi` need not be `Re A_ab`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed, a non-positive or non-finite `eta` or a non-finite
    /// frequency.
    pub fn spectral_function(
        &self,
        a: usize,
        b: usize,
        grid: &[f64],
        eta: f64,
    ) -> Result<Vec<f64>, Error> {
        const CALLER: &str = "SingleParticleGreen::spectral_function";
        let channel = self.channel(a, b, CALLER)?;
        check_retarded_grid(CALLER, grid, eta)?;
        let weights = self.weights();
        #[cfg(feature = "parallel")]
        let out: Vec<f64> = map_indices(available_threads(), grid.len(), |k| {
            self.spectral(channel, &weights, grid[k], eta)
        });
        #[cfg(not(feature = "parallel"))]
        let out: Vec<f64> = grid
            .iter()
            .map(|&omega| self.spectral(channel, &weights, omega, eta))
            .collect();
        Ok(out)
    }

    /// `Re A_ab(omega)` at one frequency, the sum of the channel over the
    /// pairs of blocks.
    fn spectral(
        &self,
        channel: usize,
        weights: &[(Vec<f64>, Vec<f64>)],
        omega: f64,
        eta: f64,
    ) -> f64 {
        let mut acc = 0.0f64;
        for (pair, (rows, cols)) in self.pairs.iter().zip(weights) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            for (m, em) in pair.rows.iter().enumerate() {
                for (n, en) in pair.cols.iter().enumerate() {
                    let weight = rows[m] + cols[n];
                    let amp = kernel.get(m, n).re;
                    if weight == 0.0 || amp == 0.0 {
                        continue;
                    }
                    let d = omega + (em - en);
                    acc += amp * weight * eta / (d * d + eta * eta);
                }
            }
        }
        acc / (PI * self.z_shift)
    }

    /// The terms of the channel `(a, b)`, `a` and `b` being indices
    /// into `SingleParticleGreen::modes`, with the approximations of `opts` applied.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a tolerance that is not finite and non-negative.
    pub fn terms(
        &self,
        a: usize,
        b: usize,
        opts: &PoleReductionOpts,
    ) -> Result<LehmannTerms, Error> {
        let channel = self.channel(a, b, "SingleParticleGreen::terms")?;
        let mut rows = Vec::new();
        for pair in &self.pairs {
            // without a kernel on the pair the row keeps its terms, zero
            let kernel = pair.kernels[channel].as_ref();
            for (m, &em) in pair.rows.iter().enumerate() {
                let terms = pair
                    .cols
                    .iter()
                    .enumerate()
                    .map(|(n, &en)| {
                        (
                            en,
                            kernel.map_or(Complex::ZERO, |k| k.get(m, n)),
                            pair.col_masked[n],
                        )
                    })
                    .collect();
                rows.push(row(self.beta, em, pair.row_masked[m], terms));
            }
        }
        build(self.beta, self.z_shift, rows, opts)
    }
}

/// Check the fermion modes and index them in order of first appearance.
pub(super) fn index_channels(
    caller: &str,
    space: &Space,
    requested: &[(FactorId, FactorId)],
) -> Result<IndexedChannels, Error> {
    let mut modes: Vec<FactorId> = Vec::new();
    // Index each fermion at first use, keeping the requested channel order.
    let mut index = |id| -> Result<usize, Error> {
        space.check_fermion(id, caller)?;
        Ok(modes.iter().position(|&m| m == id).unwrap_or_else(|| {
            modes.push(id);
            modes.len() - 1
        }))
    };
    let mut channels = Vec::with_capacity(requested.len());
    for &(a, b) in requested {
        channels.push((index(a)?, index(b)?));
    }
    Ok((modes, channels))
}

/// The `matrix` when it holds a non-zero element, `None` otherwise: a
/// kernel of zeros is not kept.
fn non_zero(matrix: DenseMat) -> Option<DenseMat> {
    (!matrix.as_slice().iter().all(|z| *z == Complex::ZERO)).then_some(matrix)
}

/// The elementwise product `a_ij conj(b_ij)`.
fn hadamard_conj(a: &DenseMat, b: &DenseMat) -> DenseMat {
    let mut out = DenseMat::zeros_shape(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(i, j, a.get(i, j) * b.get(i, j).conj());
        }
    }
    out
}

/// The single-particle Lehmann representation of the thermal state
/// `ts` on the channels of `opts`:
/// `G_ab(tau) = -(1/Z_shift) sum_{mn} e^{-(beta - tau)(E_m - E_min)}
/// e^{-tau (E_n - E_min)} <m|c_a|n><n|c^dag_b|m>`.
///
/// The kernels are billed before they are built, by the pairs of
/// blocks both operators of a channel connect; a channel keeps no
/// kernel on a pair of blocks without both of its links there or with
/// a kernel that vanishes on it.
///
/// # Errors
/// Returns `Error::InvalidInput` for a channel naming a mode that is
/// not a fermion or a missing addition or removal image,
/// `Error::CapacityExceeded` when the kernels need more
/// than the budget of `opts`, and the errors of `Diagonalized::connect`.
pub fn lehmann_single(ts: &ThermalState, opts: LehmannOpts) -> Result<SingleParticleGreen, Error> {
    let diag = ts.diagonalized();
    let (modes, channels) = index_channels("lehmann_single", &diag.space, &opts.channels)?;
    let ops: Vec<Expr> = modes
        .iter()
        .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
        .collect();

    // Annihilation links determine the matrix elements in both directions,
    // but cannot reveal missing creation targets in a restricted space.
    let dimension: usize = diag.blocks().iter().map(|block| block.basis.len()).sum();
    let additions =
        (dimension != diag.space.dim()).then(|| ops.iter().map(Expr::dagger).collect::<Vec<_>>());

    // The kernels of the channels, and the links of the block that
    // takes most of them.
    let mut kernels = 0usize;
    let mut transient = 0usize;
    for (source, block) in diag.blocks().iter().enumerate() {
        if let Some(additions) = &additions {
            diag.targets(source, additions, 0.0)?;
        }
        let connected = diag.targets(source, &ops, 0.0)?;
        let bytes: Vec<Vec<usize>> = connected
            .iter()
            .map(|targets| {
                targets
                    .iter()
                    .map(|&target| {
                        dense_bytes(diag.blocks()[target].basis.len(), block.basis.len(), 1)
                    })
                    .collect()
            })
            .collect();
        for (a, b) in &channels {
            for (target, bytes) in connected[*a].iter().zip(&bytes[*a]) {
                if connected[*b].contains(target) {
                    kernels = kernels.saturating_add(*bytes);
                }
            }
        }
        let of_block: usize = bytes.iter().flatten().sum();
        transient = transient.max(of_block);
    }
    ensure(kernels.saturating_add(transient), opts.budget)?;

    let mut pairs = Vec::new();
    for source in 0..diag.blocks().len() {
        let forward = Forward::of(diag, &ops, source)?;
        for &target in &forward.targets {
            let link = |mode: usize| leading(&forward.links[mode], target);
            // the kernel of a channel, kept with a non-zero element only
            let kernel = |a: usize, b: usize| match (link(a), link(b)) {
                (Some(left), Some(right)) => non_zero(hadamard_conj(left, right)),
                _ => None,
            };
            let kernels: Vec<Option<DenseMat>> =
                channels.iter().map(|&(a, b)| kernel(a, b)).collect();
            // a pair no channel connects is left out
            if kernels.iter().all(Option::is_none) {
                continue;
            }
            pairs.push(BlockPairTerms {
                rows: shifted_energies(diag, target),
                cols: shifted_energies(diag, source),
                row_masked: ts.mask(target).to_vec(),
                col_masked: ts.mask(source).to_vec(),
                kernels,
            });
        }
    }
    Ok(SingleParticleGreen {
        beta: ts.beta(),
        z_shift: ts.shifted_partition_function(),
        modes,
        channels,
        pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    use std::mem::size_of;
    use std::slice::from_ref;

    use fir::linalg::DenseMat;

    use fir::math::linspace;

    use crate::blocks::{BlockBasis, Projection};
    use crate::dense::MatrixExt;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, Factor, Sector, Space, Spin};
    use crate::operators::{Elem, Expr, Term};
    use crate::realtime::{OperatorEvolution, OperatorEvolutionOpts, TrackSpec};
    use crate::thermal::ThermalState;

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::greens::lehmann_single;
    use crate::operators::hermitian_pair;

    use crate::testing::{
        atom, empty_level, fock_blocks, hubbard, lehmann, quarter_level, slices_close, thermal,
    };

    const GRID: [f64; 6] = [0.0, 0.3, 1.7, 4.0, 12.5, -0.9];

    /// The Lehmann representation of the diagonal channel of the mode `a`.
    fn diagonal_of(state: &ThermalState, a: FactorId) -> SingleParticleGreen {
        let opts = LehmannOpts {
            channels: vec![(a, a)],
            ..Default::default()
        };
        lehmann_single(state, opts).expect("lehmann")
    }

    /// The times of the tests of the real-time functions.
    /// One channel `(a, a)` of the mode `a`.
    fn diagonal(a: FactorId) -> LehmannOpts {
        LehmannOpts {
            channels: vec![(a, a)],
            ..Default::default()
        }
    }

    /// Two modes with an imaginary hopping: the off-diagonal Green's
    /// function is complex and `rho = -G(beta)` is Hermitian.
    #[test]
    fn with_an_imaginary_hopping_the_off_diagonal_greens_function_is_complex_and_rho_is_hermitian()
    {
        let ids = [FactorId::new(0), FactorId::new(1)];
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("Space::new");
        let hop = Complex::new(0.0, 0.4);
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[0])]),
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[1])]),
            Term::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])]),
            Term::new(
                hop.conj(),
                vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
            ),
        ]);
        let beta = 5.0;
        let state = thermal(&h, &space, beta);
        let opts = LehmannOpts {
            channels: vec![(ids[0], ids[1]), (ids[1], ids[0])],
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts).expect("lehmann");
        let g01 = lehmann.tau(0, 1, &[beta]).expect("tau")[0];
        let g10 = lehmann.tau(1, 0, &[beta]).expect("tau")[0];
        assert!(g01.im.abs() > 1e-3);
        let rho = state.density_matrix(&ids).expect("rho");
        assert!((rho[1] + g01).abs() < 1e-14);
        assert!((rho[2] + g10).abs() < 1e-14);
        assert!((rho[1] - rho[2].conj()).abs() < 1e-14);
    }

    /// A low temperature does not produce non-finite values.
    #[test]
    fn a_low_temperature_produces_no_non_finite_values() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let beta = 200.0;
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let g = lehmann
            .tau(0, 0, &[0.0, 0.5, 100.0, 199.5, beta])
            .expect("tau");
        assert!(g.iter().all(|z| z.is_finite()));
        let n = state.occupation(a).expect("n");
        assert!((g[0].re + 1.0 - n).abs() < 1e-12);
        assert!((g[4].re + n).abs() < 1e-12);
        assert!(lehmann.tau(0, 0, &[beta + 1.0]).is_err());
        assert!(lehmann.tau(1, 1, &[0.0]).is_err());
    }

    /// A masked state is no origin of a trace and counts with the weight
    /// zero where both ends are weighted: the single level with
    /// `e^{-beta eps} = 1/4` truncated at `0.3` loses `0.2`, and
    /// `G(tau) = -0.8 exp(-eps tau)`, the anticommutator `0.8` (the
    /// integral of the spectral function), the spectral function the
    /// Lorentzian of strength `0.8`, and `G^> = G^R = -i 0.8
    /// exp(-i eps t)`, `G^< = 0`.
    #[test]
    fn a_masked_state_is_no_origin_of_a_trace_and_counts_with_the_weight_zero() {
        let beta = 3.0;
        let (space, h, mode) = quarter_level(beta);
        let state = thermal(&h, &space, beta);
        let cut = state.truncate(0.3).expect("truncate");
        assert!((cut.omitted - 0.2).abs() < 1e-12);
        let lehmann = lehmann_single(&cut.state, diagonal(mode)).expect("lehmann");
        let eps = 4f64.ln() / beta;
        let strength = Complex::from(1.0 - cut.omitted);
        let taus = [0.0, 0.5, 1.7, beta];
        let g = lehmann.tau(0, 0, &taus).expect("tau");
        for (g, &tau) in g.iter().zip(&taus) {
            let expected = strength.scale((-eps * tau).exp());
            assert!((*g + expected).abs() < 1e-12, "{g} vs {expected}");
        }
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti - strength).abs() < 1e-12, "{anti}");
        let (eta, omegas) = (0.2, [-1.0, 0.0, eps, 2.0 + eps]);
        let a = lehmann
            .spectral_function(0, 0, &omegas, eta)
            .expect("spectral");
        for (a, &omega) in a.iter().zip(&omegas) {
            let d = omega - eps;
            let expected = strength.re * eta / (PI * (d * d + eta * eta));
            assert!((a - expected).abs() < 1e-12, "{a} vs {expected}");
        }
        let times = [0.0, 0.7, -2.3, 12.5];
        let gtr = lehmann.greens_gtr(0, 0, &times).expect(">");
        let les = lehmann.greens_les(0, 0, &times).expect("<");
        let ret = lehmann.greens_ret(0, 0, &times).expect("R");
        for k in 0..times.len() {
            let phase = Complex::from_polar(1.0, -eps * times[k]);
            let expected = strength * phase * Complex::new(0.0, -1.0);
            assert!((gtr[k] - expected).abs() < 1e-12);
            assert_eq!(les[k], Complex::ZERO);
            assert!((ret[k] - expected).abs() < 1e-12);
        }
    }

    /// The annihilator of the first of two up modes over a down mode on
    /// heterogeneous blocks, the singly occupied states split by spin
    /// and the doubly occupied ones together: from the two-particle
    /// block it reaches both singly occupied blocks, one state each,
    /// where dropping a block receiving a part of the images left
    /// none, and the Green's function is the one of the particle-number
    /// sectors.
    #[test]
    fn connect_keeps_the_part_landing_in_the_block() {
        let ids: Vec<FactorId> = (0..3).map(FactorId::new).collect();
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        let h = Expr::new(Complex::from(0.3), vec![Elem::Number(ids[0])])
            + Expr::new(Complex::from(-0.7), vec![Elem::Number(ids[1])])
            + Expr::new(Complex::from(1.1), vec![Elem::Number(ids[2])]);
        let block =
            |charges: &[Charge]| BlockBasis::Fock(Sector::new(&space, charges).expect("sector"));
        let blocks = vec![
            block(&[Charge::NFermion(0)]),
            block(&[Charge::NUp(1), Charge::NDown(0)]),
            block(&[Charge::NUp(0), Charge::NDown(1)]),
            block(&[Charge::NFermion(2)]),
            block(&[Charge::NFermion(3)]),
        ];
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        let found = diag.connect(&c, 3, 0.0).expect("connect");
        assert_eq!(found.iter().map(|(j, _)| *j).collect::<Vec<_>>(), [1, 2]);
        assert_eq!((found[0].1.nrows(), found[0].1.ncols()), (2, 3));
        assert_eq!((found[1].1.nrows(), found[1].1.ncols()), (1, 3));
        let opts = LehmannOpts {
            channels: vec![(ids[0], ids[0])],
            ..Default::default()
        };
        let mixed = lehmann_single(
            &ThermalState::new(diag, 1.3).expect("thermal"),
            opts.clone(),
        )
        .expect("lehmann");
        let plain: Vec<BlockBasis> = (0..=3).map(|n| block(&[Charge::NFermion(n)])).collect();
        let diag =
            diagonalize(&h, &space, &plain, &DiagonalizationOpts::default()).expect("diagonalize");
        let sectors =
            lehmann_single(&ThermalState::new(diag, 1.3).expect("thermal"), opts).expect("lehmann");
        let taus = [0.0, 0.3, 0.7, 1.3];
        let mixed = mixed.tau(0, 0, &taus).expect("tau");
        let sectors = sectors.tau(0, 0, &taus).expect("tau");
        assert!(slices_close(&mixed, &sectors, 1e-14));
    }

    /// Two modes with the singly occupied sector split into its
    /// symmetric and its antisymmetric state: a projected block holds
    /// fewer states than its sector. `connected` covers the blocks
    /// `connect` lists through the states the transforms are made of,
    /// and the Lehmann representation is the one of the particle-number
    /// sectors. The Hamiltonian keeps the symmetry of the split.
    #[test]
    fn projected_blocks_of_reduced_dimension_connect() {
        let ids: Vec<FactorId> = (0..2).map(FactorId::new).collect();
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        let (eps, t) = (Complex::from(0.5), Complex::from(0.8));
        let h = Expr::new(eps, vec![Elem::Number(ids[0])])
            + Expr::new(eps, vec![Elem::Number(ids[1])])
            + Expr::new(t, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])])
            + Expr::new(t, vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])]);
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let root = Complex::from(FRAC_1_SQRT_2);
        let split = |sign: f64| {
            let transform = DenseMat::from_vec(2, 1, vec![root, root.scale(sign)]);
            BlockBasis::Projected(Projection::new(one.clone(), transform).expect("projection"))
        };
        let blocks = vec![
            BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(0)]).expect("sector")),
            split(1.0),
            split(-1.0),
            BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(2)]).expect("sector")),
        ];
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let mut ops = Vec::new();
        for &id in &ids {
            ops.push(Expr::new(Complex::ONE, vec![Elem::Annihilate(id)]));
            ops.push(Expr::new(Complex::ONE, vec![Elem::Create(id)]));
        }
        for source in 0..blocks.len() {
            let listed = diag.targets(source, &ops, 0.0).expect("targets");
            for (op, targets) in ops.iter().zip(&listed) {
                let found: Vec<usize> = diag
                    .connect(op, source, 0.0)
                    .expect("connect")
                    .iter()
                    .map(|(j, _)| *j)
                    .collect();
                assert!(
                    found.iter().all(|j| targets.contains(j)),
                    "the block {source}: {targets:?} do not cover {found:?}"
                );
            }
        }
        // a creation operator from the empty state reaches both projected blocks
        assert_eq!(diag.targets(0, &ops, 0.0).expect("targets")[1], [1, 2]);
        let opts = LehmannOpts {
            channels: vec![(ids[0], ids[0]), (ids[1], ids[1]), (ids[0], ids[1])],
            ..Default::default()
        };
        let mixed = lehmann_single(
            &ThermalState::new(diag, 1.0).expect("thermal"),
            opts.clone(),
        )
        .expect("lehmann");
        let plain: Vec<BlockBasis> = (0..=2)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        let diag =
            diagonalize(&h, &space, &plain, &DiagonalizationOpts::default()).expect("diagonalize");
        let sectors =
            lehmann_single(&ThermalState::new(diag, 1.0).expect("thermal"), opts).expect("lehmann");
        let taus = [0.0, 0.4, 1.0];
        for (a, b) in [(0, 0), (1, 1), (0, 1)] {
            assert!(slices_close(
                &mixed.tau(a, b, &taus).expect("tau"),
                &sectors.tau(a, b, &taus).expect("tau"),
                1e-14
            ));
        }
    }

    /// A quench to the initial Hamiltonian is the equilibrium Lehmann
    /// representation: `|Delta|^2 <= 1e-18` for every pair of times,
    /// and a conserved observable stays constant.
    #[test]
    fn no_quench_is_the_lehmann_representation() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let (dt, beta, nt) = (0.25, 8.0, 6);
        let modes = [FactorId::new(0), FactorId::new(3)];
        let number = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])]);
        let tracked = TrackSpec {
            modes: &modes,
            observables: from_ref(&number),
        };
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            nt,
            &space,
            &blocks,
            tracked,
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: modes.iter().map(|mode| (*mode, *mode)).collect(),
                ..Default::default()
            },
        )
        .expect("lehmann");
        for (k, &mode) in modes.iter().enumerate() {
            for n in 0..=nt {
                for np in 0..=nt {
                    let t = (n as f64 - np as f64) * dt;
                    let g = evo.greens_gtr(mode, n, np).expect("gtr");
                    let expected = lehmann.greens_gtr(k, k, &[t]).expect("gtr")[0];
                    assert!((g - expected).abs_sqr() <= 1e-18, "G^>({n}, {np})");
                    let l = evo.greens_les(mode, n, np).expect("les");
                    let expected = lehmann.greens_les(k, k, &[t]).expect("les")[0];
                    assert!((l - expected).abs_sqr() <= 1e-18, "G^<({n}, {np})");
                    let r = evo.greens_ret(mode, n, np).expect("ret");
                    if np <= n {
                        let expected = lehmann.greens_ret(k, k, &[t]).expect("ret")[0];
                        assert!((r - expected).abs_sqr() <= 1e-18, "G^R({n}, {np})");
                    } else {
                        assert_eq!(r, Complex::ZERO);
                    }
                }
            }
        }
        let occupation = state.occupation(modes[0]).expect("n");
        for n in 0..=nt {
            let gap = (evo.expectation(0, n).expect("n") - Complex::from(occupation)).abs();
            assert!(gap < 1e-13, "n at {n}: {gap:.3e}");
        }
        let full = (nt + 1) * 3 * space.dim() * space.dim() * size_of::<Complex>();
        assert!(evo.history_bytes() < full / 2, "{}", evo.history_bytes());
    }

    /// At `t = 0` the mixed branches are the imaginary-time Green's
    /// function: `G^{t tau}(0, tau) = G(tau)` and
    /// `G^{tau t}(tau, 0) = -G(beta - tau)`.
    #[test]
    fn at_zero_time_the_mixed_branches_are_lehmann() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let (dt, beta, nt) = (0.25, 8.0, 2);
        let mode = FactorId::new(0);
        let evo = OperatorEvolution::quench(
            &h,
            &h,
            nt,
            &space,
            &fock_blocks(&space),
            TrackSpec {
                modes: from_ref(&mode),
                observables: &[],
            },
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let lehmann = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: vec![(mode, mode)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let grid: Vec<f64> = linspace(0.0, beta, 41);
        let backward: Vec<f64> = grid.iter().map(|x| beta - x).collect();
        let forward = lehmann.tau(0, 0, &grid).expect("tau");
        let backward = lehmann.tau(0, 0, &backward).expect("tau");
        for (k, &tau) in grid.iter().enumerate() {
            let found = evo.greens_mixed(mode, 0, tau).expect("mixed");
            let missed = (found - forward[k]).abs();
            assert!(missed <= 1e-12, "tau {tau}: {missed}");
            let found = evo.greens_mixed_transpose(mode, 0, tau).expect("mixed");
            let missed = (found + backward[k]).abs();
            assert!(missed <= 1e-12, "tau {tau}: {missed}");
        }
    }

    /// The greater, lesser and retarded components of the mode `a` of
    /// the Hubbard dimer agree with the dense propagation
    /// `-i Tr[rho c(t) c^dag]`, `+i Tr[rho c^dag c(t)]`, `c(t) = U^dag c U`.
    #[test]
    fn dimer_matches_the_dense_propagation() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let beta = 8.0;
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = diagonal_of(&state, a);
        let gtr = lehmann.greens_gtr(0, 0, &GRID).expect("gtr");
        let les = lehmann.greens_les(0, 0, &GRID).expect("les");
        let ret = lehmann.greens_ret(0, 0, &GRID).expect("ret");

        let all = Sector::new(&space, &[]).expect("sector");
        let dense = h.assemble(&space, &all, &all, 0.0).expect("assemble");
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(a)])
            .assemble(&space, &all, &all, 0.0)
            .expect("c");
        let n = dense.nrows();
        let (evals, evecs) = eigh(&dense).expect("eigh");
        let emin = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mut rho = DenseMat::zeros(n);
        for (i, &w) in weights.iter().enumerate() {
            rho.set(i, i, Complex::from(w / z));
        }
        let rho = evecs.matmul(&rho).matmul(&evecs.adjoint());
        for (i, &t) in GRID.iter().enumerate() {
            let mut u = DenseMat::zeros(n);
            for (k, &e) in evals.iter().enumerate() {
                u.set(k, k, Complex::from_polar(1.0, -e * t));
            }
            let u = evecs.matmul(&u).matmul(&evecs.adjoint());
            let c_fock = u.adjoint().matmul(&c).matmul(&u);
            let g = rho.matmul(&c_fock).matmul(&c.adjoint());
            let l = rho.matmul(&c.adjoint()).matmul(&c_fock);
            let mut sum_g = Complex::ZERO;
            let mut sum_l = Complex::ZERO;
            for k in 0..n {
                sum_g += g.get(k, k);
                sum_l += l.get(k, k);
            }
            let g = sum_g * Complex::new(0.0, -1.0);
            let l = sum_l * Complex::new(0.0, 1.0);
            assert!(
                (gtr[i] - g).abs() < 1e-13,
                "G^> at t = {t}: {} vs {g}",
                gtr[i]
            );
            assert!(
                (les[i] - l).abs() < 1e-13,
                "G^< at t = {t}: {} vs {l}",
                les[i]
            );
            assert!((ret[i] - (g - l)).abs() < 1e-13, "G^R at t = {t}");
        }

        let defect = gtr[0] - les[0] + Complex::new(0.0, 1.0);
        assert!(defect.abs_sqr() <= 1e-20);
        let defect = ret[0] + Complex::new(0.0, 1.0);
        assert!(defect.abs_sqr() <= 1e-20);
        let occupation = state.occupation(a).expect("n");
        assert!((les[0] - Complex::new(0.0, occupation)).abs() < 1e-14);
        assert!((ret[5] - (gtr[5] - les[5])).abs() < 1e-14);
    }

    /// The Hubbard dimer: ground-state energy and the sum rules
    /// `G(0^+) = -(1 - n)`, `G(beta) = -n` and `rho = -G(beta)`.
    #[test]
    fn the_dimer_keeps_its_sum_rules() {
        let (u, t) = (1.0, 0.5);
        let (space, h) = hubbard(2, t, u, 0.0);
        let state = thermal(&h, &space, 8.0);
        let e0 = (u - (u * u + 16.0 * t * t).sqrt()) / 2.0;
        assert!((state.energy_min() - e0).abs() < 1e-12);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let n = state.occupation(a).expect("n");
        let g = lehmann.tau(0, 0, &[0.0, 8.0]).expect("tau");
        assert!((g[0].re + 1.0 - n).abs() < 1e-14);
        assert!((g[1].re + n).abs() < 1e-14);
        let rho = state.density_matrix(&[a]).expect("rho")[0];
        assert!((rho + g[1]).abs() < 1e-14);
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti.re - 1.0).abs() < 1e-12);
    }

    /// The Hubbard atom with `E_min != 0`: the same sum rules.
    #[test]
    fn the_hubbard_atom_with_a_non_zero_e_min_keeps_the_sum_rules() {
        let (u, mu, beta) = (1.7, 0.6, 4.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let z = 1.0 + 2.0 * (beta * mu).exp() + (beta * (2.0 * mu - u)).exp();
        let n = ((beta * mu).exp() + (beta * (2.0 * mu - u)).exp()) / z;
        let g = lehmann.tau(0, 0, &[0.0, beta]).expect("tau");
        assert!((g[0].re + 1.0 - n).abs() < 1e-14);
        assert!((g[1].re + n).abs() < 1e-14);
    }

    /// The spectral function of the Hubbard atom at low temperature
    /// integrates to the anticommutator and peaks at the removal pole
    /// `-mu` and the addition pole `U - mu`, each with half of the
    /// degenerate ground-state weight.
    #[test]
    fn the_spectral_function_of_the_hubbard_atom_integrates_to_the_anticommutator_and_peaks_at_the_removal_and_addition_poles()
     {
        let (u, mu, beta) = (1.7, 0.6, 40.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let (eta, step, half) = (0.05, 0.01, 3000);
        let grid: Vec<f64> = (-half..=half).map(|k| step * k as f64).collect();
        let spectral = lehmann
            .spectral_function(0, 0, &grid, eta)
            .expect("spectral function");
        let sum: f64 = spectral.iter().sum::<f64>() * step;
        assert!((sum - 1.0).abs() < 3e-3, "sum rule: {sum}");
        for pole in [-mu, -mu + u] {
            let k = ((pole / step).round() as isize + half) as usize;
            let peak = spectral[k];
            assert!(peak > 0.45 / (PI * eta), "pole at {pole}: {peak}");
            let wing = if pole < 0.0 { k - 40 } else { k + 40 };
            assert!(
                spectral[wing] < 0.03 * peak,
                "wing at {pole}: {}",
                spectral[wing]
            );
        }
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti.re - 1.0).abs() < 1e-12);
    }

    /// For a real hopping the off-diagonal spectrum is real and
    /// symmetric: `A_01 = A_10`.
    #[test]
    fn for_a_real_hopping_the_off_diagonal_spectrum_is_real_and_symmetric() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let state = thermal(&h, &space, 8.0);
        let ids = [space.storage_order()[0], space.storage_order()[2]];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[1]), (ids[1], ids[0])],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let grid = [-1.2, 0.0, 0.7];
        let a01 = lehmann.spectral_function(0, 1, &grid, 0.1).expect("A_01");
        let a10 = lehmann.spectral_function(1, 0, &grid, 0.1).expect("A_10");
        for k in 0..grid.len() {
            assert!((a01[k] - a10[k]).abs() < 1e-14);
            assert!(a01[k].abs() > 1e-3 || k == 1);
        }
    }

    /// A channel keeps no kernel on a pair of blocks without both of
    /// its links there. A spin-up and a spin-down fermion in the sectors
    /// of `(N_up, N_down)`: `c_up` leads a sector to the one of a spin-up
    /// particle fewer and `c_down` to the one of a spin-down particle
    /// fewer, so of the channels `(c_up, c_up)`, `(c_down, c_down)` and
    /// `(c_up, c_down)` every connected pair of blocks carries one
    /// kernel, and the mixed channel is zero. A boson in a channel, or a
    /// mode outside the space, is refused.
    #[test]
    fn a_channel_without_a_link_has_no_kernel() {
        let ids = [FactorId::new(0), FactorId::new(1)];
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-0.4), vec![Elem::Number(ids[0])]),
            Term::new(Complex::from(0.7), vec![Elem::Number(ids[1])]),
        ]);
        let blocks: Vec<BlockBasis> = [(1, 1), (0, 1), (1, 0), (0, 0)]
            .iter()
            .map(|&(up, down)| {
                BlockBasis::Fock(
                    Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
                )
            })
            .collect();
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 5.0).expect("thermal state");
        let found = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[0]), (ids[1], ids[1]), (ids[0], ids[1])],
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        assert_eq!(found.pairs.len(), 4);
        for pair in &found.pairs {
            let kept: Vec<bool> = pair.kernels.iter().map(Option::is_some).collect();
            assert_eq!(kept.iter().filter(|k| **k).count(), 1, "{kept:?}");
        }
        let grid = [0.0, 2.5, 5.0];
        let (up, down, mixed) = (
            found.tau(0, 0, &grid).expect("tau"),
            found.tau(1, 1, &grid).expect("tau"),
            found.tau(0, 1, &grid).expect("tau"),
        );
        assert!(up.iter().any(|z| z.abs() > 1e-3));
        assert!(down.iter().any(|z| z.abs() > 1e-3));
        assert_eq!(mixed, [Complex::ZERO; 3]);
        assert_eq!(found.anticommutator(0, 1).expect("sum"), Complex::ZERO);
        // the terms of a channel without a kernel are those of rows of zero
        found.terms(0, 1, &Default::default()).expect("terms");

        // a fermion and a boson: the boson is no mode of the representation
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 2,
            },
        ])
        .expect("Space::new");
        let h = Expr::new(Complex::from(0.7), vec![Elem::Number(ids[1])]);
        let diag = diagonalize(
            &h,
            &space,
            &[BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize");
        let state = ThermalState::new(diag, 5.0).expect("thermal state");
        assert!(matches!(
            lehmann_single(&state, diagonal(ids[1])),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            lehmann_single(&state, diagonal(FactorId::new(7))),
            Err(Error::InvalidInput(_))
        ));
    }

    /// An annihilator that kills the vacuum does not make the missing
    /// addition spectrum zero. Both images must have a resolution.
    #[test]
    fn a_vacuum_projection_cannot_supply_the_addition_spectrum() {
        let (space, modes) = crate::testing::modes(1);
        let sector = Sector::new(&space, &[]).expect("parent");
        let vacuum =
            Projection::new(sector, DenseMat::from_real(2, 1, &[1.0, 0.0])).expect("vacuum");
        let diag = diagonalize(
            &Expr::default(),
            &space,
            &[BlockBasis::Projected(vacuum)],
            &Default::default(),
        )
        .expect("diag");
        let ts = ThermalState::new(diag, 1.0).expect("thermal");
        assert_eq!(ts.occupation(modes[0]).expect("occupation"), 0.0);
        assert!(matches!(
            lehmann_single(&ts, diagonal(modes[0])),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A cutoff of zero changes nothing: the representation of the state
    /// `truncate(0.0)` returns, and its term lists, evaluate bit for bit
    /// as those of the state itself, with and without approximations.
    #[test]
    fn a_zero_cutoff_changes_nothing() {
        let (space, h) = hubbard(2, 0.6, 2.3, 1.1);
        let beta = 5.0;
        let state = thermal(&h, &space, beta);
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let modes = space.storage_order();
        let opts = LehmannOpts {
            channels: vec![(modes[0], modes[0]), (modes[2], modes[2])],
            ..Default::default()
        };
        let a = lehmann_single(&state, opts.clone()).expect("lehmann");
        let b = lehmann_single(&plain, opts).expect("lehmann");
        let taus = [0.0, 0.3, 1.7, 4.0, beta];
        let times = [0.0, 0.3, 1.7, 4.0, 12.5, -0.9];
        let omegas = [-3.0, -0.5, 0.0, 1.1, 4.0];
        let ns = [-3, -1, 0, 2, 7];
        for c in 0..2usize {
            assert_eq!(
                a.tau(c, c, &taus).expect("tau"),
                b.tau(c, c, &taus).expect("tau")
            );
            assert_eq!(
                a.spectral_function(c, c, &omegas, 0.1).expect("spectral"),
                b.spectral_function(c, c, &omegas, 0.1).expect("spectral")
            );
            assert_eq!(
                a.greens_gtr(c, c, &times).expect(">"),
                b.greens_gtr(c, c, &times).expect(">")
            );
            assert_eq!(
                a.greens_les(c, c, &times).expect("<"),
                b.greens_les(c, c, &times).expect("<")
            );
            assert_eq!(
                a.greens_ret(c, c, &times).expect("R"),
                b.greens_ret(c, c, &times).expect("R")
            );
            assert_eq!(
                a.anticommutator(c, c).expect("sum"),
                b.anticommutator(c, c).expect("sum")
            );
            for list in [
                crate::greens::PoleReductionOpts::default(),
                crate::greens::PoleReductionOpts {
                    pole_tol: 1e-3,
                    coeff_tol: 1e-4,
                    thermal_cutoff: 1e-6,
                },
            ] {
                let x = a.terms(c, c, &list).expect("terms");
                let y = b.terms(c, c, &list).expect("terms");
                assert_eq!(x.len(), y.len());
                assert_eq!(x.tau(&taus).expect("tau"), y.tau(&taus).expect("tau"));
                assert_eq!(
                    x.imfreq(&ns).expect("imfreq"),
                    y.imfreq(&ns).expect("imfreq")
                );
                assert_eq!(
                    x.retarded(&omegas, 0.1).expect("retarded"),
                    y.retarded(&omegas, 0.1).expect("retarded")
                );
                assert_eq!(
                    x.spectral_function(&omegas, 0.1).expect("spectral"),
                    y.spectral_function(&omegas, 0.1).expect("spectral")
                );
                assert_eq!(x.moment(2), y.moment(2));
            }
        }
    }

    /// For a unit-modulus complex hopping `t`, the off-diagonal spectral
    /// weights at the two poles are `+t/2` and `-t/2`, not real numbers.
    #[test]
    fn a_complex_hopping_distinguishes_the_real_spectrum_from_minus_im_g() {
        let (space, _, a, b) = atom(0.0, 0.0);
        let t = Complex::new(0.6, 0.8);
        let h = hermitian_pair(t, &[Elem::Create(a), Elem::Annihilate(b)]);
        let green = lehmann(&thermal(&h, &space, 4.0), 2);
        let (grid, eta) = ([0.0, 1.0], 0.2);
        let opts = crate::greens::PoleReductionOpts::default();
        let ab = green.terms(0, 1, &opts).expect("ab");
        let ba = green.terms(1, 0, &opts).expect("ba");
        let g_ab = ab.retarded(&grid, eta).expect("G_ab");
        let g_ba = ba.retarded(&grid, eta).expect("G_ba");
        let real = green.spectral_function(0, 1, &grid, eta).expect("Re A_ab");
        let terms = ab.spectral_function(&grid, eta).expect("Re A_ab");
        for (k, &w) in grid.iter().enumerate() {
            let line = |x: f64| eta / (PI * (x * x + eta * eta));
            let expected = t.scale(0.5 * (line(w - 1.0) - line(w + 1.0)));
            let spectral = Complex::new(0.0, 0.5 / PI) * (g_ab[k] - g_ba[k].conj());
            assert!((spectral - expected).abs() < 1e-13);
            assert!((real[k] - expected.re).abs() < 1e-13);
            assert!((terms[k] - expected.re).abs() < 1e-13);
        }
        assert!((real[0] + g_ab[0].im / PI).abs() > 0.1);
    }

    /// The kernels are billed before they are built, by the pairs of
    /// blocks both operators of a channel connect: `c` bridges the `56`
    /// elements of the dimer among its particle-number sectors, and the
    /// links of one block at most `24` more.
    #[test]
    fn the_kernels_are_billed_before_they_are_built() {
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, 8.0);
        let build = |budget: usize| {
            lehmann_single(
                &state,
                LehmannOpts {
                    channels: vec![(FactorId::new(0), FactorId::new(0))],
                    budget,
                },
            )
        };
        let estimate = (56 + 24) * 16;
        let full = build(estimate).expect("the exact estimate fits");
        let stored: usize = full
            .pairs
            .iter()
            .map(|pair| {
                pair.kernels
                    .iter()
                    .flatten()
                    .map(|k| k.as_slice().len())
                    .sum::<usize>()
            })
            .sum();
        assert_eq!(stored, 56);
        assert!(matches!(
            build(estimate - 1),
            Err(Error::CapacityExceeded { requested, limit })
                if requested == estimate && limit == estimate - 1
        ));
    }

    /// With the feature `parallel`, the values of a grid evaluated at
    /// the same time are those of the Lehmann sums done alone, bit by
    /// bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_evaluation_is_the_serial_one() {
        let beta = 5.0;
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(2)),
                    (FactorId::new(1), FactorId::new(1)),
                ],
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        let grid: Vec<f64> = linspace(0.0, beta, 257);
        // The modes are listed in order of first appearance: the channels
        // `(0, 2)` and `(1, 1)` are the pairs of indices `(0, 1)` and `(2, 2)`.
        for (a, b) in [(0, 1), (2, 2)] {
            let found = lehmann.tau(a, b, &grid).expect("tau");
            let channel = lehmann
                .channels
                .iter()
                .position(|listed| *listed == (a, b))
                .expect("the channel is computed");
            let expected: Vec<Complex> = grid
                .iter()
                .map(|&tau| lehmann.value(channel, tau))
                .collect();
            assert_eq!(found, expected);
        }
    }

    /// An empty level at `beta eps = 40` truncated at `1e-10`: the
    /// particle pole is kept, the anticommutator is `1 - omitted`, and
    /// `G(0^+)` differs from `-(1 - n)` by at most the omitted weight.
    #[test]
    fn the_particle_pole_of_an_empty_level_is_kept() {
        let beta = 2.0;
        let (space, h, mode) = empty_level(beta);
        let state = thermal(&h, &space, beta);
        let cut = state.truncate(1e-10).expect("truncate");
        let tiny = (-40f64).exp();
        assert!((cut.omitted - tiny / (1.0 + tiny)).abs() < 1e-17);
        let lehmann = lehmann_single(&cut.state, diagonal(mode)).expect("lehmann");
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti.re - (1.0 - cut.omitted)).abs() < 1e-15, "{anti}");
        let g0 = lehmann.tau(0, 0, &[0.0]).expect("tau")[0];
        let n = cut.state.occupation(mode).expect("n");
        assert!((g0 + Complex::from(1.0 - n)).abs() <= cut.omitted * (1.0 + 1e-12));
    }

    /// A masked state is masked in its pair, and a state without a
    /// masked one leaves every mask unset.
    #[test]
    fn the_masks_follow_the_truncation() {
        let (beta, u) = (20.0, 3.0);
        let (space, h, up, _) = atom(u, u / 2.0);
        let state = thermal(&h, &space, beta);
        let cut = state.clone().truncate(1e-6).expect("truncate");
        let opts = diagonal(up);
        let found = lehmann_single(&cut.state, opts.clone()).expect("lehmann");
        assert!(
            found
                .pairs
                .iter()
                .any(|pair| pair.row_masked.iter().any(|&m| m))
        );
        // without a masked state no mask is set
        let plain = lehmann_single(&state, opts).expect("lehmann");
        assert!(
            plain
                .pairs
                .iter()
                .all(|pair| pair.row_masked.iter().all(|&m| !m))
        );
    }

    /// `SingleParticleGreen::density_matrix` and `SingleParticleGreen::n` are those of the thermal
    /// state up to the order of the sums: on the Hubbard atom, the dimer
    /// and the dimer with an imaginary hopping, with every pair of modes
    /// a channel in a scrambled order and on a truncated state. A pair of
    /// modes without its channel gives zero; a mode that is not listed or
    /// without its diagonal channel is refused.
    #[test]
    fn the_density_matrix_from_the_kernels() {
        let dimer = hubbard(2, 1.0, 4.0, 2.0);
        let ids = dimer.0.storage_order();
        let hop = Complex::new(0.0, 0.7);
        let imaginary = dimer.1.clone()
            + Expr::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[2])])
            + Expr::new(
                hop.conj(),
                vec![Elem::Create(ids[2]), Elem::Annihilate(ids[0])],
            );
        let atom = hubbard(1, 0.0, 1.7, 0.6);
        let models = [
            (atom.0, atom.1, 4.0, None),
            (dimer.0.clone(), dimer.1, 5.0, Some(0.05)),
            (dimer.0, imaginary, 5.0, None),
        ];
        for (space, h, beta, cutoff) in models {
            let state = thermal(&h, &space, beta);
            let state = match cutoff {
                Some(cutoff) => state.truncate(cutoff).expect("truncate").state,
                None => state,
            };
            let modes = space.storage_order();
            let k = modes.len();
            // every pair of modes a channel, the diagonal ones last
            let mut channels: Vec<(FactorId, FactorId)> = (0..k)
                .flat_map(|a| (0..k).map(move |b| (modes[a], modes[b])))
                .collect();
            channels.reverse();
            let lehmann = lehmann_single(
                &state,
                LehmannOpts {
                    channels,
                    ..Default::default()
                },
            )
            .expect("lehmann");
            // the modes follow their first appearance, the last one first here
            assert_eq!(lehmann.modes()[0], modes[k - 1]);
            let position = |mode: FactorId| {
                lehmann
                    .modes()
                    .iter()
                    .position(|&m| m == mode)
                    .expect("listed")
            };
            let expected = state.density_matrix(modes).expect("rho");
            let found = lehmann.density_matrix();
            assert_eq!(found.len(), k * k);
            for (a, &first) in modes.iter().enumerate() {
                for (b, &second) in modes.iter().enumerate() {
                    let x = found[position(first) * k + position(second)];
                    let y = expected[a * k + b];
                    assert!(
                        (x - y).abs() < 1e-13 * (1.0 + y.abs()),
                        "({a}, {b}): {x} vs {y}"
                    );
                }
                let x = lehmann.occupation(first).expect("n");
                let y = state.occupation(first).expect("n");
                assert!((x - y).abs() < 1e-13, "the mode {first:?}: {x} vs {y}");
            }
        }

        // Two modes with an imaginary hopping, the diagonal channel of
        // the second one missing.
        let ids = [FactorId::new(0), FactorId::new(1)];
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("Space::new");
        let hop = Complex::new(0.0, 0.4);
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[0])]),
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[1])]),
            Term::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])]),
            Term::new(
                hop.conj(),
                vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
            ),
        ]);
        let state = thermal(&h, &space, 5.0);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[0]), (ids[0], ids[1]), (ids[1], ids[0])],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let found = lehmann.density_matrix();
        let reference = state.density_matrix(&ids).expect("rho");
        for slot in 0..3 {
            assert!(
                (found[slot] - reference[slot]).abs() < 1e-13,
                "the entry {slot}"
            );
        }
        // the channel `(1, 1)` is missing: zero where the state holds `<n_1>`
        assert_eq!(found[3], Complex::ZERO);
        assert!(reference[3].re > 1e-3);
        assert!((lehmann.occupation(ids[0]).expect("n") - reference[0].re).abs() < 1e-13);
        assert!(matches!(
            lehmann.occupation(ids[1]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            lehmann.occupation(FactorId::new(7)),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Channels that were not computed and non-finite times are
    /// refused.
    #[test]
    fn the_real_time_functions_refuse_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 4.0);
        let lehmann = diagonal_of(&state, space.storage_order()[0]);
        assert!(lehmann.greens_gtr(0, 1, &[0.0]).is_err());
        assert!(lehmann.greens_les(1, 0, &[0.0]).is_err());
        assert!(lehmann.greens_ret(0, 0, &[f64::NAN]).is_err());
    }

    /// Invalid inputs are refused.
    #[test]
    fn the_spectral_function_refuses_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 4.0);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        assert!(
            lehmann
                .spectral_function(0, 0, &[], 0.1)
                .expect("empty")
                .is_empty()
        );
        assert!(lehmann.spectral_function(0, 0, &[], f64::NAN).is_err());
        assert!(lehmann.spectral_function(1, 1, &[0.0], 0.1).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], 0.0).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], -0.1).is_err());
        assert!(
            lehmann
                .spectral_function(0, 0, &[f64::INFINITY], 0.1)
                .is_err()
        );
    }
}
