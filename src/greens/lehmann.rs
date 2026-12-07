//
// Project : RustED (风荷)
// File    : src/greens/lehmann.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation on the
//           imaginary-time axis
//

use std::collections::BTreeSet;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use serde::{Deserialize, Serialize};

use crate::basis::FactorId;
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::ThermalState;

use crate::capacity::DENSE_BUDGET;

use crate::capacity::{dense, ensure};

/// The Lehmann terms of one pair of connected blocks, serialized with
/// its energies and its kernels, `null` for a channel without one. A
/// deserialized pair holds finite energies and, per channel, a kernel
/// of the shape of the pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "PairData")]
pub(super) struct Pair {
    /// Shifted energies `E_m - E_min` of the target eigenstates (rows).
    pub(super) rows: Vec<f64>,

    /// Shifted energies `E_n - E_min` of the source eigenstates (columns).
    pub(super) cols: Vec<f64>,

    /// Per target eigenstate, whether its thermal weight is masked: it
    /// is then no origin of a trace and has the weight zero. A list
    /// without a mask is not written.
    #[serde(skip_serializing_if = "none_masked")]
    pub(super) row_masked: Vec<bool>,

    /// Per source eigenstate, whether its thermal weight is masked.
    #[serde(skip_serializing_if = "none_masked")]
    pub(super) col_masked: Vec<bool>,

    /// Per channel, the kernel `<m|F_a|n><n|F_b|m>` of the Lehmann sum:
    /// `None` for a channel the pair does not both link or whose kernel
    /// vanishes on it, no element being kept for it.
    pub(super) kernels: Vec<Option<Matrix>>,
}

/// A pair of connected blocks as deserialized, before its kernels are
/// checked against its energies.
#[derive(Deserialize)]
struct PairData {
    /// Shifted energies of the target eigenstates.
    rows: Vec<f64>,

    /// Shifted energies of the source eigenstates.
    cols: Vec<f64>,

    /// Per target eigenstate, whether its weight is masked.
    #[serde(default)]
    row_masked: Vec<bool>,

    /// Per source eigenstate, whether its weight is masked.
    #[serde(default)]
    col_masked: Vec<bool>,

    /// Per channel, the kernel or `None`.
    kernels: Vec<Option<Matrix>>,
}

/// Whether no state is masked.
fn none_masked(masked: &[bool]) -> bool {
    masked.iter().all(|&state| !state)
}

/// The masks of the `len` states: an absent list, written before the
/// masking existed, masks nothing; one of another length is refused.
fn masks(masked: Vec<bool>, len: usize, what: &str) -> Result<Vec<bool>, String> {
    match masked.len() {
        0 => Ok(vec![false; len]),
        found if found == len => Ok(masked),
        found => Err(format!("Pair: {found} masks for the {len} {what}")),
    }
}

impl TryFrom<PairData> for Pair {
    type Error = String;

    fn try_from(raw: PairData) -> Result<Pair, String> {
        if raw.rows.iter().chain(&raw.cols).any(|e| !e.is_finite()) {
            return Err("Pair: an energy is not finite".to_owned());
        }
        if raw
            .kernels
            .iter()
            .flatten()
            .any(|k| k.nrows() != raw.rows.len() || k.ncols() != raw.cols.len())
        {
            return Err(format!(
                "Pair: a kernel does not have the shape {}x{} of the pair",
                raw.rows.len(),
                raw.cols.len()
            ));
        }
        let row_masked = masks(raw.row_masked, raw.rows.len(), "target eigenstates")?;
        let col_masked = masks(raw.col_masked, raw.cols.len(), "source eigenstates")?;
        Ok(Pair {
            rows: raw.rows,
            cols: raw.cols,
            row_masked,
            col_masked,
            kernels: raw.kernels,
        })
    }
}

/// Options of the single-particle Lehmann representation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LehmannOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// Maximal memory of the kernels of the channels and of the links
    /// of one block they are built from, in bytes. A kernel holds the
    /// exact poles of a channel, one complex number per pair of
    /// eigenstates of two connected blocks.
    pub budget: usize,

    /// Pole tolerance of the pruned representation.
    pub pole_tol: f64,

    /// Coefficient tolerance of the pruned representation.
    pub coeff_tol: f64,

    /// Thermal cutoff of the pruned representation.
    pub thermal_cutoff: f64,
}

impl Default for LehmannOpts {
    /// No channel, the default budget `DENSE_BUDGET` and no
    /// approximation.
    fn default() -> LehmannOpts {
        LehmannOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
            pole_tol: 0.0,
            coeff_tol: 0.0,
            thermal_cutoff: 0.0,
        }
    }
}

/// The single-particle Lehmann representation of the chosen channels,
/// serialized with its pairs. A deserialized representation holds
/// distinct modes, channels indexing them and, on every pair, one
/// kernel per channel: its evaluations do not depend on a space, so
/// the modes are not checked against one.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "LehmannData")]
pub struct Lehmann {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The modes of the channels, in order of first appearance.
    pub(super) modes: Vec<FactorId>,

    /// The channels, as pairs of indices into `modes`.
    pub(super) channels: Vec<(usize, usize)>,

    /// The connected pairs of blocks.
    pub(super) pairs: Vec<Pair>,
}

/// A representation as deserialized, before its channels and its pairs
/// are checked against its modes.
#[derive(Deserialize)]
struct LehmannData {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The modes of the channels.
    modes: Vec<FactorId>,

    /// The channels, as pairs of indices into `modes`.
    channels: Vec<(usize, usize)>,

    /// The connected pairs of blocks.
    pairs: Vec<Pair>,
}

impl TryFrom<LehmannData> for Lehmann {
    type Error = String;

    fn try_from(raw: LehmannData) -> Result<Lehmann, String> {
        if !raw.beta.is_finite() || raw.beta < 0.0 {
            return Err(format!(
                "Lehmann: beta must be finite and non-negative, got {}",
                raw.beta
            ));
        }
        if !raw.z_shift.is_finite() || raw.z_shift <= 0.0 {
            return Err(format!(
                "Lehmann: z_shift must be finite and positive, got {}",
                raw.z_shift
            ));
        }
        if (0..raw.modes.len()).any(|a| raw.modes[..a].contains(&raw.modes[a])) {
            return Err("Lehmann: a mode appears twice".to_owned());
        }
        if raw
            .channels
            .iter()
            .any(|&(a, b)| a >= raw.modes.len() || b >= raw.modes.len())
        {
            return Err(format!(
                "Lehmann: a channel does not index the {} modes",
                raw.modes.len()
            ));
        }
        if raw
            .pairs
            .iter()
            .any(|pair| pair.kernels.len() != raw.channels.len())
        {
            return Err(format!(
                "Lehmann: a pair does not carry one kernel per channel, {} channels",
                raw.channels.len()
            ));
        }
        Ok(Lehmann {
            beta: raw.beta,
            z_shift: raw.z_shift,
            modes: raw.modes,
            channels: raw.channels,
            pairs: raw.pairs,
        })
    }
}

impl Lehmann {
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
        let channel = self
            .channels
            .iter()
            .position(|(x, y)| *x == a && *y == b)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Lehmann::tau: the channel ({a}, {b}) was not computed"
                ))
            })?;
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "Lehmann::tau: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = grid
            .par_iter()
            .map(|&tau| self.value(channel, tau))
            .collect();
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
            // `e^{-tau E_n}` of every column, and the kernel row by row
            let columns: Vec<f64> = pair.cols.iter().map(|en| (-tau * en).exp()).collect();
            let width = columns.len();
            for (m, em) in pair.rows.iter().enumerate() {
                // a masked state is no origin of a trace
                if pair.row_masked[m] {
                    continue;
                }
                let row = (-(self.beta - tau) * em).exp();
                if row == 0.0 {
                    continue;
                }
                let mut acc = Complex::ZERO;
                let line = &kernel.raw()[m * width..(m + 1) * width];
                for (z, &column) in line.iter().zip(&columns) {
                    acc += z.scale(column);
                }
                sum += acc.scale(row);
            }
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
        let channel = self
            .channels
            .iter()
            .position(|(x, y)| *x == a && *y == b)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Lehmann::anticommutator: the channel ({a}, {b}) was not computed"
                ))
            })?;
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
    /// order of `Lehmann::modes` and row-major with `a` the row and `b`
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
    pub fn n(&self, mode: FactorId) -> Result<f64, Error> {
        let a = self.modes.iter().position(|&m| m == mode).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Lehmann::n: the mode {} is not among the modes of the representation",
                mode.index()
            ))
        })?;
        let channel = self.channel(a, a, "n")?;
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
            for line in kernel.raw().chunks_exact(width) {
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
}

/// The elementwise product `a_ij conj(b_ij)`.
fn hadamard_conj(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros_shape(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(i, j, a.get(i, j) * b.get(i, j).conj());
        }
    }
    out
}

/// The `matrix` when it holds a non-zero element, `None` otherwise: a
/// kernel of zeros is not kept.
pub(super) fn kept(matrix: Matrix) -> Option<Matrix> {
    (!matrix.raw().iter().all(|z| *z == Complex::ZERO)).then_some(matrix)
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
/// Returns `Error::CapacityExceeded` when the kernels need more than
/// the budget of `opts`, and the errors of `Diagonalized::connect`.
pub fn lehmann_single(ts: &ThermalState, opts: LehmannOpts) -> Result<Lehmann, Error> {
    let diag = ts.diagonalized();
    let mut modes: Vec<FactorId> = Vec::new();
    for (a, b) in &opts.channels {
        for id in [*a, *b] {
            if !modes.contains(&id) {
                modes.push(id);
            }
        }
    }
    let index = |id: FactorId| modes.iter().position(|m| *m == id).expect("a listed mode");
    let channels: Vec<(usize, usize)> = opts
        .channels
        .iter()
        .map(|(a, b)| (index(*a), index(*b)))
        .collect();
    let ops: Vec<Expr> = modes
        .iter()
        .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
        .collect();

    // The kernels of the channels, and the links of the block that
    // takes most of them.
    let mut kernels = 0usize;
    let mut transient = 0usize;
    for (source, block) in diag.blocks.iter().enumerate() {
        let connected = diag.connected(source, &ops, 0.0)?;
        let bytes: Vec<Vec<usize>> = connected
            .iter()
            .map(|targets| {
                targets
                    .iter()
                    .map(|&target| dense(diag.blocks[target].basis.len(), block.basis.len(), 1))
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
    for (source, block) in diag.blocks.iter().enumerate() {
        let mut links: Vec<Vec<(usize, Matrix)>> = Vec::new();
        for op in &ops {
            links.push(diag.connect(op, source, 0.0)?);
        }
        let targets: BTreeSet<usize> = links.iter().flatten().map(|(j, _)| *j).collect();
        for target in targets {
            // the link of an operator to the target block, `None` without
            // one: the links are used where they are
            let link = |mode: usize| {
                links[mode]
                    .iter()
                    .find(|(j, _)| *j == target)
                    .map(|(_, m)| m)
            };
            // the kernel of a channel, kept with a non-zero element only
            let kernel = |a: usize, b: usize| match (link(a), link(b)) {
                (Some(left), Some(right)) => kept(hadamard_conj(left, right)),
                _ => None,
            };
            let kernels: Vec<Option<Matrix>> =
                channels.iter().map(|&(a, b)| kernel(a, b)).collect();
            // a pair no channel connects is left out
            if kernels.iter().all(Option::is_none) {
                continue;
            }
            pairs.push(Pair {
                rows: diag.blocks[target]
                    .evals
                    .iter()
                    .map(|e| e - diag.emin)
                    .collect(),
                cols: block.evals.iter().map(|e| e - diag.emin).collect(),
                row_masked: ts.mask(target).to_vec(),
                col_masked: ts.mask(source).to_vec(),
                kernels,
            });
        }
    }
    Ok(Lehmann {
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

    use std::f64::consts::PI;

    use crate::basis::{BlockBasis, Charge, Factor, Sector, Space, Spin};
    use crate::ops::Term;
    use crate::spectrum::{DiagOpts, ThermalState};

    use crate::spectrum::diagonalize;
    use crate::testing::{atom, empty_level, hubbard, quarter_level, thermal};

    /// One channel `(a, a)` of the mode `a`.
    fn diagonal(a: FactorId) -> LehmannOpts {
        LehmannOpts {
            channels: vec![(a, a)],
            ..Default::default()
        }
    }

    /// The Hubbard dimer: ground-state energy and the sum rules
    /// `G(0^+) = -(1 - n)`, `G(beta) = -n` and `rho = -G(beta)`.
    #[test]
    fn dimer_sum_rules() {
        let (u, t) = (1.0, 0.5);
        let (space, h) = hubbard(2, t, u, 0.0);
        let state = thermal(&h, &space, 8.0);
        let e0 = (u - (u * u + 16.0 * t * t).sqrt()) / 2.0;
        assert!((state.energy_min() - e0).abs() < 1e-12);
        let a = space.original_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let n = state.n(a).expect("n");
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
    fn atom_sum_rules() {
        let (u, mu, beta) = (1.7, 0.6, 4.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let a = space.original_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let z = 1.0 + 2.0 * (beta * mu).exp() + (beta * (2.0 * mu - u)).exp();
        let n = ((beta * mu).exp() + (beta * (2.0 * mu - u)).exp()) / z;
        let g = lehmann.tau(0, 0, &[0.0, beta]).expect("tau");
        assert!((g[0].re + 1.0 - n).abs() < 1e-14);
        assert!((g[1].re + n).abs() < 1e-14);
    }

    /// Two modes with an imaginary hopping: the off-diagonal Green's
    /// function is complex and `rho = -G(beta)` is Hermitian.
    #[test]
    fn imaginary_hopping() {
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
    fn low_temperature() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let beta = 200.0;
        let state = thermal(&h, &space, beta);
        let a = space.original_order()[0];
        let lehmann = lehmann_single(&state, diagonal(a)).expect("lehmann");
        let g = lehmann
            .tau(0, 0, &[0.0, 0.5, 100.0, 199.5, beta])
            .expect("tau");
        assert!(g.iter().all(|z| z.is_finite()));
        let n = state.n(a).expect("n");
        assert!((g[0].re + 1.0 - n).abs() < 1e-12);
        assert!((g[4].re + n).abs() < 1e-12);
        assert!(lehmann.tau(0, 0, &[beta + 1.0]).is_err());
        assert!(lehmann.tau(1, 1, &[0.0]).is_err());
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
                    ..LehmannOpts::default()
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
                    .map(|k| k.raw().len())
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

    /// A channel keeps no kernel on a pair of blocks without both of
    /// its links there. A fermion and a boson in the sectors of the
    /// fermion number: `c` leads the occupied sector to the empty one
    /// and `b` every sector to itself, so of the channels `(c, c)`,
    /// `(b, b)` and `(c, b)` every pair of blocks carries one kernel,
    /// and the mixed channel is zero.
    #[test]
    fn a_channel_without_a_link_has_no_kernel() {
        let ids = [FactorId::new(0), FactorId::new(1)];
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
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-0.4), vec![Elem::Number(ids[0])]),
            Term::new(Complex::from(0.7), vec![Elem::Number(ids[1])]),
        ]);
        let blocks: Vec<BlockBasis> = (0..=1)
            .map(|k| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(k)]).expect("sector")))
            .collect();
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 5.0).expect("thermal state");
        let found = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[0]), (ids[1], ids[1]), (ids[0], ids[1])],
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        assert_eq!(found.pairs.len(), 3);
        for pair in &found.pairs {
            let kept: Vec<bool> = pair.kernels.iter().map(Option::is_some).collect();
            assert_eq!(kept.iter().filter(|k| **k).count(), 1, "{kept:?}");
        }
        let grid = [0.0, 2.5, 5.0];
        let (c, b, mixed) = (
            found.tau(0, 0, &grid).expect("tau"),
            found.tau(1, 1, &grid).expect("tau"),
            found.tau(0, 1, &grid).expect("tau"),
        );
        assert!(c.iter().any(|z| z.abs() > 1e-3));
        assert!(b.iter().any(|z| z.abs() > 1e-3));
        assert_eq!(mixed, [Complex::ZERO; 3]);
        assert_eq!(found.anticommutator(0, 1).expect("sum"), Complex::ZERO);
        // the terms of a channel without a kernel are those of rows of zero
        found
            .term_list(0, 1, &LehmannOpts::default())
            .expect("terms");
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
        let grid: Vec<f64> = (0..257).map(|k| beta * k as f64 / 256.0).collect();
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

    /// The representation of `G_00` and `G_03` of the 3-site chain on
    /// its spin-resolved sectors, the modes being `0` and `3`: the
    /// second channel keeps no kernel.
    fn spin_resolved() -> Lehmann {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = (0..=3)
            .flat_map(|up| (0..=3).map(move |down| (up, down)))
            .map(|(up, down)| {
                BlockBasis::Fock(
                    Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
                )
            })
            .collect();
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 6.0).expect("thermal state");
        lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(0)),
                    (FactorId::new(0), FactorId::new(3)),
                ],
                ..Default::default()
            },
        )
        .expect("lehmann")
    }

    /// A representation is JSON and comes back with the same values, the
    /// floats within the rounding of the parser, a channel without a
    /// kernel staying without one.
    #[test]
    fn a_representation_is_json_and_comes_back() {
        let found = spin_resolved();
        assert!(!found.pairs.is_empty());
        assert!(found.pairs.iter().all(|pair| pair.kernels[0].is_some()));
        assert!(found.pairs.iter().all(|pair| pair.kernels[1].is_none()));
        let json = serde_json::to_string(&found).expect("serialize");
        let back: Lehmann = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.modes, found.modes);
        assert_eq!(back.channels, found.channels);
        assert!((back.beta - found.beta).abs() <= 1e-14);
        assert!(((back.z_shift - found.z_shift) / found.z_shift).abs() <= 1e-14);
        assert_eq!(back.pairs.len(), found.pairs.len());
        for (x, y) in back.pairs.iter().zip(&found.pairs) {
            assert_eq!(x.rows.len(), y.rows.len());
            assert_eq!(x.cols.len(), y.cols.len());
            assert_eq!(x.kernels.len(), y.kernels.len());
            assert!(
                x.rows
                    .iter()
                    .zip(&y.rows)
                    .all(|(x, y)| (x - y).abs() <= 1e-13)
            );
            assert!(
                x.cols
                    .iter()
                    .zip(&y.cols)
                    .all(|(x, y)| (x - y).abs() <= 1e-13)
            );
            for (x, y) in x.kernels.iter().zip(&y.kernels) {
                assert_eq!(x.is_some(), y.is_some());
                if let (Some(x), Some(y)) = (x, y) {
                    assert!(
                        x.raw()
                            .iter()
                            .zip(y.raw())
                            .all(|(x, y)| (*x - *y).abs() <= 1e-13)
                    );
                }
            }
        }
        let grid = [0.0, 3.0, 6.0];
        for (a, b) in [(0, 0), (0, 1)] {
            let x = found.tau(a, b, &grid).expect("tau");
            let y = back.tau(a, b, &grid).expect("tau");
            assert!(x.iter().zip(&y).all(|(x, y)| (*x - *y).abs() <= 1e-13));
        }
    }

    /// A representation that comes back is refused with a channel that
    /// does not index its modes, a mode twice, a pair without one kernel
    /// per channel, a kernel of another shape than its pair, a negative
    /// `beta` or a partition function that is not positive.
    #[test]
    fn a_representation_is_checked_when_it_comes_back() {
        let found = spin_resolved();
        let refused = |change: fn(&mut serde_json::Value), what: &str| {
            let mut value = serde_json::to_value(&found).expect("value");
            change(&mut value);
            let error = serde_json::from_value::<Lehmann>(value).expect_err(what);
            assert!(error.to_string().contains(what), "{error}");
        };
        refused(
            |v| v["channels"][0] = serde_json::json!([0, 7]),
            "does not index",
        );
        refused(|v| v["modes"][1] = serde_json::json!(0), "appears twice");
        refused(
            |v| {
                v["pairs"][0]["kernels"]
                    .as_array_mut()
                    .expect("kernels")
                    .pop();
            },
            "one kernel per channel",
        );
        refused(
            |v| {
                v["pairs"][0]["kernels"][0] =
                    serde_json::json!({"rows": 1, "cols": 1, "data": [{"re": 0.0, "im": 0.0}]})
            },
            "the shape",
        );
        refused(|v| v["beta"] = serde_json::json!(-1.0), "beta must be");
        refused(|v| v["z_shift"] = serde_json::json!(0.0), "z_shift must be");
    }

    /// The options are JSON and come back, the floats within the
    /// rounding of the parser.
    #[test]
    fn the_options_are_json() {
        let opts = LehmannOpts {
            channels: vec![(FactorId::new(0), FactorId::new(1))],
            budget: 1234,
            pole_tol: 1e-3,
            coeff_tol: 1e-4,
            thermal_cutoff: 1e-6,
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: LehmannOpts = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.channels, opts.channels);
        assert_eq!(back.budget, 1234);
        for (x, y) in [
            (back.pole_tol, 1e-3),
            (back.coeff_tol, 1e-4),
            (back.thermal_cutoff, 1e-6),
        ] {
            assert!((x - y).abs() <= 1e-12 * y);
        }
    }

    /// A masked state is no origin of a trace and counts with the weight
    /// zero where both ends are weighted: the single level with
    /// `e^{-beta eps} = 1/4` truncated at `0.3` loses `0.2`, and
    /// `G(tau) = -0.8 exp(-eps tau)`, the anticommutator `0.8` (the
    /// integral of the spectral function), the spectral function the
    /// Lorentzian of strength `0.8`, and `G^> = G^R = -i 0.8
    /// exp(-i eps t)`, `G^< = 0`.
    #[test]
    fn masked_states_in_the_lehmann_representation() {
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
        let n = cut.state.n(mode).expect("n");
        assert!((g0 + Complex::from(1.0 - n)).abs() <= cut.omitted * (1.0 + 1e-12));
    }

    /// The masks are JSON: a masked representation comes back with its
    /// masks and the same values, one without a mask writes none, and a
    /// mask of another length than the states of its pair is refused.
    #[test]
    fn the_masks_are_json() {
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
        let json = serde_json::to_string(&found).expect("serialize");
        let back: Lehmann = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.pairs.len(), found.pairs.len());
        for (x, y) in back.pairs.iter().zip(&found.pairs) {
            assert_eq!(x.row_masked, y.row_masked);
            assert_eq!(x.col_masked, y.col_masked);
        }
        let taus = [0.0, 4.0, 10.0, beta];
        let x = found.tau(0, 0, &taus).expect("tau");
        let y = back.tau(0, 0, &taus).expect("tau");
        assert!(x.iter().zip(&y).all(|(x, y)| (*x - *y).abs() <= 1e-13));

        // without a masked state the representation writes no mask
        let plain = lehmann_single(&state, opts).expect("lehmann");
        assert!(
            plain
                .pairs
                .iter()
                .all(|pair| pair.row_masked.iter().all(|&m| !m))
        );
        let json = serde_json::to_string(&plain).expect("serialize");
        assert!(!json.contains("masked"), "{json}");
        let back: Lehmann = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            back.tau(0, 0, &taus).expect("tau"),
            plain.tau(0, 0, &taus).expect("tau")
        );

        let mut value = serde_json::to_value(&found).expect("value");
        let pair = found
            .pairs
            .iter()
            .position(|pair| pair.rows.len() != 1)
            .expect("a pair of two rows");
        value["pairs"][pair]["row_masked"] = serde_json::json!([true]);
        let error = serde_json::from_value::<Lehmann>(value).expect_err("length");
        assert!(error.to_string().contains("masks for"), "{error}");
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
        let modes = space.original_order();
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
                LehmannOpts::default(),
                LehmannOpts {
                    pole_tol: 1e-3,
                    coeff_tol: 1e-4,
                    thermal_cutoff: 1e-6,
                    ..Default::default()
                },
            ] {
                let x = a.term_list(c, c, &list).expect("terms");
                let y = b.term_list(c, c, &list).expect("terms");
                assert_eq!(x.len(), y.len());
                assert_eq!(x.tau(&taus).expect("tau"), y.tau(&taus).expect("tau"));
                assert_eq!(x.iomega(&ns), y.iomega(&ns));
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

    /// `Lehmann::density_matrix` and `Lehmann::n` are those of the thermal
    /// state up to the order of the sums: on the Hubbard atom, the dimer
    /// and the dimer with an imaginary hopping, with every pair of modes
    /// a channel in a scrambled order and on a truncated state. A pair of
    /// modes without its channel gives zero; a mode that is not listed or
    /// without its diagonal channel is refused.
    #[test]
    fn the_density_matrix_from_the_kernels() {
        let dimer = hubbard(2, 1.0, 4.0, 2.0);
        let ids = dimer.0.original_order();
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
            let modes = space.original_order();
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
                let x = lehmann.n(first).expect("n");
                let y = state.n(first).expect("n");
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
        assert!((lehmann.n(ids[0]).expect("n") - reference[0].re).abs() < 1e-13);
        assert!(matches!(lehmann.n(ids[1]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            lehmann.n(FactorId::new(7)),
            Err(Error::InvalidInput(_))
        ));
    }
}
