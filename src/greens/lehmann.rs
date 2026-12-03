//
// Project : RustED (风荷)
// File    : src/greens/lehmann.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation on the
//           imaginary-time axis
//

use std::collections::BTreeSet;

use crate::basis::FactorId;
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::ThermalState;

/// The Lehmann terms of one pair of connected blocks.
#[derive(Clone, Debug)]
pub(super) struct Pair {
    /// Shifted energies `E_m - E_min` of the target eigenstates (rows).
    pub(super) rows: Vec<f64>,

    /// Shifted energies `E_n - E_min` of the source eigenstates (columns).
    pub(super) cols: Vec<f64>,

    /// Per channel, the kernel `C_a[m, n] conj(C_b[m, n])`.
    pub(super) kernels: Vec<Matrix>,
}

/// Options of the single-particle Lehmann representation.
#[derive(Clone, Debug, Default)]
pub struct LehmannOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// Whether to materialize the exact poles (billed separately).
    pub materialize_poles: bool,

    /// Pole tolerance of the pruned representation.
    pub pole_tol: f64,

    /// Coefficient tolerance of the pruned representation.
    pub coeff_tol: f64,

    /// Thermal cutoff of the pruned representation.
    pub thermal_cutoff: f64,
}

/// The single-particle Lehmann representation of the chosen channels.
#[derive(Clone, Debug)]
pub struct Lehmann {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The modes of the channels, in order of first appearance.
    modes: Vec<FactorId>,

    /// The channels, as pairs of indices into `modes`.
    pub(super) channels: Vec<(usize, usize)>,

    /// The connected pairs of blocks.
    pub(super) pairs: Vec<Pair>,
}

impl Lehmann {
    /// The modes of the channels, in order of first appearance.
    pub fn modes(&self) -> &[FactorId] {
        &self.modes
    }

    /// `G_ab(tau)` on the `grid` for the channel `(modes[a], modes[b])`.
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
        let mut out = Vec::with_capacity(grid.len());
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "Lehmann::tau: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
            let mut sum = Complex::ZERO;
            for pair in &self.pairs {
                let kernel = &pair.kernels[channel];
                for (m, em) in pair.rows.iter().enumerate() {
                    let row = (-(self.beta - tau) * em).exp();
                    if row == 0.0 {
                        continue;
                    }
                    let mut acc = Complex::ZERO;
                    for (n, en) in pair.cols.iter().enumerate() {
                        acc += kernel.get(m, n).scale((-tau * en).exp());
                    }
                    sum += acc.scale(row);
                }
            }
            out.push(sum.scale(-1.0 / self.z_shift));
        }
        Ok(out)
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
        let mut sum = Complex::ZERO;
        for pair in &self.pairs {
            let kernel = &pair.kernels[channel];
            for (m, em) in pair.rows.iter().enumerate() {
                let wm = (-self.beta * em).exp();
                for (n, en) in pair.cols.iter().enumerate() {
                    let wn = (-self.beta * en).exp();
                    sum += kernel.get(m, n).scale(wm + wn);
                }
            }
        }
        Ok(sum.scale(1.0 / self.z_shift))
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

/// The single-particle Lehmann representation of the thermal state
/// `ts` on the channels of `opts`:
/// `G_ab(tau) = -(1/Z_shift) sum_{mn} e^{-(beta - tau)(E_m - E_min)}
/// e^{-tau (E_n - E_min)} <m|c_a|n><n|c^dag_b|m>`.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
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

    let mut pairs = Vec::new();
    for (source, block) in diag.blocks.iter().enumerate() {
        let mut links: Vec<Vec<(usize, Matrix)>> = Vec::new();
        for id in &modes {
            let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]);
            links.push(diag.connect(&c, source, 0.0)?);
        }
        let targets: BTreeSet<usize> = links.iter().flatten().map(|(j, _)| *j).collect();
        for target in targets {
            let rows_of = |mode: usize| {
                links[mode]
                    .iter()
                    .find(|(j, _)| *j == target)
                    .map(|(_, m)| m.clone())
                    .unwrap_or_else(|| {
                        Matrix::zeros_shape(diag.blocks[target].basis.len(), block.basis.len())
                    })
            };
            let kernels: Vec<Matrix> = channels
                .iter()
                .map(|(a, b)| hadamard_conj(&rows_of(*a), &rows_of(*b)))
                .collect();
            if kernels
                .iter()
                .all(|k| k.raw().iter().all(|z| *z == Complex::ZERO))
            {
                continue;
            }
            pairs.push(Pair {
                rows: diag.blocks[target]
                    .evals
                    .iter()
                    .map(|e| e - diag.emin)
                    .collect(),
                cols: block.evals.iter().map(|e| e - diag.emin).collect(),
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

    use crate::basis::{Factor, Space, Spin};
    use crate::ops::Term;

    use crate::testing::{hubbard, thermal};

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
}
