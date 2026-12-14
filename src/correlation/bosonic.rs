//
// Project : RustED (风荷)
// File    : src/correlation/bosonic.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bosonic correlation functions of pairs of operators on
//           the imaginary time and the Matsubara axis
//

use std::collections::BTreeSet;
use std::f64::consts::PI;

use fir::complex::Complex;

use crate::basis::Factor;
use crate::dense::Matrix;
use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::ops::{Elem, Expr};

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// The links of the first operators `a` of the pairs `(a, b)` away from
/// the block they act on: per pair, the blocks `a` leads it to with the
/// matrix elements between the eigenstates.
pub(super) type Forward = Vec<Vec<(usize, Matrix)>>;

/// The terms of a pair of blocks of the bosonic correlation functions.
#[derive(Clone, Debug)]
struct Part {
    /// The shifted energies `E_m - E_min` of the eigenstates of the
    /// block the first operator of a channel leads the other block to,
    /// the rows `m` of the kernels.
    rows: Vec<f64>,

    /// The shifted energies `E_n - E_min` of the eigenstates of the
    /// block it acts on, the columns `n` of the kernels.
    cols: Vec<f64>,

    /// Per row, whether the weight of the eigenstate is masked: it is
    /// then no origin of a trace.
    row_masked: Vec<bool>,

    /// Per channel, the kernel `A[m, n] B[n, m]`, `None` where the pair
    /// of blocks is connected by the channel in one direction alone.
    kernels: Vec<Option<Matrix>>,
}

/// The bosonic correlation functions `chi_AB(tau) = <T A(tau) B>` of
/// pairs `(A, B)` of operators on a thermal state, on the imaginary
/// time and the Matsubara axis, the operators leaving every block or
/// leading one block to another:
/// `chi_AB(tau) = (1/Z) sum_{mn} e^{-(beta - tau)(E_m - E_min)} e^{-tau (E_n - E_min)} <m|A|n><n|B|m>`.
#[derive(Clone, Debug)]
pub struct Susceptibility {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// Per channel, the expectations `<A>` and `<B>`.
    means: Vec<(Complex, Complex)>,

    /// The pairs of blocks.
    parts: Vec<Part>,
}

impl Susceptibility {
    /// Whether the `channel` exists.
    fn check(&self, channel: usize) -> Result<(), Error> {
        if channel < self.means.len() {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "Susceptibility: no channel {channel}"
            )))
        }
    }

    /// The expectations `<A>` and `<B>` of the `channel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel.
    pub fn means(&self, channel: usize) -> Result<(Complex, Complex), Error> {
        self.check(channel)?;
        Ok(self.means[channel])
    }

    /// The product `<A><B>` of the `channel`.
    fn product(&self, channel: usize) -> Result<Complex, Error> {
        let (a, b) = self.means(channel)?;
        Ok(a * b)
    }

    /// `chi_AB(tau)` of the `channel` on the `grid`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel or a `tau`
    /// outside `[0, beta]`.
    pub fn tau(&self, channel: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        self.check(channel)?;
        for &tau in grid {
            if !tau.is_finite() || !(0.0..=self.beta).contains(&tau) {
                return Err(Error::InvalidInput(format!(
                    "Susceptibility::tau: tau = {tau} is outside [0, {}]",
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

    /// `chi_AB(tau)` at one `tau`: the sum over the blocks, the factors
    /// `e^{-tau E_n}` of the columns of a block taken once.
    fn value(&self, channel: usize, tau: f64) -> Complex {
        let mut sum = Complex::ZERO;
        for part in &self.parts {
            let Some(kernel) = part.kernels[channel].as_ref() else {
                continue;
            };
            let columns: Vec<f64> = part.cols.iter().map(|&en| (-tau * en).exp()).collect();
            for (m, &em) in part.rows.iter().enumerate() {
                // a masked state is no origin of a trace
                if part.row_masked[m] {
                    continue;
                }
                let row = (-(self.beta - tau) * em).exp();
                if row == 0.0 {
                    continue;
                }
                let mut acc = Complex::ZERO;
                for (n, &column) in columns.iter().enumerate() {
                    acc += kernel.get(m, n).scale(column);
                }
                sum += acc.scale(row);
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The connected part `chi_AB(tau) - <A><B>` of the `channel` on
    /// the `grid`.
    ///
    /// # Errors
    /// Returns the errors of `Susceptibility::tau`.
    pub fn tau_connected(&self, channel: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        let product = self.product(channel)?;
        Ok(self
            .tau(channel, grid)?
            .into_iter()
            .map(|z| z - product)
            .collect())
    }

    /// `chi_AB(i Omega_n)` of the `channel` at the bosonic Matsubara
    /// indices `ns`, `Omega_n = 2 n pi / beta`: the transform of
    /// `chi_AB(tau)` of `Self::tau`,
    /// `(1/Z) sum_{mn} <m|A|n><n|B|m> (w_n - w_m) / (i Omega_n + E_m - E_n)`
    /// over the states `m` that are not masked, the weights of the
    /// states `n` met on the way being unchanged.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel.
    pub fn imfreq(&self, channel: usize, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        self.check(channel)?;
        // the smaller Boltzmann weight of every pair of states of a
        // block, taken once for the indices
        let smaller: Vec<Vec<f64>> = self
            .parts
            .iter()
            .map(|part| {
                part.rows
                    .iter()
                    .flat_map(|em| {
                        part.cols
                            .iter()
                            .map(move |en| (-self.beta * if en >= em { em } else { en }).exp())
                    })
                    .collect()
            })
            .collect();
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = ns
            .par_iter()
            .map(|&n| self.value_at(channel, &smaller, n))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = ns
            .iter()
            .map(|&n| self.value_at(channel, &smaller, n))
            .collect();
        Ok(out)
    }

    /// `chi_AB(i Omega_n)` at one Matsubara index.
    fn value_at(&self, channel: usize, smaller: &[Vec<f64>], n: i64) -> Complex {
        let omega = 2.0 * n as f64 * PI / self.beta;
        let mut sum = Complex::ZERO;
        for (part, smaller) in self.parts.iter().zip(smaller) {
            let Some(kernel) = part.kernels[channel].as_ref() else {
                continue;
            };
            let width = part.cols.len();
            for (m, &em) in part.rows.iter().enumerate() {
                // a masked state is no origin of a trace
                if part.row_masked[m] {
                    continue;
                }
                for (k, &en) in part.cols.iter().enumerate() {
                    let coefficient = kernel.get(m, k);
                    if coefficient != Complex::ZERO {
                        sum += coefficient * self.factor(em, en, smaller[m * width + k], omega);
                    }
                }
            }
        }
        sum.scale(1.0 / self.z_shift)
    }

    /// The connected part of `Susceptibility::imfreq`: the index `n = 0`
    /// without `beta <A><B>`, the others unchanged.
    ///
    /// # Errors
    /// Returns the errors of `Susceptibility::imfreq`.
    pub fn imfreq_connected(&self, channel: usize, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        let product = self.product(channel)?.scale(self.beta);
        Ok(self
            .imfreq(channel, ns)?
            .into_iter()
            .zip(ns)
            .map(|(z, &n)| if n == 0 { z - product } else { z })
            .collect())
    }

    /// The factor `(w_n - w_m) / (i Omega + E_m - E_n)` of a term, in a
    /// form that stays finite at the degenerate limit `E_m = E_n`: it is
    /// `-beta w_m phi(beta (E_n - E_m)) (E_n - E_m) / (i Omega - (E_n - E_m))`
    /// with `phi(x) = (1 - exp(-x)) / x`, the weight taken on the side
    /// where it is the smaller one.
    fn factor(&self, em: f64, en: f64, smaller: f64, omega: f64) -> Complex {
        let d = en - em;
        let x = self.beta * d.abs();
        let phi = if x < 1e-8 {
            1.0 - x / 2.0 + x * x / 6.0
        } else {
            -(-x).exp_m1() / x
        };
        let magnitude = self.beta * smaller * phi;
        if omega == 0.0 && d == 0.0 {
            Complex::from(magnitude)
        } else {
            Complex::from(-magnitude * d) / (Complex::new(0.0, omega) - Complex::from(d))
        }
    }
}

/// Whether every term of the `op` holds an even number of fermionic
/// ladder operators: the statistics of the correlation functions is
/// bosonic. A mode outside the space is none of them: the operator is
/// refused afterwards, by the operator layer.
fn even(op: &Expr, diag: &Diagonalized) -> bool {
    op.terms().iter().all(|term| {
        term.ops
            .iter()
            .filter(|elem| {
                matches!(elem, Elem::Create(id) | Elem::Annihilate(id)
                    if diag.space.storage_order().contains(id)
                        && matches!(diag.space.factor(*id), Factor::Fermion { .. }))
            })
            .count()
            % 2
            == 0
    })
}

/// The matrix of the operator leading the block it acts on to the block
/// `target` among the `links`, `None` when it does not lead there.
pub(super) fn leading(links: &[(usize, Matrix)], target: usize) -> Option<&Matrix> {
    links
        .iter()
        .find(|(found, _)| *found == target)
        .map(|(_, matrix)| matrix)
}

/// The matrix of the operator `op` between the eigenstates of the block
/// `source` and those of the block `target`, `None` when the operator
/// does not lead there.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn leading_to(
    diag: &Diagonalized,
    op: &Expr,
    source: usize,
    target: usize,
) -> Result<Option<Matrix>, Error> {
    Ok(leading(&diag.connect(op, source, 0.0)?, target).cloned())
}

/// The block `source` paired with every block the first operators `a`
/// of the `operators` `(a, b)` lead it to, itself included, with the
/// links of the `a`: the targets and, per pair, the links to look them
/// up in.
///
/// # Errors
/// Returns the errors of `Diagonalized::connect`.
pub(super) fn leading_pairs(
    diag: &Diagonalized,
    operators: &[(&Expr, &Expr)],
    source: usize,
) -> Result<(BTreeSet<usize>, Forward), Error> {
    let forward: Forward = operators
        .iter()
        .map(|(a, _)| diag.connect(a, source, 0.0))
        .collect::<Result<_, Error>>()?;
    let mut targets = BTreeSet::from([source]);
    for links in &forward {
        for (target, _) in links {
            targets.insert(*target);
        }
    }
    Ok((targets, forward))
}

/// The bosonic correlation functions of the `operators` `(A, B)` on the
/// thermal state `ts`: an operator may leave every block or lead one
/// block to another, as a spin flip does.
///
/// # Errors
/// Returns `Error::InvalidInput` without a pair and for an operator that
/// is not even in the fermionic ladder operators, and the errors of
/// `Diagonalized::connect`.
pub fn susceptibility(
    ts: &ThermalState,
    operators: &[(Expr, Expr)],
) -> Result<Susceptibility, Error> {
    if operators.is_empty() {
        return Err(Error::InvalidInput(
            "susceptibility: at least one pair of operators".to_owned(),
        ));
    }
    let diag = ts.diagonalized();
    for (a, b) in operators {
        if !even(a, diag) || !even(b, diag) {
            return Err(Error::InvalidInput(
                "susceptibility: the operators must be even in the fermionic ladder operators"
                    .to_owned(),
            ));
        }
    }
    let mut means = vec![(Complex::ZERO, Complex::ZERO); operators.len()];
    let mut parts = Vec::with_capacity(diag.blocks().len());
    let borrowed: Vec<(&Expr, &Expr)> = operators.iter().map(|(a, b)| (a, b)).collect();
    for (source, block) in diag.blocks().iter().enumerate() {
        let (weights, size) = (ts.weights(source), block.evals.len());
        // the blocks the first operators lead this one to, itself included
        let (targets, forward) = leading_pairs(diag, &borrowed, source)?;
        for target in targets {
            let mut kernels = Vec::with_capacity(operators.len());
            for (channel, ((a, b), links)) in operators.iter().zip(&forward).enumerate() {
                // `<m|A|n>`: from the columns of the kernel to its rows
                let x = leading(links, target);
                if x.is_none() && target != source {
                    kernels.push(None);
                    continue;
                }
                // `<n|B|m>`: from the rows back to the columns
                let y = leading_to(diag, b, target, source)?;
                let kernel = match (x, y.as_ref()) {
                    (Some(x), Some(y)) => x.hadamard_reverse(y),
                    _ => Matrix::zeros_shape(diag.blocks()[target].evals.len(), size),
                };
                if target == source {
                    let first = leading_to(diag, a, source, source)?
                        .unwrap_or_else(|| Matrix::zeros_shape(size, size));
                    let second = leading_to(diag, b, source, source)?
                        .unwrap_or_else(|| Matrix::zeros_shape(size, size));
                    for (n, &weight) in weights.iter().enumerate().take(size) {
                        means[channel].0 += first.get(n, n).scale(weight);
                        means[channel].1 += second.get(n, n).scale(weight);
                    }
                }
                kernels.push(Some(kernel));
            }
            // a pair of blocks no channel connects both ways is left out
            if kernels.iter().all(Option::is_none) {
                continue;
            }
            parts.push(Part {
                rows: diag.blocks()[target]
                    .evals
                    .iter()
                    .map(|e| e - diag.emin)
                    .collect(),
                cols: block.evals.iter().map(|e| e - diag.emin).collect(),
                row_masked: ts.mask(target).to_vec(),
                kernels,
            });
        }
    }
    let z_shift = ts.shifted_partition_function();
    for mean in &mut means {
        *mean = (mean.0.scale(1.0 / z_shift), mean.1.scale(1.0 / z_shift));
    }
    Ok(Susceptibility {
        beta: ts.beta(),
        z_shift,
        means,
        parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{FactorId, Spin};
    use crate::greens::{LehmannOpts, SingleParticleGreen};
    use crate::ops::{Elem, Term};

    use crate::greens::lehmann_single;
    use crate::models::hubbard_chain;
    use crate::ops::constant;
    use crate::testing::{atom, dense_weights, gauss, hubbard, ordered_diagonal, thermal};

    /// The coefficient matrix `a_ij` of a quadratic operator
    /// `sum a_ij c^dag_i c_j`.
    type Coefficients = Vec<Vec<f64>>;

    /// A pair `(A, B)` of quadratic operators by their coefficients.
    type Pair = (Coefficients, Coefficients);

    /// The operator `sum_ij a_ij c^dag_i c_j`.
    fn quadratic(a: &Coefficients, ids: &[FactorId]) -> Expr {
        let mut terms = Vec::new();
        for (i, row) in a.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    terms.push(Term::new(
                        Complex::from(value),
                        vec![Elem::Create(ids[i]), Elem::Annihilate(ids[j])],
                    ));
                }
            }
        }
        Expr::from_terms(terms)
    }

    /// The matrix `E_ij` of `size` modes.
    fn unit(size: usize, i: usize, j: usize) -> Coefficients {
        let mut a = vec![vec![0.0; size]; size];
        a[i][j] = 1.0;
        a
    }

    /// The linear combination `x a + y b`.
    fn combine(x: f64, a: &Coefficients, y: f64, b: &Coefficients) -> Coefficients {
        a.iter()
            .zip(b)
            .map(|(p, q)| p.iter().zip(q).map(|(&p, &q)| x * p + y * q).collect())
            .collect()
    }

    /// The Green's function matrix `G_ab(tau)` of the modes on the
    /// thermal state.
    fn green(lehmann: &SingleParticleGreen, size: usize, tau: f64) -> Vec<Vec<Complex>> {
        (0..size)
            .map(|a| {
                (0..size)
                    .map(|b| lehmann.tau(a, b, &[tau]).expect("tau")[0])
                    .collect()
            })
            .collect()
    }

    /// The connected correlation of `A = sum a_ij c^dag_i c_j` and
    /// `B = sum b_kl c^dag_k c_l` of free fermions by Wick's theorem:
    /// `sum a_ij b_kl G_li(beta - tau) G_jk(tau)`.
    fn wick(
        a: &Coefficients,
        b: &Coefficients,
        at: &[Vec<Complex>],
        rest: &[Vec<Complex>],
    ) -> Complex {
        let size = a.len();
        let mut sum = Complex::ZERO;
        for i in 0..size {
            for j in 0..size {
                if a[i][j] == 0.0 {
                    continue;
                }
                for k in 0..size {
                    for l in 0..size {
                        sum += rest[l][i] * at[j][k].scale(a[i][j] * b[k][l]);
                    }
                }
            }
        }
        sum
    }

    /// A chain without interaction: the correlation functions of the
    /// quadratic operators follow Wick's theorem and the Matsubara axis
    /// is the Fourier integral of the imaginary time.
    #[test]
    fn free_fermions_follow_wick() {
        let (sites, t, mu, beta) = (3, 0.7, 0.3, 6.0);
        let (space, h) = hubbard(sites, t, 0.0, mu);
        let ids = space.storage_order();
        let size = ids.len();
        let state = thermal(&h, &space, beta);
        let channels: Vec<(FactorId, FactorId)> = ids
            .iter()
            .flat_map(|a| ids.iter().map(move |b| (*a, *b)))
            .collect();
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels,
                ..Default::default()
            },
        )
        .expect("lehmann");

        let (n0, n1, n4) = (unit(size, 0, 0), unit(size, 1, 1), unit(size, 4, 4));
        let cases: Vec<Pair> = vec![
            (n0.clone(), n0.clone()),
            (n0.clone(), n1.clone()),
            (n0.clone(), n4.clone()),
            (unit(size, 0, 1), unit(size, 1, 0)),
            (
                combine(1.0, &unit(size, 0, 1), -0.3, &unit(size, 2, 3)),
                combine(0.7, &unit(size, 3, 0), 1.2, &unit(size, 5, 5)),
            ),
            (combine(1.0, &n0, -1.0, &n1), combine(1.0, &n1, 1.0, &n4)),
        ];
        let operators: Vec<(Expr, Expr)> = cases
            .iter()
            .map(|(a, b)| (quadratic(a, ids), quadratic(b, ids)))
            .collect();
        let chi = susceptibility(&state, &operators).expect("susceptibility");

        let grid = [0.0, beta / 7.0, beta / 3.0, beta / 2.0, 0.9 * beta, beta];
        for (channel, (a, b)) in cases.iter().enumerate() {
            let (mean_a, mean_b) = chi.means(channel).expect("channel");
            let exact_a = state.expectation(&operators[channel].0).expect("<A>");
            let exact_b = state.expectation(&operators[channel].1).expect("<B>");
            assert!((mean_a - exact_a).abs() < 1e-13);
            assert!((mean_b - exact_b).abs() < 1e-13);
            for &tau in &grid {
                let (at, rest) = (
                    green(&lehmann, size, tau),
                    green(&lehmann, size, beta - tau),
                );
                let exact = wick(a, b, &at, &rest);
                let found = chi.tau_connected(channel, &[tau]).expect("tau")[0];
                assert!(
                    (found - exact).abs() < 1e-12 * (1.0 + exact.abs()),
                    "{channel} at {tau}: {found} vs {exact}"
                );
            }
        }

        // the Fourier integral of the imaginary time, by Simpson's rule
        let steps = 600;
        let h = beta / steps as f64;
        let times: Vec<f64> = (0..=steps).map(|k| k as f64 * h).collect();
        let ns: Vec<i64> = (-3..=3).collect();
        for (channel, _) in cases.iter().enumerate() {
            let values = chi.tau(channel, &times).expect("tau");
            for (n, &exact) in ns.iter().zip(&chi.imfreq(channel, &ns).expect("imfreq")) {
                let omega = 2.0 * *n as f64 * PI / beta;
                let mut integral = Complex::ZERO;
                for (k, (&tau, &value)) in times.iter().zip(&values).enumerate() {
                    let weight = if k == 0 || k == steps {
                        1.0
                    } else if k.is_multiple_of(2) {
                        2.0
                    } else {
                        4.0
                    };
                    let phase = Complex::new((omega * tau).cos(), (omega * tau).sin());
                    integral += value * phase.scale(weight);
                }
                integral = integral.scale(h / 3.0);
                assert!(
                    (integral - exact).abs() < 1e-7 * (1.0 + exact.abs()),
                    "{channel} at n {n}: {integral} vs {exact}"
                );
            }
        }
    }

    /// The Hubbard atom in a field along `z`: the density, the spin-flip
    /// and the `S^z` correlation functions against their closed forms.
    #[test]
    fn the_hubbard_atom_is_exact() {
        let (u, mu, h, beta) = (1.3, 0.4, 0.7, 5.0);
        let atom = hubbard_chain(1, 0.0, u, mu).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let field = Expr::new(Complex::from(-h), vec![Elem::Number(up)])
            + Expr::new(Complex::from(h), vec![Elem::Number(down)]);
        let hamiltonian = atom.hamiltonian.clone() + field;
        let state = thermal(&hamiltonian, &atom.space, beta);

        // the weights of |0>, |up>, |down> and |up down>
        let (w0, w_up, w_down, w_double) = (
            1.0,
            (beta * (mu + h)).exp(),
            (beta * (mu - h)).exp(),
            (beta * (2.0 * mu - u)).exp(),
        );
        let z = w0 + w_up + w_down + w_double;

        let number = Expr::new(Complex::ONE, vec![Elem::Number(up)]);
        let plus = Expr::new(Complex::ONE, vec![Elem::Create(up), Elem::Annihilate(down)]);
        let minus = Expr::new(Complex::ONE, vec![Elem::Create(down), Elem::Annihilate(up)]);
        let sz = Expr::new(Complex::from(0.5), vec![Elem::Number(up)])
            + Expr::new(Complex::from(-0.5), vec![Elem::Number(down)]);
        let chi = susceptibility(
            &state,
            &[(number.clone(), number), (plus, minus), (sz.clone(), sz)],
        )
        .expect("susceptibility");

        let grid = [0.0, beta / 5.0, beta / 2.0, beta];
        let ns: Vec<i64> = (-3..=3).collect();

        // the density is diagonal in the energy eigenstates: its
        // correlation does not depend on `tau`, its connected part is the
        // thermal variance of the density and the Matsubara axis holds the
        // static values alone
        let mean = (w_up + w_double) / z;
        let variance = mean * (1.0 - mean);
        for tau in chi.tau(0, &grid).expect("tau") {
            assert!((tau - Complex::from(mean)).abs() < 1e-13, "{tau}");
        }
        for tau in chi.tau_connected(0, &grid).expect("tau") {
            assert!((tau - Complex::from(variance)).abs() < 1e-13, "{tau}");
        }
        for (n, &value) in ns.iter().zip(&chi.imfreq(0, &ns).expect("imfreq")) {
            let exact = if *n == 0 { beta * mean } else { 0.0 };
            assert!((value - Complex::from(exact)).abs() < 1e-12, "{value}");
        }
        for (n, &value) in ns
            .iter()
            .zip(&chi.imfreq_connected(0, &ns).expect("imfreq"))
        {
            let exact = if *n == 0 { beta * variance } else { 0.0 };
            assert!((value - Complex::from(exact)).abs() < 1e-12, "{value}");
        }

        // the spin flip: |up> goes to |down>, `2 h` higher in energy,
        // and comes back
        for &tau in &grid {
            let exact = w_up / z * (-2.0 * h * tau).exp();
            let found = chi.tau(1, &[tau]).expect("tau")[0];
            assert!(
                (found - Complex::from(exact)).abs() < 1e-13,
                "{found} vs {exact}"
            );
        }
        for (n, &value) in ns.iter().zip(&chi.imfreq(1, &ns).expect("imfreq")) {
            let omega = 2.0 * *n as f64 * PI / beta;
            let exact = Complex::from(w_down - w_up)
                / (Complex::new(0.0, omega) - Complex::from(2.0 * h)).scale(z);
            assert!((value - exact).abs() < 1e-12, "{value} vs {exact}");
        }

        // `S^z` is diagonal as well: its connected static susceptibility
        // is the variance of `S^z`
        let variance = (w_up + w_down) / (4.0 * z) - ((w_up - w_down) / (2.0 * z)).powi(2);
        for (n, &value) in ns
            .iter()
            .zip(&chi.imfreq_connected(2, &ns).expect("imfreq"))
        {
            let exact = if *n == 0 { beta * variance } else { 0.0 };
            assert!((value - Complex::from(exact)).abs() < 1e-12, "{value}");
        }
    }

    /// The Hubbard dimer in a field `-h S^z` on every site: its thermal
    /// state and the total `S^z`.
    fn magnetized(t: f64, u: f64, beta: f64, h: f64) -> (ThermalState, Expr) {
        let dimer = hubbard_chain(2, t, u, u / 2.0).expect("chain");
        let mut hamiltonian = dimer.hamiltonian.clone();
        let mut sz = constant(Complex::ZERO);
        for site in 0..2 {
            let (up, down) = (dimer.mode(site, Spin::Up), dimer.mode(site, Spin::Down));
            hamiltonian = hamiltonian
                + Expr::new(Complex::from(-h / 2.0), vec![Elem::Number(up)])
                + Expr::new(Complex::from(h / 2.0), vec![Elem::Number(down)]);
            sz = sz
                + Expr::new(Complex::from(0.5), vec![Elem::Number(up)])
                + Expr::new(Complex::from(-0.5), vec![Elem::Number(down)]);
        }
        (thermal(&hamiltonian, &dimer.space, beta), sz)
    }

    /// The static connected spin susceptibility of the Hubbard dimer is
    /// the derivative of the magnetization with respect to the field, and
    /// the bosonic function is periodic on the imaginary time.
    #[test]
    fn the_static_susceptibility_is_the_derivative_of_the_magnetization() {
        let (t, u, beta, field) = (0.5, 2.0, 5.0, 1e-5);
        let (state, sz) = magnetized(t, u, beta, 0.0);
        let chi = susceptibility(&state, &[(sz.clone(), sz.clone())]).expect("susceptibility");

        // the degenerate limit of the `n = 0` term, against a finite
        // difference
        let static_value = chi.imfreq_connected(0, &[0]).expect("imfreq")[0];
        let (plus, _) = magnetized(t, u, beta, field);
        let (minus, _) = magnetized(t, u, beta, -field);
        let derivative = (plus.expectation(&sz).expect("<S^z>")
            - minus.expectation(&sz).expect("<S^z>"))
        .re / (2.0 * field);
        assert!(
            (static_value.re - derivative).abs() < 1e-7 * (1.0 + derivative.abs()),
            "{} vs {derivative}",
            static_value.re
        );
        assert!(static_value.im.abs() < 1e-13);

        // `chi(tau)` is periodic with the inverse temperature
        let ends = chi.tau(0, &[0.0, beta]).expect("tau");
        assert!((ends[0] - ends[1]).abs() < 1e-13 * (1.0 + ends[0].abs()));
    }

    /// An operator that leaves the blocks, no pair, an unknown channel
    /// and a `tau` outside `[0, beta]` are rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.5);
        let ids = space.storage_order();
        let beta = 4.0;
        let state = thermal(&h, &space, beta);
        let number = Expr::new(Complex::ONE, vec![Elem::Number(ids[0])]);
        assert!(matches!(
            susceptibility(&state, &[]),
            Err(Error::InvalidInput(_))
        ));
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        assert!(matches!(
            susceptibility(&state, &[(leaving, number.clone())]),
            Err(Error::InvalidInput(_))
        ));
        // an operator naming a mode outside the space: refused by the
        // operator layer, no panic on its parity
        let outside = Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(9)),
                Elem::Annihilate(FactorId::new(9)),
            ],
        );
        assert!(matches!(
            susceptibility(&state, &[(outside, number.clone())]),
            Err(Error::InvalidInput(_))
        ));
        // the spin flip leads every block of a fixed `(N_up, N_down)` to
        // another: `S^+` takes `|down>` to `|up>` and `S^-` brings it
        // back, both at the energy `-mu`, the correlation is the shifted
        // weight of the doublet over the shifted partition function
        let mu = 0.5;
        let plus = Expr::new(
            Complex::ONE,
            vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])],
        );
        let minus = Expr::new(
            Complex::ONE,
            vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
        );
        let chi = susceptibility(&state, &[(plus, minus)]).expect("susceptibility");
        assert_eq!(
            chi.means(0).expect("channel"),
            (Complex::ZERO, Complex::ZERO)
        );
        let exact = Complex::from(1.0 / (2.0 + 2.0 * (-beta * mu).exp()));
        for &tau in &[0.0, beta / 3.0, beta] {
            assert_eq!(chi.tau(0, &[tau]).expect("tau")[0], exact, "{tau}");
        }
        // a degenerate pair: the Matsubara axis holds the static value alone
        let ns = [-2, 0, 3];
        let found = chi.imfreq(0, &ns).expect("imfreq");
        for (n, &value) in ns.iter().zip(&found) {
            let expected = if *n == 0 {
                Complex::from(beta) * exact
            } else {
                Complex::ZERO
            };
            assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
        }
        let chi = susceptibility(&state, &[(number.clone(), number)]).expect("susceptibility");
        assert!(matches!(chi.tau(1, &[0.0]), Err(Error::InvalidInput(_))));
        assert!(matches!(chi.tau(0, &[-0.1]), Err(Error::InvalidInput(_))));
        assert!(matches!(chi.tau(0, &[4.1]), Err(Error::InvalidInput(_))));
        assert!(matches!(chi.imfreq(1, &[0]), Err(Error::InvalidInput(_))));
        assert!(chi.tau(0, &[beta]).is_ok());
    }

    /// A cutoff of zero changes nothing, bit for bit.
    #[test]
    fn a_zero_cutoff_changes_nothing() {
        let (space, h) = hubbard(2, 0.6, 2.3, 1.1);
        let beta = 5.0;
        let state = thermal(&h, &space, beta);
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let ids = space.storage_order();
        let number = |id: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(id)]);
        let flip = |a: FactorId, b: FactorId| {
            Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)])
        };
        let operators = [
            (number(ids[0]), number(ids[1])),
            (flip(ids[0], ids[1]), flip(ids[1], ids[0])),
        ];
        let a = susceptibility(&state, &operators).expect("full");
        let b = susceptibility(&plain, &operators).expect("plain");
        let taus = [0.0, 0.7, 2.5, beta];
        let ns = [-3, 0, 2];
        for channel in 0..operators.len() {
            assert_eq!(a.means(channel), b.means(channel));
            assert_eq!(a.tau(channel, &taus), b.tau(channel, &taus));
            assert_eq!(
                a.tau_connected(channel, &taus),
                b.tau_connected(channel, &taus)
            );
            assert_eq!(a.imfreq(channel, &ns), b.imfreq(channel, &ns));
            assert_eq!(
                a.imfreq_connected(channel, &ns),
                b.imfreq_connected(channel, &ns)
            );
        }
    }

    /// A masked state is no origin of the bosonic correlation. On the
    /// Hubbard atom at `beta = 20`, half filled, truncated at `1e-6`:
    /// `chi(tau)` is the dense trace over the unmasked states, its
    /// distance to the untruncated function stays below `omitted` times
    /// the largest diagonal element of `A(tau) B` on a masked state (the
    /// connected part counting the error of the product of the means),
    /// and `chi(i Omega_n)` is the transform of the masked `chi(tau)`.
    #[test]
    fn masked_states_in_the_susceptibility() {
        let (u, mu, beta, cutoff) = (3.0, 1.5, 20.0, 1e-6);
        let (space, h, up, down) = atom(u, mu);
        let state = thermal(&h, &space, beta);
        let cut = state.clone().truncate(cutoff).expect("truncate");
        let number = |id: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(id)]);
        let flip = |a: FactorId, b: FactorId| {
            Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)])
        };
        let total = number(up) + number(down);
        let operators = [
            (number(up), number(down)),
            (total.clone(), total),
            (flip(up, down), flip(down, up)),
        ];
        let full = susceptibility(&state, &operators).expect("full");
        let masked = susceptibility(&cut.state, &operators).expect("masked");

        // the dense weights decide which eigenstates the cutoff masks
        let (evals, _) = ordered_diagonal(&space, &h, &[], &[], &operators[0].0);
        let weights = dense_weights(&evals, beta);
        let hidden: Vec<usize> = (0..evals.len()).filter(|&i| weights[i] < cutoff).collect();
        assert_eq!(hidden.len(), 2);
        let hidden_weight: f64 = hidden.iter().map(|&i| weights[i]).sum();
        assert!((hidden_weight - cut.omitted).abs() < 1e-12 * cut.omitted);
        // the trace over the unmasked or the masked states alone
        let trace = |diag: &[Complex], unmasked: bool| -> Complex {
            (0..evals.len())
                .filter(|&i| unmasked == !hidden.contains(&i))
                .map(|i| diag[i].scale(weights[i]))
                .fold(Complex::ZERO, |sum, z| sum + z)
        };
        // the largest diagonal element on a masked state
        let largest =
            |diag: &[Complex]| -> f64 { hidden.iter().map(|&i| diag[i].abs()).fold(0.0, f64::max) };

        let taus = [0.0, 1.0, 4.0, 9.0, 17.0, 19.9, beta];
        for (channel, (a, b)) in operators.iter().enumerate() {
            let (_, diag_a) = ordered_diagonal(&space, &h, &[], &[], a);
            let (_, diag_b) = ordered_diagonal(&space, &h, &[], &[], b);
            let (mean_a, mean_b) = masked.means(channel).expect("means");
            assert!((mean_a - trace(&diag_a, true)).abs() < 1e-12);
            assert!((mean_b - trace(&diag_b, true)).abs() < 1e-12);
            let error_a = cut.omitted * largest(&diag_a);
            let error_b = cut.omitted * largest(&diag_b);
            let (whole_a, whole_b) = full.means(channel).expect("means");
            let means = error_a * whole_b.abs() + whole_a.abs() * error_b + error_a * error_b;
            for &tau in &taus {
                let (_, diag) = ordered_diagonal(&space, &h, &[a], &[tau], b);
                let dense = trace(&diag, true);
                let found = masked.tau(channel, &[tau]).expect("tau")[0];
                assert!(
                    (found - dense).abs() < 1e-12 * (1.0 + dense.abs()),
                    "channel {channel}, tau {tau}: {found} vs {dense}"
                );
                let bound = cut.omitted * largest(&diag);
                let whole = full.tau(channel, &[tau]).expect("tau")[0];
                assert!(
                    (whole - found).abs() <= bound * (1.0 + 1e-12),
                    "channel {channel}, tau {tau}: {} vs {bound}",
                    (whole - found).abs()
                );
                let whole = full.tau_connected(channel, &[tau]).expect("tau")[0];
                let found = masked.tau_connected(channel, &[tau]).expect("tau")[0];
                assert!((whole - found).abs() <= (bound + means) * (1.0 + 1e-12));
            }
        }

        // `chi(i Omega_n)` is the transform of the masked `chi(tau)`, the
        // connected part included
        let (nodes, rule) = gauss(40);
        let points: Vec<f64> = nodes.iter().map(|&x| beta * x).collect();
        let ns = [-3, -1, 0, 1, 4];
        for channel in 0..operators.len() {
            let bare = masked.tau(channel, &points).expect("tau");
            let connected = masked.tau_connected(channel, &points).expect("tau");
            let bare_axis = masked.imfreq(channel, &ns).expect("imfreq");
            let connected_axis = masked.imfreq_connected(channel, &ns).expect("imfreq");
            for (k, &n) in ns.iter().enumerate() {
                let omega = 2.0 * n as f64 * PI / beta;
                let transform = |values: &[Complex]| -> Complex {
                    points
                        .iter()
                        .zip(&rule)
                        .zip(values)
                        .map(|((&tau, &w), &value)| {
                            Complex::new(0.0, omega * tau).exp() * value.scale(beta * w)
                        })
                        .fold(Complex::ZERO, |sum, z| sum + z)
                };
                let expected = transform(&bare);
                assert!(
                    (bare_axis[k] - expected).abs() < 1e-11 * (1.0 + expected.abs()),
                    "channel {channel}, n {n}: {} vs {expected}",
                    bare_axis[k]
                );
                let expected = transform(&connected);
                assert!(
                    (connected_axis[k] - expected).abs() < 1e-11 * (1.0 + expected.abs()),
                    "connected, channel {channel}, n {n}: {} vs {expected}",
                    connected_axis[k]
                );
            }
        }
    }
}
