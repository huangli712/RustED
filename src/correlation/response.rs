//
// Project : RustED (风荷)
// File    : src/correlation/response.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the retarded response of two operators of the same parity
//           on a thermal state, and the absorption and emission spectra
//

use std::f64::consts::PI;

use crate::complex::Complex;
use crate::correlation::multi_time::oddness;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::Expr;
use crate::spectrum::ThermalState;

use crate::correlation::bosonic::{hadamard_reverse, leading, leading_pairs, leading_to};

/// The line shape of the absorption and the emission spectra, of unit
/// integral.
#[derive(Clone, Copy, Debug)]
pub enum Broadening {
    /// A Lorentzian of the half width `eta`,
    /// `(eta / pi) / (x^2 + eta^2)`.
    Lorentzian(f64),

    /// A Gaussian of the standard deviation `sigma`,
    /// `exp(-x^2 / (2 sigma^2)) / (sigma sqrt(2 pi))`.
    Gaussian(f64),
}

/// The terms of one pair of blocks of a response.
#[derive(Clone, Debug)]
struct Part {
    /// The shifted energies `E_m - E_min` of the target eigenstates
    /// (rows) and `E_n - E_min` of the source eigenstates (columns).
    rows: Vec<f64>,

    /// The shifted energies of the source eigenstates.
    cols: Vec<f64>,

    /// The masked weights `e^{-beta (E - E_min)}` of the rows and of the
    /// columns, zero for a masked state.
    wm: Vec<f64>,

    /// The masked weights of the columns.
    wn: Vec<f64>,

    /// The kernel `<m|B|n><n|A|m>`.
    kernel: Matrix,

    /// The strength `|<n|A|m>|^2`.
    square: Matrix,
}

/// The retarded response `<<B; A>>^R` of the operators `B` and `A` on a
/// thermal state, both even or both odd in the fermionic ladder
/// operators:
/// `<<B; A>>^R(omega) = sum_{mn} (p_m - xi p_n) <m|B|n><n|A|m> /
/// (omega - (E_n - E_m) + i eta)`,
/// the commutator `xi = 1` for an even pair, the anticommutator `xi = -1`
/// for an odd one: `-i` times the Fourier transform of
/// `<[B(t), A]>` or `<{B(t), A}>` over the positive times. `B` evolves
/// in time and comes first. The populations are those of the thermal
/// state, a state masked by `ThermalState::truncate` counting with the
/// weight zero. With `B = c_a` and `A = c^dag_a` this is the retarded
/// Green's function of `Lehmann::spectral_function`.
#[derive(Clone, Debug)]
pub struct Response {
    /// The shifted partition function.
    z_shift: f64,

    /// Whether the operators are odd: the anticommutator `p_m + p_n`
    /// then, the commutator `p_m - p_n` otherwise.
    anticommutator: bool,

    /// The pairs of blocks.
    parts: Vec<Part>,
}

impl Response {
    /// `<<B; A>>^R(omega + i eta)` on the `omega`, the sum over the
    /// pairs of eigenstates.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an `eta` that is not finite and
    /// positive or a frequency that is not finite.
    pub fn retarded(&self, omega: &[f64], eta: f64) -> Result<Vec<Complex>, Error> {
        let eta = width(eta, "eta")?;
        frequencies(omega)?;
        Ok(omega
            .iter()
            .map(|&w| {
                let mut sum = Complex::ZERO;
                for part in &self.parts {
                    for (m, &em) in part.rows.iter().enumerate() {
                        for (n, &en) in part.cols.iter().enumerate() {
                            let kernel = part.kernel.get(m, n);
                            if kernel == Complex::ZERO {
                                continue;
                            }
                            let population = if self.anticommutator {
                                part.wm[m] + part.wn[n]
                            } else {
                                part.wm[m] - part.wn[n]
                            };
                            sum += kernel.scale(population) / Complex::new(w - (en - em), eta);
                        }
                    }
                }
                sum.scale(1.0 / self.z_shift)
            })
            .collect())
    }

    /// The spectral function `-Im <<B; A>>^R(omega + i eta) / pi` on the
    /// `omega`.
    ///
    /// # Errors
    /// Returns the errors of `Response::retarded`.
    pub fn spectral_function(&self, omega: &[f64], eta: f64) -> Result<Vec<f64>, Error> {
        Ok(self
            .retarded(omega, eta)?
            .iter()
            .map(|z| -z.im / PI)
            .collect())
    }

    /// The absorption spectrum `sum_{mn} p_m |<n|A|m>|^2 L(omega - (E_n -
    /// E_m))` on the `omega`, `L` the line shape: what the state at `m`
    /// absorbs in reaching `n` through `A`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a width that is not finite and
    /// positive or a frequency that is not finite.
    pub fn absorption(&self, omega: &[f64], broadening: Broadening) -> Result<Vec<f64>, Error> {
        self.spectrum(omega, broadening, true)
    }

    /// The emission spectrum `sum_{mn} p_n |<n|A|m>|^2 L(omega + (E_n -
    /// E_m))` on the `omega`: what the state at `n` gives off in falling
    /// to `m` through `A`.
    ///
    /// # Errors
    /// Returns the errors of `Response::absorption`.
    pub fn emission(&self, omega: &[f64], broadening: Broadening) -> Result<Vec<f64>, Error> {
        self.spectrum(omega, broadening, false)
    }

    /// The absorption or the emission spectrum on the `omega`.
    fn spectrum(
        &self,
        omega: &[f64],
        broadening: Broadening,
        absorbed: bool,
    ) -> Result<Vec<f64>, Error> {
        match broadening {
            Broadening::Lorentzian(eta) => width(eta, "eta")?,
            Broadening::Gaussian(sigma) => width(sigma, "sigma")?,
        };
        frequencies(omega)?;
        Ok(omega
            .iter()
            .map(|&w| {
                let mut sum = 0.0;
                for part in &self.parts {
                    for (m, &em) in part.rows.iter().enumerate() {
                        for (n, &en) in part.cols.iter().enumerate() {
                            let strength = part.square.get(m, n).re;
                            if strength == 0.0 {
                                continue;
                            }
                            let (delta, population) = if absorbed {
                                (en - em, part.wm[m])
                            } else {
                                (em - en, part.wn[n])
                            };
                            sum += population * strength * line(broadening, w - delta);
                        }
                    }
                }
                sum / self.z_shift
            })
            .collect())
    }
}

/// The retarded response `<<B; A>>^R` of the operators `B = b` and `A = a`
/// on the thermal state `state`.
///
/// # Errors
/// Returns `Error::InvalidInput` for operators that are not all even or
/// all odd in the fermionic ladder operators, both of the same parity,
/// and the errors of `Diagonalized::connect`.
pub fn response(state: &ThermalState, a: &Expr, b: &Expr) -> Result<Response, Error> {
    let diag = state.diagonalized();
    let odd = match (oddness(&diag.space, a), oddness(&diag.space, b)) {
        (Some(first), Some(second)) if first == second => first,
        _ => {
            return Err(Error::InvalidInput(
                "response: the operators must be even or odd in the fermionic ladder operators, every term alike, both of the same parity"
                    .to_owned(),
            ));
        }
    };
    let (beta, emin) = (state.beta(), diag.emin);
    let weight = |block: usize, n: usize| {
        if state.mask(block)[n] {
            0.0
        } else {
            (-beta * (diag.blocks[block].evals[n] - emin)).exp()
        }
    };
    let mut parts = Vec::new();
    for source in 0..diag.blocks.len() {
        let (targets, forward) = leading_pairs(diag, &[(b, a)], source)?;
        for target in targets {
            // `<m|B|n>`: from the columns of the kernel to its rows
            let x = leading(&forward[0], target);
            if x.is_none() && target != source {
                continue;
            }
            // `<n|A|m>`: from the rows back to the columns
            let y = leading_to(diag, a, target, source)?;
            let shape = (
                diag.blocks[target].evals.len(),
                diag.blocks[source].evals.len(),
            );
            let kernel = match (x, y.as_ref()) {
                (Some(x), Some(y)) => hadamard_reverse(x, y),
                _ => Matrix::zeros_shape(shape.0, shape.1),
            };
            let square = match &y {
                Some(y) => squares(y, shape.0, shape.1),
                None => Matrix::zeros_shape(shape.0, shape.1),
            };
            // a pair of blocks without a kernel and without strength is
            // left out
            if kernel.raw().iter().all(|z| *z == Complex::ZERO)
                && square.raw().iter().all(|z| *z == Complex::ZERO)
            {
                continue;
            }
            parts.push(Part {
                rows: diag.blocks[target].evals.iter().map(|e| e - emin).collect(),
                cols: diag.blocks[source].evals.iter().map(|e| e - emin).collect(),
                wm: (0..shape.0).map(|m| weight(target, m)).collect(),
                wn: (0..shape.1).map(|n| weight(source, n)).collect(),
                kernel,
                square,
            });
        }
    }
    Ok(Response {
        z_shift: state.shifted_partition_function(),
        anticommutator: odd,
        parts,
    })
}

/// The strengths `|<n|A|m>|^2` at `[m][n]` from the link
/// `y[n][m] = <n|A|m>` of `rows` targets and `cols` sources.
fn squares(y: &Matrix, rows: usize, cols: usize) -> Matrix {
    let mut out = Matrix::zeros_shape(rows, cols);
    for m in 0..rows {
        for n in 0..cols {
            let z = y.get(n, m);
            out.set(m, n, z * z.conj());
        }
    }
    out
}

/// The line shape at `x`, of unit integral.
pub(crate) fn line(broadening: Broadening, x: f64) -> f64 {
    match broadening {
        Broadening::Lorentzian(eta) => eta / (PI * (x * x + eta * eta)),
        Broadening::Gaussian(sigma) => {
            (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
        }
    }
}

/// Check a half width or a standard deviation: finite and positive.
fn width(value: f64, what: &str) -> Result<f64, Error> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "Response: {what} must be finite and positive, got {value}"
        )));
    }
    Ok(value)
}

/// Check the frequencies: finite.
fn frequencies(omega: &[f64]) -> Result<(), Error> {
    if omega.iter().any(|w| !w.is_finite()) {
        return Err(Error::InvalidInput(
            "Response: a frequency is not finite".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::basis::{Factor, FactorId, Sector, Space};
    use crate::greens::{LehmannOpts, lehmann_single};
    use crate::linalg::eigh;
    use crate::ops::Elem;

    use crate::correlation::susceptibility;
    use crate::testing::{atom, dense_weights, hubbard, thermal};

    /// The annihilator of the mode.
    fn c(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
    }

    /// The creation operator of the mode.
    fn cd(mode: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
    }

    /// The Hubbard atom `(u, mu)` in the field `field` on its spin, the
    /// term `- field (n_up - n_down) / 2`: its space, Hamiltonian and the
    /// two modes.
    fn magnetized(u: f64, mu: f64, field: f64) -> (Space, Expr, FactorId, FactorId) {
        let (space, h, up, down) = atom(u, mu);
        let h = h
            + Expr::new(Complex::from(-field / 2.0), vec![Elem::Number(up)])
            + Expr::new(Complex::from(field / 2.0), vec![Elem::Number(down)]);
        (space, h, up, down)
    }

    /// `S^+ = c^dag_up c_down` of the two modes.
    fn splus(up: FactorId, down: FactorId) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Create(up), Elem::Annihilate(down)])
    }

    /// `S^- = c^dag_down c_up` of the two modes.
    fn sminus(up: FactorId, down: FactorId) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Create(down), Elem::Annihilate(up)])
    }

    /// A spin `1 / 2`: its space and its factor.
    fn spin() -> (Space, FactorId) {
        (
            Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("Space::new"),
            FactorId::new(0),
        )
    }

    /// `S^x` of the factor.
    fn sx(s: FactorId) -> Expr {
        Expr::new(Complex::from(0.5), vec![Elem::Splus(s)])
            + Expr::new(Complex::from(0.5), vec![Elem::Sminus(s)])
    }

    /// `S^z` of the factor.
    fn sz(s: FactorId) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sz(s)])
    }

    /// The integral of the `values` on their grid of the step `step`, by
    /// the trapezoidal rule.
    fn integrate(values: &[f64], step: f64) -> f64 {
        (values.iter().sum::<f64>() - (values[0] + values[values.len() - 1]) / 2.0) * step
    }

    /// With `B = c_a` and `A = c^dag_a` the response is the retarded
    /// Green's function of `Lehmann`: the spectral function and the
    /// retarded continuation of the dimer, whole and truncated.
    #[test]
    fn the_fermionic_channel_is_the_lehmann_function() {
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let plain = thermal(&h, &space, 5.0);
        let cut = plain.clone().truncate(0.05).expect("truncate");
        let omegas: Vec<f64> = (-40..=40).map(|k| k as f64 * 0.25).collect();
        let eta = 0.2;
        for state in [&plain, &cut.state] {
            for mode in 0..4usize {
                let lehmann = lehmann_single(
                    state,
                    LehmannOpts {
                        channels: vec![(FactorId::new(mode), FactorId::new(mode))],
                        ..Default::default()
                    },
                )
                .expect("lehmann");
                let chi = response(state, &cd(mode), &c(mode)).expect("response");
                let expected = lehmann
                    .spectral_function(0, 0, &omegas, eta)
                    .expect("spectral");
                let found = chi.spectral_function(&omegas, eta).expect("spectral");
                assert!(
                    found
                        .iter()
                        .zip(&expected)
                        .all(|(x, y)| (x - y).abs() < 1e-12 * (1.0 + y.abs())),
                    "the mode {mode}"
                );
                let expected = lehmann
                    .term_list(0, 0, &LehmannOpts::default())
                    .expect("terms")
                    .retarded(&omegas, eta)
                    .expect("retarded");
                let found = chi.retarded(&omegas, eta).expect("retarded");
                assert!(
                    found
                        .iter()
                        .zip(&expected)
                        .all(|(x, y)| (*x - *y).abs() < 1e-12 * (1.0 + y.abs())),
                    "the mode {mode}"
                );
            }
        }
    }

    /// The spectral function integrates to the anticommutator of an odd
    /// pair, to the real part of the commutator of an even one: the dimer
    /// whole and truncated, and the spin flip `[S^+, S^-] = 2 S^z` of the
    /// atom in a field.
    #[test]
    fn the_spectral_function_integrates_to_the_commutator() {
        let (eta, half, steps) = (0.05, 100.0, 200_000usize);
        let omegas: Vec<f64> = (0..=steps)
            .map(|k| -half + 2.0 * half * k as f64 / steps as f64)
            .collect();
        let step = 2.0 * half / steps as f64;
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let plain = thermal(&h, &space, 5.0);
        let cut = plain.clone().truncate(0.05).expect("truncate");
        for (state, anticommutator) in [(&plain, 1.0), (&cut.state, 1.0 - cut.omitted)] {
            let found = response(state, &cd(0), &c(0))
                .expect("response")
                .spectral_function(&omegas, eta)
                .expect("spectral");
            let integral = integrate(&found, step);
            assert!(
                (integral - anticommutator).abs() < 1e-3 * anticommutator,
                "{integral} vs {anticommutator}"
            );
        }

        let (u, mu, field, beta) = (1.7, 0.6, 0.9, 3.0);
        let (space, h, up, down) = magnetized(u, mu, field);
        let state = thermal(&h, &space, beta);
        // `<S^+ S^-> - <S^- S^+>`
        let product = |first: &[Elem], second: &[Elem]| {
            let mut ops = first.to_vec();
            ops.extend_from_slice(second);
            Expr::new(Complex::ONE, ops)
        };
        let ladder = [
            Elem::Create(up),
            Elem::Annihilate(down),
            Elem::Create(down),
            Elem::Annihilate(up),
        ];
        let commutator = (state
            .expectation(&product(&ladder[..2], &ladder[2..]))
            .expect("<+->")
            - state
                .expectation(&product(&ladder[2..], &ladder[..2]))
                .expect("<-+>"))
        .re;
        assert!(commutator.abs() > 0.1, "{commutator}");
        let found = response(&state, &sminus(up, down), &splus(up, down))
            .expect("response")
            .spectral_function(&omegas, eta)
            .expect("spectral");
        let integral = integrate(&found, step);
        assert!(
            (integral - commutator).abs() < 1e-3 * commutator.abs(),
            "{integral} vs {commutator}"
        );
    }

    /// Fluctuation and dissipation: on a spin `1 / 2` in a field, gapped
    /// and without equal-energy matrix elements of `S^x`, the static
    /// susceptibility `- <<S^x; S^x>>^R(0)` is `2 int_0^infinity A(w) / w`,
    /// by the pole sum and by the integral of the spectrum as `eta` goes
    /// to zero; the commutator response of the conserved `S^z` vanishes
    /// where `Susceptibility::tau` does not.
    #[test]
    fn fluctuation_and_dissipation() {
        let (field, beta) = (0.8, 3.0);
        let (space, s) = spin();
        let state = thermal(&sz(s).scale(Complex::from(field)), &space, beta);
        let closed = (beta * field / 2.0).tanh() / (2.0 * field);
        let chi = response(&state, &sx(s), &sx(s)).expect("response");
        // the pole sum, `eta` to zero
        for eta in [1e-3, 1e-6] {
            let value = -chi.retarded(&[0.0], eta).expect("retarded")[0].re;
            assert!(
                (value - closed).abs() < 1e-3 * closed,
                "eta {eta}: {value} vs {closed}"
            );
        }
        // the integral of the spectrum
        let (half, steps) = (20.0, 200_000usize);
        let omegas: Vec<f64> = (1..=steps)
            .map(|k| half * k as f64 / steps as f64)
            .collect();
        for eta in [0.004, 0.002] {
            let a = chi.spectral_function(&omegas, eta).expect("spectral");
            let integral: f64 =
                a.iter().zip(&omegas).map(|(&x, &w)| x / w).sum::<f64>() * (half / steps as f64);
            assert!(
                (2.0 * integral - closed).abs() < 1e-3 * closed,
                "eta {eta}: {} vs {closed}",
                2.0 * integral
            );
        }
        // the conserved `S^z`: no commutator response, a nonzero
        // correlation
        let conserved = response(&state, &sz(s), &sz(s)).expect("response");
        assert!(
            conserved
                .retarded(&[-1.0, 0.0, 1.0], 0.1)
                .expect("retarded")
                .iter()
                .all(|z| z.abs() < 1e-14)
        );
        let correlation = susceptibility(&state, &[(sz(s), sz(s))]).expect("susceptibility");
        assert!((correlation.tau(0, &[0.0]).expect("tau")[0] - Complex::from(0.25)).abs() < 1e-14);
    }

    /// The spin flip of the Hubbard atom in a field has its closed form:
    /// `<<S^+; S^->>^R(w) = (p_up - p_down) / (w - h + i eta)`, one line at
    /// the field; through `S^-` the state `up` absorbs at `h` and the
    /// state `down` emits at `-h`.
    #[test]
    fn the_spin_flip_of_the_atom_has_its_closed_form() {
        let (u, mu, field, beta) = (1.7, 0.6, 0.9, 3.0);
        let (space, h, up, down) = magnetized(u, mu, field);
        let state = thermal(&h, &space, beta);
        // the weights of the doublet, `E_up = -mu - h / 2` and
        // `E_down = -mu + h / 2`
        let z = 1.0
            + 2.0 * (beta * mu).exp() * (beta * field / 2.0).cosh()
            + (beta * (2.0 * mu - u)).exp();
        let difference = 2.0 * (beta * mu).exp() * (beta * field / 2.0).sinh() / z;
        let (eta, omegas) = (0.1, vec![-2.0, 0.0, field - 0.3, field, field + 0.3, 3.0]);
        let chi = response(&state, &sminus(up, down), &splus(up, down)).expect("response");
        let found = chi.retarded(&omegas, eta).expect("retarded");
        for (&w, &value) in omegas.iter().zip(&found) {
            let expected = Complex::from(difference) / Complex::new(w - field, eta);
            assert!(
                (value - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                "w = {w}: {value} vs {expected}"
            );
        }
        let found = chi.spectral_function(&omegas, eta).expect("spectral");
        for (&w, &value) in omegas.iter().zip(&found) {
            let expected = difference * eta / (PI * ((w - field).powi(2) + eta * eta));
            assert!((value - expected).abs() < 1e-12 * (1.0 + expected));
        }

        // the absorption and the emission through `S^-`: the state `up`
        // absorbs at the field, the state `down` emits
        let up_weight = (beta * (mu + field / 2.0)).exp() / z;
        let down_weight = (beta * (mu - field / 2.0)).exp() / z;
        let found = chi
            .absorption(&omegas, Broadening::Lorentzian(eta))
            .expect("absorption");
        for (&w, &value) in omegas.iter().zip(&found) {
            let expected = up_weight * eta / (PI * ((w - field).powi(2) + eta * eta));
            assert!(
                (value - expected).abs() < 1e-12 * (1.0 + expected),
                "w = {w}"
            );
        }
        let found = chi
            .emission(&omegas, Broadening::Lorentzian(eta))
            .expect("emission");
        for (&w, &value) in omegas.iter().zip(&found) {
            let expected = down_weight * eta / (PI * ((w + field).powi(2) + eta * eta));
            assert!(
                (value - expected).abs() < 1e-12 * (1.0 + expected),
                "w = {w}"
            );
        }
    }

    /// An odd string against the direct Lehmann sum over the eigenstates
    /// of the whole space, on a truncated state; with `B = c_a` and
    /// `A = c^dag_a` the absorption and the emission add up to the
    /// spectral function, the emission taken at the opposite frequency,
    /// and integrate to `<c c^dag>` and `<c^dag c>`.
    #[test]
    fn an_odd_string_is_the_direct_sum() {
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let (beta, cutoff) = (5.0, 0.05);
        let state = thermal(&h, &space, beta)
            .truncate(cutoff)
            .expect("truncate")
            .state;
        let string = Expr::new(
            Complex::ONE,
            vec![
                Elem::Annihilate(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
                Elem::Annihilate(FactorId::new(2)),
            ],
        );
        let dagger = string.dagger();
        let chi = response(&state, &dagger, &string).expect("response");

        let whole = Sector::new(&space, &[]).expect("sector");
        let dense = |op: &Expr| op.assemble(&space, &whole, &whole, 0.0).expect("block");
        let (evals, vectors) = eigh(&dense(&h)).expect("eigh");
        let rotate = |op: &Expr| vectors.adjoint().matmul(&dense(op)).matmul(&vectors);
        let (first, second) = (rotate(&string), rotate(&dagger));
        // a masked state counts with the weight zero
        let weights: Vec<f64> = dense_weights(&evals, beta)
            .into_iter()
            .map(|w| if w < cutoff { 0.0 } else { w })
            .collect();
        let size = evals.len();
        let (eta, omegas) = (0.15, vec![-2.3, 0.0, 0.7, 4.0]);
        let found = chi.retarded(&omegas, eta).expect("retarded");
        for (&w, &value) in omegas.iter().zip(&found) {
            let mut expected = Complex::ZERO;
            for m in 0..size {
                for k in 0..size {
                    let kernel = first.get(m, k) * second.get(k, m);
                    if kernel == Complex::ZERO {
                        continue;
                    }
                    let population = weights[m] + weights[k];
                    expected +=
                        kernel.scale(population) / Complex::new(w - (evals[k] - evals[m]), eta);
                }
            }
            assert!(
                (value - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                "w = {w}: {value} vs {expected}"
            );
        }

        // the absorption and the emission of the mode 0
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(FactorId::new(0), FactorId::new(0))],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let chi = response(&state, &cd(0), &c(0)).expect("response");
        let omegas: Vec<f64> = (-120..=120).map(|k| k as f64 * 0.25).collect();
        let spectrum = chi.spectral_function(&omegas, eta).expect("spectral");
        let absorbed = chi
            .absorption(&omegas, Broadening::Lorentzian(eta))
            .expect("absorption");
        let opposite: Vec<f64> = omegas.iter().rev().map(|w| -w).collect();
        let emitted = chi
            .emission(&opposite, Broadening::Lorentzian(eta))
            .expect("emission");
        for k in 0..omegas.len() {
            let sum = absorbed[k] + emitted[omegas.len() - 1 - k];
            assert!(
                (sum - spectrum[k]).abs() < 1e-12 * (1.0 + spectrum[k]),
                "{k}"
            );
        }
        // a Gaussian line: `int <c c^dag>` is absorbed, `int <c^dag c>` emitted
        let omegas: Vec<f64> = (-300..=300).map(|k| k as f64 * 0.1).collect();
        let absorbed = chi
            .absorption(&omegas, Broadening::Gaussian(0.3))
            .expect("absorption");
        let emitted = chi
            .emission(&omegas, Broadening::Gaussian(0.3))
            .expect("emission");
        let (particle, hole) = (integrate(&absorbed, 0.1), integrate(&emitted, 0.1));
        let expected = (
            -lehmann.tau(0, 0, &[0.0]).expect("tau")[0].re,
            state.n(FactorId::new(0)).expect("n"),
        );
        assert!(
            (particle - expected.0).abs() < 1e-6,
            "{particle} vs {}",
            expected.0
        );
        assert!((hole - expected.1).abs() < 1e-6, "{hole} vs {}", expected.1);
    }

    /// Operators of different or of mixed parities, a width that is not
    /// positive and a frequency that is not finite are refused.
    #[test]
    fn invalid_requests_are_refused() {
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, 5.0);
        let mixed = c(0)
            + Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(1)),
                    Elem::Annihilate(FactorId::new(2)),
                ],
            );
        let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        for (case, (a, b)) in [
            (&number, &c(0)),
            (&c(0), &number),
            (&mixed, &c(0)),
            (&c(0), &mixed),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                matches!(response(&state, a, b), Err(Error::InvalidInput(_))),
                "the case {case}"
            );
        }
        let chi = response(&state, &cd(0), &c(0)).expect("response");
        for eta in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                chi.retarded(&[0.0], eta),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                chi.spectral_function(&[0.0], eta),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                chi.absorption(&[0.0], Broadening::Lorentzian(eta)),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                chi.emission(&[0.0], Broadening::Gaussian(eta)),
                Err(Error::InvalidInput(_))
            ));
        }
        for broadening in [Broadening::Lorentzian(0.1), Broadening::Gaussian(0.1)] {
            assert!(matches!(
                chi.absorption(&[f64::NAN], broadening),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                chi.emission(&[f64::INFINITY], broadening),
                Err(Error::InvalidInput(_))
            ));
        }
        assert!(
            chi.retarded(&[f64::NAN], 0.1).is_err()
                && chi.spectral_function(&[f64::NAN], 0.1).is_err()
        );
    }
}
