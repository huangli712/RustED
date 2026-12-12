//
// Project : RustED (风荷)
// File    : src/correlation/response.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the retarded response of two operators of the same parity
//           on a thermal state, and the absorption and emission spectra
//

use std::f64::consts::{PI, SQRT_2};

use crate::complex::Complex;
use crate::correlation::multi_time::oddness;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::Expr;
use crate::spectrum::ThermalState;

use crate::correlation::bosonic::{hadamard_reverse, leading, leading_pairs, leading_to};
use crate::linalg::faddeeva;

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

    /// A Voigt profile, the convolution of a Gaussian of the standard
    /// deviation `sigma` and a Lorentzian of the half width `gamma`:
    /// `Re w(z) / (sigma sqrt(2 pi))` with `z = (x + i gamma) / (sigma
    /// sqrt 2)`, `w` the Faddeeva function. It tends to the Gaussian as
    /// `gamma -> 0` and to the Lorentzian as `sigma -> 0`; its relative
    /// error is of the order of `1e-4`.
    Voigt {
        /// The standard deviation of the Gaussian.
        sigma: f64,

        /// The half width of the Lorentzian.
        gamma: f64,
    },
}

/// The width of the lines of the spectra of the X-ray spectroscopy, `L`
/// the line shape of the broadening of the options.
#[derive(Clone, Debug)]
pub enum Width {
    /// Every line takes the width of `L`.
    Constant,

    /// The lines are Lorentzian, of the half width interpolated
    /// linearly between the `(energy, half width)` of the table at the
    /// position of the line and held at the ends of the table; `L` is
    /// then the Lorentzian alone.
    Table(Vec<(f64, f64)>),
}

impl Width {
    /// The line shape of the line at the `position`.
    pub(crate) fn at(&self, broadening: Broadening, position: f64) -> Result<Broadening, Error> {
        self.check(broadening)?;
        match self {
            Width::Constant => Ok(broadening),
            Width::Table(table) => Ok(Broadening::Lorentzian(half_width(table, position))),
        }
    }

    /// The width is usable: a table is not empty, holds finite energies
    /// in strict ascent and finite positive half widths, and goes with
    /// the Lorentzian alone.
    pub(crate) fn check(&self, broadening: Broadening) -> Result<(), Error> {
        let Width::Table(table) = self else {
            return Ok(());
        };
        let refuse = |what: &str| Error::InvalidInput(format!("the table of the widths {what}"));
        if !matches!(broadening, Broadening::Lorentzian(_)) {
            return Err(refuse("goes with the Lorentzian broadening alone"));
        }
        if table.is_empty() {
            return Err(refuse("is empty"));
        }
        if table
            .iter()
            .any(|&(energy, half)| !energy.is_finite() || !half.is_finite() || half <= 0.0)
        {
            return Err(refuse(
                "holds an energy that is not finite or a half width not finite and positive",
            ));
        }
        if table.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(refuse("holds energies that do not ascend strictly"));
        }
        Ok(())
    }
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
            Broadening::Voigt { sigma, gamma } => {
                width(sigma, "sigma")?;
                width(gamma, "gamma")?
            }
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

/// The half width of the `table` at the `energy`: linear between its
/// points, held at its ends. The table is not empty and ascends.
fn half_width(table: &[(f64, f64)], energy: f64) -> f64 {
    if energy <= table[0].0 {
        return table[0].1;
    }
    let last = table.len() - 1;
    if energy >= table[last].0 {
        return table[last].1;
    }
    let next = table
        .iter()
        .position(|&(point, _)| point >= energy)
        .unwrap_or(last);
    let (previous, following) = (table[next - 1], table[next]);
    let share = (energy - previous.0) / (following.0 - previous.0);
    previous.1 + share * (following.1 - previous.1)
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
        Broadening::Voigt { sigma, gamma } => {
            let scale = sigma * SQRT_2;
            faddeeva(Complex::new(x / scale, gamma / scale)).re / (sigma * (2.0 * PI).sqrt())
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

    use serde_json::Value;

    use crate::basis::{BlockBasis, Charge, Factor, FactorId, Sector, Space};
    use crate::greens::{LehmannOpts, lehmann_single};
    use crate::linalg::eigh;
    use crate::models::{Exchange, Hopping, Lattice};
    use crate::ops::Elem;
    use crate::spectrum::{DiagOpts, ThermalState};
    use crate::stochastic::{DynamicsOpts, TransportOpts};

    use crate::correlation::{response_functions, susceptibility};
    use crate::models::{bond_kinetic, current, heisenberg_lattice, hubbard_lattice};
    use crate::ops::spin_sz;
    use crate::spectrum::{diagonalize, diagonalize_thermal};
    use crate::stochastic::conductivity;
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

    /// The regular conductivity of `conductivity` is the retarded
    /// response of the current line by line: on the half-filled block of
    /// the Hubbard ring of four sites at `beta = 5`, its low states kept
    /// and the others left out, every pair of eigenstates of the kernel
    /// with a gap gives the line `pi (w_m - w_n) K / (Z V Delta)` with
    /// `K = <m|J|n><n|J|m>` and `Delta = E_n - E_m`, the weights and `Z`
    /// counted as `conductivity` does, over the kept states alone, a
    /// state left out weighing nothing; convolved with the Lorentzian the
    /// lines are `sigma_reg`.
    #[test]
    fn the_conductivity_is_the_response_line_by_line() {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let model = hubbard_lattice(&lattice, &hopping, &[4.0; 4], 2.0).expect("model");
        let j = current(&lattice, &hopping, 0).expect("current");
        let tau = bond_kinetic(&lattice, &hopping, 0).expect("bond_kinetic");
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [BlockBasis::Fock(
            Sector::new(space, &[Charge::NFermion(4)]).expect("sector"),
        )];
        let volume = lattice.volume();
        let (beta, degeneracy, width) = (5.0, 1e-8, 0.1);
        // the states kept: the lowest ones up to a gap of the spectrum,
        // so that no multiplet is cut by the limit
        let diagonalized =
            diagonalize(h, space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let e: Vec<f64> = diagonalized.blocks[0].evals.clone();
        let cut = (5..e.len())
            .find(|&k| e[k] - e[k - 1] > 0.1)
            .expect("a gap of the spectrum");
        let dynamics = DynamicsOpts {
            cutoff: 0.0,
            max_states: cut,
            ..DynamicsOpts::default()
        };
        let opts = TransportOpts {
            beta: Some(beta),
            degeneracy,
            width,
            dynamics: dynamics.clone(),
        };
        let omega: Vec<f64> = (-48..=48).map(|n| 0.25 * n as f64).collect();
        let found =
            conductivity(h, space, &blocks, &j, &tau, volume, &omega, &opts).expect("conductivity");

        // the states `diagonalize_thermal` kept are the lowest `cut` ones
        let kept = diagonalize_thermal(
            h,
            space,
            &blocks,
            beta,
            dynamics.cutoff,
            dynamics.max_states,
            &dynamics.lanczos,
        )
        .expect("low states");
        assert_eq!(kept.blocks[0].evals.len(), cut);
        for (k, &energy) in kept.blocks[0].evals.iter().enumerate() {
            assert!(
                (energy - e[k]).abs() <= 1e-8,
                "the state {k}: {energy} against {}",
                e[k]
            );
        }

        // the response on the thermal state of every state of the block
        let state = ThermalState::new(diagonalized, beta).expect("thermal state");
        let retarded = response(&state, &j, &j).expect("response");
        let emin = state.diagonalized().emin;
        let z: f64 = e[..cut]
            .iter()
            .map(|&energy| (-beta * (energy - emin)).exp())
            .sum();
        let mut lines = Vec::new();
        for part in &retarded.parts {
            // `J` maps the block into itself: its rows and its columns
            // are the same eigenstates, the ones of the block
            assert!(part.rows.iter().eq(part.cols.iter()));
            assert!(
                part.rows
                    .iter()
                    .zip(&e)
                    .all(|(&shifted, &energy)| (shifted + emin - energy).abs() <= 1e-12)
            );
            for (m, &em) in part.rows.iter().enumerate() {
                for (n, &en) in part.cols.iter().enumerate() {
                    let kernel = part.kernel.get(m, n).re;
                    let gap = en - em;
                    if kernel == 0.0 || gap.abs() <= degeneracy {
                        continue;
                    }
                    let (w_m, w_n) = (
                        if m < cut { part.wm[m] } else { 0.0 },
                        if n < cut { part.wn[n] } else { 0.0 },
                    );
                    if w_m != w_n {
                        lines.push((gap, PI * (w_m - w_n) * kernel / (z * volume * gap)));
                    }
                }
            }
        }
        assert!(!lines.is_empty());
        // the lines at the two sides of zero frequency: the kept pairs
        // and the pairs with a state left out, in a direction each
        println!(
            "the block of {} states, {cut} kept: {} lines from the kernel, {} of the call",
            e.len(),
            lines.len(),
            found.lines.len()
        );
        for (n, &omega) in omega.iter().enumerate() {
            let expected: f64 = lines
                .iter()
                .map(|&(at, weight)| weight * line(Broadening::Lorentzian(width), omega - at))
                .sum();
            assert!(
                (found.sigma_reg[n] - expected).abs() <= 1e-10,
                "at {omega}: {} against {}",
                found.sigma_reg[n],
                expected
            );
        }
    }

    /// The fixture of SciPy, `tests/fixtures/lineshape.json`.
    fn lineshape() -> Value {
        serde_json::from_str(include_str!("../../tests/fixtures/lineshape.json"))
            .expect("lineshape.json")
    }

    /// The numbers of a list of the fixture.
    fn numbers(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    }

    /// The Gaussian of unit integral.
    fn gaussian(x: f64, sigma: f64) -> f64 {
        (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
    }

    /// The Lorentzian of unit integral.
    fn lorentzian(x: f64, eta: f64) -> f64 {
        eta / (PI * (x * x + eta * eta))
    }

    /// A case of the fixture: its Voigt profile, its regular grid and
    /// the values of SciPy on it.
    fn profile(case: &Value) -> (Broadening, Vec<f64>, Vec<f64>) {
        let broadening = Broadening::Voigt {
            sigma: case["sigma"].as_f64().expect("sigma"),
            gamma: case["gamma"].as_f64().expect("gamma"),
        };
        let start = case["start"].as_f64().expect("start");
        let step = case["step"].as_f64().expect("step");
        let values = numbers(&case["value"]);
        let grid: Vec<f64> = (0..values.len()).map(|k| start + step * k as f64).collect();
        (broadening, grid, values)
    }

    /// The Voigt profile agrees with the profile of SciPy, and a lone
    /// line of the absorption takes it.
    #[test]
    fn the_voigt_profile_agrees_with_scipy() {
        let data = lineshape();
        let cases = data["voigt"].as_array().expect("the cases");
        assert_eq!(cases.len(), 2);
        let mut worst: f64 = 0.0;
        for case in cases {
            let (broadening, grid, values) = profile(case);
            for (x, &expected) in grid.iter().zip(&values) {
                let relative = (line(broadening, *x) - expected).abs() / expected.abs();
                worst = worst.max(relative);
            }
        }
        assert!(worst <= 1e-4, "the worst relative error {worst:e}");

        // a lone line: the field split of the atom, the ground state alone
        let (u, mu, field, beta) = (1.7, 0.6, 0.9, 40.0);
        let (space, h, up, down) = magnetized(u, mu, field);
        let state = thermal(&h, &space, beta);
        let omegas: Vec<f64> = (-40..=40).map(|k| field + 0.1 * f64::from(k)).collect();
        let broadening = Broadening::Voigt {
            sigma: 0.3,
            gamma: 0.2,
        };
        let found = response(&state, &sminus(up, down), &splus(up, down))
            .expect("response")
            .absorption(&omegas, broadening)
            .expect("the absorption");
        for (x, &value) in omegas.iter().zip(&found) {
            let expected = line(broadening, x - field);
            assert!(
                (value - expected).abs() <= 1e-13 * expected,
                "at {x}: {value} against {expected}"
            );
        }
    }

    /// As `gamma -> 0` the Voigt profile is the Gaussian on a bounded
    /// interval about the centre, as `sigma -> 0` the Lorentzian away
    /// from it.
    #[test]
    fn the_voigt_profile_has_its_limits() {
        let thin = Broadening::Voigt {
            sigma: 1.0,
            gamma: 1e-6,
        };
        let mut worst: f64 = 0.0;
        for step in -300..=300 {
            let x = 0.01 * f64::from(step);
            worst = worst.max((line(thin, x) - gaussian(x, 1.0)).abs());
        }
        assert!(worst <= 1e-4, "against the Gaussian on |x| <= 3: {worst:e}");
        // the exact profile parts from the Gaussian at `x = 3` already
        let data = lineshape();
        let (_, grid, values) = profile(&data["voigt"][0]);
        let k = 220;
        let relative = (values[k] - gaussian(grid[k], 1.0)).abs() / gaussian(grid[k], 1.0);
        assert!(
            (1.2e-5..=1.4e-5).contains(&relative),
            "at x = 3: {relative:e}"
        );

        let narrow = Broadening::Voigt {
            sigma: 1e-3,
            gamma: 1.0,
        };
        let mut worst: f64 = 0.0;
        for step in -80..=80 {
            let x = 0.1 * f64::from(step);
            if x.abs() >= 0.5 {
                let relative = (line(narrow, x) - lorentzian(x, 1.0)).abs() / lorentzian(x, 1.0);
                worst = worst.max(relative);
            }
        }
        assert!(
            worst <= 1e-4,
            "against the Lorentzian on 0.5 <= |x| <= 8: {worst:e}"
        );
    }

    /// The Voigt profile is of unit integral: its area over the wide
    /// grid of the fixture and the Lorentzian tail beyond it, and the
    /// area of the reference of SciPy the same way.
    #[test]
    fn the_voigt_profile_is_of_unit_integral() {
        let data = lineshape();
        let cases = data["area"].as_array().expect("the cases");
        assert_eq!(cases.len(), 2);
        for case in cases {
            let (broadening, grid, values) = profile(case);
            let gamma = case["gamma"].as_f64().expect("gamma");
            let step = case["step"].as_f64().expect("step");
            let end = grid[grid.len() - 1];
            let tail = 1. - (2. / PI) * (end / gamma).atan();
            let reference = integrate(&values, step) + tail;
            assert!((reference - 1.0).abs() <= 1e-9, "SciPy: {reference}");
            let ours: Vec<f64> = grid.iter().map(|&x| line(broadening, x)).collect();
            let area = integrate(&ours, step) + tail;
            assert!((area - 1.0).abs() <= 1e-4, "the profile: {area}");
        }
    }

    /// A Voigt profile without a Gaussian or without a Lorentzian part
    /// is refused, as a profile of no width is.
    #[test]
    fn a_voigt_profile_of_no_width_is_refused() {
        let (space, h, up, down) = magnetized(1.7, 0.6, 0.9);
        let state = thermal(&h, &space, 3.0);
        let pair = response(&state, &splus(up, down), &sminus(up, down)).expect("response");
        for broadening in [
            Broadening::Voigt {
                sigma: 0.0,
                gamma: 0.2,
            },
            Broadening::Voigt {
                sigma: 0.3,
                gamma: 0.0,
            },
            Broadening::Voigt {
                sigma: f64::NAN,
                gamma: 0.2,
            },
            Broadening::Voigt {
                sigma: 0.3,
                gamma: f64::INFINITY,
            },
        ] {
            assert!(
                matches!(
                    pair.absorption(&[0.9], broadening),
                    Err(Error::InvalidInput(_))
                ),
                "{broadening:?}"
            );
            assert!(
                matches!(
                    pair.emission(&[0.9], broadening),
                    Err(Error::InvalidInput(_))
                ),
                "{broadening:?}"
            );
        }
    }

    /// The table of the widths gives the Lorentzian of the half width
    /// interpolated linearly at the position of the line and held at the
    /// ends of the table; the constant width leaves the broadening.
    #[test]
    fn the_table_of_the_widths_interpolates() {
        let broadening = Broadening::Gaussian(0.3);
        assert!(matches!(
            Width::Constant.at(broadening, 7.0),
            Ok(Broadening::Gaussian(0.3))
        ));
        assert!(
            Width::Constant
                .check(Broadening::Voigt {
                    sigma: 1.0,
                    gamma: 0.1
                })
                .is_ok()
        );

        let table = Width::Table(vec![(0.0, 0.1), (4.0, 0.5), (6.0, 0.5)]);
        for (position, half) in [
            (-3.0, 0.1),
            (0.0, 0.1),
            (1.0, 0.2),
            (2.0, 0.3),
            (4.0, 0.5),
            (5.0, 0.5),
            (9.0, 0.5),
        ] {
            match table.at(Broadening::Lorentzian(0.3), position) {
                Ok(Broadening::Lorentzian(eta)) => {
                    assert!(
                        (eta - half).abs() <= 1e-15,
                        "at {position}: {eta} against {half}"
                    );
                }
                other => panic!("at {position}: {other:?}"),
            }
        }
    }

    /// A table that is empty, out of order, of a half width that is not
    /// finite and positive, or that goes with another profile than the
    /// Lorentzian is refused.
    #[test]
    fn a_bad_table_of_the_widths_is_refused() {
        let table = |entries: &[(f64, f64)]| Width::Table(entries.to_vec());
        for width in [
            table(&[]),
            table(&[(1.0, 0.1), (0.0, 0.2)]),
            table(&[(0.0, 0.1), (0.0, 0.2)]),
            table(&[(0.0, 0.0)]),
            table(&[(0.0, -0.1)]),
            table(&[(f64::NAN, 0.1)]),
            table(&[(0.0, f64::INFINITY)]),
        ] {
            assert!(
                matches!(
                    width.check(Broadening::Lorentzian(0.3)),
                    Err(Error::InvalidInput(_))
                ),
                "{width:?}"
            );
            assert!(
                width.at(Broadening::Lorentzian(0.3), 1.0).is_err(),
                "{width:?}"
            );
        }
        for broadening in [
            Broadening::Gaussian(0.3),
            Broadening::Voigt {
                sigma: 1.0,
                gamma: 0.1,
            },
        ] {
            assert!(matches!(
                table(&[(0.0, 0.1)]).check(broadening),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The first-order response function of `response_functions` is
    /// minus the retarded response rebuilt in the time domain from the
    /// lines of `response`,
    /// `<<B; A>>^R(t) = -i sum_{mn} (p_m - p_n) <m|B|n><n|A|m>
    /// e^{i (E_m - E_n) t}` for `t > 0`, while `R^{(1)}(g) = i <[B(g),
    /// A]>`: on the Heisenberg chain of eight spins with `A = S^z_0` and
    /// `B = S^z_5`, value by value to `1e-12`.
    #[test]
    fn the_first_order_response_function_is_the_retarded_response() {
        let lattice = Lattice::chain(8, false).expect("the chain");
        let exchange = Exchange {
            j: vec![1.0],
            delta: vec![0.0],
            dm: vec![0.0],
            field: 0.0,
        };
        let model = heisenberg_lattice(&lattice, &exchange).expect("the model");
        // the sectors of the total spin projection, the charge twice
        // the projection: `-2` per spin pointing down
        let blocks: Vec<BlockBasis> = (0..=8)
            .map(|down| {
                BlockBasis::Fock(
                    Sector::new(&model.space, &[Charge::Sz(8 - 2 * down as isize)])
                        .expect("the sector"),
                )
            })
            .collect();
        let diag = diagonalize(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &DiagOpts::default(),
        )
        .expect("the diagonalization");
        let state = ThermalState::new(diag, 3.0).expect("the thermal state");
        let (a, b) = (spin_sz(FactorId::new(0)), spin_sz(FactorId::new(5)));
        let retarded = response(&state, &a, &b).expect("the response");
        let grid = [0.2, 0.5, 0.9, 1.6, 2.7];
        let found = response_functions(&state, state.diagonalized(), &a, &b, &grid, &[], &[])
            .expect("the response functions");
        assert_eq!(found.first.len(), grid.len());
        let mut size = 0.0f64;
        for (k, &t) in grid.iter().enumerate() {
            let mut value = Complex::ZERO;
            for part in &retarded.parts {
                for (m, &em) in part.rows.iter().enumerate() {
                    for (n, &en) in part.cols.iter().enumerate() {
                        let kernel = part.kernel.get(m, n);
                        if kernel == Complex::ZERO {
                            continue;
                        }
                        value += kernel.scale(part.wm[m] - part.wn[n])
                            * Complex::from_polar(1.0, (em - en) * t);
                    }
                }
            }
            // `-i`, and the weights over `Z_shift`
            let value = value.scale(1.0 / retarded.z_shift) * Complex::new(0.0, -1.0);
            size += value.re * value.re;
            assert!(value.im.abs() <= 1e-12, "t = {t}: {value}");
            assert!(
                (value.re + found.first[k]).abs() <= 1e-12,
                "t = {t}: the response {value}, the response function {}",
                found.first[k]
            );
        }
        assert!(size >= 1e-6, "{size:e}");
    }
}
