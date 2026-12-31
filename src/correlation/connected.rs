//
// Project : RustED (风荷)
// File    : src/correlation/connected.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the connected two-particle function in Lehmann
//           representation
//

use fir::complex::Complex;

use crate::correlation::twopoint::FourPointFrequencies;
use crate::correlation::{TwoParticle, TwoParticleModes, TwoParticleOpts};
use crate::error::Error;
use crate::greens::{LehmannOpts, PoleReductionOpts, SingleParticleGreen};
use crate::spectral::MatsubaraAxis;
use crate::thermal::ThermalState;

use crate::correlation::two_particle;
use crate::greens::lehmann_single;

/// The settings of connected two-particle functions.
#[derive(Clone, Debug)]
pub struct ConnectedTwoParticleOpts {
    /// The settings of the two-particle functions the connected ones
    /// are cut out of: their channels and their budget.
    pub two_particle: TwoParticleOpts,
}

impl Default for ConnectedTwoParticleOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> ConnectedTwoParticleOpts {
        ConnectedTwoParticleOpts {
            two_particle: TwoParticleOpts::default(),
        }
    }
}

/// The connected two-particle function on a thermal state, in the
/// channels `(i, j, k, l)`:
/// `F_ijkl(i w_1, i w_2, i w_3) = chi_ijkl(i w_1, i w_2, i w_3) -
/// chi0_ijkl(i w_1, i w_2, i w_3)`, the two-particle function of
/// `TwoParticle` without its Wick part: the connected quantity without
/// amputation, nothing being divided by the single-particle functions.
///
/// The conventions are frozen here. The three frequencies are the
/// fermionic ones, `w_n = (2 n + 1) pi / beta`, `c_i`, `c_j` and `c^dag_k`
/// carrying `exp(i w_1 t)`, `exp(i w_2 t)` and `exp(-i w_3 t)`, and the
/// thermal average carries no further sign or factor. The Wick part is
/// a product of the single-particle functions of `SingleParticleGreen`,
///
/// `chi0_ijkl = beta (d(n2, n3) G_il(i w_1) G_jk(i w_2)
/// - d(n1, n3) G_ik(i w_1) G_jl(i w_2))`,
///
/// `d` being the Kronecker symbol: the Wick theorem gives products of
/// functions of time differences, and the Fourier transform of
/// `G(t_a - t_b) exp(i w_a t_a - i w_b t_b)` over the square vanishes
/// unless the two frequencies agree, its value then being
/// `beta G(i w_a)`. The Wick part therefore lives on the two lines
/// `n_2 = n_3` and `n_1 = n_3` of the triples only.
#[derive(Clone, Debug)]
pub struct ConnectedTwoParticle {
    /// The inverse temperature.
    beta: f64,

    /// The channels.
    channels: Vec<TwoParticleModes>,

    /// The two-particle functions.
    chi: TwoParticle,

    /// Per channel, the single-particle functions of its modes.
    green: Vec<SingleParticleGreen>,
}

impl ConnectedTwoParticle {
    /// The number of channels.
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    /// Whether there is no channel.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// The two-particle functions `chi`.
    pub fn chi(&self) -> &TwoParticle {
        &self.chi
    }

    /// The single-particle functions of the modes of the `channel`.
    fn greens(&self, channel: usize) -> Result<&SingleParticleGreen, Error> {
        self.green.get(channel).ok_or_else(|| {
            Error::InvalidInput(format!(
                "ConnectedTwoParticle: no channel {channel} of {}",
                self.green.len()
            ))
        })
    }

    /// The positions of the modes of the `channel` among the modes of
    /// its single-particle functions, with these functions.
    fn positions(&self, channel: usize) -> Result<([usize; 4], &SingleParticleGreen), Error> {
        let green = self.greens(channel)?;
        let modes = green.modes();
        let position = |mode| {
            modes
                .iter()
                .position(|found| *found == mode)
                .expect("the modes of the channel are listed")
        };
        let (i, j, k, l) = self.channels[channel];
        Ok(([position(i), position(j), position(k), position(l)], green))
    }

    /// The Wick part (the bubble) `chi0_ijkl(i w_n1, i w_n2, i w_n3)` of
    /// the `channel` at the Matsubara triples.
    ///
    /// # Errors
    /// Returns the channel and frequency errors of `TwoParticle::imfreq`
    /// and the errors of `SingleParticleGreen::terms`.
    pub fn bubble(
        &self,
        channel: usize,
        triples: &[(i64, i64, i64)],
    ) -> Result<Vec<Complex>, Error> {
        let ([pi, pj, pk, pl], green) = self.positions(channel)?;
        let axis = MatsubaraAxis::new(self.beta)?;
        for &triple in triples {
            FourPointFrequencies::new(&axis, triple)?;
        }
        let first: Vec<i64> = triples.iter().map(|triple| triple.0).collect();
        let second: Vec<i64> = triples.iter().map(|triple| triple.1).collect();
        let opts = PoleReductionOpts::default();
        let g_ik = green.terms(pi, pk, &opts)?.imfreq(&first)?;
        let g_jl = green.terms(pj, pl, &opts)?.imfreq(&second)?;
        let g_il = green.terms(pi, pl, &opts)?.imfreq(&first)?;
        let g_jk = green.terms(pj, pk, &opts)?.imfreq(&second)?;
        Ok(triples
            .iter()
            .enumerate()
            .map(|(t, &(n1, n2, n3))| {
                let mut value = Complex::ZERO;
                if n2 == n3 {
                    value += g_il[t] * g_jk[t];
                }
                if n1 == n3 {
                    value -= g_ik[t] * g_jl[t];
                }
                value.scale(self.beta)
            })
            .collect())
    }

    /// The Wick part (the bubble) `chi0_ijkl(t1, t2, t3)` of the
    /// `channel` at the time triples:
    /// `G_il(t1) G_jk(t2 - t3) - G_ik(t1 - t3) G_jl(t2)`, the
    /// single-particle functions of `SingleParticleGreen::tau`, a function of a
    /// negative time being its value at `t + beta` with the opposite
    /// sign. Its Fourier transform over the cube is `Self::bubble`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, a time
    /// outside `[0, beta)` and the errors of `SingleParticleGreen::tau`.
    pub fn bubble_tau(
        &self,
        channel: usize,
        triples: &[(f64, f64, f64)],
    ) -> Result<Vec<Complex>, Error> {
        let ([pi, pj, pk, pl], green) = self.positions(channel)?;
        for &(t1, t2, t3) in triples {
            if [t1, t2, t3]
                .iter()
                .any(|&t| !t.is_finite() || !(0.0..self.beta).contains(&t))
            {
                return Err(Error::InvalidInput(format!(
                    "ConnectedTwoParticle::bubble_tau: a time is outside [0, {})",
                    self.beta
                )));
            }
        }
        // the differences of times brought back to `[0, beta)`, with
        // the sign of the antiperiodicity
        let back = |t: f64| {
            if t < 0.0 {
                (t + self.beta, -1.0)
            } else {
                (t, 1.0)
            }
        };
        let first: Vec<f64> = triples.iter().map(|triple| triple.0).collect();
        let second: Vec<f64> = triples.iter().map(|triple| triple.1).collect();
        let (mut jk, mut ik): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let (mut sign_jk, mut sign_ik): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        for &(t1, t2, t3) in triples {
            let (t, sign) = back(t2 - t3);
            jk.push(t);
            sign_jk.push(sign);
            let (t, sign) = back(t1 - t3);
            ik.push(t);
            sign_ik.push(sign);
        }
        let g_il = green.tau(pi, pl, &first)?;
        let g_jl = green.tau(pj, pl, &second)?;
        let g_jk = green.tau(pj, pk, &jk)?;
        let g_ik = green.tau(pi, pk, &ik)?;
        Ok((0..triples.len())
            .map(|t| g_il[t] * g_jk[t].scale(sign_jk[t]) - g_ik[t].scale(sign_ik[t]) * g_jl[t])
            .collect())
    }

    /// `F_ijkl(t1, t2, t3)`, the two-particle function without its Wick
    /// part, of the `channel` at the time triples.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, a time
    /// outside `[0, beta)` or two equal times, and the errors of
    /// `SingleParticleGreen::tau`.
    pub fn tau(&self, channel: usize, triples: &[(f64, f64, f64)]) -> Result<Vec<Complex>, Error> {
        let chi = self.chi.tau(channel, triples)?;
        let bubble = self.bubble_tau(channel, triples)?;
        Ok(chi.iter().zip(&bubble).map(|(x, y)| *x - *y).collect())
    }

    /// `F_ijkl(i w_n1, i w_n2, i w_n3)`, the two-particle function
    /// without its Wick part, of the `channel` at the Matsubara
    /// triples.
    ///
    /// # Errors
    /// Returns the channel and frequency errors of `TwoParticle::imfreq`
    /// and the errors of `SingleParticleGreen::terms`.
    pub fn imfreq(
        &self,
        channel: usize,
        triples: &[(i64, i64, i64)],
    ) -> Result<Vec<Complex>, Error> {
        let chi = self.chi.imfreq(channel, triples)?;
        let bubble = self.bubble(channel, triples)?;
        Ok(chi.iter().zip(&bubble).map(|(x, y)| *x - *y).collect())
    }
}

/// The connected two-particle functions of the channels of `opts` on
/// the thermal state `ts`.
///
/// # Errors
/// Returns the errors of `two_particle` and of `lehmann_single`.
pub fn connected_two_particle(
    ts: &ThermalState,
    opts: &ConnectedTwoParticleOpts,
) -> Result<ConnectedTwoParticle, Error> {
    let chi = two_particle(ts, &opts.two_particle)?;
    let channels = &opts.two_particle.channels;
    let mut green = Vec::with_capacity(channels.len());
    for &(i, j, k, l) in channels {
        let settings = LehmannOpts {
            channels: vec![(i, k), (j, l), (i, l), (j, k)],
            ..LehmannOpts::default()
        };
        green.push(lehmann_single(ts, settings)?);
    }
    Ok(ConnectedTwoParticle {
        beta: ts.beta(),
        channels: channels.clone(),
        chi,
        green,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::iomega;

    use crate::hilbert::{Factor, FactorId, Space, Spin};
    use crate::operators::{Elem, Expr};

    use crate::budget::DENSE_BUDGET;

    use crate::testing::{atom, hubbard, thermal};

    /// The largest distance of the values to zero.
    fn magnitude(values: &[Complex]) -> f64 {
        values.iter().map(|z| z.abs()).fold(0.0, f64::max)
    }

    /// Every triple of the indices `-n..=n`.
    fn triples(n: i64) -> Vec<(i64, i64, i64)> {
        let mut found = Vec::new();
        for n1 in -n..=n {
            for n2 in -n..=n {
                for n3 in -n..=n {
                    found.push((n1, n2, n3));
                }
            }
        }
        found
    }

    /// The options of the channels given as numbers of modes.
    fn options(
        channels: &[(usize, usize, usize, usize)],
        budget: usize,
    ) -> ConnectedTwoParticleOpts {
        ConnectedTwoParticleOpts {
            two_particle: TwoParticleOpts {
                channels: channels
                    .iter()
                    .map(|&(i, j, k, l)| {
                        (
                            FactorId::new(i),
                            FactorId::new(j),
                            FactorId::new(k),
                            FactorId::new(l),
                        )
                    })
                    .collect(),
                budget,
            },
        }
    }

    /// `int_0^beta dt1 exp(a1 t1) int_0^t1 dt2 exp(a2 t2) int_0^t2 dt3 exp(a3 t3)`
    /// by its raw closed form, none of `a1`, `a2`, `a3`, `a2 + a3`,
    /// `a1 + a2` and `a1 + a2 + a3` vanishing.
    fn tetrahedron(beta: f64, a1: Complex, a2: Complex, a3: Complex) -> Complex {
        let grown = |a: Complex| a.scale(beta).exp() - Complex::ONE;
        let (e1, e12, e123) = (grown(a1), grown(a1 + a2), grown(a1 + a2 + a3));
        (e123 / ((a2 + a3) * (a1 + a2 + a3)) - e1 / ((a2 + a3) * a1) - e12 / (a2 * (a1 + a2))
            + e1 / (a2 * a1))
            / a3
    }

    #[test]
    fn all_three_matsubara_indices_must_be_usable() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.5);
        for (beta, point) in [
            (0.0, (0, 0, 0)),
            (2.0, (i64::MIN, 0, 0)),
            (2.0, (0, i64::MAX, 0)),
            (2.0, (0, 0, (1 << 52) + 1)),
            (f64::MIN_POSITIVE, (0, 0, 1)),
            (f64::MIN_POSITIVE, (0, 0, 0)),
            (2.0, (1 << 51, 1 << 51, 0)),
        ] {
            let state = thermal(&h, &space, beta);
            let full = connected_two_particle(&state, &options(&[(0, 1, 0, 1)], DENSE_BUDGET))
                .expect("connected");
            assert!(matches!(
                full.chi().imfreq(0, &[point]),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                full.bubble(0, &[point]),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                full.imfreq(0, &[point]),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// Per origin state `m` of the Hubbard atom `U n_up n_down -
    /// mu (n_up + n_down)`: the sum of the chains `m -> s -> t -> u -> m`
    /// of the two-particle function `chi_ijkl(i w_1, i w_2, i w_3)`, the
    /// mode 0 up and the mode 1 down, per unit of the Boltzmann weight of
    /// `m`, and the sum of their magnitudes, before the division by `Z`.
    /// Every chain joined by the operators in the order of the times
    /// contributes its matrix elements and the integral of the
    /// exponential over its tetrahedron.
    fn atom_origins(
        channel: (usize, usize, usize, usize),
        u: f64,
        mu: f64,
        beta: f64,
        triple: (i64, i64, i64),
    ) -> (Vec<Complex>, Vec<f64>) {
        let (i, j, k, l) = channel;
        // The states `|0>`, `|up>`, `|down>` and `|up down>`.
        let energies = [0.0, -mu, -mu, u - 2.0 * mu];

        // The annihilators, `<row|c|col>`: `c_up |up> = |0>` and
        // `c_up |up down> = |down>`; `c_down |down> = |0>` and
        // `c_down |up down> = -|up>`.
        let mut up = [[0.0; 4]; 4];
        up[0][1] = 1.0;
        up[2][3] = 1.0;
        let mut down = [[0.0; 4]; 4];
        down[0][2] = 1.0;
        down[1][3] = -1.0;
        let dagger = |m: &[[f64; 4]; 4]| {
            let mut found = [[0.0; 4]; 4];
            for row in 0..4 {
                for col in 0..4 {
                    found[row][col] = m[col][row];
                }
            }
            found
        };
        let single = [up, down, dagger(&up), dagger(&down)];
        // `c_i`, `c_j`, `c^dag_k` and `c^dag_l`: the last one stays at
        // the time zero
        let operators = [single[i], single[j], single[2 + k], single[2 + l]];

        // The phases of the operators: `c_i` and `c_j` carry
        // `exp(i w t)`, `c^dag_k` carries `exp(-i w t)`
        let phases = [
            Complex::new(0.0, iomega(beta, triple.0)),
            Complex::new(0.0, iomega(beta, triple.1)),
            Complex::new(0.0, -iomega(beta, triple.2)),
            Complex::ZERO,
        ];

        let mut sums = vec![Complex::ZERO; 4];
        let mut sizes = vec![0.0; 4];
        for (p, q, r) in [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ] {
            // The sign of the time ordering of the three operators at
            // positive times, the parity of its permutation.
            let sequence = [p, q, r];
            let inversions = (0..3)
                .flat_map(|a| (a + 1..3).map(move |b| usize::from(sequence[a] > sequence[b])))
                .sum::<usize>();
            let sign = if inversions.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            for m in 0..4 {
                for s in 0..4 {
                    let first = operators[p][m][s];
                    if first == 0.0 {
                        continue;
                    }
                    for t in 0..4 {
                        let second = operators[q][s][t];
                        if second == 0.0 {
                            continue;
                        }
                        for last in 0..4 {
                            let product =
                                first * second * operators[r][t][last] * operators[3][last][m];
                            if product == 0.0 {
                                continue;
                            }
                            let a1 = Complex::from(energies[m] - energies[s]) + phases[p];
                            let a2 = Complex::from(energies[s] - energies[t]) + phases[q];
                            let a3 = Complex::from(energies[t] - energies[last]) + phases[r];
                            let integral = tetrahedron(beta, a1, a2, a3);
                            let factor = sign * product;
                            sums[m] += integral.scale(factor);
                            // the bound of the integral: its closed form;
                            // where that fails on a removable singularity,
                            // the integral of the absolute value, the same
                            // integral of the real parts; where that fails
                            // too, the volume times the largest value of the
                            // integrand
                            let magnitude = if integral.is_finite() {
                                integral.abs()
                            } else {
                                let absolute = tetrahedron(
                                    beta,
                                    Complex::from(a1.re),
                                    Complex::from(a2.re),
                                    Complex::from(a3.re),
                                );
                                if absolute.is_finite() {
                                    absolute.re
                                } else {
                                    let grown: f64 =
                                        [a1, a2, a3].iter().map(|a| a.re.max(0.0)).sum();
                                    beta.powi(3) / 6.0 * (beta * grown).exp()
                                }
                            };
                            sizes[m] += magnitude * factor.abs();
                        }
                    }
                }
            }
        }
        (sums, sizes)
    }

    /// The two-particle function `chi_ijkl(i w_1, i w_2, i w_3)` of the
    /// Hubbard atom: the chains of every origin.
    fn atom_chi(
        channel: (usize, usize, usize, usize),
        u: f64,
        mu: f64,
        beta: f64,
        triple: (i64, i64, i64),
    ) -> Complex {
        let energies = [0.0, -mu, -mu, u - 2.0 * mu];
        let z: f64 = energies.iter().map(|e| (-beta * e).exp()).sum();
        let (sums, _) = atom_origins(channel, u, mu, beta, triple);
        (0..4)
            .map(|m| sums[m].scale((-beta * energies[m]).exp()))
            .fold(Complex::ZERO, |total, value| total + value)
            / Complex::from(z)
    }

    /// Per origin state `m` of the Hubbard atom: the terms of
    /// `G_ab(i w_n) = (1/Z) sum (w_m + w_n) <m|c_a|n><n|c^dag_b|m> /
    /// (i w_n - (E_n - E_m))`, `a` and `b` numbering the modes up and
    /// down, their sum and the sum of their magnitudes, before the
    /// division by `Z`.
    fn atom_green(
        a: usize,
        b: usize,
        u: f64,
        mu: f64,
        beta: f64,
        n: i64,
    ) -> (Vec<Complex>, Vec<f64>) {
        let energies = [0.0, -mu, -mu, u - 2.0 * mu];
        // `<row|c|col>`: `c_up |up> = |0>` and `c_up |up down> = |down>`;
        // `c_down |down> = |0>` and `c_down |up down> = -|up>`
        let up = [
            [0.0, 1.0, 0.0, 0.0],
            [0.0; 4],
            [0.0, 0.0, 0.0, 1.0],
            [0.0; 4],
        ];
        let down = [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0; 4],
            [0.0; 4],
        ];
        let annihilate = [&up, &down];
        let z = Complex::new(0.0, iomega(beta, n));
        let mut sums = vec![Complex::ZERO; 4];
        let mut sizes = vec![0.0; 4];
        for m in 0..4 {
            for state in 0..4 {
                // `<m|c_a|n> conj(<m|c_b|n>)`, real
                let (first, second) = (annihilate[a][m][state], annihilate[b][m][state]);
                if first == 0.0 || second == 0.0 {
                    continue;
                }
                let kernel = Complex::from(first * second);
                let delta = Complex::from(energies[state] - energies[m]);
                let weight = (-beta * energies[m]).exp() + (-beta * energies[state]).exp();
                let term = Complex::from(weight) / (z - delta);
                sums[m] += kernel * term;
                sizes[m] += term.abs();
            }
        }
        (sums, sizes)
    }

    /// At low temperature one Boltzmann weight underflows while the
    /// matching exponential overflows. The Wick product still fixes both
    /// the four-point function and the vanishing connected part.
    #[test]
    fn the_low_temperature_connected_part_of_two_free_levels_vanishes() {
        let beta = 800.0;
        let (space, _, a, b) = atom(0.0, 0.0);
        let points = [(0, 0, 0), (0, -1, 0), (-1, 0, -1)];
        for (ea, eb) in [
            (1.0, 1.0 / 16.0),
            (1.0 / 16.0, 1.0),
            (0.001, 0.001),
            (0.001, 0.001_f64.next_up()),
        ] {
            let h = Expr::new(Complex::from(ea), vec![Elem::Number(a)])
                + Expr::new(Complex::from(eb), vec![Elem::Number(b)]);
            let state = thermal(&h, &space, beta);
            let full = connected_two_particle(&state, &options(&[(0, 1, 0, 1)], DENSE_BUDGET))
                .expect("connected");
            let chi = full.chi().imfreq(0, &points).expect("chi");
            let connected = full.imfreq(0, &points).expect("connected");
            for (k, &(n1, n2, _)) in points.iter().enumerate() {
                let expected = Complex::from(-beta)
                    / (Complex::new(-ea, iomega(beta, n1)) * Complex::new(-eb, iomega(beta, n2)));
                let tolerance = 1e-12 * expected.abs();
                assert!(
                    (chi[k] - expected).abs() < tolerance && connected[k].abs() < tolerance,
                    "{ea}, {eb}, {:?}: chi {}, Wick {expected}, connected {}",
                    points[k],
                    chi[k],
                    connected[k]
                );
            }
        }
    }

    /// The total phase of `(n, 0, n)` is the lowest fermionic frequency
    /// even when the two high frequencies would round it away. At tiny
    /// beta the product of four rates can overflow before division.
    #[test]
    fn the_high_frequency_wick_product_keeps_the_low_frequency() {
        let (space, h) = hubbard(1, 0.0, 0.0, 0.0);
        for (beta, n) in [(1.0, 1 << 51), (1e-90, 0)] {
            let state = thermal(&h, &space, beta);
            let full = connected_two_particle(&state, &options(&[(0, 1, 0, 1)], DENSE_BUDGET))
                .expect("connected");
            let chi = full.chi().imfreq(0, &[(n, 0, n)]).expect("chi")[0];
            let expected = Complex::from(beta / iomega(beta, n) / iomega(beta, 0));
            assert!(
                (chi - expected).abs() < 1e-12 * expected.abs(),
                "{beta:e}, {n}: {chi} vs {expected}"
            );
        }
    }

    /// A free system obeys the Wick theorem: its connected part
    /// vanishes on every triple, the two lines of the Wick part included.
    #[test]
    fn the_connected_part_of_a_free_system_vanishes() {
        // one free level
        let beta = 2.0;
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("Space::new");
        let h = Expr::new(Complex::new(0.7, 0.0), vec![Elem::Number(FactorId::new(0))]);
        let state = thermal(&h, &space, beta);
        let full = connected_two_particle(&state, &options(&[(0, 0, 0, 0)], DENSE_BUDGET))
            .expect("connected");
        let found = full.imfreq(0, &triples(3)).expect("imfreq");
        let worst = magnitude(&found);
        eprintln!("one free level: the connected part {worst:.3e}");
        assert!(worst < 1e-14, "one level: {worst:e}");

        // The Wick part itself is not zero on its two lines, and it is
        // zero off them.
        let bubble = full
            .bubble(0, &[(0, 1, 0), (0, 1, 1), (0, 1, 2)])
            .expect("bubble");
        assert!(bubble[0].abs() > 1e-2, "{bubble:?}");
        assert!(bubble[1].abs() > 1e-2, "{bubble:?}");
        assert_eq!(bubble[2], Complex::ZERO);

        // The free dimer: its single-particle functions have
        // off-diagonal elements.
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 0.0, 0.3);
        let state = thermal(&h, &space, beta);
        let channels = [
            (0, 1, 2, 3),
            (0, 0, 1, 1),
            (0, 2, 0, 2),
            (1, 3, 3, 1),
            (0, 1, 1, 0),
        ];
        let full =
            connected_two_particle(&state, &options(&channels, DENSE_BUDGET)).expect("connected");
        let points = triples(2);
        for (index, &(i, j, k, l)) in channels.iter().enumerate() {
            let found = full.imfreq(index, &points).expect("imfreq");
            let worst = magnitude(&found);
            eprintln!("the free dimer, ({i}, {j}, {k}, {l}): the connected part {worst:.3e}");
            assert!(worst < 1e-14, "({i}, {j}, {k}, {l}): {worst:e}");
        }
    }

    /// Off the lines of its Wick part, the connected part of the
    /// Hubbard atom is its two-particle function, which has its closed
    /// form.
    #[test]
    fn the_hubbard_atom_has_its_closed_form() {
        for (u, mu, beta) in [(1.3, 0.5, 7.0), (2.3, 0.7, 6.5)] {
            let (space, h) = hubbard(1, 0.0, u, mu);
            let state = thermal(&h, &space, beta);
            let channels = [(0, 1, 0, 1), (0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1)];
            let full = connected_two_particle(&state, &options(&channels, DENSE_BUDGET))
                .expect("connected");
            // The triples off the three lines `n_1 = n_3` (the Wick
            // part), `n_2 = n_3` and `n_1 + n_2 + 1 = 0` (denominators of
            // the closed form). The first two hold `7 x 7` points and
            // the third `6 x 7`, `n_2 = -n_1 - 1` leaving the range for
            // `n_1 = 3`; the first two meet in `7` points and the third
            // meets each of them in `6`, all three in none.
            let points: Vec<(i64, i64, i64)> = triples(3)
                .into_iter()
                .filter(|&(n1, n2, n3)| n1 != n3 && n2 != n3 && n1 + n2 + 1 != 0)
                .collect();
            assert_eq!(points.len(), 343 - 2 * 49 - 6 * 7 + 7 + 2 * 6);
            for (index, &(i, j, k, l)) in channels.iter().enumerate() {
                let found = full.imfreq(index, &points).expect("imfreq");
                let mut worst = 0.0_f64;
                for (&value, &triple) in found.iter().zip(&points) {
                    let expected = atom_chi((i, j, k, l), u, mu, beta, triple);
                    worst = worst.max((value - expected).abs() / (1.0 + expected.abs()));
                }
                eprintln!("the Hubbard atom, U {u}, ({i}, {j}, {k}, {l}): {worst:.3e}");
                assert!(worst < 1e-13, "({i}, {j}, {k}, {l}), U {u}: {worst:e}");
            }
        }
    }

    /// The same on the imaginary time: the Wick part of a free system is
    /// its two-particle function, the connected part vanishes at every
    /// triple of distinct times, whichever ordering; the Wick part itself
    /// does not vanish, and a time outside `[0, beta)` is refused.
    #[test]
    fn the_connected_part_of_a_free_system_vanishes_in_time() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 0.0, 0.3);
        let state = thermal(&h, &space, beta);
        let channels = [
            (0, 1, 2, 3),
            (0, 0, 1, 1),
            (0, 2, 0, 2),
            (1, 3, 3, 1),
            (0, 1, 1, 0),
        ];
        let full =
            connected_two_particle(&state, &options(&channels, DENSE_BUDGET)).expect("connected");
        // the orderings of three distinct times
        let unit = [
            [0.1, 0.4, 0.7],
            [0.3, 0.2, 0.6],
            [0.5, 0.1, 0.05],
            [0.05, 0.6, 0.2],
            [0.45, 0.25, 0.9],
            [0.8, 0.35, 0.15],
        ];
        let triples: Vec<(f64, f64, f64)> = unit
            .iter()
            .map(|t| (t[0] * beta, t[1] * beta, t[2] * beta))
            .collect();
        for (index, &(i, j, k, l)) in channels.iter().enumerate() {
            let found = full.tau(index, &triples).expect("tau");
            let worst = magnitude(&found);
            eprintln!(
                "the free dimer in time, ({i}, {j}, {k}, {l}): the connected part {worst:.3e}"
            );
            assert!(worst < 1e-11, "({i}, {j}, {k}, {l}): {worst:e}");
        }
        let bubble = full.bubble_tau(0, &triples).expect("bubble");
        assert!(magnitude(&bubble) > 1e-2, "{bubble:?}");
        assert!(matches!(
            full.bubble_tau(0, &[(0.0, beta, 0.5)]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Without a channel, with an unknown channel or with a budget too
    /// small, a connected two-particle function is not built or
    /// evaluated.
    #[test]
    fn invalid_requests_are_refused() {
        let (space, h) = hubbard(1, 0.0, 1.3, 0.5);
        let state = thermal(&h, &space, 7.0);
        let found = connected_two_particle(&state, &ConnectedTwoParticleOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");

        let opts = options(&[(0, 0, 0, 0)], 1);
        let found = connected_two_particle(&state, &opts);
        assert!(
            matches!(found, Err(Error::CapacityExceeded { requested, limit }) if requested > limit),
            "{found:?}"
        );

        let full = connected_two_particle(&state, &options(&[(0, 0, 0, 0)], DENSE_BUDGET))
            .expect("connected");
        assert_eq!(full.len(), 1);
        let found = full.imfreq(1, &[(0, 0, 0)]);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let found = full.bubble(1, &[(0, 0, 0)]);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        // the two-particle functions are those of `TwoParticle`
        let chi = full.chi().tau(0, &[(0.3, 0.9, 2.1)]).expect("tau");
        assert!(chi[0].is_finite());
    }

    /// A masked state is no origin of the chains of the connected part.
    /// On the Hubbard atom truncated at `0.01` the empty and the doubly
    /// occupied states are masked: off the lines of its Wick part the
    /// connected part is the two-particle function of the unmasked
    /// origins alone, and on every triple its distance to the
    /// untruncated connected part stays below `omitted` times the largest
    /// contribution of a masked origin, the chains of the two-particle
    /// function and the single-particle functions of the Wick part alike.
    /// A cutoff of zero changes nothing.
    #[test]
    fn a_masked_state_is_no_origin_of_the_chains_of_the_connected_part() {
        let (u, mu, beta, cutoff) = (2.3, 0.7, 6.5, 0.01);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let cut = state.clone().truncate(cutoff).expect("truncate");
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let channels = [(0, 1, 0, 1), (0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1)];
        let opts = options(&channels, DENSE_BUDGET);
        let full = connected_two_particle(&state, &opts).expect("connected");
        let masked = connected_two_particle(&cut.state, &opts).expect("connected");
        let same = connected_two_particle(&plain, &opts).expect("connected");

        let energies = [0.0, -mu, -mu, u - 2.0 * mu];
        let weights: Vec<f64> = energies.iter().map(|e| (-beta * e).exp()).collect();
        let z: f64 = weights.iter().sum();
        // the empty and the doubly occupied states alone lie below the cutoff
        let hidden: Vec<usize> = (0..4).filter(|&m| weights[m] / z < cutoff).collect();
        assert_eq!(hidden, [0, 3]);
        let full_value = |sums: &[Complex]| -> Complex {
            (0..4)
                .map(|m| sums[m].scale(weights[m]))
                .fold(Complex::ZERO, |sum, z| sum + z)
                / Complex::from(z)
        };
        // `omitted` times the largest sum of magnitudes on a masked origin
        let reach = |sizes: &[f64]| -> f64 {
            cut.omitted * hidden.iter().map(|&m| sizes[m]).fold(0.0, f64::max)
        };
        let points = triples(3);
        for (index, &(i, j, k, l)) in channels.iter().enumerate() {
            let whole = full.imfreq(index, &points).expect("imfreq");
            assert_eq!(whole, same.imfreq(index, &points).expect("imfreq"));
            let found = masked.imfreq(index, &points).expect("imfreq");
            for ((&found, &whole), &(n1, n2, n3)) in found.iter().zip(&whole).zip(&points) {
                let (sums, sizes) = atom_origins((i, j, k, l), u, mu, beta, (n1, n2, n3));
                let mut bound = reach(&sizes);
                // off the lines of its Wick part the connected part is
                // the two-particle function alone
                if n1 != n3 && n2 != n3 && n1 + n2 + 1 != 0 {
                    let two: Complex = (0..4)
                        .filter(|m| !hidden.contains(m))
                        .map(|m| sums[m].scale(weights[m]))
                        .fold(Complex::ZERO, |sum, z| sum + z)
                        / Complex::from(z);
                    assert!(
                        (found - two).abs() < 1e-13 * (1.0 + two.abs()),
                        "({i}, {j}, {k}, {l}) at ({n1}, {n2}, {n3}): {found} vs {two}"
                    );
                }
                // the Wick part `beta (d(n2, n3) G_il G_jk - d(n1, n3) G_ik G_jl)`:
                // the change of a product is bounded by the reach of
                // either factor times the value of the other one
                let product = |first: (usize, usize, i64), second: (usize, usize, i64)| -> f64 {
                    let (x, sx) = atom_green(first.0, first.1, u, mu, beta, first.2);
                    let (y, sy) = atom_green(second.0, second.1, u, mu, beta, second.2);
                    let (reach_x, reach_y) = (reach(&sx), reach(&sy));
                    reach_x * full_value(&y).abs()
                        + full_value(&x).abs() * reach_y
                        + reach_x * reach_y
                };
                if n2 == n3 {
                    bound += beta * product((i, l, n1), (j, k, n2));
                }
                if n1 == n3 {
                    bound += beta * product((i, k, n1), (j, l, n2));
                }
                assert!(
                    (whole - found).abs() <= bound * (1.0 + 1e-9) + 1e-12,
                    "({i}, {j}, {k}, {l}) at ({n1}, {n2}, {n3}): {} vs {bound}",
                    (whole - found).abs()
                );
            }
        }
    }
}
