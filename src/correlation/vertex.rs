//
// Project : RustED (风荷)
// File    : src/correlation/vertex.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the full two-particle vertex in Lehmann representation
//

use crate::complex::Complex;
use crate::correlation::{Channel, TwoParticle, TwoParticleOpts};
use crate::error::Error;
use crate::greens::{Lehmann, LehmannOpts};
use crate::spectrum::ThermalState;

use crate::capacity::DENSE_BUDGET;

use crate::correlation::two_particle;
use crate::greens::lehmann_single;

/// The settings of full vertices.
#[derive(Clone, Debug)]
pub struct VertexOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<Channel>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for VertexOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> VertexOpts {
        VertexOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// A full vertex on a thermal state, in the channels `(i, j, k, l)`:
/// `F_ijkl(i w_1, i w_2, i w_3) = chi_ijkl(i w_1, i w_2, i w_3) -
/// chi0_ijkl(i w_1, i w_2, i w_3)`, the two-particle function of
/// `TwoParticle` without its Wick part: the connected quantity without
/// amputation, nothing being divided by the single-particle functions.
///
/// The conventions are frozen here. The three frequencies are the
/// fermionic ones, `w_n = (2 n + 1) pi / beta`, `c_i`, `c_j` and `c^dag_k`
/// carrying `exp(i w_1 t)`, `exp(i w_2 t)` and `exp(-i w_3 t)`, and the
/// thermal average carries no further sign or factor. The Wick part is
/// a product of the single-particle functions of `Lehmann`,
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
pub struct Vertex {
    /// The inverse temperature.
    beta: f64,

    /// The channels.
    channels: Vec<Channel>,

    /// The two-particle functions.
    chi: TwoParticle,

    /// Per channel, the single-particle functions of its modes.
    green: Vec<Lehmann>,
}

impl Vertex {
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
    fn pairs(&self, channel: usize) -> Result<&Lehmann, Error> {
        self.green.get(channel).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Vertex: no channel {channel} of {}",
                self.green.len()
            ))
        })
    }

    /// The Wick parts `chi0_ijkl(i w_n1, i w_n2, i w_n3)` of the
    /// `channel` at the Matsubara triples.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel and the
    /// errors of `Lehmann::term_list`.
    pub fn bubble(
        &self,
        channel: usize,
        triples: &[(i64, i64, i64)],
    ) -> Result<Vec<Complex>, Error> {
        let pairs = self.pairs(channel)?;
        // The positions of the modes of the channel among the modes of
        // the single-particle functions.
        let modes = pairs.modes();
        let position = |mode| {
            modes
                .iter()
                .position(|found| *found == mode)
                .expect("the modes of the channel are listed")
        };
        let (i, j, k, l) = self.channels[channel];
        let (pi, pj, pk, pl) = (position(i), position(j), position(k), position(l));
        let first: Vec<i64> = triples.iter().map(|triple| triple.0).collect();
        let second: Vec<i64> = triples.iter().map(|triple| triple.1).collect();
        let opts = LehmannOpts::default();
        let g_ik = pairs.term_list(pi, pk, &opts)?.iomega(&first);
        let g_jl = pairs.term_list(pj, pl, &opts)?.iomega(&second);
        let g_il = pairs.term_list(pi, pl, &opts)?.iomega(&first);
        let g_jk = pairs.term_list(pj, pk, &opts)?.iomega(&second);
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

    /// The Wick parts `chi0_ijkl(t1, t2, t3)` of the `channel` at the
    /// time triples:
    /// `G_il(t1) G_jk(t2 - t3) - G_ik(t1 - t3) G_jl(t2)`, the
    /// single-particle functions of `Lehmann::tau`, a function of a
    /// negative time being its value at `t + beta` with the opposite
    /// sign. Its Fourier transform over the cube is `Self::bubble`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, a time
    /// outside `[0, beta)` and the errors of `Lehmann::tau`.
    pub fn bubble_tau(
        &self,
        channel: usize,
        triples: &[(f64, f64, f64)],
    ) -> Result<Vec<Complex>, Error> {
        let pairs = self.pairs(channel)?;
        for &(t1, t2, t3) in triples {
            if [t1, t2, t3]
                .iter()
                .any(|&t| !t.is_finite() || !(0.0..self.beta).contains(&t))
            {
                return Err(Error::InvalidInput(format!(
                    "Vertex::bubble_tau: a time is outside [0, {})",
                    self.beta
                )));
            }
        }
        // The positions of the modes of the channel among the modes of
        // the single-particle functions.
        let modes = pairs.modes();
        let position = |mode| {
            modes
                .iter()
                .position(|found| *found == mode)
                .expect("the modes of the channel are listed")
        };
        let (i, j, k, l) = self.channels[channel];
        let (pi, pj, pk, pl) = (position(i), position(j), position(k), position(l));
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
        let g_il = pairs.tau(pi, pl, &first)?;
        let g_jl = pairs.tau(pj, pl, &second)?;
        let g_jk = pairs.tau(pj, pk, &jk)?;
        let g_ik = pairs.tau(pi, pk, &ik)?;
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
    /// `Lehmann::tau`.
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
    /// Returns `Error::InvalidInput` for an unknown channel and the
    /// errors of `Lehmann::term_list`.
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

/// The full vertices of the channels of `opts` on the thermal state
/// `ts`.
///
/// # Errors
/// Returns the errors of `two_particle` and of `lehmann_single`.
pub fn vertex(ts: &ThermalState, opts: &VertexOpts) -> Result<Vertex, Error> {
    let chi = two_particle(
        ts,
        &TwoParticleOpts {
            channels: opts.channels.clone(),
            budget: opts.budget,
        },
    )?;
    let mut green = Vec::with_capacity(opts.channels.len());
    for &(i, j, k, l) in &opts.channels {
        let settings = LehmannOpts {
            channels: vec![(i, k), (j, l), (i, l), (j, k)],
            ..LehmannOpts::default()
        };
        green.push(lehmann_single(ts, settings)?);
    }
    Ok(Vertex {
        beta: ts.beta(),
        channels: opts.channels.clone(),
        chi,
        green,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Space, Spin};
    use crate::ops::{Elem, Expr};

    use crate::greens::iomega;
    use crate::testing::{hubbard, thermal};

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
    fn options(channels: &[(usize, usize, usize, usize)], budget: usize) -> VertexOpts {
        VertexOpts {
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
        }
    }

    /// A free system obeys the Wick theorem: its vertex vanishes on
    /// every triple, the two lines of the Wick part included.
    #[test]
    fn the_vertex_of_a_free_system_vanishes() {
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
        let full = vertex(&state, &options(&[(0, 0, 0, 0)], DENSE_BUDGET)).expect("vertex");
        let found = full.imfreq(0, &triples(3)).expect("imfreq");
        let worst = magnitude(&found);
        eprintln!("one free level: the vertex {worst:.3e}");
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
        let full = vertex(&state, &options(&channels, DENSE_BUDGET)).expect("vertex");
        let points = triples(2);
        for (index, &(i, j, k, l)) in channels.iter().enumerate() {
            let found = full.imfreq(index, &points).expect("imfreq");
            let worst = magnitude(&found);
            eprintln!("the free dimer, ({i}, {j}, {k}, {l}): the vertex {worst:.3e}");
            assert!(worst < 1e-14, "({i}, {j}, {k}, {l}): {worst:e}");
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

    /// The two-particle function `chi_ijkl(i w_1, i w_2, i w_3)` of the
    /// Hubbard atom `U n_up n_down - mu (n_up + n_down)` by a dense
    /// enumeration of its chains of eigenstates, the mode 0 up and the
    /// mode 1 down: every chain `m -> s -> t -> u -> m` joined by the
    /// operators in the order of the times contributes its matrix
    /// elements, the Boltzmann weight of `m` and the integral of the
    /// exponential over its tetrahedron.
    fn atom_chi(
        channel: (usize, usize, usize, usize),
        u: f64,
        mu: f64,
        beta: f64,
        triple: (i64, i64, i64),
    ) -> Complex {
        let (i, j, k, l) = channel;
        // The states `|0>`, `|up>`, `|down>` and `|up down>`.
        let energies = [0.0, -mu, -mu, u - 2.0 * mu];
        let z = energies.iter().map(|e| (-beta * e).exp()).sum::<f64>();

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

        let mut sum = Complex::ZERO;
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
                            let weight = sign * product * (-beta * energies[m]).exp();
                            sum += tetrahedron(beta, a1, a2, a3).scale(weight);
                        }
                    }
                }
            }
        }
        sum / Complex::from(z)
    }

    /// Off the lines of its Wick part, the vertex of the Hubbard atom
    /// is its two-particle function, which has its closed form.
    #[test]
    fn the_hubbard_atom_has_its_closed_form() {
        for (u, mu, beta) in [(1.3, 0.5, 7.0), (2.3, 0.7, 6.5)] {
            let (space, h) = hubbard(1, 0.0, u, mu);
            let state = thermal(&h, &space, beta);
            let channels = [(0, 1, 0, 1), (0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1)];
            let full = vertex(&state, &options(&channels, DENSE_BUDGET)).expect("vertex");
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

    /// Without a channel, with an unknown channel or with a budget too
    /// small, a vertex is not built or evaluated.
    #[test]
    fn invalid_requests_are_rejected() {
        let (space, h) = hubbard(1, 0.0, 1.3, 0.5);
        let state = thermal(&h, &space, 7.0);
        let found = vertex(&state, &VertexOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");

        let opts = options(&[(0, 0, 0, 0)], 1);
        let found = vertex(&state, &opts);
        assert!(
            matches!(found, Err(Error::CapacityExceeded { requested, limit }) if requested > limit),
            "{found:?}"
        );

        let full = vertex(&state, &options(&[(0, 0, 0, 0)], DENSE_BUDGET)).expect("vertex");
        assert_eq!(full.len(), 1);
        let found = full.imfreq(1, &[(0, 0, 0)]);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let found = full.bubble(1, &[(0, 0, 0)]);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        // the two-particle functions are those of `TwoParticle`
        let chi = full.chi().tau(0, &[(0.3, 0.9, 2.1)]).expect("tau");
        assert!(chi[0].is_finite());
    }
    /// The same on the imaginary time: the Wick part of a free system is
    /// its two-particle function, the vertex vanishes at every triple of
    /// distinct times, whichever ordering; the Wick part itself does not
    /// vanish, and a time outside `[0, beta)` is rejected.
    #[test]
    fn the_vertex_of_a_free_system_vanishes_in_time() {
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
        let full = vertex(&state, &options(&channels, DENSE_BUDGET)).expect("vertex");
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
            eprintln!("the free dimer in time, ({i}, {j}, {k}, {l}): the vertex {worst:.3e}");
            assert!(worst < 1e-11, "({i}, {j}, {k}, {l}): {worst:e}");
        }
        let bubble = full.bubble_tau(0, &triples).expect("bubble");
        assert!(magnitude(&bubble) > 1e-2, "{bubble:?}");
        assert!(matches!(
            full.bubble_tau(0, &[(0.0, beta, 0.5)]),
            Err(Error::InvalidInput(_))
        ));
    }
}
