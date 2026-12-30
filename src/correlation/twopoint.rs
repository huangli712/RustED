//
// Project : RustED (风荷)
// File    : src/correlation/twopoint.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fermionic two-particle Green's function in Lehmann
//           representation
//

use std::array::from_fn;

use fir::complex::Complex;

use crate::correlation::chains::{Chain, ChainSearch};
use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr};
use crate::spectral::{Links, MatsubaraAxis};
use crate::thermal::ThermalState;

use crate::budget::DENSE_BUDGET;

use crate::correlation::chains::{check_modes, orderings, sign};
use crate::spectral::boltzmann_quotient;

/// A channel `(i, j, k, l)` of the two-particle Green's function, the
/// operators `c_i`, `c_j`, `c^dag_k` and `c^dag_l` in the order of the
/// definition of `TwoParticle`.
pub type TwoParticleModes = (FactorId, FactorId, FactorId, FactorId);

/// The settings of the two-particle Green's functions.
#[derive(Clone, Debug)]
pub struct TwoParticleOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the chains of one channel, in bytes, over its
    /// six orderings.
    pub budget: usize,
}

impl Default for TwoParticleOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> TwoParticleOpts {
        TwoParticleOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The three signed frequencies, their pair sums (indexed by the
/// omitted operator), and their total. Add indices before conversion:
/// `(omega_n + omega_0) - omega_n` can lose the low frequency entirely.
pub(super) struct FourPointFrequencies {
    single: [f64; 3],
    pair: [f64; 3],
    total: f64,
}

impl FourPointFrequencies {
    pub(super) fn new(axis: &MatsubaraAxis, (n1, n2, n3): (i64, i64, i64)) -> Result<Self, Error> {
        // The input index bounds also keep the sums within `i64`.
        let single = [
            axis.fermionic(n1)?,
            axis.fermionic(n2)?,
            -axis.fermionic(n3)?,
        ];
        let pair = [
            axis.bosonic(n2 - n3)?,
            axis.bosonic(n1 - n3)?,
            axis.bosonic(n1 + n2 + 1)?,
        ];
        Ok(Self {
            single,
            pair,
            total: axis.fermionic(n1 + n2 - n3)?,
        })
    }
}

/// The fermionic two-particle Green's functions
/// `chi_ijkl(t1, t2, t3) = <T c_i(t1) c_j(t2) c^dag_k(t3) c^dag_l(0)>`
/// of fermionic modes on a thermal state, on the imaginary time and the
/// Matsubara axis
/// `chi_ijkl(i w_1, i w_2, i w_3) = int_0^beta dt1 dt2 dt3 chi_ijkl(t1, t2, t3) exp(i w_1 t1 + i w_2 t2 - i w_3 t3)`.
#[derive(Clone, Debug)]
pub struct TwoParticle {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The channels.
    channels: Vec<ChannelTerms>,
}

impl TwoParticle {
    /// The functions of the `channels` on the thermal state `ts`.
    fn assemble(ts: &ThermalState, channels: Vec<ChannelTerms>) -> TwoParticle {
        TwoParticle {
            beta: ts.beta(),
            z_shift: ts.shifted_partition_function(),
            channels,
        }
    }

    /// The channels.
    fn channel(&self, channel: usize) -> Result<&ChannelTerms, Error> {
        self.channels.get(channel).ok_or_else(|| {
            Error::InvalidInput(format!(
                "TwoParticle: no channel {channel} of {}",
                self.channels.len()
            ))
        })
    }

    /// The number of channels.
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    /// Whether there is no channel.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// The chains of the `channel`, over its six orderings.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel.
    pub fn chains(&self, channel: usize) -> Result<usize, Error> {
        let terms = &self.channel(channel)?.terms;
        Ok(terms.iter().map(Vec::len).sum())
    }

    /// `chi_ijkl(i w_n1, i w_n2, i w_n3)` of the `channel` at the
    /// Matsubara triples.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, `beta = 0`,
    /// an index (including a sum) outside `[-2^52, 2^52]` or a frequency
    /// that overflows.
    pub fn imfreq(
        &self,
        channel: usize,
        triples: &[(i64, i64, i64)],
    ) -> Result<Vec<Complex>, Error> {
        let terms = &self.channel(channel)?.terms;
        let axis = MatsubaraAxis::new(self.beta)?;
        triples
            .iter()
            .map(|&triple| {
                let freq = FourPointFrequencies::new(&axis, triple)?;
                let mut sum = Complex::ZERO;
                for (terms, [p, q, r]) in terms.iter().zip(time_orderings()) {
                    for chain in terms {
                        sum += chain.matrix * integral(chain, self.beta, [p, q, r], &freq);
                    }
                }
                Ok(sum.scale(1.0 / self.z_shift))
            })
            .collect()
    }

    /// `chi_ijkl(t1, t2, t3)` of the `channel` at the time triples, the
    /// times in `[0, beta)` and pairwise distinct.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown channel, a time
    /// outside `[0, beta)` or two equal times.
    pub fn tau(&self, channel: usize, triples: &[(f64, f64, f64)]) -> Result<Vec<Complex>, Error> {
        let terms = &self.channel(channel)?.terms;
        let orderings = time_orderings();
        let mut out = Vec::with_capacity(triples.len());
        for &(t1, t2, t3) in triples {
            let times = [t1, t2, t3];
            if times
                .iter()
                .any(|&t| !t.is_finite() || !(0.0..self.beta).contains(&t))
            {
                return Err(Error::InvalidInput(format!(
                    "TwoParticle::tau: a time is outside [0, {})",
                    self.beta
                )));
            }
            // the operators by decreasing time
            let mut order = [0, 1, 2];
            order.sort_by(|a, b| times[*b].total_cmp(&times[*a]));
            if times[order[0]] == times[order[1]] || times[order[1]] == times[order[2]] {
                return Err(Error::InvalidInput(
                    "TwoParticle::tau: the times must differ".to_owned(),
                ));
            }
            let k = orderings
                .iter()
                .position(|listed| *listed == order)
                .expect("every ordering is listed");
            let [p, q, r] = orderings[k];
            let (tp, tq, tr) = (times[p], times[q], times[r]);
            let mut sum = Complex::ZERO;
            for chain in &terms[k] {
                // the weight of the origin in the exponent: at a low
                // temperature it underflows while the rates, close to the
                // time `beta`, grow it back into a finite factor
                let exponent = chain.log_weight
                    + tp * chain.rates[0]
                    + tq * chain.rates[1]
                    + tr * chain.rates[2];
                sum += chain.matrix.scale(exponent.exp());
            }
            out.push(sum.scale(1.0 / self.z_shift));
        }
        Ok(out)
    }
}

/// The chains of the six orderings of one channel.
#[derive(Clone, Debug, PartialEq)]
struct ChannelTerms {
    /// Per ordering, its chains.
    terms: [Vec<Chain>; 6],
}

/// The six orderings of the three operators at positive times by
/// decreasing time `(p, q, r)`, the fourth operator staying at the time
/// zero.
fn time_orderings() -> [[usize; 3]; 6] {
    let mut found = [[0; 3]; 6];
    for (slot, order) in found.iter_mut().zip(orderings(3)) {
        *slot = [order[0], order[1], order[2]];
    }
    found
}

/// The thermal weight of the origin of the `chain` times the integral
/// of `exp(a1 T1 + a2 T2 + a3 T3)` over `0 < T3 < T2 < T1 < beta`.
///
/// The rates are those of the operators `O_p`, `O_q` and `O_r`: the
/// energy the operator absorbs and the rate of its phase. The sums
/// `a1 + a2` and `a2 + a3` can vanish when the phases cancel. Use
/// the endpoint energies and weights for both divided differences.
fn integral(
    chain: &Chain,
    beta: f64,
    [p, q, r]: [usize; 3],
    freq: &FourPointFrequencies,
) -> Complex {
    let (latest, middle, early) = (chain.rates[0], chain.rates[1], chain.rates[2]);
    let a1 = Complex::new(latest, freq.single[p]);
    let a2 = Complex::new(middle, freq.single[q]);
    let a3 = Complex::new(early, freq.single[r]);
    let a13 = Complex::new(latest + early, freq.pair[q]);
    let a123 = Complex::new(latest + middle + early, freq.total);
    // the weights of the states of the chain: the Boltzmann factor of
    // the origin, then the ones the rates of the operators lead to,
    // `w_s = w_m e^{beta (E_m - E_s)}`
    let weight = |shift: f64| (chain.log_weight + beta * shift).exp();
    let (wm, ws, wt, wu) = (
        weight(0.0),
        weight(latest),
        weight(latest + middle),
        weight(latest + middle + early),
    );
    let over_d = boltzmann_quotient(beta, middle + early, freq.pair[p], ws.max(wu));
    let over_12 = boltzmann_quotient(beta, latest + middle, freq.pair[r], wm.max(wt));

    // Divide successively: a product of four finite rates can overflow.
    -over_d / a123 / a3 - (a13 / a1).scale(ws + wm) / a2 / a123 / a3 - over_12 / a2 / a3
}

/// The operators `c_i`, `c_j`, `c^dag_k` and `c^dag_l` of a channel.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode outside the space or one
/// that is not fermionic.
fn operators(space: &Space, channel: &TwoParticleModes) -> Result<[Expr; 4], Error> {
    let modes = [channel.0, channel.1, channel.2, channel.3];
    check_modes(space, modes, "two_particle")?;
    Ok([
        Expr::new(Complex::ONE, vec![Elem::Annihilate(modes[0])]),
        Expr::new(Complex::ONE, vec![Elem::Annihilate(modes[1])]),
        Expr::new(Complex::ONE, vec![Elem::Create(modes[2])]),
        Expr::new(Complex::ONE, vec![Elem::Create(modes[3])]),
    ])
}

/// The two-particle Green's functions of the channels of `opts` on the
/// thermal state `ts`.
///
/// The chains of a channel are the sequences of four eigenstates
/// `m -> s -> t -> u -> m` joined by its four operators: their number,
/// not the dimension of the space alone, decides whether a channel fits
/// the memory.
///
/// # Errors
/// Returns `Error::InvalidInput` without a channel, for a mode outside
/// the space or one that is not fermionic, the errors of
/// `Diagonalized::connect`, and `Error::CapacityExceeded` when the
/// chains of a channel need more than the budget.
pub fn two_particle(ts: &ThermalState, opts: &TwoParticleOpts) -> Result<TwoParticle, Error> {
    let diag = ts.diagonalized();
    if opts.channels.is_empty() {
        return Err(Error::InvalidInput(
            "two_particle: at least one channel".to_owned(),
        ));
    }
    // the four operators of a channel are odd in the fermionic ladder
    // operators
    let odd = [true; 3];
    let mut channels = Vec::with_capacity(opts.channels.len());
    for channel in &opts.channels {
        let operators = operators(&diag.space, channel)?;
        let linked = Links::of(diag, &operators)?;
        let mut search = ChainSearch::new(ts, &linked, opts.budget);
        let mut terms: [Vec<Chain>; 6] = from_fn(|_| Vec::new());
        for (slot, [p, q, r]) in terms.iter_mut().zip(time_orderings()) {
            *slot = search.chains(&[p, q, r], 3, sign(&[p, q, r], &odd))?;
        }
        channels.push(ChannelTerms { terms });
    }
    Ok(TwoParticle::assemble(ts, channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::mem::size_of;

    use fir::linalg::DenseMat;

    use fir::math::{boltzmann_weights, iomega};

    use crate::hilbert::{Factor, Spin};
    use crate::thermal::MaskedThermalState;

    use crate::models::hubbard_chain;
    use crate::testing::{gauss, ordered_diagonal, thermal};

    /// The pair correlation `<T c_up(t1) c_down(t2) c^dag_up(t3) c^dag_down(0)>` of the Hubbard atom by its closed form: six chains of eigenstates contribute, three from the empty state and three from the singly occupied one.
    ///
    /// The frequency triples stay away from `n1 = n3`, `n2 = n3` and `n2 = -n1 - 1`, where the closed form has removable singularities.
    fn atom_exact(u: f64, mu: f64, beta: f64, triples: &[(i64, i64, i64)]) -> Vec<Complex> {
        // the addition energy and the weights of the empty, the singly
        // and the doubly occupied states
        let p = u - mu;
        let (w0, w1, w2) = (1.0, (beta * mu).exp(), (-beta * (u - 2.0 * mu)).exp());
        let z = w0 + 2.0 * w1 + w2;

        // `int_0^beta exp(x t) dt`
        let phi = |x: Complex| {
            if x == Complex::ZERO {
                Complex::from(beta)
            } else {
                (x.scale(beta).exp() - Complex::ONE) / x
            }
        };
        // `int_{0 < T3 < T2 < T1 < beta} exp(a1 T1 + a2 T2 + a3 T3)`
        let simplex = |a1: Complex, a2: Complex, a3: Complex| -> Complex {
            let d = a2 + a3;
            phi(a1 + d) / (a3 * d) + phi(a1) / (a2 * d) - phi(a1 + a2) / (a2 * a3)
        };

        triples
            .iter()
            .map(|&(n1, n2, n3)| {
                let (o1, o2, o3) = (
                    Complex::new(0.0, iomega(beta, n1)),
                    Complex::new(0.0, iomega(beta, n2)),
                    Complex::new(0.0, iomega(beta, n3)),
                );
                let (m, plus, minus) = (Complex::from(mu), Complex::from(p), Complex::from(-p));
                // the chains of the empty state
                let empty = simplex(m + o1, minus + o2, plus - o3)
                    + simplex(m + o1, -m - o3, m + o2)
                    + simplex(m + o2, minus + o1, plus - o3);
                // the chains of the singly occupied state: the first one
                // turns it into the doubly occupied state and back, the
                // other two start from the empty state
                let single = simplex(minus + o2, plus - o3, minus + o1)
                    + simplex(-m - o3, m + o1, minus + o2)
                    + simplex(-m - o3, m + o2, minus + o1);
                (single.scale(w1) - empty.scale(w0)).scale(1.0 / z)
            })
            .collect()
    }

    /// The Hubbard atom, a chain of three spinless modes and the Hubbard
    /// dimer: their spaces, Hamiltonians and modes.
    fn samples() -> Vec<(Space, Expr, Vec<FactorId>)> {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");

        let space = Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let ids: Vec<FactorId> = space.storage_order().to_vec();
        let number = |mode: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(mode)]);
        let hop = |a: FactorId, b: FactorId, t: f64| {
            Expr::new(Complex::from(t), vec![Elem::Create(a), Elem::Annihilate(b)])
                + Expr::new(Complex::from(t), vec![Elem::Create(b), Elem::Annihilate(a)])
        };
        let hamiltonian = number(ids[0]).scale(Complex::from(0.3))
            + number(ids[1]).scale(Complex::from(-0.2))
            + number(ids[2]).scale(Complex::from(0.5))
            + hop(ids[0], ids[1], 0.7)
            + hop(ids[1], ids[2], -0.4)
            + Expr::new(
                Complex::from(1.9),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            );
        let atom_modes = [atom.mode(0, Spin::Up), atom.mode(0, Spin::Down)];
        let dimer_modes = [
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
            dimer.mode(1, Spin::Down),
        ];
        vec![
            (atom.space, atom.hamiltonian, atom_modes.to_vec()),
            (space, hamiltonian, ids),
            (dimer.space, dimer.hamiltonian, dimer_modes.to_vec()),
        ]
    }

    /// The chains of the six orderings by the plain enumeration: the
    /// matrix of every operator between all the eigenstates, and every
    /// chain of four eigenstates with a non-zero matrix element.
    fn naive(ts: &ThermalState, links: &Links) -> ChannelTerms {
        let diag = ts.diagonalized();
        let mut offsets = vec![0];
        for block in diag.blocks().iter() {
            offsets.push(offsets[offsets.len() - 1] + block.evals.len());
        }
        let size = offsets[offsets.len() - 1];

        // the matrix of every operator between all the eigenstates
        let whole: Vec<DenseMat> = links
            .iter()
            .map(|from| {
                let mut matrix = DenseMat::zeros_shape(size, size);
                for (source, targets) in from.iter().enumerate() {
                    for (target, part) in targets {
                        for a in 0..part.nrows() {
                            for b in 0..part.ncols() {
                                matrix.set(
                                    offsets[*target] + a,
                                    offsets[source] + b,
                                    part.get(a, b),
                                );
                            }
                        }
                    }
                }
                matrix
            })
            .collect();
        let energies: Vec<f64> = diag
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().map(|e| e - diag.emin))
            .collect();

        // the four operators of a channel are odd in the fermionic ladder
        // operators
        let odd = [true; 3];
        let mut terms: [Vec<Chain>; 6] = from_fn(|_| Vec::new());
        for (k, order) in time_orderings().iter().enumerate() {
            let sign = sign(order, &odd);
            let [p, q, r] = *order;
            for m in 0..size {
                for s in 0..size {
                    let first = whole[p].get(m, s);
                    if first == Complex::ZERO {
                        continue;
                    }
                    for t in 0..size {
                        let second = whole[q].get(s, t);
                        if second == Complex::ZERO {
                            continue;
                        }
                        for u in 0..size {
                            let (third, fourth) = (whole[r].get(t, u), whole[3].get(u, m));
                            if third == Complex::ZERO || fourth == Complex::ZERO {
                                continue;
                            }
                            terms[k].push(Chain {
                                matrix: sign * first * second * third * fourth,
                                rates: [
                                    energies[m] - energies[s],
                                    energies[s] - energies[t],
                                    energies[t] - energies[u],
                                ],
                                log_weight: -ts.beta() * energies[m],
                            });
                        }
                    }
                }
            }
        }
        ChannelTerms { terms }
    }

    /// The pair correlation of the Hubbard atom against its closed form.
    #[test]
    fn the_hubbard_atom_is_exact() {
        let (u, mu, beta) = (1.3, 0.5, 7.0);
        let atom = hubbard_chain(1, 0.0, u, mu).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, beta);
        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (2, 0, -1),
            (-2, -1, 0),
            (3, -2, 1),
        ];
        let exact = atom_exact(u, mu, beta, &triples);
        let found = functions.imfreq(0, &triples).expect("imfreq");
        for (found, exact) in found.iter().zip(&exact) {
            assert!(
                (*found - *exact).abs() < 1e-12 * (1.0 + exact.abs()),
                "{found} vs {exact}"
            );
        }
    }

    /// `chi(i w_1, i w_2, i w_3)` is the Fourier integral of
    /// `chi(t1, t2, t3)`: the numerical integration of the imaginary
    /// time over the six orderings agrees, at generic Matsubara indices
    /// and at the ones where two phases cancel.
    #[test]
    fn the_matsubara_function_is_the_fourier_integral() {
        let (t, u, mu, beta) = (0.6, 2.3, 1.1, 5.0);
        let dimer = hubbard_chain(2, t, u, mu).expect("chain");
        let state = thermal(&dimer.hamiltonian, &dimer.space, beta);
        let (up0, down0, up1) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let opts = TwoParticleOpts {
            channels: vec![(up0, down0, up0, down0), (up0, up1, up0, up1)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");

        // the last four indices make two phases cancel
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (1, 0, 1),
            (0, -1, 2),
            (2, 1, 1),
            (1, 1, 1),
        ];
        let (nodes, weights) = gauss(32);
        let count = nodes.len();
        for channel in 0..functions.len() {
            // the times of the six orderings on the unit cube, the latest
            // one `beta u1`, the middle one `beta u1 u2` and the earliest
            // one `beta u1 u2 u3`, with the weight of the rule and the
            // Jacobian `beta^3 u1^2 u2`
            let mut points: Vec<((f64, f64, f64), f64)> =
                Vec::with_capacity(6 * count * count * count);
            for [p, q, r] in time_orderings() {
                for (u1, w1) in nodes.iter().zip(&weights) {
                    for (u2, w2) in nodes.iter().zip(&weights) {
                        for (u3, w3) in nodes.iter().zip(&weights) {
                            let mut t = [0.0; 3];
                            t[p] = beta * u1;
                            t[q] = beta * u1 * u2;
                            t[r] = beta * u1 * u2 * u3;
                            points.push((
                                (t[0], t[1], t[2]),
                                beta.powi(3) * u1 * u1 * u2 * w1 * w2 * w3,
                            ));
                        }
                    }
                }
            }
            let times: Vec<(f64, f64, f64)> = points.iter().map(|(time, _)| *time).collect();
            let values = functions.tau(channel, &times).expect("tau");
            let analytic = functions.imfreq(channel, &triples).expect("imfreq");
            for (analytic, &(n1, n2, n3)) in analytic.iter().zip(&triples) {
                let mut integral = Complex::ZERO;
                for (point, value) in points.iter().zip(&values) {
                    let ((t1, t2, t3), factor) = point;
                    let exponent =
                        iomega(beta, n1) * t1 + iomega(beta, n2) * t2 - iomega(beta, n3) * t3;
                    integral += Complex::new(0.0, exponent).exp().scale(*factor) * *value;
                }
                assert!(
                    (integral - *analytic).abs() < 1e-9 * (1.0 + analytic.abs()),
                    "channel {channel} at ({n1}, {n2}, {n3}): {integral} vs {analytic}"
                );
            }
        }
    }

    /// The chains of a channel are the chains of the plain enumeration,
    /// on the Hubbard atom, on the chain of three modes and on the
    /// Hubbard dimer.
    #[test]
    fn the_chains_agree_with_the_naive_enumeration() {
        for (space, hamiltonian, modes) in samples() {
            let state = thermal(&hamiltonian, &space, 4.0);
            let channel = (modes[0], modes[1], modes[0], modes[1]);
            let operators = operators(&space, &channel).expect("operators");
            let links = Links::of(state.diagonalized(), &operators).expect("links");
            let found = two_particle(
                &state,
                &TwoParticleOpts {
                    channels: vec![channel],
                    budget: DENSE_BUDGET,
                },
            )
            .expect("two-particle");
            let plain = TwoParticle::assemble(&state, vec![naive(&state, &links)]);
            assert_eq!(
                found.chains(0).expect("chains"),
                plain.chains(0).expect("chains")
            );

            let triples = [(0, 1, 2), (-1, 0, 1), (1, 1, 1), (2, -1, 0)];
            for (kept, plain) in found
                .imfreq(0, &triples)
                .expect("imfreq")
                .iter()
                .zip(&plain.imfreq(0, &triples).expect("imfreq"))
            {
                assert!(
                    (*kept - *plain).abs() < 1e-13 * (1.0 + kept.abs()),
                    "{kept} vs {plain}"
                );
            }
            let times = [(0.1, 0.7, 2.9), (2.5, 0.3, 1.1), (3.9, 3.8, 0.2)];
            for (kept, plain) in found
                .tau(0, &times)
                .expect("tau")
                .iter()
                .zip(&plain.tau(0, &times).expect("tau"))
            {
                assert!(
                    (*kept - *plain).abs() < 1e-13 * (1.0 + kept.abs()),
                    "{kept} vs {plain}"
                );
            }
        }
    }

    /// Exchanging the two annihilators with their times changes the sign,
    /// `chi_ijkl(n1, n2, n3) = -chi_jikl(n2, n1, n3)`, and so does
    /// exchanging the two creation operators,
    /// `chi_ijkl(n1, n2, n3) = -chi_ijlk(n1, n2, n4)` with
    /// `n4 = n1 + n2 - n3`.
    #[test]
    fn the_operators_anticommute() {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (a, b, c, d) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(1, Spin::Down),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 4.0);
        let opts = TwoParticleOpts {
            channels: vec![(a, b, c, d), (b, a, c, d), (a, b, d, c)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");

        let triples = [(0, 1, 2), (-1, 3, 0), (2, -1, 1), (1, 1, 0)];
        let annihilators: Vec<(i64, i64, i64)> =
            triples.iter().map(|&(n1, n2, n3)| (n2, n1, n3)).collect();
        let creators: Vec<(i64, i64, i64)> = triples
            .iter()
            .map(|&(n1, n2, n3)| (n1, n2, n1 + n2 - n3))
            .collect();
        let plain = functions.imfreq(0, &triples).expect("imfreq");
        let swapped = functions.imfreq(1, &annihilators).expect("imfreq");
        let moved = functions.imfreq(2, &creators).expect("imfreq");
        for ((plain, swapped), moved) in plain.iter().zip(&swapped).zip(&moved) {
            assert!(
                (*plain + *swapped).abs() < 1e-13 * (1.0 + plain.abs()),
                "{plain} vs {swapped}"
            );
            assert!(
                (*plain + *moved).abs() < 1e-13 * (1.0 + plain.abs()),
                "{plain} vs {moved}"
            );
        }
    }

    /// The search of the candidates stops at the budget instead of
    /// collecting every chain first: with a budget of ten candidates the
    /// error reports the eleventh, not the many the channel holds.
    #[test]
    fn the_search_of_the_candidates_stops_at_the_budget() {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (a, b, c, d) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(1, Spin::Down),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 4.0);
        let channels = vec![(a, b, c, d)];
        let full = two_particle(
            &state,
            &TwoParticleOpts {
                channels: channels.clone(),
                ..TwoParticleOpts::default()
            },
        )
        .expect("two-particle");
        assert!(full.chains(0).expect("chains") > 10);

        let budget = 10 * size_of::<Chain>();
        let found = two_particle(&state, &TwoParticleOpts { channels, budget });
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 11 * size_of::<Chain>() && limit == budget
            ),
            "{found:?}"
        );
    }

    /// `chi(i w_1, i w_2, i w_3)` of the truncated dimer is the Fourier
    /// integral of its `chi(t1, t2, t3)`: the numerical integration over
    /// the six orderings agrees, and the truncation changed the function.
    #[test]
    fn the_matsubara_function_of_a_truncated_state() {
        let beta = 5.0;
        let (_, _, state, cut, channels) = truncated();
        let opts = TwoParticleOpts {
            channels,
            ..TwoParticleOpts::default()
        };
        let full = two_particle(&state, &opts).expect("full");
        let masked = two_particle(&cut.state, &opts).expect("masked");
        let triples = [
            (0, 1, 2),
            (-1, 2, 1),
            (1, -1, 0),
            (1, 0, 1),
            (0, -1, 2),
            (2, 1, 1),
            (1, 1, 1),
        ];
        let (nodes, weights) = gauss(32);
        let count = nodes.len();
        for channel in 0..opts.channels.len() {
            // the times of the six orderings on the unit cube, with the
            // weight of the rule and the Jacobian `beta^3 u1^2 u2`
            let mut points: Vec<((f64, f64, f64), f64)> =
                Vec::with_capacity(6 * count * count * count);
            for [p, q, r] in time_orderings() {
                for (u1, w1) in nodes.iter().zip(&weights) {
                    for (u2, w2) in nodes.iter().zip(&weights) {
                        for (u3, w3) in nodes.iter().zip(&weights) {
                            let mut t = [0.0; 3];
                            t[p] = beta * u1;
                            t[q] = beta * u1 * u2;
                            t[r] = beta * u1 * u2 * u3;
                            points.push((
                                (t[0], t[1], t[2]),
                                beta.powi(3) * u1 * u1 * u2 * w1 * w2 * w3,
                            ));
                        }
                    }
                }
            }
            let times: Vec<(f64, f64, f64)> = points.iter().map(|(time, _)| *time).collect();
            let values = masked.tau(channel, &times).expect("tau");
            let analytic = masked.imfreq(channel, &triples).expect("imfreq");
            let whole = full.imfreq(channel, &triples).expect("imfreq");
            for ((analytic, &whole), &(n1, n2, n3)) in analytic.iter().zip(&whole).zip(&triples) {
                let mut integral = Complex::ZERO;
                for (point, value) in points.iter().zip(&values) {
                    let ((t1, t2, t3), factor) = point;
                    let exponent =
                        iomega(beta, n1) * t1 + iomega(beta, n2) * t2 - iomega(beta, n3) * t3;
                    integral += Complex::new(0.0, exponent).exp().scale(*factor) * *value;
                }
                assert!(
                    (integral - *analytic).abs() < 1e-9 * (1.0 + analytic.abs()),
                    "channel {channel} at ({n1}, {n2}, {n3}): {integral} vs {analytic}"
                );
                // the masked chains carried weight
                assert!((whole - *analytic).abs() > 1e-6);
            }
        }
    }

    /// No channel, a mode outside the space, a mode that is not
    /// fermionic, an unknown channel and a time outside `[0, beta)` or
    /// equal to another one are refused.
    #[test]
    fn invalid_requests_are_refused() {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, 4.0);
        assert!(matches!(
            two_particle(&state, &TwoParticleOpts::default()),
            Err(Error::InvalidInput(_))
        ));

        let outside = TwoParticleOpts {
            channels: vec![(up, down, FactorId::new(7), up)],
            ..TwoParticleOpts::default()
        };
        assert!(matches!(
            two_particle(&state, &outside),
            Err(Error::InvalidInput(_))
        ));

        // a bosonic mode is not a fermionic one
        let mixed = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Boson {
                site: 1,
                orbital: 0,
                n_max: 2,
            },
        ])
        .expect("Space::new");
        let (fermion, boson) = (mixed.storage_order()[0], mixed.storage_order()[1]);
        assert!(matches!(
            operators(&mixed, &(fermion, fermion, boson, fermion)),
            Err(Error::InvalidInput(_))
        ));

        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            ..TwoParticleOpts::default()
        };
        let functions = two_particle(&state, &opts).expect("two-particle");
        assert!(matches!(
            functions.imfreq(1, &[(0, 0, 0)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(1, &[(0.1, 0.2, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(-0.1, 0.2, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(0.1, 0.2, 4.0)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            functions.tau(0, &[(0.5, 0.5, 0.3)]),
            Err(Error::InvalidInput(_))
        ));
        assert!(functions.tau(0, &[(0.0, 0.2, 3.9)]).is_ok());
    }

    /// The candidates of a channel need more than the budget.
    #[test]
    fn a_small_budget_is_exceeded() {
        let atom = hubbard_chain(1, 0.0, 1.3, 0.5).expect("chain");
        let (up, down) = (atom.mode(0, Spin::Up), atom.mode(0, Spin::Down));
        let state = thermal(&atom.hamiltonian, &atom.space, 4.0);
        let opts = TwoParticleOpts {
            channels: vec![(up, down, up, down)],
            budget: 1,
        };
        assert!(matches!(
            two_particle(&state, &opts),
            Err(Error::CapacityExceeded { limit: 1, .. })
        ));
    }

    /// The dimer at `beta = 5` with the channels `(up0, down0, up0,
    /// down0)` and `(up0, up1, up0, up1)`, whole and truncated at
    /// `0.05`: the space, the Hamiltonian, the two states and the
    /// channels.
    fn truncated() -> (
        Space,
        Expr,
        ThermalState,
        MaskedThermalState,
        Vec<TwoParticleModes>,
    ) {
        let dimer = hubbard_chain(2, 0.6, 2.3, 1.1).expect("chain");
        let (up0, down0, up1) = (
            dimer.mode(0, Spin::Up),
            dimer.mode(0, Spin::Down),
            dimer.mode(1, Spin::Up),
        );
        let state = thermal(&dimer.hamiltonian, &dimer.space, 5.0);
        let cut = state.clone().truncate(0.05).expect("truncate");
        let channels = vec![(up0, down0, up0, down0), (up0, up1, up0, up1)];
        (dimer.space, dimer.hamiltonian, state, cut, channels)
    }

    /// A masked state is no origin of the chains: on the truncated dimer
    /// the pair correlation of times in decreasing order is the dense
    /// trace over the unmasked states alone, its distance to the
    /// untruncated one stays below `omitted` times the largest diagonal
    /// element of the time-ordered product on a masked state, and a
    /// cutoff of zero changes nothing.
    #[test]
    fn a_masked_state_is_no_origin_of_the_chains_of_the_pair_correlation() {
        let (beta, cutoff) = (5.0, 0.05);
        let (space, h, state, cut, channels) = truncated();
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let opts = TwoParticleOpts {
            channels: channels.clone(),
            ..TwoParticleOpts::default()
        };
        let full = two_particle(&state, &opts).expect("full");
        let masked = two_particle(&cut.state, &opts).expect("masked");
        let same = two_particle(&plain, &opts).expect("plain");

        // the dense weights decide which eigenstates the cutoff masks
        let [first, _, _, _] = operators(&space, &channels[0]).expect("operators");
        let (evals, _) = ordered_diagonal(&space, &h, &[], &[], &first);
        let weights = boltzmann_weights(&evals, beta);
        let hidden: Vec<usize> = (0..evals.len()).filter(|&i| weights[i] < cutoff).collect();
        assert!(!hidden.is_empty() && hidden.len() < evals.len());
        // the times in decreasing order
        let triples: Vec<(f64, f64, f64)> = [
            [0.9, 0.5, 0.2],
            [0.6, 0.55, 0.05],
            [0.3, 0.2, 0.1],
            [0.95, 0.9, 0.85],
        ]
        .iter()
        .map(|&[a, b, c]| (beta * a, beta * b, beta * c))
        .collect();
        let ns = [(-2, 0, 1), (1, 1, 1), (3, -1, 0)];
        for (channel, ops) in channels.iter().enumerate() {
            assert!(
                masked.chains(channel).expect("chains") < full.chains(channel).expect("chains")
            );
            let whole = full.tau(channel, &triples).expect("tau");
            assert_eq!(whole, same.tau(channel, &triples).expect("tau"));
            assert_eq!(
                full.imfreq(channel, &ns).expect("imfreq"),
                same.imfreq(channel, &ns).expect("imfreq")
            );
            let found = masked.tau(channel, &triples).expect("tau");
            let [ci, cj, cdk, cdl] = operators(&space, ops).expect("operators");
            for (k, &(t1, t2, t3)) in triples.iter().enumerate() {
                let (_, diag) =
                    ordered_diagonal(&space, &h, &[&ci, &cj, &cdk], &[t1, t2, t3], &cdl);
                let dense: Complex = (0..evals.len())
                    .filter(|&i| !hidden.contains(&i))
                    .map(|i| diag[i].scale(weights[i]))
                    .fold(Complex::ZERO, |sum, z| sum + z);
                assert!(
                    (found[k] - dense).abs() < 1e-11 * (1.0 + dense.abs()),
                    "channel {channel} at ({t1}, {t2}, {t3}): {} vs {dense}",
                    found[k]
                );
                let bound = cut.omitted * hidden.iter().map(|&i| diag[i].abs()).fold(0.0, f64::max);
                assert!(
                    (whole[k] - found[k]).abs() <= bound * (1.0 + 1e-12),
                    "channel {channel} at ({t1}, {t2}, {t3}): {} vs {bound}",
                    (whole[k] - found[k]).abs()
                );
            }
        }
    }
}
