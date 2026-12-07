//
// Project : RustED (风荷)
// File    : src/correlation/three_point.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the three-point susceptibilities in Lehmann
//           representation
//

use std::mem::size_of;

use crate::basis::{Factor, FactorId};
use crate::complex::Complex;
use crate::correlation::multi_time::{Chain, Links};
use crate::error::Error;
use crate::ops::{Elem, Expr};
use crate::spectrum::ThermalState;

use crate::capacity::DENSE_BUDGET;

use crate::capacity::ensure;
use crate::correlation::multi_time::{chains, links};
use crate::greens::iomega;

/// Below it the triangle integral is evaluated by its series: the
/// largest of `|a beta|`, `|c beta|` and `|(a + c) beta|`.
const SERIES_LIMIT: f64 = 0.25;

/// The total order of the series of the triangle integral.
const SERIES_ORDER: usize = 14;

/// A channel of the three-point susceptibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreePointChannel {
    /// Particle-particle: `c^dag_1` and `c^dag_3` at the times, `c_2`
    /// just after the time zero and `c_4` at it.
    Pp,

    /// Particle-hole: `c^dag_1` and `c_2` at the times, `c^dag_3` just
    /// after the time zero and `c_4` at it.
    Ph,

    /// Crossed particle-hole: `c^dag_1` and `c_4` at the times, `c^dag_3`
    /// just after the time zero and `c_2` at it.
    CrossedPh,
}

/// The settings of a three-point susceptibility.
#[derive(Clone, Debug)]
pub struct ThreePointOpts {
    /// The modes of `c^dag_1`, `c_2`, `c^dag_3` and `c_4`, in the order
    /// of the definition of `ThreePoint`.
    pub modes: (FactorId, FactorId, FactorId, FactorId),

    /// Maximal memory of the chains of one region, in bytes.
    pub budget: usize,
}

impl ThreePointOpts {
    /// The settings of the susceptibility of the `modes`, with the
    /// default budget `DENSE_BUDGET`.
    pub fn new(modes: (FactorId, FactorId, FactorId, FactorId)) -> ThreePointOpts {
        ThreePointOpts {
            modes,
            budget: DENSE_BUDGET,
        }
    }
}

/// One region of the square of the two times: `tau_1 > tau_2`, or the
/// other way.
#[derive(Clone, Debug)]
struct Region {
    /// The chains of the operators by decreasing time, with the sign of
    /// the region.
    chains: Vec<Chain>,

    /// Whether the operator at `tau_1` is the latest one; the one at
    /// `tau_2` is it otherwise.
    latest_is_first: bool,
}

/// A three-point susceptibility on a thermal state:
/// `chi(i w_1, i w_2) = int_0^beta dtau_1 dtau_2 e^{-i w_1 tau_1}
/// e^{s i w_2 tau_2} (1/Z) <T c^dag_1(tau_1) O_2 O_3 O_4>`, with the
/// sign `s = -1` in the particle-particle channel and `s = +1` in the
/// other two, `O_2` at `tau_2`, `O_3` just after the time zero and
/// `O_4` at it, the four operators being those of the channel. The
/// frequencies are the fermionic ones, `w_n = (2 n + 1) pi / beta`.
#[derive(Clone, Debug)]
pub struct ThreePoint {
    /// The inverse temperature.
    beta: f64,

    /// The shifted partition function.
    z_shift: f64,

    /// The sign `s` of the phase of the second time.
    sign: f64,

    /// The two regions of the square of the times.
    regions: [Region; 2],
}

impl ThreePoint {
    /// The number of chains, over the two regions.
    pub fn len(&self) -> usize {
        self.regions.iter().map(|region| region.chains.len()).sum()
    }

    /// Whether there is no chain.
    pub fn is_empty(&self) -> bool {
        self.regions.iter().all(|region| region.chains.is_empty())
    }

    /// `chi(i w_n1, i w_n2)` at the Matsubara pairs `ns`, with
    /// `w_n = (2 n + 1) pi / beta`.
    pub fn imfreq(&self, ns: &[(i64, i64)]) -> Vec<Complex> {
        ns.iter()
            .map(|&(n1, n2)| {
                // The phases of the times: `-i w_1` for `tau_1` and
                // `s i w_2` for `tau_2`.
                let first = Complex::new(0.0, -iomega(self.beta, n1));
                let second = Complex::new(0.0, self.sign * iomega(self.beta, n2));
                let mut sum = Complex::ZERO;
                for region in &self.regions {
                    let (latest, earlier) = if region.latest_is_first {
                        (first, second)
                    } else {
                        (second, first)
                    };
                    for chain in &region.chains {
                        let a = Complex::from(chain.rates[0]) + latest;
                        let c = Complex::from(chain.rates[1]) + earlier;
                        let weight = chain.matrix.scale(chain.weight);
                        sum += weight * triangle(self.beta, a, c);
                    }
                }
                sum.scale(1.0 / self.z_shift)
            })
            .collect()
    }
}

/// `exp(z) - 1`, without the loss of the subtraction near the origin.
fn exp_m1(z: Complex) -> Complex {
    let (sin, cos) = (0.5 * z.im).sin_cos();
    // `exp(re) cos(im) - 1` is `(exp(re) - 1) cos(im) - (1 - cos(im))`, with
    // `cos(im)` and `1 - cos(im)` free of their cancellation
    Complex::new(
        z.re.exp_m1() * (2.0 * cos * cos - 1.0) - 2.0 * sin * sin,
        z.re.exp() * z.im.sin(),
    )
}

/// `(exp(z) - 1) / z`, `1` at the origin.
fn exprel(z: Complex) -> Complex {
    if z == Complex::ZERO {
        Complex::ONE
    } else {
        exp_m1(z) / z
    }
}

/// The triangle integral over `beta^2` by its series:
/// `sum_{m, n} x^m y^n / ((m + n + 2) (n + 1) m! n!)`.
fn series(x: Complex, y: Complex) -> Complex {
    let mut sum = Complex::ZERO;
    let mut power_x = Complex::ONE;
    for m in 0..=SERIES_ORDER {
        let mut power_y = Complex::ONE;
        for n in 0..=SERIES_ORDER - m {
            sum += power_x * power_y / Complex::from(((m + n + 2) * (n + 1)) as f64);
            power_y = power_y * y / Complex::from((n + 1) as f64);
        }
        power_x = power_x * x / Complex::from((m + 1) as f64);
    }
    sum
}

/// `int_0^beta dT int_0^T dt exp(a T + c t)`.
///
/// The closed form is a difference divided by one of `c`, `a` and
/// `a + c`. Its three equivalent forms differ by that denominator and
/// the one with the largest is evaluated: the vanishing of any of the
/// three, on a degenerate pair of levels with matching frequencies,
/// needs no special case. Close to the origin, where all three are
/// small, the series is summed.
fn triangle(beta: f64, a: Complex, c: Complex) -> Complex {
    let x = a.scale(beta);
    let y = c.scale(beta);
    let p = x + y;
    let (dx, dy, dp) = (x.abs(), y.abs(), p.abs());
    if dx.max(dy).max(dp) < SERIES_LIMIT {
        return series(x, y).scale(beta * beta);
    }
    let (e_x, g_x, g_y, g_p) = (x.exp(), exprel(x), exprel(y), exprel(p));
    let scaled = if dp >= dx && dp >= dy {
        (e_x * g_y - g_x) / p
    } else if dx >= dy {
        (e_x * g_y - g_p) / x
    } else {
        (g_p - g_x) / y
    };
    scaled.scale(beta * beta)
}

/// The operators `c^dag_1` at `tau_1`, the one at `tau_2`, the one
/// just after the time zero and the one at it; the sign `s` of the
/// phase of `tau_2`; and the sign of the time ordering of the region
/// `tau_1 > tau_2`.
fn definition(
    channel: ThreePointChannel,
    modes: (FactorId, FactorId, FactorId, FactorId),
) -> ([Expr; 4], f64, f64) {
    let (one, two, three, four) = modes;
    let create = |id: FactorId| Expr::new(Complex::ONE, vec![Elem::Create(id)]);
    let annihilate = |id: FactorId| Expr::new(Complex::ONE, vec![Elem::Annihilate(id)]);
    match channel {
        ThreePointChannel::Pp => (
            [
                create(one),
                create(three),
                annihilate(two),
                annihilate(four),
            ],
            -1.0,
            -1.0,
        ),
        ThreePointChannel::Ph => (
            [
                create(one),
                annihilate(two),
                create(three),
                annihilate(four),
            ],
            1.0,
            1.0,
        ),
        ThreePointChannel::CrossedPh => (
            [
                create(one),
                annihilate(four),
                create(three),
                annihilate(two),
            ],
            1.0,
            -1.0,
        ),
    }
}

/// The three-point susceptibility of the `channel` on the thermal
/// state `ts`.
///
/// The square of the two times is cut into its two triangles, `tau_1 >
/// tau_2` and `tau_2 > tau_1`. In a triangle the operators by
/// decreasing time give the chains of eigenstates, and the double
/// integral of a chain is the triangle integral of the rates of its
/// two slots.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode outside the space or one
/// that is not fermionic, the errors of `Diagonalized::connect`, and
/// `Error::CapacityExceeded` when the chains of a region need more
/// than the budget.
pub fn three_point(
    ts: &ThermalState,
    channel: ThreePointChannel,
    opts: &ThreePointOpts,
) -> Result<ThreePoint, Error> {
    let diag = ts.diagonalized();
    let (one, two, three, four) = opts.modes;
    for id in [one, two, three, four] {
        if !diag.space.original_order().contains(&id) {
            return Err(Error::InvalidInput(format!("three_point: no mode {id:?}")));
        }
        if !matches!(*diag.space.factor(id), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "three_point: the mode {id:?} is not fermionic"
            )));
        }
    }
    let (operators, sign, ordering) = definition(channel, opts.modes);
    let linked: Links = links(diag, &operators)?;
    let region = |positions: &[usize], sign: f64, latest_is_first: bool| -> Result<Region, Error> {
        let found = chains(ts, &linked, positions, 3, Complex::from(sign));
        let requested = found.len() * size_of::<Chain>();
        ensure(requested, opts.budget)?;
        Ok(Region {
            chains: found,
            latest_is_first,
        })
    };
    let regions = [
        region(&[0, 1, 2], ordering, true)?,
        region(&[1, 0, 2], -ordering, false)?,
    ];
    Ok(ThreePoint {
        beta: ts.beta(),
        z_shift: ts.shifted_partition_function(),
        sign,
        regions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::basis::{BlockBasis, Sector, Space, Spin};
    use crate::correlation::{MultiTime, MultiTimeOpts};
    use crate::spectrum::DiagOpts;

    use crate::spectrum::diagonalize;
    use crate::testing::{hubbard, thermal};

    /// The Hubbard atom `U n_up n_down - mu (n_up + n_down)`, the mode
    /// 0 being up and the mode 1 down: its thermal state on the whole
    /// space as one block.
    fn atom(u: f64, mu: f64, beta: f64) -> ThermalState {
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
        let number = |mode: usize| Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(mode))]);
        let pair = Expr::new(
            Complex::new(u, 0.0),
            vec![
                Elem::Number(FactorId::new(0)),
                Elem::Number(FactorId::new(1)),
            ],
        );
        let h =
            pair - number(0).scale(Complex::new(mu, 0.0)) - number(1).scale(Complex::new(mu, 0.0));
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[]).expect("the whole space"),
        )];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        ThermalState::new(diag, beta).expect("thermal state")
    }

    /// The modes of the atom with the operators
    /// `(c^dag_up, c_up, c^dag_down, c_down)`.
    const ATOM: (FactorId, FactorId, FactorId, FactorId) = (
        FactorId::new(0),
        FactorId::new(0),
        FactorId::new(1),
        FactorId::new(1),
    );

    /// The Matsubara pairs `-2..=2` of both indices.
    fn pairs() -> Vec<(i64, i64)> {
        let mut found = Vec::new();
        for n1 in -2..=2 {
            for n2 in -2..=2 {
                found.push((n1, n2));
            }
        }
        found
    }

    /// `int_0^beta dT int_0^T dt exp(a T + c t)` by its raw closed form,
    /// `beta / c` standing for its first term when `a + c` vanishes.
    fn raw_triangle(beta: f64, a: Complex, c: Complex) -> Complex {
        let first = if a + c == Complex::ZERO {
            Complex::from(beta) / c
        } else {
            ((a + c).scale(beta).exp() - Complex::ONE) / (c * (a + c))
        };
        first - (a.scale(beta).exp() - Complex::ONE) / (c * a)
    }

    /// The closed form of the atom with the operators
    /// `(c^dag_up, c_up, c^dag_down, c_down)`.
    fn closed(channel: ThreePointChannel, u: f64, mu: f64, beta: f64, w1: f64, w2: f64) -> Complex {
        let ed = u - 2.0 * mu;
        let p = mu + ed;
        let z = 2.0 * (beta * mu).exp() + 1.0 + (-beta * ed).exp();
        let i1 = Complex::new(0.0, w1);
        let i2 = Complex::new(0.0, w2);
        let (k, m) = (Complex::from(p), Complex::from(mu));
        match channel {
            ThreePointChannel::Pp => {
                (-beta * ed).exp()
                    * (raw_triangle(beta, k - i1, -m - i2) + raw_triangle(beta, k - i2, -m - i1))
                    / Complex::from(z)
            }
            ThreePointChannel::Ph => {
                ((-beta * ed).exp() * raw_triangle(beta, k - i1, -k + i2)
                    - (beta * mu).exp() * raw_triangle(beta, -k + i2, k - i1))
                    / Complex::from(z)
            }
            ThreePointChannel::CrossedPh => {
                -(beta * mu).exp()
                    * (raw_triangle(beta, -m - i1, m + i2) + raw_triangle(beta, -k + i2, k - i1))
                    / Complex::from(z)
            }
        }
    }

    /// The nodes and the weights of the Gauss-Legendre rule of `n`
    /// points on `(0, 1)`.
    fn rule(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut nodes = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for k in 1..=n.div_ceil(2) {
            // The value and the slope, in `u = 2 x - 1`, of the
            // Legendre polynomial of degree `n`.
            let legendre = |x: f64| {
                let u = 2.0 * x - 1.0;
                let mut previous = 1.0;
                let mut current = u;
                for degree in 2..=n {
                    let next = ((2.0 * degree as f64 - 1.0) * u * current
                        - (degree as f64 - 1.0) * previous)
                        / degree as f64;
                    previous = current;
                    current = next;
                }
                (current, n as f64 * (u * current - previous) / (u * u - 1.0))
            };
            // Newton's method from the initial estimate of the `k`-th root
            let mut x = ((PI * (4.0 * k as f64 - 1.0) / (4.0 * n as f64 + 2.0)).cos() + 1.0) * 0.5;
            loop {
                let (value, slope) = legendre(x);
                let step = value / (2.0 * slope);
                x -= step;
                if step.abs() < 1e-16 {
                    break;
                }
            }
            let (_, slope) = legendre(x);
            let weight = 1.0 / ((1.0 - (2.0 * x - 1.0).powi(2)) * slope * slope);
            nodes.push(x);
            weights.push(weight);
            if k <= n / 2 {
                nodes.push(1.0 - x);
                weights.push(weight);
            }
        }
        (nodes, weights)
    }

    /// The functions of the atom are their closed forms. The indices
    /// `-2..=2` cover the lines `n_1 = n_2` and `n_1 + n_2 + 1 = 0`,
    /// where the denominators `a + c` of the triangle integrals vanish.
    #[test]
    fn the_hubbard_atom_has_its_closed_forms() {
        for (u, mu, beta) in [(1.3, 0.5, 7.0), (2.3, 0.7, 6.5)] {
            let state = atom(u, mu, beta);
            for channel in [
                ThreePointChannel::Pp,
                ThreePointChannel::Ph,
                ThreePointChannel::CrossedPh,
            ] {
                let found = three_point(&state, channel, &ThreePointOpts::new(ATOM))
                    .expect("three point")
                    .imfreq(&pairs());
                let mut worst = 0.0_f64;
                for (&(n1, n2), &value) in pairs().iter().zip(&found) {
                    let expected = closed(channel, u, mu, beta, iomega(beta, n1), iomega(beta, n2));
                    worst = worst.max((value - expected).abs());
                }
                assert!(worst < 1e-12, "{channel:?}, U {u}: {worst:e}");
            }
        }
    }

    /// The triangle integral is the quadrature of its integrand, on
    /// generic, resonant, small, large and vanishing arguments.
    #[test]
    fn the_triangle_integral_agrees_with_the_quadrature() {
        let beta = 5.0;
        let (nodes, weights) = rule(48);
        let zero = Complex::new(0.0, 0.0);
        for (a, c) in [
            (Complex::new(0.3, -1.2), Complex::new(-0.7, 0.9)),
            // `a + c` vanishes
            (Complex::new(0.8, 2.0), Complex::new(-0.8, -2.0)),
            // the series
            (Complex::new(0.01, 0.02), Complex::new(-0.03, 0.01)),
            // large
            (Complex::new(-6.0, 2.0), Complex::new(6.0, -2.01)),
            // only `a` nearly vanishes
            (Complex::new(1e-9, 0.5), Complex::new(0.7, -0.3)),
            (zero, zero),
            (Complex::new(1e-9, 0.0), Complex::new(-1e-9, 0.0)),
        ] {
            let mut expected = Complex::ZERO;
            for (&outer, &w_outer) in nodes.iter().zip(&weights) {
                let big = beta * outer;
                for (&inner, &w_inner) in nodes.iter().zip(&weights) {
                    let exponent = a * Complex::from(big) + c * Complex::from(big * inner);
                    expected += exponent.exp().scale(w_outer * w_inner * beta * big);
                }
            }
            let found = triangle(beta, a, c);
            let error = (found - expected).abs() / expected.abs().max(1e-300);
            assert!(error < 1e-13, "({a:?}, {c:?}): {found:?} vs {expected:?}");
        }
    }

    /// The Matsubara function is the Fourier integral of the function
    /// of the two times, over the two triangles.
    #[test]
    fn the_matsubara_function_is_the_fourier_integral() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let (nodes, weights) = rule(32);
        // Per pair of nodes, the points of the two triangles and the
        // element of area `dT dt`.
        let mut areas = Vec::new();
        for (&outer, &w_outer) in nodes.iter().zip(&weights) {
            let big = beta * outer;
            for (&inner, &w_inner) in nodes.iter().zip(&weights) {
                let small = big * inner;
                areas.push(([big, small], [small, big], w_outer * w_inner * beta * big));
            }
        }
        for channel in [
            ThreePointChannel::Pp,
            ThreePointChannel::Ph,
            ThreePointChannel::CrossedPh,
        ] {
            let found =
                three_point(&state, channel, &ThreePointOpts::new(ATOM)).expect("three point");
            let (operators, sign, ordering) = definition(channel, ATOM);
            let function =
                MultiTime::new(&state, &operators, &MultiTimeOpts::default()).expect("multi");
            // The values at the points of the two triangles, the third
            // operator sitting just after the time zero.
            let points: Vec<[f64; 3]> = areas
                .iter()
                .flat_map(|(first, second, _)| {
                    [[first[0], first[1], 0.0], [second[0], second[1], 0.0]]
                })
                .collect();
            let borrowed: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();
            let values = function.tau(&borrowed).expect("tau");
            for n1 in [-2, 0, 1, 2] {
                for n2 in [-2, 0, 1, 2] {
                    let first = Complex::new(0.0, -iomega(beta, n1));
                    let second = Complex::new(0.0, sign * iomega(beta, n2));
                    let phase = |tau1: f64, tau2: f64| {
                        (first * Complex::from(tau1) + second * Complex::from(tau2)).exp()
                    };
                    let mut expected = Complex::ZERO;
                    for ((first_point, second_point, area), pair) in
                        areas.iter().zip(values.as_chunks::<2>().0)
                    {
                        let integrand = phase(first_point[0], first_point[1]) * pair[0]
                            + phase(second_point[0], second_point[1]) * pair[1];
                        expected += integrand.scale(*area);
                    }
                    // The chains carry the sign of the time ordering relative to the
                    // written order of the definition, the function of the several
                    // times the sign relative to the order of its own operators: the
                    // two orders differ by a permutation of the first two operators.
                    let expected = expected.scale(ordering);
                    let value = found.imfreq(&[(n1, n2)])[0];
                    assert!(
                        (value - expected).abs() < 1e-10,
                        "{channel:?}, ({n1}, {n2}): {value:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    /// Swapping the two creation operators flips the sign of the
    /// particle-particle function together with its frequencies, and
    /// the crossed particle-hole channel is the negative of the
    /// particle-hole one.
    #[test]
    fn the_channels_are_related() {
        let state = atom(1.3, 0.5, 7.0);
        let swapped: Vec<(i64, i64)> = pairs().iter().map(|&(n1, n2)| (n2, n1)).collect();
        let particle = (
            three_point(&state, ThreePointChannel::Pp, &ThreePointOpts::new(ATOM))
                .expect("three point")
                .imfreq(&pairs()),
            three_point(
                &state,
                ThreePointChannel::Pp,
                &ThreePointOpts::new((
                    FactorId::new(1),
                    FactorId::new(0),
                    FactorId::new(0),
                    FactorId::new(1),
                )),
            )
            .expect("three point")
            .imfreq(&swapped),
        );
        for (index, (x, y)) in particle.0.iter().zip(&particle.1).enumerate() {
            assert!(
                (*x + *y).abs() < 1e-13,
                "the pair {index:?}: {x:?} vs {y:?}"
            );
        }
        let hole = (
            three_point(&state, ThreePointChannel::Ph, &ThreePointOpts::new(ATOM))
                .expect("three point")
                .imfreq(&pairs()),
            three_point(
                &state,
                ThreePointChannel::CrossedPh,
                &ThreePointOpts::new((
                    FactorId::new(0),
                    FactorId::new(1),
                    FactorId::new(1),
                    FactorId::new(0),
                )),
            )
            .expect("three point")
            .imfreq(&pairs()),
        );
        for (index, (x, y)) in hole.0.iter().zip(&hole.1).enumerate() {
            assert!(
                (*x + *y).abs() < 1e-13,
                "the pair {index:?}: {x:?} vs {y:?}"
            );
        }
    }

    /// A mode outside the space, a boson and a budget too small are
    /// rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let beta = 7.0;
        let state = atom(1.3, 0.5, beta);
        let outside = (
            FactorId::new(0),
            FactorId::new(0),
            FactorId::new(1),
            FactorId::new(7),
        );
        let found = three_point(&state, ThreePointChannel::Pp, &ThreePointOpts::new(outside));
        assert!(matches!(found, Err(Error::InvalidInput(_))));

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
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 1,
            },
        ])
        .expect("Space::new");
        let h = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(2))]);
        let blocks = [
            BlockBasis::Fock(Sector::fermion_parity(&space, true).expect("even")),
            BlockBasis::Fock(Sector::fermion_parity(&space, false).expect("odd")),
        ];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, beta).expect("thermal state");
        let boson = (
            FactorId::new(0),
            FactorId::new(0),
            FactorId::new(1),
            FactorId::new(2),
        );
        let found = three_point(&state, ThreePointChannel::Pp, &ThreePointOpts::new(boson));
        assert!(matches!(found, Err(Error::InvalidInput(_))));

        let state = atom(1.3, 0.5, beta);
        let opts = ThreePointOpts {
            modes: ATOM,
            budget: 1,
        };
        let found = three_point(&state, ThreePointChannel::Ph, &opts);
        assert!(
            matches!(found, Err(Error::CapacityExceeded { requested, limit }) if requested > limit),
            "{found:?}"
        );
    }

    /// On a truncated dimer the three-point function is the Fourier
    /// integral of the function of the two times built on the same
    /// truncated state, the truncation changes it, and a cutoff of zero
    /// changes nothing.
    #[test]
    fn the_matsubara_function_of_a_truncated_state() {
        let (beta, cutoff) = (5.0, 0.05);
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let cut = state.clone().truncate(cutoff).expect("truncate");
        let plain = state.clone().truncate(0.0).expect("zero").state;
        let (nodes, weights) = rule(32);
        // Per pair of nodes, the points of the two triangles and the
        // element of area `dT dt`.
        let mut areas = Vec::new();
        for (&outer, &w_outer) in nodes.iter().zip(&weights) {
            let big = beta * outer;
            for (&inner, &w_inner) in nodes.iter().zip(&weights) {
                let small = big * inner;
                areas.push(([big, small], [small, big], w_outer * w_inner * beta * big));
            }
        }
        for channel in [
            ThreePointChannel::Pp,
            ThreePointChannel::Ph,
            ThreePointChannel::CrossedPh,
        ] {
            let found =
                three_point(&cut.state, channel, &ThreePointOpts::new(ATOM)).expect("three point");
            let (operators, sign, ordering) = definition(channel, ATOM);
            let function =
                MultiTime::new(&cut.state, &operators, &MultiTimeOpts::default()).expect("multi");
            // The values at the points of the two triangles, the third
            // operator sitting just after the time zero.
            let points: Vec<[f64; 3]> = areas
                .iter()
                .flat_map(|(first, second, _)| {
                    [[first[0], first[1], 0.0], [second[0], second[1], 0.0]]
                })
                .collect();
            let borrowed: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();
            let values = function.tau(&borrowed).expect("tau");
            for n1 in [-2, 0, 1, 2] {
                for n2 in [-2, 0, 1, 2] {
                    let first = Complex::new(0.0, -iomega(beta, n1));
                    let second = Complex::new(0.0, sign * iomega(beta, n2));
                    let phase = |tau1: f64, tau2: f64| {
                        (first * Complex::from(tau1) + second * Complex::from(tau2)).exp()
                    };
                    let mut expected = Complex::ZERO;
                    for ((first_point, second_point, area), pair) in
                        areas.iter().zip(values.as_chunks::<2>().0)
                    {
                        let integrand = phase(first_point[0], first_point[1]) * pair[0]
                            + phase(second_point[0], second_point[1]) * pair[1];
                        expected += integrand.scale(*area);
                    }
                    expected = expected.scale(ordering);
                    let value = found.imfreq(&[(n1, n2)])[0];
                    assert!(
                        (value - expected).abs() < 1e-10,
                        "{channel:?}, ({n1}, {n2}): {value:?} vs {expected:?}"
                    );
                }
            }
            // a cutoff of zero changes nothing, the truncation changed the
            // function
            let whole = three_point(&state, channel, &ThreePointOpts::new(ATOM))
                .expect("three point")
                .imfreq(&pairs());
            let same = three_point(&plain, channel, &ThreePointOpts::new(ATOM))
                .expect("three point")
                .imfreq(&pairs());
            assert_eq!(whole, same, "{channel:?}");
            let found = found.imfreq(&pairs());
            assert!(
                whole
                    .iter()
                    .zip(&found)
                    .any(|(x, y)| (*x - *y).abs() > 1e-6),
                "{channel:?}"
            );
        }
    }
}
