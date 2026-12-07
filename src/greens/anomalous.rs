//
// Project : RustED (风荷)
// File    : src/greens/anomalous.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the anomalous single-particle Green's functions in
//           Lehmann representation
//

use std::collections::BTreeSet;

use crate::basis::{Factor, FactorId};
use crate::complex::Complex;
use crate::error::Error;
use crate::greens::{Lehmann, lehmann::Pair};
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::ThermalState;

use crate::greens::iomega;
use crate::greens::lehmann::kept;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// Options of the anomalous single-particle Lehmann representation.
#[derive(Clone, Debug, Default)]
pub struct AnomalousOpts {
    /// The channels `(a, b)` of `F_ab(tau) = -<T c_a(tau) c_b>`.
    pub channels: Vec<(FactorId, FactorId)>,
}

/// The anomalous single-particle Green's functions of a thermal state
/// on the channels of `AnomalousOpts`:
/// `F_ab(tau) = -(1/Z) sum_{mn} e^{-(beta - tau)(E_m - E_min)}
/// e^{-tau (E_n - E_min)} <m|c_a|n><n|c_b|m>`.
///
/// The terms are those of `Lehmann` with the kernel
/// `<m|c_a|n><n|c_b|m>` in place of `<m|c_a|n><n|c^dag_b|m>`, so that
/// the two functions share their evaluation on the imaginary time
/// axis.
#[derive(Clone, Debug)]
pub struct Anomalous {
    /// The terms, with the anomalous kernels.
    terms: Lehmann,
}

impl Anomalous {
    /// The modes of the channels, in order of first appearance.
    pub fn modes(&self) -> &[FactorId] {
        self.terms.modes()
    }

    /// `F_ab(tau) = -<T c_a(tau) c_b>` on the `grid` for the channel
    /// `(modes[a], modes[b])`.
    ///
    /// `tau = 0` holds the limit from above, `-<c_a c_b>`, and
    /// `tau = beta` the limit from below, `-<c_b c_a>`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed or a `tau` outside `[0, beta]`.
    pub fn tau(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        self.terms.tau(a, b, grid)
    }

    /// `F^dag_ab(tau) = -<T c^dag_a(tau) c^dag_b>` on the `grid` for
    /// the channel `(modes[a], modes[b])`: the conjugate of `F_ba(tau)`.
    ///
    /// # Errors
    /// Returns the errors of `Anomalous::tau` for the channel
    /// `(b, a)`.
    pub fn tau_dagger(&self, a: usize, b: usize, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        let found = self.terms.tau(b, a, grid)?;
        Ok(found.into_iter().map(|z| z.conj()).collect())
    }

    /// `F_ab(i w_n)` at the Matsubara indices `ns`,
    /// `w_n = (2 n + 1) pi / beta`, for the channel
    /// `(modes[a], modes[b])`:
    /// `(1/Z) sum_{mn} (w_m + w_n) <m|c_a|n><n|c_b|m> /
    /// (i w_n - (E_n - E_m))`, the transform of `F_ab(tau)` of
    /// `Anomalous::tau`: the terms of a masked state `m` are left out,
    /// the weights of the states `n` met on the way are unchanged.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed.
    pub fn imfreq(&self, a: usize, b: usize, ns: &[i64]) -> Result<Vec<Complex>, Error> {
        let channel = self.terms.channel(a, b, "imfreq")?;
        // the Boltzmann weights of the columns of every pair, taken once
        let columns: Vec<Vec<f64>> = self
            .terms
            .pairs
            .iter()
            .map(|pair| {
                pair.cols
                    .iter()
                    .map(|en| (-self.terms.beta * en).exp())
                    .collect()
            })
            .collect();
        #[cfg(feature = "parallel")]
        let found: Vec<Complex> = ns
            .par_iter()
            .map(|&n| self.at(channel, &columns, n))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let found: Vec<Complex> = ns.iter().map(|&n| self.at(channel, &columns, n)).collect();
        Ok(found)
    }

    /// `F_ab(i w_n)` at one Matsubara index, the sum of the channel over
    /// the pairs of blocks.
    fn at(&self, channel: usize, columns: &[Vec<f64>], n: i64) -> Complex {
        let z = Complex::new(0.0, iomega(self.terms.beta, n));
        let mut sum = Complex::ZERO;
        for (pair, columns) in self.terms.pairs.iter().zip(columns) {
            let Some(kernel) = pair.kernels[channel].as_ref() else {
                continue;
            };
            for (m, em) in pair.rows.iter().enumerate() {
                // a masked state is no origin of a trace
                if pair.row_masked[m] {
                    continue;
                }
                let wm = (-self.terms.beta * em).exp();
                for (k, en) in pair.cols.iter().enumerate() {
                    let pole = Complex::from(en - em);
                    sum += kernel.get(m, k).scale(wm + columns[k]) / (z - pole);
                }
            }
        }
        sum.scale(1.0 / self.terms.z_shift)
    }
}

/// The elementwise product `a_ij b_ji`: `a` the operator from the
/// columns to the rows of the kernel, `b` the same operator from the
/// rows back to the columns.
fn hadamard_reverse(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros_shape(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(i, j, a.get(i, j) * b.get(j, i));
        }
    }
    out
}

/// The matrix elements of an operator leading the block it acts on
/// to the block `block`, `None` when it does not lead there.
fn leading_to(list: &[(usize, Matrix)], block: usize) -> Option<&Matrix> {
    list.iter().find(|(j, _)| *j == block).map(|(_, m)| m)
}

/// The anomalous single-particle Green's functions of the thermal
/// state `ts` on the channels of `opts`.
///
/// A pairing term in the Hamiltonian breaks the conservation of the
/// particle number. The blocks of `ts` are then the blocks of the
/// fermion parity (`Sector::fermion_parity`) or unions of them: the
/// sectors of a fixed particle number are no blocks of such a
/// Hamiltonian.
///
/// # Errors
/// Returns `Error::InvalidInput` for a channel naming a mode that is
/// not a fermion, and the errors of `Diagonalized::connect`.
pub fn anomalous_single(ts: &ThermalState, opts: AnomalousOpts) -> Result<Anomalous, Error> {
    let diag = ts.diagonalized();
    for (a, b) in &opts.channels {
        for id in [*a, *b] {
            if !matches!(diag.space.factor(id), Factor::Fermion { .. }) {
                return Err(Error::InvalidInput(format!(
                    "anomalous_single: the mode {} is not a fermion",
                    id.index()
                )));
            }
        }
    }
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

    // The blocks every annihilator leads the block `from` to, with its
    // matrix elements between the eigenstates.
    let links = |from: usize| -> Result<Vec<Vec<(usize, Matrix)>>, Error> {
        modes
            .iter()
            .map(|id| {
                let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]);
                diag.connect(&c, from, 0.0)
            })
            .collect()
    };

    let mut pairs = Vec::new();
    for (source, block) in diag.blocks.iter().enumerate() {
        // `<m|c|n>`: from the columns of the kernel to its rows
        let forward = links(source)?;
        let targets: BTreeSet<usize> = forward.iter().flatten().map(|(j, _)| *j).collect();
        for target in targets {
            // `<n|c|m>`: from the rows back to the columns
            let backward = links(target)?;
            // the kernel of a channel, kept with a non-zero element only
            let kernels: Vec<Option<Matrix>> = channels
                .iter()
                .map(|(a, b)| {
                    match (
                        leading_to(&forward[*a], target),
                        leading_to(&backward[*b], source),
                    ) {
                        (Some(first), Some(second)) => kept(hadamard_reverse(first, second)),
                        _ => None,
                    }
                })
                .collect();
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
    Ok(Anomalous {
        terms: Lehmann {
            beta: ts.beta(),
            z_shift: ts.shifted_partition_function(),
            modes,
            channels,
            pairs,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{BlockBasis, Sector, Space, Spin};
    use crate::greens::LehmannOpts;
    use crate::spectrum::DiagOpts;

    use crate::greens::lehmann_single;
    use crate::spectrum::diagonalize;

    /// The Hubbard atom with a pairing term
    /// `delta (c^dag_up c^dag_down + h.c.)`, the mode 0 being up and
    /// the mode 1 down, thermalized on its two parity blocks, or on
    /// the whole space as one block.
    fn atom(u: f64, mu: f64, delta: f64, beta: f64, whole: bool) -> ThermalState {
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
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let h = Expr::new(Complex::new(u, 0.0), vec![Elem::Number(a), Elem::Number(b)])
            - Expr::new(Complex::new(mu, 0.0), vec![Elem::Number(a)])
            - Expr::new(Complex::new(mu, 0.0), vec![Elem::Number(b)]);
        let pair = Expr::new(
            Complex::new(delta, 0.0),
            vec![Elem::Create(a), Elem::Create(b)],
        );
        let h = h + pair.clone() + pair.dagger();
        let blocks = if whole {
            vec![BlockBasis::Fock(
                Sector::new(&space, &[]).expect("the whole space"),
            )]
        } else {
            vec![
                BlockBasis::Fock(Sector::fermion_parity(&space, true).expect("even")),
                BlockBasis::Fock(Sector::fermion_parity(&space, false).expect("odd")),
            ]
        };
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        ThermalState::new(diag, beta).expect("thermal state")
    }

    /// The terms of a closed form: `(residue, pole)`.
    type Terms = Vec<(f64, f64)>;

    /// The functions of the atom in closed form (the reference of
    /// Pomerol, test/GF1siteAnomalousTest.cpp): the terms of the
    /// normal function of the spin down and of `F_up_down`, each as
    /// `(residue, pole)` of `sum residue / (i w - pole)`.
    fn closed(u: f64, mu: f64, delta: f64, beta: f64) -> (Terms, Terms) {
        let e1 = -mu;
        let e2 = -2.0 * mu + u;
        let ep = (e2 * e2 + 4.0 * delta * delta).sqrt();
        let esc1 = 0.5 * (e2 - ep);
        let esc2 = 0.5 * (e2 + ep);
        let a = -esc2 / (delta * delta + esc2 * esc2).sqrt();
        let b = -esc1 / (delta * delta + esc1 * esc1).sqrt();
        let w1 = (-beta * e1).exp();
        let ws1 = (-beta * esc1).exp();
        let ws2 = (-beta * esc2).exp();
        let z = 2.0 * w1 + ws1 + ws2;
        let (w1, ws1, ws2) = (w1 / z, ws1 / z, ws2 / z);
        let g = vec![
            ((w1 + ws1) * a * a, e1 - esc1),
            ((w1 + ws2) * (1.0 - a * a), e1 - esc2),
            ((ws1 + w1) * b * b, esc1 - e1),
            ((ws2 + w1) * (1.0 - b * b), esc2 - e1),
        ];
        let f = vec![
            ((w1 + ws1) * delta / ep, e1 - esc1),
            (-(w1 + ws2) * delta / ep, e1 - esc2),
            (-(ws1 + w1) * delta / ep, esc1 - e1),
            ((ws2 + w1) * delta / ep, esc2 - e1),
        ];
        (g, f)
    }

    /// `sum residue / (z - pole)`, the function on the Matsubara axis.
    fn on_the_axis(terms: &[(f64, f64)], z: Complex) -> Complex {
        terms.iter().fold(Complex::ZERO, |acc, &(residue, pole)| {
            acc + Complex::from(residue) / (z - Complex::from(pole))
        })
    }

    /// `sum residue e^{-tau pole} / (1 + e^{-beta pole})`, the
    /// negative of the function on the imaginary time axis.
    fn in_time(terms: &[(f64, f64)], beta: f64, tau: f64) -> Complex {
        terms.iter().fold(Complex::ZERO, |acc, &(residue, pole)| {
            acc - Complex::from(residue * (-tau * pole).exp() / (1.0 + (-beta * pole).exp()))
        })
    }

    /// The largest distance of the values `found` to the values
    /// `expected`.
    fn distance(found: &[Complex], expected: &[Complex]) -> f64 {
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// On both axes the functions are the closed forms.
    #[test]
    fn the_pairing_atom_matches_the_closed_forms() {
        for (u, mu, delta, beta) in [(1.0, 0.4, 0.1, 10.0), (2.3, 0.7, 0.4, 6.5)] {
            let state = atom(u, mu, delta, beta, false);
            let (g_terms, f_terms) = closed(u, mu, delta, beta);
            let anomalous = anomalous_single(
                &state,
                AnomalousOpts {
                    channels: vec![(FactorId::new(0), FactorId::new(1))],
                },
            )
            .expect("anomalous");
            let normal = lehmann_single(
                &state,
                LehmannOpts {
                    channels: vec![(FactorId::new(1), FactorId::new(1))],
                    ..LehmannOpts::default()
                },
            )
            .expect("normal");

            let ns: Vec<i64> = (-20..=32).collect();
            let z: Vec<Complex> = ns
                .iter()
                .map(|&n| Complex::new(0.0, iomega(beta, n)))
                .collect();
            let expected: Vec<Complex> = z.iter().map(|&z| on_the_axis(&f_terms, z)).collect();
            let found = anomalous.imfreq(0, 1, &ns).expect("F(iw)");
            assert!(
                distance(&found, &expected) < 1e-12,
                "F(iw), U {u}: {:?}",
                distance(&found, &expected)
            );
            let expected: Vec<Complex> = z.iter().map(|&z| on_the_axis(&g_terms, z)).collect();
            let list = normal
                .term_list(0, 0, &LehmannOpts::default())
                .expect("the terms");
            let found = list.iomega(&ns);
            assert!(
                distance(&found, &expected) < 1e-12,
                "G(iw), U {u}: {:?}",
                distance(&found, &expected)
            );

            let grid: Vec<f64> = (0..=40).map(|k| beta * f64::from(k) / 40.0).collect();
            let expected: Vec<Complex> = grid
                .iter()
                .map(|&tau| in_time(&f_terms, beta, tau))
                .collect();
            let found = anomalous.tau(0, 1, &grid).expect("F(tau)");
            assert!(
                distance(&found, &expected) < 1e-12,
                "F(tau), U {u}: {:?}",
                distance(&found, &expected)
            );
            let expected: Vec<Complex> = grid
                .iter()
                .map(|&tau| in_time(&g_terms, beta, tau))
                .collect();
            let found = normal.tau(0, 0, &grid).expect("G(tau)");
            assert!(
                distance(&found, &expected) < 1e-12,
                "G(tau), U {u}: {:?}",
                distance(&found, &expected)
            );
        }
    }

    /// The two parity blocks and the whole space as one block give the
    /// same functions.
    #[test]
    fn the_blocks_do_not_matter() {
        let (u, mu, delta, beta) = (2.3, 0.7, 0.4, 6.5);
        let opts = AnomalousOpts {
            channels: vec![
                (FactorId::new(0), FactorId::new(1)),
                (FactorId::new(1), FactorId::new(0)),
            ],
        };
        let parity = anomalous_single(&atom(u, mu, delta, beta, false), opts.clone())
            .expect("parity blocks");
        let whole = anomalous_single(&atom(u, mu, delta, beta, true), opts).expect("one block");
        let grid: Vec<f64> = (0..=16).map(|k| beta * f64::from(k) / 16.0).collect();
        for (a, b) in [(0, 1), (1, 0)] {
            let found = parity.tau(a, b, &grid).expect("tau");
            let expected = whole.tau(a, b, &grid).expect("tau");
            assert!(distance(&found, &expected) < 1e-13, "F(tau), ({a}, {b})");
            let found = parity.imfreq(a, b, &[-3, 0, 7]).expect("imfreq");
            let expected = whole.imfreq(a, b, &[-3, 0, 7]).expect("imfreq");
            assert!(distance(&found, &expected) < 1e-13, "F(iw), ({a}, {b})");
        }
    }

    /// `F_ab(0+) = -<c_a c_b>`, `F_ab(beta-) = -<c_b c_a>`,
    /// `F^dag_ab(0+) = -<c^dag_a c^dag_b>` and
    /// `F_ba(tau) = F_ab(beta - tau)`.
    #[test]
    fn the_equal_time_values_are_the_expectation_values() {
        let beta = 10.0;
        let state = atom(1.0, 0.4, 0.1, beta, false);
        let anomalous = anomalous_single(
            &state,
            AnomalousOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(1)),
                    (FactorId::new(1), FactorId::new(0)),
                ],
            },
        )
        .expect("anomalous");
        let value = |ops: Vec<Elem>| {
            state
                .expectation(&Expr::new(Complex::ONE, ops))
                .expect("expectation")
        };
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let found = anomalous.tau(0, 1, &[0.0]).expect("tau");
        let expected = [-value(vec![Elem::Annihilate(a), Elem::Annihilate(b)])];
        assert!(distance(&found, &expected) < 1e-14, "F(0+)");
        let found = anomalous.tau(0, 1, &[beta]).expect("tau");
        let expected = [-value(vec![Elem::Annihilate(b), Elem::Annihilate(a)])];
        assert!(distance(&found, &expected) < 1e-14, "F(beta-)");
        let found = anomalous.tau_dagger(0, 1, &[0.0]).expect("tau");
        let expected = [-value(vec![Elem::Create(a), Elem::Create(b)])];
        assert!(distance(&found, &expected) < 1e-14, "F^dag(0+)");
        let found = anomalous.tau_dagger(0, 1, &[beta]).expect("tau");
        let expected = [-value(vec![Elem::Create(b), Elem::Create(a)])];
        assert!(distance(&found, &expected) < 1e-14, "F^dag(beta-)");

        for k in 0..=20 {
            let tau = beta * f64::from(k) / 20.0;
            let found = anomalous.tau(1, 0, &[tau]).expect("tau");
            let expected = anomalous.tau(0, 1, &[beta - tau]).expect("tau");
            assert!(distance(&found, &expected) < 1e-14, "tau {tau}");
        }
    }

    /// Without a pairing term the anomalous function is zero, where
    /// the normal function is not.
    #[test]
    fn without_pairing_the_anomalous_function_vanishes() {
        let state = atom(2.0, 0.7, 0.0, 5.0, false);
        let anomalous = anomalous_single(
            &state,
            AnomalousOpts {
                channels: vec![(FactorId::new(0), FactorId::new(1))],
            },
        )
        .expect("anomalous");
        let found = anomalous
            .tau(0, 1, &[0.0, 0.3, 1.0, 2.5, 5.0])
            .expect("tau");
        assert!(found.iter().all(|z| z.abs() < 1e-15), "{found:?}");
        let found = anomalous.imfreq(0, 1, &[-3, 0, 7]).expect("imfreq");
        assert!(found.iter().all(|z| z.abs() < 1e-15), "{found:?}");
        let normal = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(FactorId::new(1), FactorId::new(1))],
                ..LehmannOpts::default()
            },
        )
        .expect("normal");
        assert!(normal.tau(0, 0, &[0.0]).expect("tau")[0].abs() > 0.1);
    }

    /// A boson in a channel, a channel that was not computed, a time
    /// outside `[0, beta]` and the dagger of a channel without its
    /// reverse are rejected.
    #[test]
    fn rejects_invalid_requests() {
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
        let blocks = vec![
            BlockBasis::Fock(Sector::fermion_parity(&space, true).expect("even")),
            BlockBasis::Fock(Sector::fermion_parity(&space, false).expect("odd")),
        ];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 1.0).expect("thermal state");
        let found = anomalous_single(
            &state,
            AnomalousOpts {
                channels: vec![(FactorId::new(0), FactorId::new(2))],
            },
        );
        assert!(matches!(found, Err(Error::InvalidInput(_))));

        let state = atom(1.0, 0.4, 0.1, 10.0, false);
        let anomalous = anomalous_single(
            &state,
            AnomalousOpts {
                channels: vec![(FactorId::new(0), FactorId::new(1))],
            },
        )
        .expect("anomalous");
        assert!(matches!(
            anomalous.tau(0, 0, &[0.0]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            anomalous.tau(0, 1, &[-0.1]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            anomalous.tau(0, 1, &[10.1]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            anomalous.tau_dagger(0, 1, &[0.0]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            anomalous.imfreq(0, 0, &[0]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A masked state is no origin of the anomalous functions: with the
    /// cutoff `0.02` the two singlets of the pairing atom are masked,
    /// and `F` on both axes is what is left of the closed form, the
    /// terms of the singly occupied states. The Matsubara function is
    /// the transform of the masked function of the imaginary time.
    #[test]
    fn masked_states_in_the_anomalous_functions() {
        let (u, mu, delta, beta, cutoff) = (2.3, 0.7, 0.4, 6.5, 0.02);
        let state = atom(u, mu, delta, beta, false);
        let cut = state.truncate(cutoff).expect("truncate");
        // the ground level is the doubly degenerate singly occupied one
        let (_, f) = closed(u, mu, delta, beta);
        // the first two terms have the singlets as origins, the last two
        // the singly occupied states
        let kept = &f[2..4];
        let anomalous = anomalous_single(
            &cut.state,
            AnomalousOpts {
                channels: vec![(FactorId::new(0), FactorId::new(1))],
            },
        )
        .expect("anomalous");
        let taus = [0.0, 0.4, 2.0, 5.0, beta];
        let expected: Vec<Complex> = taus.iter().map(|&tau| in_time(kept, beta, tau)).collect();
        let found = anomalous.tau(0, 1, &taus).expect("F(tau)");
        assert!(distance(&found, &expected) < 1e-12, "F(tau)");
        let ns = [-5, -1, 0, 3, 8];
        let z = |n: i64| Complex::new(0.0, iomega(beta, n));
        let expected: Vec<Complex> = ns.iter().map(|&n| on_the_axis(kept, z(n))).collect();
        let found = anomalous.imfreq(0, 1, &ns).expect("F(iw)");
        assert!(distance(&found, &expected) < 1e-12, "F(iw)");
        // the singlets carry weight: the untruncated function differs
        let full: Vec<Complex> = ns.iter().map(|&n| on_the_axis(&f, z(n))).collect();
        assert!(distance(&found, &full) > 1e-3);
    }
}
