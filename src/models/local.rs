//
// Project : RustED (风荷)
// File    : src/models/local.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the local Hamiltonians of an impurity, in the energy forms
//           of the nQIST reference
//

use fir::complex::Complex;

use crate::hilbert::FactorId;
use crate::operators::{Elem, Expr, Term};

use crate::models::kanamori::kanamori_offdiag_terms;

/// The impurity Hamiltonian at one time slice, in the energy forms of
/// the nQIST reference. The mode of the orbital `orb` with the spin
/// `spin` (`0` up, `1` down) is `spin norb + orb`, where `norb` is the
/// orbital count of the variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LocalHamiltonian {
    /// A single orbital with the crystal fields `eps_up` and `eps_do`
    /// in the particle-hole symmetric form.
    SingleBand {
        /// Chemical potential.
        mu: f64,

        /// Hubbard interaction.
        u: f64,

        /// Crystal field of the spin-up mode.
        eps_up: f64,

        /// Crystal field of the spin-down mode.
        eps_do: f64,
    },

    /// Two orbitals with density-density interactions.
    TwoBand {
        /// Chemical potential.
        mu: f64,

        /// Intra-orbital interaction.
        u: f64,

        /// Hund's coupling.
        j: f64,

        /// Crystal field splitting.
        delta: f64,

        /// Zeeman field.
        bz: f64,
    },

    /// Two orbitals with the full Kanamori interaction.
    TwoBandKanamori {
        /// Chemical potential.
        mu: f64,

        /// Intra-orbital interaction.
        u: f64,

        /// Hund's coupling.
        j: f64,

        /// Crystal field splitting.
        delta: f64,

        /// Zeeman field.
        bz: f64,
    },

    /// Three orbitals with density-density interactions.
    ThreeBand {
        /// Chemical potential.
        mu: f64,

        /// Intra-orbital interaction.
        u: f64,

        /// Hund's coupling.
        j: f64,

        /// Crystal field splitting.
        delta: f64,

        /// Zeeman field.
        bz: f64,
    },

    /// Three orbitals with the full Kanamori interaction.
    ThreeBandKanamori {
        /// Chemical potential.
        mu: f64,

        /// Intra-orbital interaction.
        u: f64,

        /// Hund's coupling.
        j: f64,

        /// Crystal field splitting.
        delta: f64,

        /// Zeeman field.
        bz: f64,
    },
}

impl LocalHamiltonian {
    /// The orbital count of the impurity.
    pub fn norb(&self) -> usize {
        match self {
            LocalHamiltonian::SingleBand { .. } => 1,
            LocalHamiltonian::TwoBand { .. } | LocalHamiltonian::TwoBandKanamori { .. } => 2,
            LocalHamiltonian::ThreeBand { .. } | LocalHamiltonian::ThreeBandKanamori { .. } => 3,
        }
    }

    /// The Hamiltonian as an expression in the `2 norb` impurity modes.
    pub fn expression(&self) -> Expr {
        let number = |z: f64, mode: usize| {
            Term::new(Complex::from(z), vec![Elem::Number(FactorId::new(mode))])
        };
        let pair = |z: f64, a: usize, b: usize| {
            Term::new(
                Complex::from(z),
                vec![
                    Elem::Number(FactorId::new(a)),
                    Elem::Number(FactorId::new(b)),
                ],
            )
        };
        let mut terms = Vec::new();
        match *self {
            LocalHamiltonian::SingleBand {
                mu,
                u,
                eps_up,
                eps_do,
            } => {
                terms.push(number(eps_up - mu - u * 0.5, 0));
                terms.push(number(eps_do - mu - u * 0.5, 1));
                terms.push(pair(u, 0, 1));
            }
            LocalHamiltonian::TwoBand {
                mu,
                u,
                j,
                delta,
                bz,
            }
            | LocalHamiltonian::TwoBandKanamori {
                mu,
                u,
                j,
                delta,
                bz,
            } => {
                let half = 0.5 * (3.0 * u - 5.0 * j);
                let inter = u - 2.0 * j;
                let one_body = [
                    (bz, 0),
                    (bz, 1),
                    (-bz, 2),
                    (-bz, 3),
                    (0.5 * delta, 0),
                    (-0.5 * delta, 1),
                    (0.5 * delta, 2),
                    (-0.5 * delta, 3),
                ];
                for (z, mode) in one_body {
                    terms.push(number(z, mode));
                }
                for mode in 0..4 {
                    terms.push(number(-mu, mode));
                    terms.push(number(-half, mode));
                }
                for (z, a, b) in [
                    (u, 0, 2),
                    (u, 1, 3),
                    (inter, 0, 1),
                    (inter, 0, 3),
                    (inter, 2, 1),
                    (inter, 2, 3),
                    (-j, 0, 1),
                    (-j, 2, 3),
                ] {
                    terms.push(pair(z, a, b));
                }
                if matches!(self, LocalHamiltonian::TwoBandKanamori { .. }) {
                    terms.extend(kanamori_offdiag_terms(2, j));
                }
            }
            LocalHamiltonian::ThreeBand {
                mu,
                u,
                j,
                delta,
                bz,
            }
            | LocalHamiltonian::ThreeBandKanamori {
                mu,
                u,
                j,
                delta,
                bz,
            } => {
                let half = 0.5 * (5.0 * u - 10.0 * j);
                let inter = u - 2.0 * j;
                let one_body = [
                    (bz, 0),
                    (bz, 1),
                    (bz, 2),
                    (-bz, 3),
                    (-bz, 4),
                    (-bz, 5),
                    (0.5 * delta, 0),
                    (0.5 * delta, 3),
                    (-0.5 * delta, 1),
                    (-0.5 * delta, 4),
                    (-0.5 * delta, 2),
                    (-0.5 * delta, 5),
                ];
                for (z, mode) in one_body {
                    terms.push(number(z, mode));
                }
                for mode in 0..6 {
                    terms.push(number(-mu, mode));
                    terms.push(number(-half, mode));
                }
                for (z, a, b) in [(u, 0, 3), (u, 1, 4), (u, 2, 5)] {
                    terms.push(pair(z, a, b));
                }
                for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                    for (x, y) in [(a, b), (a, b + 3), (a + 3, b), (a + 3, b + 3)] {
                        terms.push(pair(inter, x, y));
                    }
                }
                for (z, a, b) in [
                    (-j, 0, 1),
                    (-j, 3, 4),
                    (-j, 0, 2),
                    (-j, 3, 5),
                    (-j, 1, 2),
                    (-j, 4, 5),
                ] {
                    terms.push(pair(z, a, b));
                }
                if matches!(self, LocalHamiltonian::ThreeBandKanamori { .. }) {
                    terms.extend(kanamori_offdiag_terms(3, j));
                }
            }
        }
        Expr::from_terms(terms)
    }
}
