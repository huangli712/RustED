//
// Project : RustED (风荷)
// File    : src/dynamics/fraction.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the continued fraction of a diagonal spectrum and its terminator
//

use fir::complex::Complex;

/// The terminator of the continued fraction of a diagonal spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicsTerminator {
    /// Open: the fraction ends where the tridiagonalization ended, and
    /// the spectrum is that of the Jacobi matrix of the Krylov space.
    #[default]
    Open,

    /// The square root: beyond its last level the fraction is closed as
    /// a semi-infinite chain of the mean diagonal element and the mean
    /// coupling of the last quarter of the Jacobi matrix, not at all
    /// when every coupling there is zero.
    SquareRoot,
}

/// The square root of `z` in the right half-plane, the principal one.
fn principal(z: Complex) -> Complex {
    let r = z.abs();
    let re = ((r + z.re) / 2.0).max(0.0).sqrt();
    let im = ((r - z.re) / 2.0).max(0.0).sqrt();
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

/// The centre and the coupling of the square-root terminator: the means
/// of the diagonal elements and of the non-zero couplings of the last
/// quarter of the Jacobi matrix, of all of them below four levels;
/// `None` when every coupling there is zero, an invariant subspace.
fn effective(alphas: &[f64], betas: &[f64]) -> Option<(f64, f64)> {
    let n = alphas.len();
    let from = if n < 4 { 0 } else { n - n.div_ceil(4) };
    let couplings: Vec<f64> = betas[from..]
        .iter()
        .copied()
        .filter(|&beta| beta != 0.0)
        .collect();
    if couplings.is_empty() {
        return None;
    }
    let centre = alphas[from..].iter().sum::<f64>() / (n - from) as f64;
    let coupling = couplings.iter().sum::<f64>() / couplings.len() as f64;
    Some((centre, coupling))
}

/// The continued fraction of the Jacobi matrix of a Krylov space,
/// `G(z) = |v|^2 / (z - a_0 - b_1^2 / (z - a_1 - ... - b_{N-1}^2 /
/// (z - a_{N-1} - b_inf^2 t(z))))`, closed by the `terminator`: with
/// `t(z) = 2 / (E + d)`, `E = z - a_inf` and `d` the product of the
/// principal square roots of `E - 2 b_inf` and `E + 2 b_inf`, the branch
/// continued from the positive infinity; with no terminator at all for
/// `DynamicsTerminator::Open`. The spectrum is `-(1 / pi) Im G(omega + i eta)`.
pub(super) fn continued_fraction(
    alphas: &[f64],
    betas: &[f64],
    weight: f64,
    z: Complex,
    terminator: DynamicsTerminator,
) -> Complex {
    let Some((&last, before)) = alphas.split_last() else {
        return Complex::ZERO;
    };
    let tail = match terminator {
        DynamicsTerminator::Open => Complex::ZERO,
        DynamicsTerminator::SquareRoot => match effective(alphas, betas) {
            None => Complex::ZERO,
            Some((centre, coupling)) => {
                let e = z - Complex::from(centre);
                let wide = Complex::from(2.0 * coupling);
                let d = principal(e - wide) * principal(e + wide);
                Complex::from(2.0 * coupling * coupling) / (e + d)
            }
        },
    };
    let mut denominator = z - Complex::from(last) - tail;
    for (&alpha, &beta) in before.iter().zip(betas).rev() {
        denominator = z - Complex::from(alpha) - Complex::from(beta * beta) / denominator;
    }
    Complex::from(weight) / denominator
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::slice_dotc;

    use crate::assembly::Action;
    use crate::blocks::BlockBasis;
    use crate::hilbert::{Charge, Sector};
    use crate::krylov::LanczosBasis;

    use crate::krylov::tridiagonalize;
    use crate::testing::{chain, ground_states, sz};

    /// The Krylov space `S^z_0 |0>` spans on the ground state of the spin
    /// chain of ten sites, forty levels, and the weight `|v|^2` of the
    /// start vector.
    fn fraction() -> (LanczosBasis, f64) {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let block = BlockBasis::Fock(sector.clone());
        let states = ground_states(h, space, &sector);
        let state = &states[0].1;
        // `S^z_0 |0>` and the Krylov space it spans
        let action = Action::on_block(space, &sz(0), &block, false).expect("action");
        let v = action.apply(state).expect("apply");
        let weight = slice_dotc(&v, &v).re;
        let hamiltonian = Action::on_block(space, h, &block, true).expect("action");
        let matvec = |x: &[Complex]| hamiltonian.apply(x);
        let krylov = tridiagonalize(sector.len(), &matvec, &v, 40).expect("tridiagonalize");
        assert_eq!(krylov.alphas().len(), 40);
        assert_eq!(krylov.betas().len(), 40);
        assert_eq!(krylov.betas()[39], 0.0);
        assert!((krylov.norm() * krylov.norm() - weight).abs() <= 1e-12 * weight);
        (krylov, weight)
    }

    /// Without a terminator the fraction is the resolvent of the spectral
    /// measure of the Krylov space.
    #[test]
    fn the_open_fraction_is_the_resolvent_of_the_spectral_measure() {
        let (krylov, weight) = fraction();
        let (theta, masses) = krylov.spectral_measure().expect("spectral measure");
        let resolvent = |z: Complex| {
            theta
                .iter()
                .zip(&masses)
                .map(|(&theta, &mass)| Complex::from(mass) / (z - Complex::from(theta)))
                .sum::<Complex>()
        };
        for z in [
            Complex::new(-4.3, 0.2),
            Complex::new(-4.0, 0.1),
            Complex::new(-3.75, 0.2),
            Complex::new(-2.0, 1.0),
        ] {
            let g = continued_fraction(
                krylov.alphas(),
                krylov.betas(),
                weight,
                z,
                DynamicsTerminator::Open,
            );
            let expected = resolvent(z);
            assert!(
                (g - expected).abs() <= 1e-12 * expected.abs(),
                "{z}: {g} against {expected}"
            );
        }
    }

    /// The square-root terminator makes the fraction decay as `|v|^2 / z`
    /// far away and keeps its spectrum non-negative.
    #[test]
    fn the_square_root_terminator_decays_and_keeps_the_sign() {
        let (krylov, weight) = fraction();
        let z = Complex::new(1.0e8, 0.5e8);
        let g = continued_fraction(
            krylov.alphas(),
            krylov.betas(),
            weight,
            z,
            DynamicsTerminator::SquareRoot,
        );
        let ratio = g * z / Complex::from(weight);
        assert!(
            (ratio - Complex::ONE).abs() <= 1e-6,
            "G z / |v|^2 at {z}: {ratio}"
        );
        for n in -40..=40 {
            for eta in [0.05, 0.2, 1.0] {
                let z = Complex::new(n as f64 / 20.0, eta);
                let g = continued_fraction(
                    krylov.alphas(),
                    krylov.betas(),
                    weight,
                    z,
                    DynamicsTerminator::SquareRoot,
                );
                assert!(g.im <= 1e-12 * g.abs(), "Im G at {z}: {g}");
            }
        }
    }

    /// The centre and the coupling of the terminator are the means of the
    /// diagonal elements and of the non-zero couplings of the last quarter
    /// of the Jacobi matrix, of all of them below four levels; a coupling
    /// that vanishes throughout is an invariant subspace, without one.
    #[test]
    fn the_terminator_takes_the_means_of_the_last_quarter() {
        let alphas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let betas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0];
        assert_eq!(effective(&alphas, &betas), Some((6.5, 7.0)));
        assert_eq!(
            effective(&[0.0, 1.0, 2.0], &[1.0, 2.0, 0.0]),
            Some((1.0, 1.5))
        );
        assert_eq!(effective(&[0.0], &[0.0]), None);
    }
}
