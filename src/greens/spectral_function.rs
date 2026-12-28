//
// Project : RustED (风荷)
// File    : src/greens/spectral_function.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : tests of the spectral function of the Lehmann representation
//

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use fir::complex::Complex;

    use crate::greens::LehmannOpts;
    use crate::operators::Elem;

    use crate::greens::lehmann_single;
    use crate::operators::hermitian_pair;
    use crate::testing::{atom, hubbard, lehmann, thermal};

    /// The spectral function of the Hubbard atom at low temperature
    /// integrates to the anticommutator and peaks at the removal pole
    /// `-mu` and the addition pole `U - mu`, each with half of the
    /// degenerate ground-state weight.
    #[test]
    fn atom_spectral_function() {
        let (u, mu, beta) = (1.7, 0.6, 40.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let (eta, step, half) = (0.05, 0.01, 3000);
        let grid: Vec<f64> = (-half..=half).map(|k| step * k as f64).collect();
        let spectral = lehmann
            .spectral_function(0, 0, &grid, eta)
            .expect("spectral function");
        let sum: f64 = spectral.iter().sum::<f64>() * step;
        assert!((sum - 1.0).abs() < 3e-3, "sum rule: {sum}");
        for pole in [-mu, -mu + u] {
            let k = ((pole / step).round() as isize + half) as usize;
            let peak = spectral[k];
            assert!(peak > 0.45 / (PI * eta), "pole at {pole}: {peak}");
            let wing = if pole < 0.0 { k - 40 } else { k + 40 };
            assert!(
                spectral[wing] < 0.03 * peak,
                "wing at {pole}: {}",
                spectral[wing]
            );
        }
        let anti = lehmann.anticommutator(0, 0).expect("sum");
        assert!((anti.re - 1.0).abs() < 1e-12);
    }

    /// For a real hopping the off-diagonal spectrum is real and
    /// symmetric: `A_01 = A_10`.
    #[test]
    fn off_diagonal_channel() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let state = thermal(&h, &space, 8.0);
        let ids = [space.storage_order()[0], space.storage_order()[2]];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(ids[0], ids[1]), (ids[1], ids[0])],
                ..Default::default()
            },
        )
        .expect("lehmann");
        let grid = [-1.2, 0.0, 0.7];
        let a01 = lehmann.spectral_function(0, 1, &grid, 0.1).expect("A_01");
        let a10 = lehmann.spectral_function(1, 0, &grid, 0.1).expect("A_10");
        for k in 0..grid.len() {
            assert!((a01[k] - a10[k]).abs() < 1e-14);
            assert!(a01[k].abs() > 1e-3 || k == 1);
        }
    }

    /// For a unit-modulus complex hopping `t`, the off-diagonal spectral
    /// weights at the two poles are `+t/2` and `-t/2`, not real numbers.
    #[test]
    fn a_complex_hopping_distinguishes_the_real_spectrum_from_minus_im_g() {
        let (space, _, a, b) = atom(0.0, 0.0);
        let t = Complex::new(0.6, 0.8);
        let h = hermitian_pair(&[Elem::Create(a), Elem::Annihilate(b)], t);
        let green = lehmann(&thermal(&h, &space, 4.0), 2);
        let (grid, eta) = ([0.0, 1.0], 0.2);
        let opts = crate::greens::PoleReductionOpts::default();
        let ab = green.term_list(0, 1, &opts).expect("ab");
        let ba = green.term_list(1, 0, &opts).expect("ba");
        let g_ab = ab.retarded(&grid, eta).expect("G_ab");
        let g_ba = ba.retarded(&grid, eta).expect("G_ba");
        let real = green.spectral_function(0, 1, &grid, eta).expect("Re A_ab");
        let terms = ab.spectral_function(&grid, eta).expect("Re A_ab");
        for (k, &w) in grid.iter().enumerate() {
            let line = |x: f64| eta / (PI * (x * x + eta * eta));
            let expected = t.scale(0.5 * (line(w - 1.0) - line(w + 1.0)));
            let spectral = Complex::new(0.0, 0.5 / PI) * (g_ab[k] - g_ba[k].conj());
            assert!((spectral - expected).abs() < 1e-13);
            assert!((real[k] - expected.re).abs() < 1e-13);
            assert!((terms[k] - expected.re).abs() < 1e-13);
        }
        assert!((real[0] + g_ab[0].im / PI).abs() > 0.1);
    }

    /// Invalid inputs are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 4.0);
        let a = space.storage_order()[0];
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(a, a)],
                ..Default::default()
            },
        )
        .expect("lehmann");
        assert!(
            lehmann
                .spectral_function(0, 0, &[], 0.1)
                .expect("empty")
                .is_empty()
        );
        assert!(lehmann.spectral_function(0, 0, &[], f64::NAN).is_err());
        assert!(lehmann.spectral_function(1, 1, &[0.0], 0.1).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], 0.0).is_err());
        assert!(lehmann.spectral_function(0, 0, &[0.0], -0.1).is_err());
        assert!(
            lehmann
                .spectral_function(0, 0, &[f64::INFINITY], 0.1)
                .is_err()
        );
    }
}
