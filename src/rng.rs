//
// Project : RustED (风荷)
// File    : src/rng.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the deterministic pseudo-random generators: the xorshift start
//           vectors of the Krylov methods, the linear congruential generic
//           vectors and the seeds of the stochastic draws
//

use fir::complex::Complex;

/// A small xorshift generator, for the pseudo-random vectors of the
/// solver.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// The next state of the generator.
    pub(crate) fn step(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// The next uniform number in `[0, 1)`: the high 53 bits of the next
    /// state.
    pub(crate) fn next(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A small linear congruential generator, for the generic vectors.
pub(crate) struct Noise(pub(crate) u64);

impl Noise {
    /// The next state of the generator.
    pub(crate) fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// The next uniform number in `[0, 1)`: the high 53 bits of the next
    /// state.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The next complex number, both parts uniform in `[-1, 1)`.
    pub(crate) fn next(&mut self) -> Complex {
        Complex::new(self.uniform() * 2.0 - 1.0, self.uniform() * 2.0 - 1.0)
    }
}

/// The seed of the draw `r` of the block `b`: the `seed` mixed with the
/// block and with the draw.
pub(crate) fn mixed(seed: u64, b: usize, r: usize) -> u64 {
    seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (r as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers of the generators are those of their definitions, for
    /// a few seeds: a change of a shift or of a constant would move every
    /// pseudo-random vector of the library.
    #[test]
    fn the_streams_are_pinned() {
        for seed in [1u64, 77, 0x9E37_79B9_7F4A_7C15] {
            let mut reference = seed;
            let mut rng = Rng(seed);
            for _ in 0..8 {
                reference ^= reference << 13;
                reference ^= reference >> 7;
                reference ^= reference << 17;
                assert_eq!(rng.next(), (reference >> 11) as f64 / (1u64 << 53) as f64);
            }
            let mut reference = seed;
            let mut noise = Noise(seed);
            let part = |reference: &mut u64| {
                let next = reference
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *reference = next;
                ((next >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            for _ in 0..4 {
                let re = part(&mut reference);
                let im = part(&mut reference);
                assert_eq!(noise.next(), Complex::new(re, im));
            }
        }
    }

    /// The seed of a draw takes its block and its index in.
    #[test]
    fn the_seed_of_a_draw_is_mixed() {
        assert_eq!(mixed(0, 0, 0), 0);
        assert_eq!(
            mixed(12, 3, 5),
            12 ^ 3u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 5u64.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        );
        assert_ne!(mixed(12, 3, 5), mixed(12, 5, 3));
    }
}
