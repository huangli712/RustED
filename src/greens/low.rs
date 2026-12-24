//
// Project : RustED (风荷)
// File    : src/greens/low.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation over the low
//           states of a Hamiltonian: its form
//

use crate::greens::SingleParticleGreen;

/// The Lehmann representation over the low states and what the
/// enumeration left out.
#[derive(Clone, Debug)]
pub struct LowGreen {
    /// The representation: on every pair of blocks the kept states, the
    /// origins of the trace, and, masked, the Krylov states of the
    /// images `c^dag|s>` of the kept states `s`.
    pub green: SingleParticleGreen,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the kept ones, from the enumeration: a conditional
    /// estimate, not a certificate, see `diagonalize_thermal`.
    pub bound: f64,

    /// The lowest energy found, the reference of the shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,
}
