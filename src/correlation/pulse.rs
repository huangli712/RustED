//
// Project : RustED (风荷)
// File    : src/correlation/pulse.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Peierls pulse of the high-harmonic spectrum: its vector
//           potential and its field
//

/// The pulse of Murakami, PRB 103, 035110 (2021): the field
/// `E(t) = E0 g(u) [cos(Omega u) - (u / (Omega sigma^2)) sin(Omega u)]`
/// and the vector potential
/// `A(t) = -(E0 / Omega) g(u) sin(Omega u)`, `E = -dA/dt`, around `t0`
/// with the envelope `g(u) = exp[-u^2 / (2 sigma^2)]`, `u = t - t0`. A
/// bond of the displacement `d` along the axis carries the Peierls
/// phase `A(t) d` (`e = hbar = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    /// The amplitude `E0` of the field.
    pub e0: f64,

    /// The carrier frequency `Omega`.
    pub omega: f64,

    /// The centre `t0` of the envelope.
    pub t0: f64,

    /// The width `sigma` of the envelope.
    pub sigma: f64,
}

impl Pulse {
    /// The envelope `g(t) = exp[-u^2 / (2 sigma^2)]`, `u = t - t0`.
    fn envelope(&self, t: f64) -> f64 {
        let u = t - self.t0;
        (-u * u / (2.0 * self.sigma * self.sigma)).exp()
    }

    /// The vector potential
    /// `A(t) = -(E0 / Omega) g(u) sin(Omega u)`, vanishing with the
    /// envelope.
    pub fn vector_potential(&self, t: f64) -> f64 {
        let u = t - self.t0;
        -(self.e0 / self.omega) * (self.omega * u).sin() * self.envelope(t)
    }

    /// The field `E(t) = -dA/dt`.
    pub fn field(&self, t: f64) -> f64 {
        let u = t - self.t0;
        self.e0
            * self.envelope(t)
            * ((self.omega * u).cos()
                - u / (self.omega * self.sigma * self.sigma) * (self.omega * u).sin())
    }
}
