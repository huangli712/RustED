//
// Project : RustED (风荷)
// File    : src/greens/contour.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions on the L-shaped contour: the Matsubara,
//           the two-branch Keldysh and the three-branch
//           Konstantinov-Perel forms of one Lehmann representation
//

use fir::complex::Complex;

use crate::error::Error;

use crate::greens::lehmann::SingleParticleGreen;

/// A branch of the contour.
///
/// The contour starts at the time `0`, runs along the forward branch,
/// returns along the backward branch to the time `0`, and turns down
/// the imaginary branch from `-i 0` to `-i beta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContourBranch {
    /// The forward branch, `z = t`: of two points on it the one of the
    /// larger `t` lies later.
    Forward,

    /// The backward branch, `z = t`: of two points on it the one of the
    /// smaller `t` lies later.
    Backward,

    /// The imaginary branch, `z = -i tau` with `tau` in `[0, beta]`: of
    /// two points on it the one of the larger `tau` lies later.
    Imaginary,
}

/// `G_c(z_1, z_2) = -i Tr[rho T_c c_a(z_1) c_b^dag(z_2)]` on the
/// contour, for one channel `(a, b)` of a Lehmann representation.
///
/// `c_a(z) = e^{i z H} c_a e^{-i z H}` with `z = t` on a real branch
/// and `z = -i tau` on the imaginary one, `rho = e^{-beta H} / Z`, and
/// `T_c` puts the operator of the later point on the left, the
/// exchange of the two fermion operators giving a minus sign. With
/// `G^>`, `G^<` and `G(tau)` the functions of `SingleParticleGreen::greens_gtr`,
/// `SingleParticleGreen::greens_les` and `SingleParticleGreen::tau`, and `t` real:
///
/// * `G(t, -i 0) = G^<(t)` and `G(t, -i beta) = -G^>(t)`;
/// * `G(-i 0, t) = G^>(-t)` and `G(-i beta, t) = -G^<(-t)`;
/// * `G(-i tau_1, -i tau_2)` is `i G(tau_1 - tau_2)` for `tau_1 > tau_2`
///   and `-i G(beta + tau_1 - tau_2)` for `tau_1 < tau_2`;
/// * from the forward branch to itself the value is `G^>(t_1 - t_2)`
///   for `t_1 > t_2` and `G^<(t_1 - t_2)` for `t_1 < t_2`, from the
///   backward branch to itself the other way round;
/// * a point of the forward branch being always the earlier one, the
///   value is `G^<(t_1 - t_2)` from the forward to the backward branch
///   and `G^>(t_1 - t_2)` from the backward to the forward one.
#[derive(Clone, Copy, Debug)]
pub struct ContourGreen<'a> {
    /// The representation.
    lehmann: &'a SingleParticleGreen,

    /// The channel, its index among the channels of the representation.
    channel: usize,
}

impl<'a> ContourGreen<'a> {
    /// The contour function of the channel `(a, b)`, `a` and `b`
    /// indexing the modes of the representation.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a channel that was not
    /// computed and for a representation with a masked state: the
    /// identities between the branches hold for the thermal trace over
    /// every state alone, so a truncated representation is refused.
    pub fn new(
        lehmann: &'a SingleParticleGreen,
        a: usize,
        b: usize,
    ) -> Result<ContourGreen<'a>, Error> {
        let channel = lehmann
            .channels
            .iter()
            .position(|(x, y)| *x == a && *y == b)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "ContourGreen::new: the channel ({a}, {b}) was not computed"
                ))
            })?;
        let masked: usize = lehmann
            .pairs
            .iter()
            .map(|pair| {
                pair.row_masked.iter().filter(|&&state| state).count()
                    + pair.col_masked.iter().filter(|&&state| state).count()
            })
            .sum();
        if masked > 0 {
            return Err(Error::InvalidInput(format!(
                "ContourGreen::new: {masked} states masked: the identities need the full trace"
            )));
        }
        Ok(ContourGreen { lehmann, channel })
    }

    /// `G_c(z_1, z_2)` at the point `z_1 = time1` on `branch1` and
    /// `z_2 = time2` on `branch2`.
    ///
    /// The time of a real branch is the time `t`, any finite number;
    /// the time of the imaginary branch is `tau`, in `[0, beta]`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a time that is not finite, a
    /// `tau` outside `[0, beta]` and two points coinciding on a branch.
    pub fn component(
        &self,
        branch1: ContourBranch,
        time1: f64,
        branch2: ContourBranch,
        time2: f64,
    ) -> Result<Complex, Error> {
        for (branch, time) in [(branch1, time1), (branch2, time2)] {
            if !time.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "ContourGreen::component: the time {time} is not finite"
                )));
            }
            if branch == ContourBranch::Imaginary && !(0.0..=self.lehmann.beta).contains(&time) {
                return Err(Error::InvalidInput(format!(
                    "ContourGreen::component: tau = {time} is outside [0, {}]",
                    self.lehmann.beta
                )));
            }
        }
        if branch1 == branch2 && time1 == time2 {
            return Err(Error::InvalidInput(format!(
                "ContourGreen::component: two points coincide on the {} branch",
                named(branch1)
            )));
        }
        // the real part of a point, zero on the imaginary branch, and
        // the extent `tau` of the stretch between the points on it
        let real = |branch: ContourBranch, time: f64| {
            if branch == ContourBranch::Imaginary {
                0.0
            } else {
                time
            }
        };
        let tau = match (branch1, branch2) {
            (ContourBranch::Imaginary, ContourBranch::Imaginary) => (time1 - time2).abs(),
            (ContourBranch::Imaginary, _) => time1,
            (_, ContourBranch::Imaginary) => time2,
            _ => 0.0,
        };
        Ok(self.value(
            comes_later(branch1, time1, branch2, time2),
            tau,
            real(branch1, time1) - real(branch2, time2),
        ))
    }

    /// The Lehmann sum of the channel: over the pairs of blocks, the
    /// kernel element `K_rc = <r|c_a|c><c|c_b^dag|r>` of the row state
    /// `r` and the column state `c` carrying `e^{i (E_r - E_c) dt}` and
    /// the weight of `tau`, `e^{-(beta - tau) E}` for the origin of the
    /// trace and `e^{-tau E}` for the other state. The origin is the
    /// row state when `z_1` lies later, the column state otherwise.
    fn value(&self, later: bool, tau: f64, dt: f64) -> Complex {
        let beta = self.lehmann.beta;
        let mut sum = Complex::ZERO;
        for pair in &self.lehmann.pairs {
            let Some(kernel) = pair.kernels[self.channel].as_ref() else {
                continue;
            };
            for (r, &er) in pair.rows.iter().enumerate() {
                let row = (if later { -(beta - tau) * er } else { -tau * er }).exp();
                if row == 0.0 {
                    continue;
                }
                let mut acc = Complex::ZERO;
                for (c, &ec) in pair.cols.iter().enumerate() {
                    let k = kernel.get(r, c);
                    if k == Complex::ZERO {
                        continue;
                    }
                    let col = (if later { -tau * ec } else { -(beta - tau) * ec }).exp();
                    let phase = Complex::from_polar(1.0, (er - ec) * dt);
                    acc += k.scale(row * col) * phase;
                }
                sum += acc;
            }
        }
        // `-i` with the row state the origin, `+i` with the column one
        sum.scale(1.0 / self.lehmann.z_shift) * Complex::new(0.0, if later { -1.0 } else { 1.0 })
    }
}

/// The rank of a branch along the contour: the forward branch comes
/// first, the backward branch after it, the imaginary branch last.
fn rank(branch: ContourBranch) -> u8 {
    match branch {
        ContourBranch::Forward => 0,
        ContourBranch::Backward => 1,
        ContourBranch::Imaginary => 2,
    }
}

/// The name of a branch, for the messages.
fn named(branch: ContourBranch) -> &'static str {
    match branch {
        ContourBranch::Forward => "forward",
        ContourBranch::Backward => "backward",
        ContourBranch::Imaginary => "imaginary",
    }
}

/// Whether the point `(branch1, time1)` lies later on the contour than
/// the point `(branch2, time2)`: on the backward branch the later point
/// is the one of the smaller time, on the two other branches the one of
/// the larger time, and a point of a later branch lies after every
/// point of an earlier one.
fn comes_later(branch1: ContourBranch, time1: f64, branch2: ContourBranch, time2: f64) -> bool {
    match (branch1, branch2) {
        (ContourBranch::Backward, ContourBranch::Backward) => time1 < time2,
        _ if branch1 == branch2 => time1 > time2,
        _ => rank(branch1) > rank(branch2),
    }
}

/// `G_c(z_1, z_2)` of the channel `(a, b)` of the representation:
/// `ContourGreen::new` followed by `ContourGreen::component`.
///
/// # Errors
/// Returns the errors of both: a channel that was not computed, a
/// representation with a masked state, a time that is not finite, a
/// `tau` outside `[0, beta]` and two points coinciding on a branch.
#[allow(clippy::too_many_arguments)]
pub fn contour_green(
    lehmann: &SingleParticleGreen,
    a: usize,
    b: usize,
    branch1: ContourBranch,
    time1: f64,
    branch2: ContourBranch,
    time2: f64,
) -> Result<Complex, Error> {
    ContourGreen::new(lehmann, a, b)?.component(branch1, time1, branch2, time2)
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::Value;

    use crate::basis::{FactorId, Spin};
    use crate::greens::LehmannOpts;
    use crate::models::Model;

    use crate::greens::lehmann_single;
    use crate::models::hubbard_dimer;
    use crate::testing::thermal;

    /// The channels of the fixture: the mode 0 with itself and with the
    /// mode 2, the spin up of the site 0 with the spin up of the site 1.
    const CHANNELS: [(usize, usize); 2] = [(0, 0), (0, 2)];

    /// The Hubbard dimer of the fixture, `t = 0.5`, `U = 1` and
    /// `mu = 0.3`: the model, with its modes numbered `2 site + spin`.
    fn model() -> Model {
        hubbard_dimer(0.5, 1.0, 0.3).expect("dimer")
    }

    /// Every channel among the four modes of the `model`, in the order
    /// `2 site + spin`, so that the index of a channel of the
    /// representation is the number of its mode.
    fn every_channel(model: &Model) -> LehmannOpts {
        let modes = [
            model.mode_of(0, 0, Spin::Up),
            model.mode_of(0, 0, Spin::Down),
            model.mode_of(1, 0, Spin::Up),
            model.mode_of(1, 0, Spin::Down),
        ];
        assert_eq!(
            modes,
            [
                FactorId::new(0),
                FactorId::new(1),
                FactorId::new(2),
                FactorId::new(3)
            ]
        );
        LehmannOpts {
            channels: modes
                .iter()
                .flat_map(|a| modes.iter().map(move |b| (*a, *b)))
                .collect(),
            ..Default::default()
        }
    }

    /// The Lehmann representation of every channel of the dimer at the
    /// inverse temperature `beta`.
    fn dimer(beta: f64) -> SingleParticleGreen {
        let model = model();
        let state = thermal(&model.hamiltonian, &model.space, beta);
        lehmann_single(&state, every_channel(&model)).expect("lehmann")
    }

    /// The same with every state of a relative weight below `0.05`
    /// masked: the representation and the weight the masking omits.
    fn truncated(beta: f64) -> (SingleParticleGreen, f64) {
        let model = model();
        let state = thermal(&model.hamiltonian, &model.space, beta);
        let cut = state.truncate(0.05).expect("truncate");
        let lehmann = lehmann_single(&cut.state, every_channel(&model)).expect("lehmann");
        (lehmann, cut.omitted)
    }

    /// At the two ends of the imaginary branch the contour function is
    /// the lesser and the greater function of `SingleParticleGreen`: `G(t, -i 0) =
    /// G^<(t)`, `G(t, -i beta) = -G^>(t)`, `G(-i 0, t) = G^>(-t)` and
    /// `G(-i beta, t) = -G^<(-t)`, the real point lying on either real
    /// branch.
    #[test]
    fn the_ends_of_the_imaginary_branch_are_the_real_branches() {
        let beta = 5.0;
        let lehmann = dimer(beta);
        let times = [-2.4, -0.9, -0.3, 0.0, 0.3, 0.9, 2.4];
        for (a, b) in CHANNELS {
            let g = ContourGreen::new(&lehmann, a, b).expect("the contour function");
            let gtr = lehmann.greens_gtr(a, b, &times).expect("greater");
            let les = lehmann.greens_les(a, b, &times).expect("lesser");
            let listed = |t: f64| times.iter().position(|&x| x == t).expect("a listed time");
            for (k, &t) in times.iter().enumerate() {
                for branch in [ContourBranch::Forward, ContourBranch::Backward] {
                    let found = g
                        .component(branch, t, ContourBranch::Imaginary, 0.0)
                        .expect("component");
                    let gap = (found - les[k]).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), t = {t}: {gap:e}");
                    let found = g
                        .component(branch, t, ContourBranch::Imaginary, beta)
                        .expect("component");
                    let gap = (found + gtr[k]).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), t = {t}: {gap:e}");
                }
                let found = g
                    .component(ContourBranch::Imaginary, 0.0, ContourBranch::Forward, t)
                    .expect("component");
                let gap = (found - gtr[listed(-t)]).abs();
                assert!(gap <= 1e-12, "({a}, {b}), t = {t}: {gap:e}");
                let found = g
                    .component(ContourBranch::Imaginary, beta, ContourBranch::Forward, t)
                    .expect("component");
                let gap = (found + les[listed(-t)]).abs();
                assert!(gap <= 1e-12, "({a}, {b}), t = {t}: {gap:e}");
            }
        }
    }

    /// The imaginary branch carries the Matsubara function:
    /// `G(-i tau_1, -i tau_2)` is `i G(tau_1 - tau_2)` for `tau_1 >
    /// tau_2` and `-i G(beta + tau_1 - tau_2)` for `tau_1 < tau_2`, and
    /// the Matsubara function read off the contour obeys the
    /// antiperiodicity `G(tau - beta) = -G(tau)`.
    #[test]
    fn the_imaginary_branch_is_the_matsubara_function() {
        let beta = 5.0;
        let lehmann = dimer(beta);
        let taus = [0.0, 0.9, 2.7, 4.3, 5.0];
        for (a, b) in CHANNELS {
            let g = ContourGreen::new(&lehmann, a, b).expect("the contour function");
            // the Matsubara function of `-beta < x < beta` through the
            // contour: `-i G(-i max(x, 0), -i max(-x, 0))`
            let read = |x: f64| {
                let value = g
                    .component(
                        ContourBranch::Imaginary,
                        x.max(0.0),
                        ContourBranch::Imaginary,
                        (-x).max(0.0),
                    )
                    .expect("component");
                value * Complex::new(0.0, -1.0)
            };
            let expected = lehmann.tau(a, b, &taus).expect("tau");
            let at = |tau: f64| lehmann.tau(a, b, &[tau]).expect("tau")[0];
            for (k, &tau) in taus.iter().enumerate() {
                // `-i 0` being one point of the contour, the function is
                // read off nowhere at the argument zero
                if tau > 0.0 {
                    let gap = (read(tau) - expected[k]).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), tau = {tau}: {gap:e}");
                }
                for &other in &taus {
                    if other == tau {
                        continue;
                    }
                    let found = g
                        .component(
                            ContourBranch::Imaginary,
                            tau,
                            ContourBranch::Imaginary,
                            other,
                        )
                        .expect("component");
                    let want = if tau > other {
                        Complex::new(0.0, 1.0) * at(tau - other)
                    } else {
                        Complex::new(0.0, -1.0) * at(beta + tau - other)
                    };
                    let gap = (found - want).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), ({tau}, {other}): {gap:e}");
                }
                if tau > 0.0 && tau < beta {
                    let gap = (read(tau - beta) + expected[k]).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), tau = {tau}: {gap:e}");
                }
            }
        }
    }

    /// The real branches: from the forward branch to itself the
    /// function is the time-ordered one, `G^>(t_1 - t_2)` for `t_1 >
    /// t_2` and `G^<(t_1 - t_2)` for `t_1 < t_2`, from the backward
    /// branch to itself the other way round; a point of the forward
    /// branch being always the earlier one, the value is `G^<(t_1 -
    /// t_2)` from the forward to the backward branch and `G^>(t_1 -
    /// t_2)` from the backward to the forward one.
    #[test]
    fn the_real_branches_order_the_greater_and_the_lesser_function() {
        let lehmann = dimer(5.0);
        for (a, b) in CHANNELS {
            let g = ContourGreen::new(&lehmann, a, b).expect("the contour function");
            for (t1, t2) in [(1.3, -0.6), (-0.4, 2.1)] {
                let grid = [t1 - t2, t2 - t1];
                let gtr = lehmann.greens_gtr(a, b, &grid).expect("greater");
                let les = lehmann.greens_les(a, b, &grid).expect("lesser");
                let (gtr, les) = (gtr[0], les[0]);
                // the time-ordered values of the two points
                let (ordered, reverse) = if t1 > t2 { (gtr, les) } else { (les, gtr) };
                let near = |found: Complex, expected: Complex, what: &str| {
                    let gap = (found - expected).abs();
                    assert!(gap <= 1e-12, "({a}, {b}), {what}, ({t1}, {t2}): {gap:e}");
                };
                let (forward, backward) = (ContourBranch::Forward, ContourBranch::Backward);
                near(
                    g.component(forward, t1, forward, t2).expect("component"),
                    ordered,
                    "from the forward branch to itself",
                );
                near(
                    g.component(backward, t1, backward, t2).expect("component"),
                    reverse,
                    "from the backward branch to itself",
                );
                near(
                    g.component(forward, t1, backward, t2).expect("component"),
                    les,
                    "from the forward to the backward branch",
                );
                near(
                    g.component(backward, t1, forward, t2).expect("component"),
                    gtr,
                    "from the backward to the forward branch",
                );
            }
        }
    }

    /// The fixture of the definition, `tests/fixtures/contour.json` by
    /// `ref_contour.py`: the dimer diagonalized by
    /// numpy, `c(z)` an explicit matrix for each of its complex times,
    /// the trace and the ordering taken literally, on the nine pairs of
    /// branches and three pairs of points each.
    #[test]
    fn the_contour_agrees_with_the_definition_by_dense_matrices() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/contour.json"))
                .expect("contour.json");
        assert_eq!(fixture["t"].as_f64(), Some(0.5));
        assert_eq!(fixture["u"].as_f64(), Some(1.0));
        assert_eq!(fixture["mu"].as_f64(), Some(0.3));
        let beta = fixture["beta"].as_f64().expect("beta");
        assert_eq!(fixture["channels"], serde_json::json!([[0, 0], [0, 2]]));
        let lehmann = dimer(beta);
        let branch = |name: &str| match name {
            "Forward" => ContourBranch::Forward,
            "Backward" => ContourBranch::Backward,
            "Imaginary" => ContourBranch::Imaginary,
            other => panic!("no branch {other}"),
        };
        let number = |value: &Value| value.as_f64().expect("a number");
        let cases = fixture["cases"].as_array().expect("the cases");
        assert_eq!(cases.len(), 27);
        let mut worst = 0.0f64;
        let mut count = 0usize;
        for case in cases {
            let names = case["branches"].as_array().expect("the branches");
            let (b1, b2) = (
                branch(names[0].as_str().expect("a branch")),
                branch(names[1].as_str().expect("a branch")),
            );
            let times = case["times"].as_array().expect("the times");
            let (t1, t2) = (number(&times[0]), number(&times[1]));
            let values = case["values"].as_array().expect("the values");
            assert_eq!(values.len(), CHANNELS.len());
            for (n, &(a, b)) in CHANNELS.iter().enumerate() {
                let found = contour_green(&lehmann, a, b, b1, t1, b2, t2).expect("component");
                let pair = values[n].as_array().expect("a value");
                let expected = Complex::new(number(&pair[0]), number(&pair[1]));
                worst = worst.max((found - expected).abs());
                count += 1;
            }
        }
        println!("\nthe contour against the definition: {count} values, {worst:e}");
        assert_eq!(count, 54);
        assert!(worst <= 1e-10, "{worst:e}");
    }

    /// The spin up and the spin down of the site 0 are not correlated,
    /// the Hamiltonian keeping the two particle numbers: the contour
    /// function of their channel vanishes on every pair of branches,
    /// within the rounding of the sums that cancel it.
    #[test]
    fn the_two_spins_of_a_site_are_not_correlated() {
        let lehmann = dimer(5.0);
        assert_eq!(lehmann.modes().len(), 4);
        let g = ContourGreen::new(&lehmann, 0, 1).expect("the contour function");
        for (b1, t1, b2, t2) in [
            (ContourBranch::Forward, 0.7, ContourBranch::Imaginary, 1.1),
            (ContourBranch::Imaginary, 1.1, ContourBranch::Backward, 0.7),
            (ContourBranch::Backward, 0.7, ContourBranch::Forward, 1.3),
            (ContourBranch::Imaginary, 0.4, ContourBranch::Imaginary, 3.3),
        ] {
            let found = g.component(b1, t1, b2, t2).expect("component");
            assert!(found.abs() <= 1e-14, "({t1}, {t2}): {found}");
        }
    }

    /// The same point twice on a branch, a `tau` outside `[0, beta]`, a
    /// time that is not finite, a channel that was not computed and a
    /// representation with a masked state are refused, by
    /// `Error::InvalidInput` with the function at the head of the
    /// message.
    #[test]
    fn what_cannot_be_evaluated_is_refused() {
        let beta = 5.0;
        let lehmann = dimer(beta);
        let g = ContourGreen::new(&lehmann, 0, 0).expect("the contour function");
        let refused = |out: Result<Complex, Error>| match out {
            Err(Error::InvalidInput(message)) => {
                assert!(message.starts_with("ContourGreen::component:"), "{message}")
            }
            Err(error) => panic!("another refusal: {error}"),
            Ok(value) => panic!("evaluated to {value}"),
        };
        for branch in [
            ContourBranch::Forward,
            ContourBranch::Backward,
            ContourBranch::Imaginary,
        ] {
            refused(g.component(branch, 1.3, branch, 1.3));
        }
        for tau in [-0.1, beta + 0.1] {
            refused(g.component(ContourBranch::Imaginary, tau, ContourBranch::Forward, 0.0));
            refused(g.component(ContourBranch::Forward, 0.0, ContourBranch::Imaginary, tau));
        }
        refused(g.component(
            ContourBranch::Forward,
            f64::NAN,
            ContourBranch::Forward,
            0.0,
        ));
        refused(g.component(
            ContourBranch::Forward,
            0.0,
            ContourBranch::Backward,
            f64::INFINITY,
        ));
        refused(g.component(
            ContourBranch::Imaginary,
            f64::NAN,
            ContourBranch::Imaginary,
            0.0,
        ));
        // a channel that was not computed
        match ContourGreen::new(&lehmann, 0, 4) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.starts_with("ContourGreen::new:"), "{message}")
            }
            Err(error) => panic!("another refusal: {error}"),
            Ok(_) => panic!("the channel (0, 4) was taken"),
        }
        // a representation with masked states
        let (masked, omitted) = truncated(beta);
        assert!(omitted > 0.0, "{omitted}");
        match ContourGreen::new(&masked, 0, 0) {
            Err(Error::InvalidInput(message)) => assert!(
                message.starts_with("ContourGreen::new:") && message.contains("masked"),
                "{message}"
            ),
            Err(error) => panic!("another refusal: {error}"),
            Ok(_) => panic!("a truncated representation was taken"),
        }
    }
}
