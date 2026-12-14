//
// Project : RustED (风荷)
// File    : src/correlation/nonlinear.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the nonlinear response functions of the first, the second
//           and the third order in the time domain
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::ops::Expr;

use crate::budget::DENSE_BUDGET;
use crate::ops::HERMITICITY_TOLERANCE;

use crate::budget::{dense, ensure};

/// The tolerance of an imaginary part of a response function: the
/// `1e-12` fold of its real scale.
const REAL_TOLERANCE: f64 = 1e-12;

/// The names of the three orders, for the messages.
const ORDERS: [&str; 3] = ["first", "second", "third"];

/// The response functions of the first, the second and the third order
/// in the time domain, the real parts.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearResponse {
    /// `R^{(1)}(g)`, one value per interval of the `first`.
    pub first: Vec<f64>,

    /// `R^{(2)}(g_1, g_2)`, one value per pair of intervals of the
    /// `second`.
    pub second: Vec<f64>,

    /// `R^{(3)}(g_1, g_2, g_3)`, one value per triple of intervals of
    /// the `third`.
    pub third: Vec<f64>,
}

/// An operator between the eigenstates of the blocks of a
/// diagonalization: `blocks[from][to]` holds `<m|O|n>`, `m` an
/// eigenstate of the block `to` and `n` one of the block `from`, the
/// targets the rows and the sources the columns; `None` between two
/// blocks the operator does not join.
struct Between {
    /// Per block of origin, per target, the matrix or `None`.
    blocks: Vec<Vec<Option<Matrix>>>,
}

impl Between {
    /// The operator `op` between the eigenstates of every pair of
    /// blocks, by `Diagonalized::connect` of every block: the part of
    /// the image landing in each block is kept, so that an operator
    /// spreading one block over several ones is taken whole, and the
    /// blocks joined by a zero matrix are left out.
    ///
    /// # Errors
    ///
    /// Returns the errors of `Diagonalized::connect`.
    fn of(diag: &Diagonalized, op: &Expr) -> Result<Between, Error> {
        let count = diag.blocks().len();
        let mut blocks: Vec<Vec<Option<Matrix>>> = vec![vec![None; count]; count];
        for (from, targets) in blocks.iter_mut().enumerate() {
            for (to, matrix) in diag.connect(op, from, 0.0)? {
                targets[to] = Some(matrix);
            }
        }
        Ok(Between { blocks })
    }

    /// Whether the operator is Hermitian: `max |O_nm - O_mn^dag|` over
    /// every pair of blocks against `HERMITICITY_TOLERANCE` times the
    /// Frobenius norm of its matrices, the test of `Csr::check_hermitian`.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for an operator that is not Hermitian
    /// within the tolerance.
    fn check_hermitian(&self, what: &str) -> Result<(), Error> {
        let (mut worst, mut norm) = (0.0f64, 0.0f64);
        for (from, targets) in self.blocks.iter().enumerate() {
            for (to, block) in targets.iter().enumerate() {
                let Some(block) = block else {
                    continue;
                };
                norm += block.raw().iter().map(|z| z.abs_sqr()).sum::<f64>();
                // `<n|O|m>`: the element mirrored through the diagonal,
                // zero between two blocks the operator does not join
                let mirror = self.blocks[to][from].as_ref();
                for m in 0..block.nrows() {
                    for n in 0..block.ncols() {
                        let back = mirror.map_or(Complex::ZERO, |back| back.get(n, m));
                        worst = worst.max((block.get(m, n) - back.conj()).abs());
                    }
                }
            }
        }
        let tolerance = HERMITICITY_TOLERANCE * norm.sqrt();
        if worst > tolerance {
            return Err(Error::InvalidInput(format!(
                "nonlinear_response: {what} is not Hermitian: {worst:e} against {tolerance:e}"
            )));
        }
        Ok(())
    }
}

/// The nested commutators on one thermal state.
struct Nested<'a> {
    /// The diagonalization the thermal state was built from.
    diag: &'a Diagonalized,

    /// The populations `p_n` of the eigenstates of every block, zero
    /// for a state without weight.
    populations: Vec<Vec<f64>>,

    /// The perturbation `A`.
    a: Between,

    /// The observable `B`.
    b: Between,
}

impl Nested<'_> {
    /// `e^{-i (E - E_min) time}`, the phase of a component of the
    /// state of the energy `E` under `e^{-i H time}`.
    fn phase(&self, energy: f64, time: f64) -> Complex {
        Complex::from_polar(1.0, -(energy - self.diag.emin) * time)
    }

    /// The thermal average of `<O_1(T_1) ... O_k(T_k)>`, with
    /// `O(T) = e^{i H T} O e^{-i H T}` given as the `list`, and the
    /// weight it is made of: the populations times the moduli of its
    /// values on the states of origin.
    ///
    /// The product is taken from the right, `w <- O_p(T_p) w` on the
    /// unit vectors of the states for `p = k .. 1`, and `<n|w>` closes
    /// it.
    fn average(&self, list: &[(&Between, f64)]) -> (Complex, f64) {
        let mut sum = Complex::ZERO;
        let mut weight = 0.0f64;
        let count = self.diag.blocks().len();
        for (origin, block) in self.diag.blocks().iter().enumerate() {
            let states: Vec<usize> = (0..block.evals.len())
                .filter(|&n| self.populations[origin][n] > 0.0)
                .collect();
            if states.is_empty() {
                continue;
            }
            // the last operator on the unit vectors: the columns of
            // its matrices, both phases of its time applied at once
            let &(last, time) = list.last().expect("a product of operators");
            let mut work: Vec<Option<Matrix>> = vec![None; count];
            for (to, part) in last.blocks[origin].iter().enumerate() {
                let Some(part) = part else {
                    continue;
                };
                let energies = &self.diag.blocks()[to].evals;
                let mut product = Matrix::zeros_shape(part.nrows(), states.len());
                for (column, &n) in states.iter().enumerate() {
                    let back = self.phase(block.evals[n], time);
                    for (m, &energy) in energies.iter().enumerate() {
                        let value = part.get(m, n) * back * self.phase(energy, -time);
                        product.set(m, column, value);
                    }
                }
                work[to] = Some(product);
            }
            // the other operators, the last one but one first
            for &(operator, time) in list[..list.len() - 1].iter().rev() {
                work = self.step(operator, time, work);
            }
            // `<n|w_n>` for every state of origin, in the block it
            // started from
            if let Some(closed) = &work[origin] {
                for (column, &n) in states.iter().enumerate() {
                    let value = closed.get(n, column);
                    let population = self.populations[origin][n];
                    sum += value.scale(population);
                    weight += value.abs() * population;
                }
            }
        }
        (sum, weight)
    }

    /// One operator of the product on the vectors of every block, the
    /// columns of its matrix: `w <- e^{i H time} O e^{-i H time} w`.
    fn step(
        &self,
        operator: &Between,
        time: f64,
        mut work: Vec<Option<Matrix>>,
    ) -> Vec<Option<Matrix>> {
        // `e^{-i H time}`: a component takes the phase of the energy
        // of its state
        for (from, part) in work.iter_mut().enumerate() {
            if let Some(w) = part {
                for (n, &energy) in self.diag.blocks()[from].evals.iter().enumerate() {
                    let phase = self.phase(energy, time);
                    for column in 0..w.ncols() {
                        let value = w.get(n, column);
                        if value != Complex::ZERO {
                            w.set(n, column, value * phase);
                        }
                    }
                }
            }
        }
        // the operator: every block into the blocks it joins
        let mut next: Vec<Option<Matrix>> = vec![None; work.len()];
        for (from, part) in work.iter().enumerate() {
            let Some(w) = part else {
                continue;
            };
            for (to, block) in operator.blocks[from].iter().enumerate() {
                let Some(block) = block else {
                    continue;
                };
                let product = block.matmul(w);
                match &mut next[to] {
                    Some(total) => {
                        for (slot, &value) in total.raw_mut().iter_mut().zip(product.raw()) {
                            *slot += value;
                        }
                    }
                    None => next[to] = Some(product),
                }
            }
        }
        // `e^{i H time}`
        for (to, part) in next.iter_mut().enumerate() {
            if let Some(w) = part {
                for (m, &energy) in self.diag.blocks()[to].evals.iter().enumerate() {
                    let phase = self.phase(energy, -time);
                    for column in 0..w.ncols() {
                        let value = w.get(m, column);
                        if value != Complex::ZERO {
                            w.set(m, column, value * phase);
                        }
                    }
                }
            }
        }
        next
    }

    /// `i^n` times the nested commutator of the intervals `g`, and the
    /// weight of its sum: the `2^n` ordered products
    /// `(-1)^|S| <A(T_j, j in S, the later first) B(T_0)
    /// A(T_j, j outside S)>`, the `T_j` of the intervals.
    fn response(&self, g: &[f64]) -> (Complex, f64) {
        let order = g.len();
        // `times[j]` is `T_j`
        let mut times = vec![0.0; order + 1];
        for j in (0..order).rev() {
            times[j] = g[j] + times[j + 1];
        }
        let mut sum = Complex::ZERO;
        let mut weight = 0.0f64;
        let mut list: Vec<(&Between, f64)> = Vec::with_capacity(order + 1);
        for subset in 0..(1usize << order) {
            list.clear();
            for j in (1..=order).rev() {
                if subset & (1 << (j - 1)) != 0 {
                    list.push((&self.a, times[j]));
                }
            }
            list.push((&self.b, times[0]));
            for (j, &time) in times.iter().enumerate().skip(1) {
                if subset & (1 << (j - 1)) == 0 {
                    list.push((&self.a, time));
                }
            }
            let (value, size) = self.average(&list);
            let sign = if subset.count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            sum += value.scale(sign);
            weight += size;
        }
        // `i^n`
        let factor = match order {
            1 => Complex::new(0.0, 1.0),
            2 => Complex::new(-1.0, 0.0),
            _ => Complex::new(0.0, -1.0),
        };
        (sum * factor, weight)
    }
}

/// Check the intervals `g` of a point: finite and positive.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an interval that is not finite or not
/// positive.
fn intervals(name: &str, index: usize, g: &[f64]) -> Result<(), Error> {
    for (j, &gap) in g.iter().enumerate() {
        if !gap.is_finite() || gap <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "nonlinear_response: {name}[{index}]: g_{} = {gap} is not finite and positive",
                j + 1
            )));
        }
    }
    Ok(())
}

/// The response functions of one order on the points, and the weight
/// of every sum.
fn evaluate(nested: &Nested, points: &[Vec<f64>]) -> (Vec<Complex>, Vec<f64>) {
    points.iter().map(|g| nested.response(g)).unzip()
}

/// The real parts of the response functions of the three orders: an
/// imaginary part above `REAL_TOLERANCE` times the scale is refused.
/// The scale is the larger of the largest real part and the largest
/// weight of a sum, a response function vanishing by symmetry being
/// rounding alone, its real part as much as its imaginary one.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an imaginary part above `REAL_TOLERANCE`
/// times the scale.
fn real(values: [Vec<Complex>; 3], weights: [Vec<f64>; 3]) -> Result<[Vec<f64>; 3], Error> {
    let scale = values
        .iter()
        .flatten()
        .zip(weights.iter().flatten())
        .map(|(value, &weight)| value.re.abs().max(weight))
        .fold(0.0, f64::max);
    let mut out: [Vec<f64>; 3] = Default::default();
    for order in 0..3 {
        for (index, value) in values[order].iter().enumerate() {
            let imag = value.im.abs();
            if imag > REAL_TOLERANCE * scale {
                return Err(Error::InvalidInput(format!(
                    "nonlinear_response: {}[{index}] is not real: {imag:e} over {scale:e}",
                    ORDERS[order]
                )));
            }
            out[order].push(value.re);
        }
    }
    Ok(out)
}

/// The nonlinear response functions of the observable `B = b` to the
/// perturbation `-E(t) A`, `A = a`, on the thermal state `thermal`, in
/// the time domain, `hbar = 1`:
///
/// `R^{(n)}(g_1, ..., g_n) = i^n <[[[B(T_0), A(T_1)], A(T_2)], ...,
/// A(T_n)]>`,
///
/// `T_0 = g_1 + ... + g_n`, `T_j = g_{j+1} + ... + g_n` and `T_n = 0`,
/// every `g_j > 0`: `g_1` the interval between `B` and the nearest
/// `A`, `g_n` the one between the two earliest `A`. The average is the
/// thermal one, `sum_n p_n <n| ... |n>`, a state masked by
/// `ThermalState::truncate` counting with the population zero. The
/// operators are taken at the time `0`, their coefficients held
/// constant; they must be Hermitian, the nested commutator of two
/// Hermitian operators times `i^n` being real on a thermal state, and
/// the real part is returned.
///
/// `first`, `second` and `third` list the intervals of the three
/// orders, a value returned per point. The first order is minus the
/// retarded response of `response`: `response(thermal, b, a)` gives
/// `<<B; A>>^R(t) = -i <[B(t), A]>` for `t > 0` and `R^{(1)}(g) = i
/// <[B(g), A]>`.
///
/// `diagonalized` is the diagonalization the thermal state was built
/// from, `thermal.diagonalized()`. The propagation is dense: both
/// operators between the eigenstates of every pair of blocks and the
/// vectors of the states of the largest block in every block, the
/// dimension of the whole diagonalization admitted by the dense budget
/// before anything is built.
///
/// # Errors
/// Returns `Error::InvalidInput` for an interval that is not finite and
/// positive, for a diagonalization of other blocks than the ones of
/// the thermal state, for an operator that is not Hermitian and for a
/// response function that is not real; `Error::CapacityExceeded` when
/// the dimension exceeds the dense budget; and the errors of
/// `Diagonalized::connect`.
pub fn nonlinear_response(
    thermal: &ThermalState,
    diagonalized: &Diagonalized,
    a: &Expr,
    b: &Expr,
    first: &[f64],
    second: &[[f64; 2]],
    third: &[[f64; 3]],
) -> Result<NonlinearResponse, Error> {
    let points: [Vec<Vec<f64>>; 3] = [
        first.iter().map(|&g| vec![g]).collect(),
        second.iter().map(|g| g.to_vec()).collect(),
        third.iter().map(|g| g.to_vec()).collect(),
    ];
    for (name, points) in ORDERS.iter().zip(&points) {
        for (index, g) in points.iter().enumerate() {
            intervals(name, index, g)?;
        }
    }
    let own = thermal.diagonalized();
    let same = diagonalized.blocks().len() == own.blocks().len()
        && diagonalized
            .blocks()
            .iter()
            .zip(own.blocks().iter())
            .all(|(block, own)| block.evals.len() == own.evals.len());
    if !same {
        return Err(Error::InvalidInput(
            "nonlinear_response: the diagonalization is not the one of the thermal state"
                .to_owned(),
        ));
    }
    // the budget: both operators between every pair of blocks, joined
    // or not, and the vectors of the largest block in every block, old
    // and new
    let sizes: Vec<usize> = diagonalized
        .blocks()
        .iter()
        .map(|block| block.basis.len())
        .collect();
    let total: usize = sizes.iter().sum();
    let largest = sizes.iter().copied().max().unwrap_or(0);
    ensure(
        dense(total, total, 2).saturating_add(dense(total, largest, 2)),
        DENSE_BUDGET,
    )?;
    let a = Between::of(diagonalized, a)?;
    let b = Between::of(diagonalized, b)?;
    a.check_hermitian("the operator a")?;
    b.check_hermitian("the operator b")?;
    let z_shift = thermal.shifted_partition_function();
    let nested = Nested {
        diag: diagonalized,
        populations: (0..diagonalized.blocks().len())
            .map(|block| {
                thermal
                    .weights(block)
                    .iter()
                    .map(|&weight| weight / z_shift)
                    .collect()
            })
            .collect(),
        a,
        b,
    };
    let mut values: [Vec<Complex>; 3] = Default::default();
    let mut weights: [Vec<f64>; 3] = Default::default();
    for order in 0..3 {
        let (found, size) = evaluate(&nested, &points[order]);
        values[order] = found;
        weights[order] = size;
    }
    let [first, second, third] = real(values, weights)?;
    Ok(NonlinearResponse {
        first,
        second,
        third,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::DiagOpts;
    use crate::models::{Exchange, Hopping, Lattice};
    use crate::ops::{Elem, Term};
    use crate::realtime::StateOpts;

    use crate::correlation::response;
    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::models::{heisenberg_lattice, hubbard_lattice};
    use crate::ops::{spin_sminus, spin_splus};
    use crate::realtime::evolve_state;
    use crate::testing::{fock_blocks, hubbard, thermal};

    /// The isotropic Heisenberg chain of `sites` spins `1/2`, the spin
    /// `i` the factor `i`: its space, its Hamiltonian and the ids of
    /// its spins.
    fn chain(sites: usize) -> (Space, Expr, Vec<FactorId>) {
        let lattice = Lattice::chain(sites, false).expect("the chain");
        let exchange = Exchange {
            j: vec![1.0],
            delta: vec![1.0],
            dm: vec![0.0],
            field: 0.0,
        };
        let model = heisenberg_lattice(&lattice, &exchange).expect("the chain");
        let ids = (0..sites).map(FactorId::new).collect();
        (model.space, model.hamiltonian, ids)
    }

    /// `S^x` of the spin: half the sum of the raising and the lowering
    /// operator.
    fn sx(site: FactorId) -> Expr {
        spin_splus(site).scale(Complex::from(0.5)) + spin_sminus(site).scale(Complex::from(0.5))
    }

    /// `S^x_i S^x_j` of two spins.
    fn sxsx(first: FactorId, second: FactorId) -> Expr {
        let mut terms = Vec::new();
        for a in [Elem::Splus(first), Elem::Sminus(first)] {
            for b in [Elem::Splus(second), Elem::Sminus(second)] {
                terms.push(Term::new(Complex::from(0.25), vec![a, b]));
            }
        }
        Expr::from_terms(terms)
    }

    /// The dense matrix of the operator on the whole space.
    fn whole_matrix(space: &Space, op: &Expr) -> Matrix {
        let whole = Sector::new(space, &[]).expect("the whole space");
        op.assemble(space, &whole, &whole, 0.0)
            .expect("the dense operator")
    }

    /// The operator in the eigenbasis `V` of the Hamiltonian,
    /// `V^dag O V`.
    fn in_eigenbasis(vectors: &Matrix, op: &Matrix) -> Matrix {
        vectors.adjoint().matmul(op).matmul(vectors)
    }

    /// `e^{i H time} O e^{-i H time}` in the eigenbasis of the
    /// energies `values`.
    fn at(op: &Matrix, values: &[f64], time: f64) -> Matrix {
        let phases: Vec<Complex> = values
            .iter()
            .map(|&energy| Complex::from_polar(1.0, energy * time))
            .collect();
        let mut out = Matrix::zeros_shape(op.nrows(), op.ncols());
        for m in 0..op.nrows() {
            for n in 0..op.ncols() {
                out.set(m, n, op.get(m, n) * phases[m] * phases[n].conj());
            }
        }
        out
    }

    /// `x - y`.
    fn difference(x: &Matrix, y: &Matrix) -> Matrix {
        let mut out = x.clone();
        for (slot, &value) in out.raw_mut().iter_mut().zip(y.raw()) {
            *slot -= value;
        }
        out
    }

    /// `R^{(n)}(g)` by its definition on dense matrices of the whole
    /// space: the operators in the eigenbasis of `h`, `O(T) = e^{i H T}
    /// O e^{-i H T}`, the nested commutators as matrix products, the
    /// average the trace against the diagonal density matrix, `i^n` in
    /// front.
    fn literal(h: &Matrix, a: &Matrix, b: &Matrix, beta: f64, g: &[f64]) -> Complex {
        let (values, vectors) = eigh(h).expect("the eigenvalues");
        let (a, b) = (in_eigenbasis(&vectors, a), in_eigenbasis(&vectors, b));
        let order = g.len();
        let mut times = vec![0.0; order + 1];
        for j in (0..order).rev() {
            times[j] = g[j] + times[j + 1];
        }
        // `B(T_0)`, then the commutator with `A(T_j)`, `j = 1 .. n`
        let mut nested = at(&b, &values, times[0]);
        for &time in &times[1..] {
            let operator = at(&a, &values, time);
            nested = difference(&nested.matmul(&operator), &operator.matmul(&nested));
        }
        // `Tr[rho X]`, `rho` diagonal in the eigenbasis
        let ground = values.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = values
            .iter()
            .map(|&energy| (-beta * (energy - ground)).exp())
            .collect();
        let norm: f64 = weights.iter().sum();
        let trace: Complex = weights
            .iter()
            .enumerate()
            .map(|(n, &weight)| nested.get(n, n).scale(weight / norm))
            .sum();
        let factor = match order {
            1 => Complex::new(0.0, 1.0),
            2 => Complex::new(-1.0, 0.0),
            _ => Complex::new(0.0, -1.0),
        };
        trace * factor
    }

    /// The thermal state of the spin chain `h` on the sectors of the
    /// total spin projection, the charge being twice the projection,
    /// `-2` per spin pointing down.
    fn spin_state(h: &Expr, space: &Space, sites: usize, beta: f64) -> ThermalState {
        let blocks: Vec<BlockBasis> = (0..=sites)
            .map(|down| {
                BlockBasis::Fock(
                    Sector::new(space, &[Charge::Sz2(sites as isize - 2 * down as isize)])
                        .expect("the sector"),
                )
            })
            .collect();
        let states: usize = blocks.iter().map(|block| block.len()).sum();
        assert_eq!(states, 1 << sites, "the sectors do not share the space out");
        let diag =
            diagonalize(h, space, &blocks, &DiagOpts::default()).expect("the diagonalization");
        ThermalState::new(diag, beta).expect("the thermal state")
    }

    /// A value of `nonlinear_response` against the definition `literal`
    /// takes on the same point, to `1e-12`, and not vanishing.
    fn near(h: &Matrix, a: &Matrix, b: &Matrix, beta: f64, g: &[f64], value: f64) {
        let expected = literal(h, a, b, beta, g);
        assert!(
            expected.im.abs() <= 1e-12,
            "{g:?}: the definition is not real, {}",
            expected.im
        );
        assert!(
            (value - expected.re).abs() <= 1e-12,
            "{g:?}: {value}, the definition {}",
            expected.re
        );
        assert!(value.abs() >= 1e-4, "{g:?}: {value:e} vanishes");
    }

    /// The two-level system `H_0 = Omega S^z`, `A = B = mu S^x`:
    /// `R^{(1)}(g) = 2 mu^2 w sin(Omega g)`, `R^{(2)} = 0` and
    /// `R^{(3)}(g_1, g_2, g_3) = -8 mu^4 w sin(Omega g_1) cos(Omega
    /// g_3)`, `w = tanh(beta Omega / 2)`. The numbers of the plan at
    /// `Omega = 1.3`, `mu = 1` to `1e-6`, the closed forms at the other
    /// points to `1e-12`, among them `(0.4, 0.35, 0.15)`: the cosine is
    /// the one of `g_3`, not the one of `g_2`.
    #[test]
    fn the_two_level_system_follows_its_closed_forms() {
        let (omega, mu) = (1.3, 1.0);
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("the space");
        let id = FactorId::new(0);
        let h = Expr::new(Complex::from(omega), vec![Elem::Sz(id)]);
        let a = Expr::new(Complex::from(mu), vec![Elem::Splus(id)])
            + Expr::new(Complex::from(mu), vec![Elem::Sminus(id)]);
        let first = [0.15, 0.4, 1.1, 2.3];
        let second = [[0.4, 0.2], [0.7, 0.9]];
        let third = [[0.4, 0.2, 0.2], [0.4, 0.35, 0.15], [0.9, 0.2, 0.7]];
        // the ground state, and `beta = 2`: the numbers of the plan
        for (beta, plan_first, plan_third) in
            [(40.0, 0.993760, -3.841440), (2.0, 0.856346, -3.310258)]
        {
            let state = spin_state(&h, &space, 1, beta);
            let found = nonlinear_response(
                &state,
                state.diagonalized(),
                &a,
                &a,
                &first,
                &second,
                &third,
            )
            .expect("the response functions");
            assert_eq!(
                (found.first.len(), found.second.len(), found.third.len()),
                (4, 2, 3)
            );
            assert!(
                (found.first[1] - plan_first).abs() <= 1e-6,
                "beta = {beta}: R1(0.4) = {}",
                found.first[1]
            );
            assert!(
                (found.third[0] - plan_third).abs() <= 1e-6,
                "beta = {beta}: R3(0.4, 0.2, 0.2) = {}",
                found.third[0]
            );
            let w = (beta * omega / 2.0).tanh();
            for (g, &value) in first.iter().zip(&found.first) {
                let expected = 2.0 * mu * mu * w * (omega * g).sin();
                assert!(
                    (value - expected).abs() <= 1e-12,
                    "beta = {beta}: R1({g}) = {value}, the closed form {expected}"
                );
            }
            // the half turn about `S^z` turns `S^x` into `-S^x`: the
            // even order vanishes
            for (index, value) in found.second.iter().enumerate() {
                assert!(
                    value.abs() <= 1e-14,
                    "beta = {beta}: R2{:?} = {value:e}",
                    second[index]
                );
            }
            for (g, &value) in third.iter().zip(&found.third) {
                let expected = -8.0 * mu.powi(4) * w * (omega * g[0]).sin() * (omega * g[2]).cos();
                assert!(
                    (value - expected).abs() <= 1e-12,
                    "beta = {beta}: R3{g:?} = {value}, the closed form {expected}"
                );
            }
        }
    }

    /// The chain of six spins with `A = S^x_0 S^x_1` and
    /// `B = S^x_2 S^x_3`: the operators join the sectors of `S^z` two
    /// apart and are even under the half turn about `S^x`, so that no
    /// order vanishes; the three orders against the definition on dense
    /// matrices of the whole space. The responses are small, `5e-4` to
    /// `5e-3`, rounding being `1e-15`.
    #[test]
    fn the_three_orders_are_the_nested_commutators() {
        let (space, h, ids) = chain(6);
        let (a, b) = (sxsx(ids[0], ids[1]), sxsx(ids[2], ids[3]));
        let beta = 1.7;
        let state = spin_state(&h, &space, 6, beta);
        let first = [0.5, 1.1];
        let second = [[0.4, 0.25], [0.9, 0.6], [0.5, 0.6]];
        let third = [[0.7, 0.15, 0.5], [0.6, 0.25, 0.4], [0.4, 0.3, 0.2]];
        let found = nonlinear_response(
            &state,
            state.diagonalized(),
            &a,
            &b,
            &first,
            &second,
            &third,
        )
        .expect("the response functions");
        let (h, a, b) = (
            whole_matrix(&space, &h),
            whole_matrix(&space, &a),
            whole_matrix(&space, &b),
        );
        for (g, &value) in first.iter().zip(&found.first) {
            near(&h, &a, &b, beta, &[*g], value);
        }
        for (g, &value) in second.iter().zip(&found.second) {
            near(&h, &a, &b, beta, g, value);
        }
        for (g, &value) in third.iter().zip(&found.third) {
            near(&h, &a, &b, beta, g, value);
        }
    }

    /// The Hubbard dimer with `A = c_0 + c_0^dag` and
    /// `B = c_1 + c_1^dag`: odd operators joining the sectors of the
    /// particle number, the even order vanishing and the odd ones not;
    /// against the definition on dense matrices of the whole space.
    #[test]
    fn odd_operators_joining_the_blocks_are_propagated() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.3);
        let hop = |mode: usize| {
            Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
                + Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
        };
        let (a, b) = (hop(0), hop(2));
        let beta = 2.3;
        let state = thermal(&h, &space, beta);
        let first = [0.35];
        let third = [[0.4, 0.3, 0.2], [0.8, 0.1, 0.5]];
        let found = nonlinear_response(
            &state,
            state.diagonalized(),
            &a,
            &b,
            &first,
            &[[0.4, 0.3]],
            &third,
        )
        .expect("the response functions");
        // three odd operators change the particle number by an odd
        // number: the trace over its eigenstates vanishes
        assert!(found.second[0].abs() <= 1e-14, "{}", found.second[0]);
        let (h, a, b) = (
            whole_matrix(&space, &h),
            whole_matrix(&space, &a),
            whole_matrix(&space, &b),
        );
        for (g, &value) in first.iter().zip(&found.first) {
            near(&h, &a, &b, beta, &[*g], value);
        }
        for (g, &value) in third.iter().zip(&found.third) {
            near(&h, &a, &b, beta, g, value);
        }
    }

    /// `A = S^x_0` and `B = S^x_1`: three spin flips at the second
    /// order, which vanishes by the conservation of `S^z` on every
    /// point asked for; the function is rounding then, its real part as
    /// much as its imaginary one, and is returned, not refused, while
    /// the odd orders, two and four flips, are `1e-2` to `1e-1` and
    /// against the definition.
    #[test]
    fn an_order_vanishing_by_symmetry_is_returned() {
        let (space, h, ids) = chain(6);
        let (a, b) = (sx(ids[0]), sx(ids[1]));
        let beta = 1.7;
        let state = spin_state(&h, &space, 6, beta);
        let first = [0.3, 1.1];
        let second = [[0.3, 0.5], [0.7, 0.2]];
        let third = [[0.4, 0.3, 0.2], [0.5, 0.15, 0.1]];
        let found = nonlinear_response(
            &state,
            state.diagonalized(),
            &a,
            &b,
            &first,
            &second,
            &third,
        )
        .expect("the response functions");
        for value in found.second {
            assert!(value.abs() <= 1e-14, "{value:e}");
        }
        let (h, a, b) = (
            whole_matrix(&space, &h),
            whole_matrix(&space, &a),
            whole_matrix(&space, &b),
        );
        for (g, &value) in first.iter().zip(&found.first) {
            near(&h, &a, &b, beta, &[*g], value);
        }
        for (g, &value) in third.iter().zip(&found.third) {
            near(&h, &a, &b, beta, g, value);
        }
    }

    /// The first order is minus the retarded response of `response`,
    /// both public: on the two-level system the Laplace transform of
    /// `-R^{(1)}`, taken by Simpson's rule, is `<<B; A>>^R(omega + i
    /// eta)`.
    #[test]
    fn the_first_order_is_minus_the_retarded_response() {
        let (omega, eta, mu) = (1.3, 0.5, 1.0);
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("the space");
        let id = FactorId::new(0);
        let h = Expr::new(Complex::from(omega), vec![Elem::Sz(id)]);
        let a = Expr::new(Complex::from(mu), vec![Elem::Splus(id)])
            + Expr::new(Complex::from(mu), vec![Elem::Sminus(id)]);
        let state = spin_state(&h, &space, 1, 2.0);
        let retarded = response(&state, &a, &a).expect("the response");
        // `-R^{(1)}` on the grid of the rule, from its second point:
        // the first one is `g = 0`, not taken by the function, where
        // `R^{(1)}(0) = i <[A, A]>` vanishes
        let (step, steps) = (0.005, 12_000);
        let grid: Vec<f64> = (1..=steps).map(|k| k as f64 * step).collect();
        let found = nonlinear_response(&state, state.diagonalized(), &a, &a, &grid, &[], &[])
            .expect("the response functions");
        for w in [0.0, 0.8] {
            let mut sum = Complex::ZERO;
            for (k, &g) in grid.iter().enumerate() {
                let point = k + 1;
                let weight = if point == steps {
                    1.0
                } else if point % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                let amplitude = -found.first[k] * weight * (-eta * g).exp();
                sum += Complex::from_polar(amplitude, w * g);
            }
            let expected = retarded.retarded(&[w], eta).expect("the retarded response")[0];
            let gap = (sum.scale(step / 3.0) - expected).abs();
            assert!(gap <= 1e-8, "omega = {w}: {gap:e} against {expected}");
        }
    }

    /// What cannot be evaluated is refused: an interval that is zero,
    /// negative or not finite, an operator that is not Hermitian and a
    /// diagonalization of other blocks than the thermal state, the
    /// message naming the point, the operator or the diagonalization.
    #[test]
    fn what_cannot_be_evaluated_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.3);
        let state = thermal(&h, &space, 5.0);
        let diag = state.diagonalized();
        let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let refused = |error: Error, text: &str| match error {
            Error::InvalidInput(message) => {
                assert!(
                    message.starts_with("nonlinear_response:") && message.contains(text),
                    "{message}"
                );
            }
            error => panic!("another refusal: {error}"),
        };
        refused(
            nonlinear_response(&state, diag, &number, &number, &[0.0], &[], &[])
                .expect_err("the interval zero"),
            "first[0]",
        );
        refused(
            nonlinear_response(&state, diag, &number, &number, &[], &[[0.3, -0.1]], &[])
                .expect_err("a negative interval"),
            "second[0]",
        );
        refused(
            nonlinear_response(
                &state,
                diag,
                &number,
                &number,
                &[],
                &[],
                &[[0.2, f64::NAN, 0.3]],
            )
            .expect_err("an interval that is not finite"),
            "third[0]",
        );
        refused(
            nonlinear_response(&state, diag, &number, &number, &[f64::INFINITY], &[], &[])
                .expect_err("an infinite interval"),
            "first[0]",
        );
        // a creation operator alone is not Hermitian
        let create = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        refused(
            nonlinear_response(&state, diag, &create, &number, &[0.4], &[], &[])
                .expect_err("the perturbation is not Hermitian"),
            "the operator a is not Hermitian",
        );
        refused(
            nonlinear_response(&state, diag, &number, &create, &[0.4], &[], &[])
                .expect_err("the observable is not Hermitian"),
            "the operator b is not Hermitian",
        );
        // the diagonalization of other blocks
        let blocks = fock_blocks(&space);
        let other = diagonalize(&h, &space, &blocks[..1], &DiagOpts::default()).expect("one block");
        refused(
            nonlinear_response(&state, &other, &number, &number, &[0.4], &[], &[])
                .expect_err("another diagonalization"),
            "not the one of the thermal state",
        );
    }

    /// Five fermions of spin up and a boson of the occupations
    /// `0 ..= 999`, in the sectors of two fermions and a fixed boson
    /// occupation: a thousand blocks of ten states, ten thousand states
    /// in all. The matrices of the two operators between every pair of
    /// blocks exceed the dense budget, and nothing is built.
    #[test]
    fn a_dimension_above_the_budget_is_refused() {
        let mut factors: Vec<Factor> = (0..5)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect();
        factors.push(Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 999,
        });
        let space = Space::new(factors).expect("the space");
        let boson = FactorId::new(5);
        let h = Expr::from_terms(
            (0..6)
                .map(|mode| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(mode))]))
                .collect(),
        );
        let blocks: Vec<BlockBasis> = (0..=999)
            .map(|n| {
                BlockBasis::Fock(
                    Sector::new(&space, &[Charge::NUp(2), Charge::NBoson(boson, n)])
                        .expect("the sector"),
                )
            })
            .collect();
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("the blocks");
        assert_eq!(diag.blocks().len(), 1000);
        let state = ThermalState::new(diag, 5.0).expect("the state");
        let number = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let error = nonlinear_response(
            &state,
            state.diagonalized(),
            &number,
            &number,
            &[0.4],
            &[],
            &[],
        )
        .expect_err("above the budget");
        let requested = dense(10_000, 10_000, 2) + dense(10_000, 10, 2);
        let told = matches!(
            error,
            Error::CapacityExceeded { requested: found, limit }
                if found == requested && limit == DENSE_BUDGET
        );
        assert!(told, "{error}");
    }

    /// The Gauss-Legendre rule of three or five points on `[0, 1]`: its
    /// nodes and its weights.
    fn gauss(order: usize) -> (&'static [f64], &'static [f64]) {
        const THREE: (&[f64], &[f64]) = (
            &[0.1127016653792583, 0.5, 0.8872983346207417],
            &[5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0],
        );
        const FIVE: (&[f64], &[f64]) = (
            &[
                0.04691007703066802,
                0.23076534494715845,
                0.5,
                0.7692346550528415,
                0.9530899229693319,
            ],
            &[
                0.11846344252809454,
                0.23931433524968324,
                0.28444444444444444,
                0.23931433524968324,
                0.11846344252809454,
            ],
        );
        match order {
            3 => THREE,
            _ => FIVE,
        }
    }

    /// The width of the cells of the pulse of the driven ring.
    const CELL: f64 = 0.5;

    /// The coefficients of the perturbation series in `- lambda E(t) A`,
    /// the convolution of the response functions with the pulse `pulse`
    /// of the cells of width `CELL`,
    /// `L_n(t) = int R^{(n)}(g) prod_j E(t - s_j) dg` over the ordered
    /// times `0 < g_j`, `s_j = g_1 + ... + g_j`, at `t` the end of the
    /// last cell of `pulse`. The third order is left out when `third`
    /// is `None`.
    ///
    /// The cells carry Gauss-Legendre rules, five points for the first
    /// two orders and the points of `third` for the last one. A cell
    /// cut by the order `s_1 < s_2 < ...` is mapped from the reference
    /// cube by `x_j = x_{j-1} + (1 - x_{j-1}) y_j` between two cells of
    /// one index, the response function being smooth there.
    fn convolutions(
        state: &ThermalState,
        diag: &Diagonalized,
        a: &Expr,
        b: &Expr,
        pulse: &[f64],
        third: Option<usize>,
    ) -> (f64, f64, Option<f64>) {
        let cells = pulse.len();
        // the abscissa `x_j` of a cell and the Jacobian of the map: the
        // order kept inside one cell, free between two cells
        let spread = |same: bool, before: f64, y: f64| -> (f64, f64) {
            if same {
                (before + (1.0 - before) * y, 1.0 - before)
            } else {
                (y, 1.0)
            }
        };
        let mut points1 = Vec::new();
        let mut scale1 = Vec::new();
        {
            let (nodes, weights) = gauss(5);
            for (k, &held) in pulse.iter().enumerate() {
                for (y, w) in nodes.iter().zip(weights) {
                    points1.push((cells - k) as f64 * CELL - y * CELL);
                    scale1.push(w * CELL * held);
                }
            }
        }
        let mut points2 = Vec::new();
        let mut scale2 = Vec::new();
        {
            let (nodes, weights) = gauss(5);
            for k1 in 0..cells {
                for k2 in k1..cells {
                    for (y1, w1) in nodes.iter().zip(weights) {
                        for (y2, w2) in nodes.iter().zip(weights) {
                            let (x2, j2) = spread(k1 == k2, *y1, *y2);
                            let (s1, s2) = ((k1 as f64 + y1) * CELL, (k2 as f64 + x2) * CELL);
                            points2.push([s1, s2 - s1]);
                            scale2.push(
                                CELL * CELL
                                    * j2
                                    * w1
                                    * w2
                                    * pulse[cells - 1 - k1]
                                    * pulse[cells - 1 - k2],
                            );
                        }
                    }
                }
            }
        }
        let mut points3 = Vec::new();
        let mut scale3 = Vec::new();
        if let Some(order) = third {
            let (nodes, weights) = gauss(order);
            for k1 in 0..cells {
                for k2 in k1..cells {
                    for k3 in k2..cells {
                        for (y1, w1) in nodes.iter().zip(weights) {
                            for (y2, w2) in nodes.iter().zip(weights) {
                                let (x2, j2) = spread(k1 == k2, *y1, *y2);
                                for (y3, w3) in nodes.iter().zip(weights) {
                                    let (x3, j3) = spread(k2 == k3, x2, *y3);
                                    let (s1, s2, s3) = (
                                        (k1 as f64 + y1) * CELL,
                                        (k2 as f64 + x2) * CELL,
                                        (k3 as f64 + x3) * CELL,
                                    );
                                    points3.push([s1, s2 - s1, s3 - s2]);
                                    scale3.push(
                                        CELL * CELL
                                            * CELL
                                            * j2
                                            * j3
                                            * w1
                                            * w2
                                            * w3
                                            * pulse[cells - 1 - k1]
                                            * pulse[cells - 1 - k2]
                                            * pulse[cells - 1 - k3],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let found = nonlinear_response(state, diag, a, b, &points1, &points2, &points3)
            .expect("the response functions");
        let l1: f64 = scale1
            .iter()
            .zip(&found.first)
            .map(|(scale, &value)| scale * value)
            .sum();
        let l2: f64 = scale2
            .iter()
            .zip(&found.second)
            .map(|(scale, &value)| scale * value)
            .sum();
        let l3: f64 = scale3
            .iter()
            .zip(&found.third)
            .map(|(scale, &value)| scale * value)
            .sum();
        (l1, l2, third.map(|_| l3))
    }

    /// The driven ring against the perturbation series of
    /// `nonlinear_response`: the three-site Hubbard ring at the flux
    /// `0.2`, where the two-electron ground state is a unique singlet,
    /// started in that state, under `H_0 - lambda E(t) A` with `A` the
    /// hopping over a bond, `B` the double occupancy of a site and the
    /// Gaussian `E(t) = lambda exp[-(t - 3)^2]` given to `evolve_state`
    /// at the midpoints of the steps of `0.5`. The perturbation series
    /// of `evolve_state` is the series of the sampled pulse, the
    /// commutators integrated over a step expanding the exponential of
    /// its Hamiltonian, so that
    /// `<B(t)> = B_0 + lambda L_1(t) + lambda^2 L_2(t) + lambda^3
    /// L_3(t) + ...`, `L_n` the convolution of `R^{(n)}` with the
    /// sampled pulse:
    ///
    /// `(B(lambda) + B(-lambda) - 2 B_0) / (2 lambda^2) = L_2 + lambda^2
    /// L_4 + ...`, `(B(lambda) - B(-lambda)) / (2 lambda) = L_1 +
    /// lambda^2 L_3 + ...` and `L_3` taken as `(odd - L_1) / lambda^2 =
    /// L_3 + lambda^2 L_5 + ...`.
    ///
    /// For `lambda = 0.02` and `0.01` the coefficients are within `1e-3`
    /// of the convolutions, relative; the residual at `0.02` is four
    /// times the one at `0.01`, to one percent; the Richardson
    /// extrapolation `[4 x(0.01) - x(0.02)] / 3` is within `1e-5`; and
    /// the step halved leaves `<B>` to `1e-8`.
    #[test]
    fn the_response_functions_are_the_perturbation_series() {
        let ring = Lattice::chain(3, true).expect("the ring");
        let hopping = Hopping {
            t: vec![0.25],
            flux: 0.2,
        };
        let model = hubbard_lattice(&ring, &hopping, &[0.5; 3], 0.0).expect("the model");
        let (space, h) = (&model.space, &model.hamiltonian);
        // two electrons of no spin projection: the sector of the singlet
        let sector = Sector::new(space, &[Charge::NFermion(2), Charge::Sz2(0)]).expect("sector");
        let basis = BlockBasis::Fock(sector);
        let diag = diagonalize(h, space, std::slice::from_ref(&basis), &DiagOpts::default())
            .expect("the diagonalization");
        // the ground state: `beta = 200` leaves `1e-20` of the first
        // excited state
        let state = ThermalState::new(diag, 200.0).expect("the state");
        assert!(state.weights(0)[1] < 1e-16, "{:?}", state.weights(0));
        let held = state.diagonalized();
        let psi: Vec<Complex> = (0..basis.len())
            .map(|i| held.blocks()[0].evecs.get(i, 0))
            .collect();
        let mode = |site: usize, spin: Spin| model.mode_of(site, 0, spin);
        let mut terms = Vec::new();
        for spin in [Spin::Up, Spin::Down] {
            let (p, q) = (mode(0, spin), mode(1, spin));
            terms.push(Term::new(
                Complex::from(0.5),
                vec![Elem::Create(p), Elem::Annihilate(q)],
            ));
            terms.push(Term::new(
                Complex::from(0.5),
                vec![Elem::Create(q), Elem::Annihilate(p)],
            ));
        }
        let a = Expr::from_terms(terms);
        let b = Expr::new(
            Complex::ONE,
            vec![
                Elem::Number(mode(1, Spin::Up)),
                Elem::Number(mode(1, Spin::Down)),
            ],
        );
        // the Gaussian at the midpoints of twelve cells: the drive
        let pulse: Vec<f64> = (0..12)
            .map(|k| {
                let mid = (k as f64 + 0.5) * CELL - 3.0;
                (-mid * mid).exp()
            })
            .collect();
        // `<B(t)>` on every cell under the drive of strength `lambda`,
        // sampled by the step `dt`
        let driven = |lambda: f64, dt: f64| -> Vec<f64> {
            let sub = (CELL / dt) as usize;
            let steps: Vec<Expr> = (0..12 * sub)
                .map(|k| h.clone() + a.clone().scale(Complex::from(-lambda * pulse[k / sub])))
                .collect();
            let opts = StateOpts {
                observables: vec![b.clone()],
                ..StateOpts::default()
            };
            let run =
                evolve_state(space, &steps, &basis, &psi, dt, sub, &opts).expect("the evolution");
            assert!(run.norm_error <= 1e-12, "{}", run.norm_error);
            run.expectations[0].iter().map(|value| value.re).collect()
        };
        let zero = driven(0.0, CELL);
        let lambdas = [0.02, 0.01];
        let plus: Vec<Vec<f64>> = lambdas.iter().map(|&lambda| driven(lambda, CELL)).collect();
        let minus: Vec<Vec<f64>> = lambdas
            .iter()
            .map(|&lambda| driven(-lambda, CELL))
            .collect();
        // the extracted coefficient against the convolution: within
        // `1e-3` at either `lambda`, its residual quartered, the
        // Richardson extrapolation within `1e-5`
        let series = |found: &[f64], exact: f64, t: f64, name: &str| {
            for (k, &lambda) in lambdas.iter().enumerate() {
                let gap = (found[k] - exact).abs();
                assert!(
                    gap <= 1e-3 * exact.abs(),
                    "t = {t}: {name} at lambda = {lambda} off by {gap:e}, {exact:e}"
                );
            }
            let ratio = (found[0] - exact) / (found[1] - exact);
            assert!(
                (ratio - 4.0).abs() <= 0.04,
                "t = {t}: {name}: the residual at 0.02 is {ratio:.4} times the one at 0.01"
            );
            let extrapolated = (4.0 * found[1] - found[0]) / 3.0;
            let gap = (extrapolated - exact).abs();
            assert!(
                gap <= 1e-5 * exact.abs(),
                "t = {t}: {name}: the extrapolation off by {gap:e}, {exact:e}"
            );
        };
        // the third order up to `t = 4`: its convolution is the dear
        // one
        for (cells, third) in [(7, Some(3)), (8, Some(3)), (10, None)] {
            let t = cells as f64 * CELL;
            let reference = convolutions(&state, held, &a, &b, &pulse[..cells], third);
            let odd: Vec<f64> = lambdas
                .iter()
                .enumerate()
                .map(|(k, &lambda)| (plus[k][cells] - minus[k][cells]) / (2.0 * lambda))
                .collect();
            let even: Vec<f64> = lambdas
                .iter()
                .enumerate()
                .map(|(k, &lambda)| {
                    (plus[k][cells] + minus[k][cells] - 2.0 * zero[cells]) / (2.0 * lambda * lambda)
                })
                .collect();
            series(&even, reference.1, t, "L2");
            if let Some(l3) = reference.2 {
                let extracted: Vec<f64> = odd
                    .iter()
                    .zip(lambdas)
                    .map(|(value, lambda)| (value - reference.0) / (lambda * lambda))
                    .collect();
                series(&extracted, l3, t, "L3");
            }
        }
        // the step halved
        for (k, &lambda) in lambdas.iter().enumerate() {
            let fine = driven(lambda, 0.5 * CELL);
            let change = fine
                .iter()
                .zip(&plus[k])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(change <= 1e-8, "lambda = {lambda}: {change:e}");
        }
    }
}
