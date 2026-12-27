//
// Project : RustED (风荷)
// File    : src/realtime/operator_contractions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operator contractions, expectations and correlators of an evolution
//

use std::borrow::Cow;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::realtime::OperatorEvolution;

impl OperatorEvolution {
    /// The stored blocks of the tracked operator `op` at `t_n`.
    fn blocks(&self, op: usize, n: usize) -> Result<&[Option<DenseMat>], Error> {
        if op >= self.history.len() {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: there is no operator {op}"
            )));
        }
        self.check_time_index(n)?;
        Ok(&self.history[op][n])
    }

    /// Check a time index even where a causal function vanishes.
    pub(crate) fn check_time_index(&self, n: usize) -> Result<(), Error> {
        if n > self.nsteps {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: the time index {n} is beyond the {} steps",
                self.nsteps
            )));
        }
        Ok(())
    }

    /// `sum over the pairs of sum_ij w_ij x_ij conj(y_ij)`, the weight
    /// of the row block or of the column block.
    pub(crate) fn contract(
        &self,
        op: usize,
        n: usize,
        np: usize,
        column: bool,
    ) -> Result<Complex, Error> {
        let x = self.blocks(op, n)?;
        let y = self.blocks(op, np)?;
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(x), Some(y)) = (&x[k], &y[k]) {
                for (i, &wi) in self.weights[p].iter().enumerate() {
                    for (j, &wj) in self.weights[q].iter().enumerate() {
                        let z = x.get(i, j) * y.get(i, j).conj();
                        acc += z.scale(if column { wj } else { wi });
                    }
                }
            }
        }
        Ok(acc)
    }

    /// The imaginary time `tau` of the mixed branches, in `[0, beta]`.
    fn check_tau(&self, tau: f64) -> Result<(), Error> {
        if !tau.is_finite() || tau < 0.0 || tau > self.beta {
            return Err(Error::InvalidInput(format!(
                "OperatorEvolution: tau must lie in [0, beta] = [0, {}], got {tau}",
                self.beta
            )));
        }
        Ok(())
    }

    /// `sum over the pairs of sum_ij x_ij conj(y_ij)` weighted by
    /// `e^{-(beta - tau) e}` on the rows and `e^{-tau e}` on the
    /// columns, the other way round for `transpose`: the kernel of the
    /// mixed branches, `c(t_n)` on the rows and `c^dag` at `t = 0` on
    /// the columns.
    pub(crate) fn mixed(
        &self,
        op: usize,
        n: usize,
        tau: f64,
        transpose: bool,
    ) -> Result<Complex, Error> {
        self.check_tau(tau)?;
        let x = self.blocks(op, n)?;
        let y = self.blocks(op, 0)?;
        let weight = |s: f64| -> Vec<Vec<f64>> {
            self.shifted
                .iter()
                .map(|e| e.iter().map(|&e| (-s * e).exp()).collect())
                .collect()
        };
        let (late, early) = (weight(self.beta - tau), weight(tau));
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(x), Some(y)) = (&x[k], &y[k]) {
                let (rows, cols) = if transpose {
                    (&early[p], &late[q])
                } else {
                    (&late[p], &early[q])
                };
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &col) in cols.iter().enumerate() {
                        acc += (x.get(i, j) * y.get(i, j).conj()).scale(row * col);
                    }
                }
            }
        }
        Ok(acc)
    }

    /// `Tr[rho0 A_1 ... A_m]` of the tracked operators `chain`, each
    /// `(operator, time, dagger)` in the order of the product: the
    /// stored operator at `t_n`, its adjoint for `dagger`. The blocks of
    /// the operators are multiplied along the chains of blocks and
    /// traced, with the weights of the block they return to, over the
    /// chains that close.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty chain, an operator or
    /// a time out of range.
    pub(crate) fn chain(&self, chain: &[(usize, usize, bool)]) -> Result<Complex, Error> {
        if chain.is_empty() {
            return Err(Error::InvalidInput(
                "OperatorEvolution::chain: no operator".to_owned(),
            ));
        }
        // the open chains `(first block, last block, product)`
        let mut open: Vec<(usize, usize, DenseMat)> = Vec::new();
        for (position, &(op, n, dagger)) in chain.iter().enumerate() {
            let blocks = self.blocks(op, n)?;
            let mut next: Vec<(usize, usize, DenseMat)> = Vec::new();
            for (k, &(p, q)) in self.pairs.iter().enumerate() {
                let Some(block) = &blocks[k] else {
                    continue;
                };
                // the adjoint of a block takes the pair `(q, p)`
                let (rows, cols, part): (usize, usize, Cow<DenseMat>) = if dagger {
                    (q, p, Cow::Owned(block.adjoint()))
                } else {
                    (p, q, Cow::Borrowed(block))
                };
                if position == 0 {
                    next.push((rows, cols, part.into_owned()));
                    continue;
                }
                for (first, last, product) in &open {
                    if *last == rows {
                        next.push((*first, cols, product.matmul(&part)));
                    }
                }
            }
            open = next;
        }
        let mut acc = Complex::ZERO;
        for (first, last, product) in &open {
            if first == last {
                for (i, &w) in self.weights[*first].iter().enumerate() {
                    acc += product.get(i, i).scale(w);
                }
            }
        }
        Ok(acc * Complex::from(1.0 / self.z_shift))
    }

    /// `<A(t_n)> = Tr[rho0 W_n^dag A W_n]` at `t_n = n dt` of the
    /// observable `index`, an arbitrary finite matrix that need not be
    /// Hermitian.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when there is no such observable
    /// or the time index is beyond the steps.
    pub fn expectation(&self, index: usize, n: usize) -> Result<Complex, Error> {
        let op = self
            .modes
            .len()
            .checked_add(index)
            .filter(|op| *op < self.history.len())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "OperatorEvolution::expectation: there is no observable {index}"
                ))
            })?;
        let blocks = self.blocks(op, n)?;
        let mut acc = Complex::ZERO;
        for (k, &(p, q)) in self.pairs.iter().enumerate() {
            if let (Some(block), true) = (&blocks[k], p == q) {
                for (i, &w) in self.weights[p].iter().enumerate() {
                    acc += block.get(i, i).scale(w);
                }
            }
        }
        Ok(acc * Complex::from(1.0 / self.z_shift))
    }

    /// `<X_1(t_{n_1}) ... X_m(t_{n_m})>` over the initial state, the
    /// observables of `chain` in the order of the product: each
    /// `(observable, time, dagger)` names a tracked observable by the
    /// index it has in `OperatorEvolution::expectation`, at the time
    /// `t_n`, taken as its adjoint for `dagger`. A two-time correlator is
    /// a chain of two, as `<X_1(t_n) X_2(t_np)>`; the Green's functions of
    /// the modes are `OperatorEvolution::greens_gtr` and the others.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty chain, an observable or
    /// a time out of range.
    pub fn correlator(&self, chain: &[(usize, usize, bool)]) -> Result<Complex, Error> {
        if chain.is_empty() {
            return Err(Error::InvalidInput(
                "OperatorEvolution::correlator: no observable".to_owned(),
            ));
        }
        let first = self.modes.len();
        let ops = chain
            .iter()
            .map(|&(index, n, dagger)| {
                let op = first
                    .checked_add(index)
                    .filter(|op| *op < self.history.len());
                op.map(|op| (op, n, dagger)).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "OperatorEvolution::correlator: there is no observable {index}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.chain(&ops)
    }
}
