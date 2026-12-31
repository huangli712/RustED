//
// Project : RustED (风荷)
// File    : src/atomic/coulomb.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Coulomb interaction of atomic shells given by Slater
//           integrals, as a two-body tensor
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::atomic::slater::SlaterShells;
use crate::error::Error;

use crate::atomic::angular::gaunt;
use crate::atomic::harmonics::real_order;
use crate::atomic::slater::pair_integrals;

/// The largest angular momentum of a shell, that up to which the Gaunt
/// coefficients are verified.
const LMAX: usize = 4;

/// The direct and the exchange integrals of a pair of shells.
type Integrals<'a> = Option<(&'a [f64], &'a [f64])>;

/// A Gaunt block of a degree: `block[a][b][m]` for an orbital `a` of a
/// shell, an orbital `b` of another and the `m`-th real harmonic.
type Block = Vec<Vec<Vec<f64>>>;

/// The Coulomb interaction of `order` spin orbitals,
/// `U_{ijkl} = <ij| V |kl>`, row-major in `(i, j, k, l)`: two electrons
/// in the spin orbitals `i` and `j`, scattered into `k` and `l`, its
/// `order^4` elements finite. Built by `new`, `from_slater` or
/// `from_kanamori`; the expression of the interaction is `Expr::from_coulomb`.
#[derive(Clone, Debug, PartialEq)]
pub struct CoulombTensor {
    /// The number of spin orbitals.
    pub(crate) order: usize,

    /// The `order^4` elements.
    pub(crate) u: Vec<Complex>,
}

impl CoulombTensor {
    /// The Coulomb interaction of `order` spin orbitals from its
    /// `order^4` elements `U_{ijkl}`, row-major in `(i, j, k, l)`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for no spin orbital, a number of
    /// elements other than `order^4` and an element that is not finite.
    pub fn new(order: usize, u: Vec<Complex>) -> Result<CoulombTensor, Error> {
        let refuse = |what: String| Error::InvalidInput(format!("CoulombTensor::new: {what}"));
        if order == 0 {
            return Err(refuse("at least one spin orbital".to_owned()));
        }
        let count = order
            .checked_pow(4)
            .ok_or_else(|| refuse(format!("the order {order} to the fourth is beyond a usize")))?;
        if u.len() != count {
            return Err(refuse(format!(
                "the order {order} takes {count} elements, got {}",
                u.len()
            )));
        }
        if u.iter().any(|z| !z.is_finite()) {
            return Err(refuse("an element is not finite".to_owned()));
        }
        Ok(CoulombTensor { order, u })
    }

    /// The number of spin orbitals.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The `order^4` elements `U_{ijkl}`, row-major in `(i, j, k, l)`.
    pub fn elements(&self) -> &[Complex] {
        &self.u
    }

    /// `U_{ijkl}`, `None` for an index not below `order`.
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> Option<Complex> {
        let n = self.order;
        (i < n && j < n && k < n && l < n).then(|| self.u[((i * n + j) * n + k) * n + l])
    }

    /// The Coulomb interaction of the `shells` given by their Slater
    /// integrals. The spin orbitals are the shells one after the other,
    /// the orbitals of a shell in the order of EDRIXS, the spin up
    /// then down: the spin orbital `2 a + s`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a shell of an angular momentum
    /// above 4, a list of integrals of the wrong length or holding a
    /// value that is not finite, a pair of shells that is not two
    /// distinct shells or that is listed twice.
    pub fn from_slater(shells: &SlaterShells) -> Result<CoulombTensor, Error> {
        let pairs = checked_pairs(shells)?;
        // the direct and the exchange integrals of the shells `p` and
        // `q`, the same within a shell
        let pair = |p: usize, q: usize| -> Integrals {
            if p == q {
                Some((&shells.shells[p].f, &shells.shells[p].f))
            } else {
                pairs[p.min(q)][p.max(q)]
            }
        };

        // the spin orbitals: the shell, the orbital and the spin of each
        let ell: Vec<usize> = shells.shells.iter().map(|shell| shell.l).collect();
        let (mut shell, mut orbital, mut spin): (Vec<usize>, Vec<usize>, Vec<usize>) =
            (Vec::new(), Vec::new(), Vec::new());
        for (p, &lp) in ell.iter().enumerate() {
            for a in 0..2 * lp + 1 {
                for s in 0..2 {
                    shell.push(p);
                    orbital.push(a);
                    spin.push(s);
                }
            }
        }
        let order = shell.len();
        let kernel = Kernel::of(&ell);

        let mut u = vec![Complex::ZERO; order.pow(4)];
        for i in 0..order {
            for j in 0..order {
                for k in 0..order {
                    for l in 0..order {
                        // the spin of each electron is conserved
                        if spin[i] != spin[k] || spin[j] != spin[l] {
                            continue;
                        }
                        let (p, q, r, s) = (shell[i], shell[j], shell[k], shell[l]);
                        let steps = pair_integrals(ell[p], ell[q]);
                        let diff = ell[p].abs_diff(ell[q]);
                        let mut sum = 0.0;
                        for step in 0..steps {
                            // the direct integrals scatter the electrons
                            // one by one, `k = 2 step`; the exchange ones
                            // interchange their shells,
                            // `k = |l_p - l_q| + 2 step`
                            let (degree, integrals) = if p == r && q == s {
                                (2 * step, pair(p, q).map(|(f, _)| f))
                            } else if p == s && q == r && p != q {
                                (diff + 2 * step, pair(p, q).map(|(_, g)| g))
                            } else {
                                continue;
                            };
                            let Some(slater) = integrals.map(|values| values[step]) else {
                                continue;
                            };
                            if slater == 0.0 {
                                continue;
                            }
                            let (Some(left), Some(right)) =
                                (kernel.get(p, r, degree), kernel.get(q, s, degree))
                            else {
                                continue;
                            };
                            let product: f64 = left[orbital[i]][orbital[k]]
                                .iter()
                                .zip(&right[orbital[j]][orbital[l]])
                                .map(|(x, y)| x * y)
                                .sum();
                            sum += slater * product;
                        }
                        if sum != 0.0 {
                            u[((i * order + j) * order + k) * order + l] = Complex::from(sum);
                        }
                    }
                }
            }
        }
        CoulombTensor::new(order, u)
    }

    /// The rotationally invariant Kanamori interaction of `norb`
    /// orbitals: `U` on a doubly occupied orbital, `U'` between two
    /// orbitals, the Hund `j`. The spin orbitals are `2 a + s`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for no orbital or a coupling that
    /// is not finite.
    pub fn from_kanamori(
        norb: usize,
        u: f64,
        u_prime: f64,
        j: f64,
    ) -> Result<CoulombTensor, Error> {
        if norb == 0 {
            return Err(Error::InvalidInput(
                "CoulombTensor::from_kanamori: at least one orbital".to_owned(),
            ));
        }
        if ![u, u_prime, j].iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput(
                "CoulombTensor::from_kanamori: a coupling is not finite".to_owned(),
            ));
        }
        // the Hund coupling under a name the loop indices do not shadow
        let hund = j;
        let order = 2 * norb;
        let mut tensor = vec![Complex::ZERO; order.pow(4)];
        for i in 0..order {
            for j in 0..order {
                for k in 0..order {
                    for l in 0..order {
                        // the orbital and the spin of a spin orbital
                        let (p, q, r, s) = (i / 2, j / 2, k / 2, l / 2);
                        let (si, sj, sk, sl) = (i % 2, j % 2, k % 2, l % 2);
                        let value = if p == r && q == s && si == sk && sj == sl {
                            match (p == q, si == sj) {
                                (true, false) => u,
                                (false, true) => u_prime - hund,
                                (false, false) => u_prime,
                                (true, true) => 0.0,
                            }
                        } else if si != sj
                            && si == sk
                            && sj == sl
                            && ((p != q && p == s && q == r) || (p == q && r == s && p != r))
                        {
                            // the spin flip and the pair hopping
                            hund
                        } else {
                            0.0
                        };
                        tensor[((i * order + j) * order + k) * order + l] = Complex::from(value);
                    }
                }
            }
        }
        CoulombTensor::new(order, tensor)
    }
}

/// The `shells` checked, and the integrals between every pair of them:
/// `pairs[a][b]` for `a < b` holds the direct and the exchange
/// integrals of the pair `a`, `b`, `None` for a pair not listed.
///
/// # Errors
/// Returns `Error::InvalidInput` for no shell, a shell of an angular
/// momentum above `LMAX`, a list of integrals of the wrong length or
/// holding a value that is not finite, and a pair of shells that is not
/// two distinct shells or that is listed twice.
fn checked_pairs(shells: &SlaterShells) -> Result<Vec<Vec<Integrals<'_>>>, Error> {
    let refuse = |what: String| Error::InvalidInput(format!("CoulombTensor::from_slater: {what}"));
    let n = shells.shells.len();
    if n == 0 {
        return Err(refuse("at least one shell".to_owned()));
    }
    for (s, shell) in shells.shells.iter().enumerate() {
        if shell.l > LMAX {
            return Err(refuse(format!(
                "the shell {s} has l = {}, above {LMAX}",
                shell.l
            )));
        }
        if shell.f.len() != shell.l + 1 {
            return Err(refuse(format!(
                "the shell {s} takes {} Slater integrals, got {}",
                shell.l + 1,
                shell.f.len()
            )));
        }
        if shell.f.iter().any(|f| !f.is_finite()) {
            return Err(refuse(format!(
                "the shell {s} has an integral that is not finite"
            )));
        }
    }
    // the integrals between the shells `a` and `b`, `a < b`
    let mut pairs: Vec<Vec<Integrals>> = vec![vec![None; n]; n];
    for pair in &shells.pairs {
        if pair.a >= n || pair.b >= n || pair.a == pair.b {
            return Err(refuse(format!(
                "the shells {} and {} are not two distinct shells",
                pair.a, pair.b
            )));
        }
        let count = pair_integrals(shells.shells[pair.a].l, shells.shells[pair.b].l);
        if pair.f.len() != count || pair.g.len() != count {
            return Err(refuse(format!(
                "the shells {} and {} take {count} direct and {count} exchange integrals, got {} and {}",
                pair.a,
                pair.b,
                pair.f.len(),
                pair.g.len()
            )));
        }
        if pair.f.iter().chain(&pair.g).any(|v| !v.is_finite()) {
            return Err(refuse(format!(
                "the shells {} and {} have an integral that is not finite",
                pair.a, pair.b
            )));
        }
        let (a, b) = (pair.a.min(pair.b), pair.a.max(pair.b));
        if pairs[a][b].is_some() {
            return Err(refuse(format!(
                "the shells {} and {} twice",
                pair.a, pair.b
            )));
        }
        pairs[a][b] = Some((pair.f.as_slice(), pair.g.as_slice()));
    }
    Ok(pairs)
}

/// The Gaunt coefficients of the shells: `get(p, q, k)` is the block
/// of the degree `k` between the orbitals of the shells `p` and `q`,
/// `block[a][b][m]` the coefficient of the orbital `a` of the shell
/// `p`, the orbital `b` of the shell `q` and the `m`-th real harmonic
/// of the degree `k`, times `sqrt(4 pi / (2 k + 1))`, for the degrees
/// `k` of the parity of `l_p + l_q`.
struct Kernel {
    /// The angular momenta of the shells.
    ell: Vec<usize>,

    /// The blocks: `blocks[p][q][k / 2]` for the degrees `k` of the
    /// parity of `l_p + l_q`, an empty slot for a degree below
    /// `|l_p - l_q|`, which couples nothing.
    blocks: Vec<Vec<Vec<Block>>>,
}

impl Kernel {
    /// The kernel of the shells of the angular momenta `ell`.
    fn of(ell: &[usize]) -> Kernel {
        let n = ell.len();
        let mut blocks = vec![vec![Vec::new(); n]; n];
        for p in 0..n {
            for q in 0..n {
                for k in 0..=ell[p] + ell[q] {
                    if !(k + ell[p] + ell[q]).is_multiple_of(2) {
                        continue;
                    }
                    if k < ell[p].abs_diff(ell[q]) {
                        blocks[p][q].push(Vec::new());
                        continue;
                    }
                    let norm = (4.0 * PI / (2.0 * k as f64 + 1.0)).sqrt();
                    let degrees = real_order(k);
                    let mut block =
                        vec![vec![vec![0.0; degrees.len()]; 2 * ell[q] + 1]; 2 * ell[p] + 1];
                    for (a, &ma) in real_order(ell[p]).iter().enumerate() {
                        for (b, &mb) in real_order(ell[q]).iter().enumerate() {
                            for (mi, &mk) in degrees.iter().enumerate() {
                                block[a][b][mi] = norm * gaunt(ell[p], ma, ell[q], mb, k, mk);
                            }
                        }
                    }
                    blocks[p][q].push(block);
                }
            }
        }
        Kernel {
            ell: ell.to_vec(),
            blocks,
        }
    }

    /// The block of the degree `k` between the orbitals of the shells
    /// `p` and `q`: `None` for a degree of the other parity or below
    /// `|l_p - l_q|`.
    fn get(&self, p: usize, q: usize, k: usize) -> Option<&Block> {
        if !(k + self.ell[p] + self.ell[q]).is_multiple_of(2)
            || k < self.ell[p].abs_diff(self.ell[q])
        {
            return None;
        }
        self.blocks[p][q].get(k / 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::atomic::slater::{ShellPair, SlaterShell, SlaterShells};
    use crate::hilbert::{Charge, Factor, FactorId, Sector, Space, Spin};
    use crate::models::Kanamori;
    use crate::operators::Expr;

    use crate::dense::eigh;
    use crate::models::kanamori_cluster;
    use crate::testing::whole_sector;

    /// The space of the `order` spin orbitals `2 a + s` of one site and
    /// the orbitals `a`, and their ids.
    fn shell_space(order: usize) -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..order).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|id| Factor::Fermion {
                    site: 0,
                    orbital: id.index() / 2,
                    spin: if id.index() % 2 == 0 {
                        Spin::Up
                    } else {
                        Spin::Down
                    },
                })
                .collect(),
        )
        .expect("Space::new");
        (space, ids)
    }

    /// The eigenvalues of the expression `expr` on the `n`-electron
    /// sector of the space, in ascending order.
    fn particle_eigenvalues(expr: &Expr, space: &Space, n: usize) -> Vec<f64> {
        let sector = Sector::new(space, &[Charge::NFermion(n)]).expect("sector");
        let table = expr
            .transitions(space, &sector, &sector, 0.0)
            .expect("table");
        eigh(&table.to_dense(sector.len(), sector.len()))
            .expect("eigh")
            .0
    }

    /// The levels `(energy, degeneracy)` of the sorted eigenvalues.
    fn levels(values: &[f64]) -> Vec<(f64, usize)> {
        let mut levels: Vec<(f64, usize)> = Vec::new();
        for &value in values {
            match levels.last_mut() {
                Some(last) if (value - last.0).abs() <= 1e-9 => last.1 += 1,
                _ => levels.push((value, 1)),
            }
        }
        levels
    }

    /// The Kanamori interaction of three orbitals reproduces the
    /// Hamiltonian of the Feynman form `kanamori_cluster`.
    #[test]
    fn the_kanamori_tensor_reproduces_the_feynman_form() {
        let (u, up, j) = (4.0, 3.0, 0.5);
        let cluster = kanamori_cluster(&Kanamori::uniform(3, u, up, j)).expect("cluster");
        let tensor = CoulombTensor::from_kanamori(3, u, up, j).expect("tensor");
        let expr = Expr::from_coulomb(
            &cluster.space,
            &tensor,
            &(0..6).map(FactorId::new).collect::<Vec<_>>(),
        )
        .expect("expression");
        let all = whole_sector(&cluster.space);
        let ours = expr
            .transitions(&cluster.space, &all, &all, 0.0)
            .expect("table");
        let theirs = cluster
            .hamiltonian
            .transitions(&cluster.space, &all, &all, 0.0)
            .expect("table");
        let a = ours.to_dense(all.len(), all.len());
        let b = theirs.to_dense(all.len(), all.len());
        let mut largest: f64 = 0.0;
        for i in 0..all.len() {
            for j in 0..all.len() {
                largest = largest.max((a.get(i, j) - b.get(i, j)).abs());
            }
        }
        assert!(largest <= 1e-12, "largest deviation {largest}");
    }

    /// The two-electron levels of the Kanamori interaction are the
    /// triplet `U' - J` (9-fold) and the singlets `U - J` (2-fold),
    /// `U' + J` (3-fold) and `U + 2 J`.
    #[test]
    fn the_kanamori_interaction_has_the_kanamori_levels() {
        let (u, up, j) = (4.0, 3.2, 0.5);
        let (space, ids) = shell_space(6);
        let tensor = CoulombTensor::from_kanamori(3, u, up, j).expect("tensor");
        let expr = Expr::from_coulomb(&space, &tensor, &ids).expect("expression");
        let found = levels(&particle_eigenvalues(&expr, &space, 2));
        let expected = [(up - j, 9), (u - j, 2), (up + j, 3), (u + 2.0 * j, 1)];
        assert_eq!(found.len(), expected.len());
        for ((x, nx), (y, ny)) in found.iter().zip(expected) {
            assert_eq!(*nx, ny);
            assert!((x - y).abs() <= 1e-12, "{found:?}");
        }
    }

    /// The `d^2` ion has the free-ion levels `F0 - 8 F2 / 49 - 9 F4 / 441`
    /// (`3F`, 21-fold), `F0 - 3 F2 / 49 + 36 F4 / 441` (`1D`, 5),
    /// `F0 + 7 F2 / 49 - 84 F4 / 441` (`3P`, 9), `F0 + 4 F2 / 49 +
    /// F4 / 441` (`1G`, 9) and `F0 + 14 F2 / 49 + 126 F4 / 441` (`1S`, 1).
    #[test]
    fn the_d2_ion_has_the_free_ion_levels() {
        let (f0, f2, f4) = (5.0, 4.0, 2.0);
        let shells = SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![f0, f2, f4],
            }],
            pairs: vec![],
        };
        let tensor = CoulombTensor::from_slater(&shells).expect("tensor");
        let (space, ids) = shell_space(10);
        let expr = Expr::from_coulomb(&space, &tensor, &ids).expect("expression");
        let found = levels(&particle_eigenvalues(&expr, &space, 2));
        let term = |a: f64, b: f64| f0 + a * f2 / 49.0 + b * f4 / 441.0;
        let expected = [
            (term(-8.0, -9.0), 21),
            (term(-3.0, 36.0), 5),
            (term(7.0, -84.0), 9),
            (term(4.0, 1.0), 9),
            (term(14.0, 126.0), 1),
        ];
        assert_eq!(found.len(), expected.len(), "{found:?}");
        for ((x, nx), (y, ny)) in found.iter().zip(expected) {
            assert_eq!(*nx, ny, "{found:?}");
            assert!((x - y).abs() <= 1e-10, "{found:?}");
        }
    }

    /// The Slater tensor is real and Hermitian, `U_{ijkl} = U_{lkji}^*`,
    /// and has the symmetries of the matrix elements of a symmetric
    /// two-body operator between unsymmetrized states: `U_{ijkl} =
    /// U_{jilk}` and `U_{ijkl} = U_{klij}`.
    #[test]
    fn the_slater_tensor_has_the_symmetries_of_a_two_body_interaction() {
        let shells = SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![5.0, 4.0, 2.0],
            }],
            pairs: vec![],
        };
        let tensor = CoulombTensor::from_slater(&shells).expect("tensor");
        let n = tensor.order();
        assert_eq!(n, 10);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let value = tensor.get(i, j, k, l).expect("element");
                        assert!(value.im.abs() <= 1e-14);
                        assert!((value - tensor.get(j, i, l, k).expect("element")).abs() <= 1e-12);
                        assert!((value - tensor.get(k, l, i, j).expect("element")).abs() <= 1e-12);
                        assert!((value - tensor.get(l, k, j, i).expect("element")).abs() <= 1e-12);
                    }
                }
            }
        }
    }

    /// An empty set of shells, a shell above `l = 4`, a wrong number of
    /// integrals, a non-finite integral and a pair listed twice are
    /// refused.
    #[test]
    fn bad_shells_are_refused() {
        assert!(
            CoulombTensor::from_slater(&SlaterShells {
                shells: vec![],
                pairs: vec![]
            })
            .is_err()
        );
        assert!(
            CoulombTensor::from_slater(&SlaterShells {
                shells: vec![SlaterShell {
                    l: 5,
                    f: vec![1.0; 6]
                }],
                pairs: vec![],
            })
            .is_err()
        );
        assert!(
            CoulombTensor::from_slater(&SlaterShells {
                shells: vec![SlaterShell { l: 2, f: vec![1.0] }],
                pairs: vec![],
            })
            .is_err()
        );
        assert!(
            CoulombTensor::from_slater(&SlaterShells {
                shells: vec![SlaterShell {
                    l: 1,
                    f: vec![1.0, f64::NAN]
                }],
                pairs: vec![],
            })
            .is_err()
        );
        let twice = SlaterShells {
            shells: vec![
                SlaterShell {
                    l: 1,
                    f: vec![1.0, 2.0],
                },
                SlaterShell {
                    l: 2,
                    f: vec![1.0, 2.0, 3.0],
                },
            ],
            pairs: vec![
                ShellPair {
                    a: 0,
                    b: 1,
                    f: vec![1.0, 2.0],
                    g: vec![1.0, 2.0],
                },
                ShellPair {
                    a: 1,
                    b: 0,
                    f: vec![1.0, 2.0],
                    g: vec![1.0, 2.0],
                },
            ],
        };
        assert!(CoulombTensor::from_slater(&twice).is_err());
        assert!(CoulombTensor::from_kanamori(0, 1.0, 1.0, 0.0).is_err());
        assert!(CoulombTensor::from_kanamori(2, f64::NAN, 1.0, 0.0).is_err());
    }

    /// A tensor is built from its elements by `new`, which hands them
    /// back by `order` and `elements`; the tensors of `from_slater` and
    /// `kanamori` hold `order^4` finite elements.
    #[test]
    fn a_tensor_is_built_from_its_elements() {
        let elements: Vec<Complex> = (0..16).map(|k| Complex::from(k as f64)).collect();
        let tensor = CoulombTensor::new(2, elements.clone()).expect("the tensor");
        assert_eq!(tensor.order(), 2);
        assert_eq!(tensor.elements(), elements.as_slice());
        assert_eq!(tensor.get(1, 1, 1, 1), Some(Complex::from(15.0)));
        let shells = SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![5.0, 4.0, 2.0],
            }],
            pairs: vec![],
        };
        for tensor in [
            CoulombTensor::from_slater(&shells).expect("the Slater tensor"),
            CoulombTensor::from_kanamori(3, 4.0, 3.2, 0.5).expect("the Kanamori tensor"),
        ] {
            assert_eq!(tensor.elements().len(), tensor.order().pow(4));
            assert!(tensor.elements().iter().all(|z| z.is_finite()));
        }
    }

    /// No spin orbital, a number of elements other than `order^4`, an
    /// order whose fourth power is beyond a `usize` and an element that
    /// is not finite are refused.
    #[test]
    fn a_tensor_that_cannot_hold_is_refused() {
        let refused = |found: Result<CoulombTensor, Error>| match found {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("CoulombTensor::new"), "{message}")
            }
            other => panic!("refused, got {other:?}"),
        };
        refused(CoulombTensor::new(0, vec![]));
        refused(CoulombTensor::new(2, vec![Complex::ZERO; 15]));
        refused(CoulombTensor::new(2, vec![Complex::ZERO; 17]));
        refused(CoulombTensor::new(usize::MAX, vec![]));
        let mut poison = vec![Complex::ZERO; 16];
        poison[0] = Complex::new(f64::NAN, 0.0);
        refused(CoulombTensor::new(2, poison));
        let mut overflow = vec![Complex::ZERO; 16];
        overflow[7] = Complex::new(f64::INFINITY, 0.0);
        refused(CoulombTensor::new(2, overflow));
        assert_eq!(
            CoulombTensor::new(1, vec![Complex::ZERO])
                .expect("one spin orbital")
                .order(),
            1
        );
    }

    /// The exchange between a shell `l` and an `s` shell is the same for
    /// every orbital of the shell, `G^l / (2 l + 1)`: the degrees
    /// `|l_p - l_q| + 2 step` of the exchange pick the Gaunt coefficients
    /// of their own degree, also when that difference is even and not
    /// zero, as for `d` and `s`.
    #[test]
    fn the_exchange_with_an_s_shell_is_the_same_for_every_orbital() {
        for (l, g) in [(1, 0.5), (2, 0.7), (3, 0.9)] {
            let shells = SlaterShells {
                shells: vec![
                    SlaterShell {
                        l,
                        f: vec![0.0; l + 1],
                    },
                    SlaterShell { l: 0, f: vec![0.0] },
                ],
                pairs: vec![ShellPair {
                    a: 0,
                    b: 1,
                    f: vec![0.0],
                    g: vec![g],
                }],
            };
            let tensor = CoulombTensor::from_slater(&shells).expect("tensor");
            // the first spin orbital of the `s` shell
            let s = 2 * (2 * l + 1);
            for a in 0..2 * l + 1 {
                for b in 0..2 * l + 1 {
                    for sigma in 0..2 {
                        // `<l a, s| V |s, l b>`
                        let found = tensor
                            .get(2 * a + sigma, s + sigma, s + sigma, 2 * b + sigma)
                            .expect("element");
                        let expected = if a == b { g / (2 * l + 1) as f64 } else { 0.0 };
                        assert!(
                            (found - Complex::from(expected)).abs() <= 1e-12,
                            "l = {l}, the orbitals {a} and {b}: {found}, expected {expected}"
                        );
                    }
                }
            }
        }
    }
}
