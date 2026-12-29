//
// Project : RustED (风荷)
// File    : src/atomic/configuration.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : atomic shell configurations and Slater integral layout
//

use crate::atomic::coulomb::CoulombTensor;
use crate::atomic::slater::{ShellPair, SlaterShell, SlaterShells};
use crate::error::Error;

/// The atomic data of a configuration of an element, read from the
/// table of EDRIXS the crate holds (`atom_data`): a key naming one to
/// three shells, its Slater integrals and its spin-orbit couplings.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementShells {
    /// The symbol of the element.
    pub element: String,

    /// The key of the configuration, `3d8` or `3d9_2p5`.
    pub key: String,

    /// The orbital angular momentum `l` of every shell.
    pub orbitals: Vec<usize>,

    /// The electrons of every shell.
    pub occupations: Vec<usize>,

    /// The flat list of the Slater integrals, as the table holds it.
    pub slater: Vec<f64>,

    /// The spin-orbit coupling of every shell.
    pub soc: Vec<f64>,
}

impl ElementShells {
    /// The Slater integrals cut into the shells and the pairs of
    /// shells, as `CoulombTensor::from_slater` takes them.
    ///
    /// The flat list follows `slater_integrals_name` of
    /// `edrixs/utils.py`: one shell `[F_11]`, two shells
    /// `[F_11, F_12, G_12, F_22]`, three shells
    /// `[F_11, F_12, G_12, F_22, F_13, G_13, F_23, G_23, F_33]`.
    /// `F_aa` is `F^k` for `k = 0, 2, ..., 2 l_a`; `F_ab` for `a < b`
    /// is `F^k` for `k = 0, 2, ..., 2 min(l_a, l_b)`; `G_ab` is `G^k`
    /// for `k = |l_a - l_b|, |l_a - l_b| + 2, ..., l_a + l_b`, as many
    /// of either. The list of the table is a prefix: the zeros EDRIXS
    /// pads on the right complete it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a number of shells out of one
    /// to three and for a list of Slater integrals longer than the full
    /// one.
    pub fn slater(&self) -> Result<SlaterShells, Error> {
        let (flat, _) = self.padded("slater")?;
        let l = &self.orbitals;
        let mut at = 0;
        let mut take = |count: usize| {
            let block = flat[at..at + count].to_vec();
            at += count;
            block
        };
        let mut shells = vec![SlaterShell {
            l: l[0],
            f: take(l[0] + 1),
        }];
        let mut pairs = Vec::new();
        for b in 1..l.len() {
            for a in 0..b {
                let count = between(l[a], l[b]);
                pairs.push(ShellPair {
                    a,
                    b,
                    f: take(count),
                    g: take(count),
                });
            }
            shells.push(SlaterShell {
                l: l[b],
                f: take(l[b] + 1),
            });
        }
        Ok(SlaterShells { shells, pairs })
    }

    /// The Coulomb interaction of the configuration, `scale` on the
    /// `F^k` of `k >= 2` and on every `G^k`, the `F^0` untouched: the
    /// value a model fixes otherwise, by `with_f0`.
    ///
    /// # Errors
    /// Returns the errors of `slater` and of `CoulombTensor::from_slater`.
    pub fn coulomb(&self, scale: f64) -> Result<CoulombTensor, Error> {
        let mut shells = self.slater()?;
        let direct = shells
            .shells
            .iter_mut()
            .map(|shell| &mut shell.f)
            .chain(shells.pairs.iter_mut().map(|pair| &mut pair.f));
        for list in direct {
            for f in list.iter_mut().skip(1) {
                *f *= scale;
            }
        }
        for g in shells.pairs.iter_mut().flat_map(|pair| &mut pair.g) {
            *g *= scale;
        }
        CoulombTensor::from_slater(&shells)
    }

    /// The configuration with the `F^0` of every shell replaced by a
    /// value of `f0`, one a shell; the list is completed to its full
    /// length first, the integrals missing being zeros.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a number of values other than
    /// the number of shells, and the errors of `slater` on the list.
    pub fn with_f0(&self, f0: &[f64]) -> Result<ElementShells, Error> {
        let refuse = |what: String| Error::InvalidInput(format!("ElementShells::with_f0: {what}"));
        let count = self.orbitals.len();
        if f0.len() != count {
            return Err(refuse(format!(
                "{count} shells take {count} values, got {}",
                f0.len()
            )));
        }
        let (mut slater, zeros) = self.padded("with_f0")?;
        for (position, value) in zeros.into_iter().zip(f0) {
            slater[position] = *value;
        }
        Ok(Self {
            slater,
            ..self.clone()
        })
    }

    /// The spin-orbit couplings multiplied by `scale`.
    pub fn zeta(&self, scale: f64) -> Vec<f64> {
        self.soc.iter().map(|soc| soc * scale).collect()
    }

    /// The flat list completed with zeros to its full length, and the
    /// position of the `F^0` of every shell in it.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a number of shells other than one to
    /// three and for more Slater integrals than the shells have `F^k`.
    fn padded(&self, caller: &str) -> Result<(Vec<f64>, Vec<usize>), Error> {
        let refuse = |what: String| Error::InvalidInput(format!("ElementShells::{caller}: {what}"));
        let l = &self.orbitals;
        if l.is_empty() || l.len() > 3 {
            return Err(refuse(format!("{} shells, one to three", l.len())));
        }
        let (full, zeros) = layout(l);
        if self.slater.len() > full {
            return Err(refuse(format!(
                "{} Slater integrals, at most {full} for shells of l = {l:?}",
                self.slater.len()
            )));
        }
        let flat = (0..full)
            .map(|at| self.slater.get(at).copied().unwrap_or(0.0))
            .collect();
        Ok((flat, zeros))
    }
}

/// The number of the direct and of the exchange integrals of two
/// shells of the angular momenta `a` and `b`: as many `F^k` for
/// `k = 0, 2, ..., 2 min(a, b)` as `G^k` for `k = |a - b|`,
/// `|a - b| + 2, ..., a + b`.
fn between(a: usize, b: usize) -> usize {
    a.min(b) + 1
}

/// The full length of the flat list of the shells `l` and the position
/// of the `F^0` of every shell in it.
pub(super) fn layout(l: &[usize]) -> (usize, Vec<usize>) {
    let (mut at, mut zeros) = (l[0] + 1, vec![0]);
    for b in 1..l.len() {
        for a in 0..b {
            at += 2 * between(l[a], l[b]);
        }
        zeros.push(at);
        at += l[b] + 1;
    }
    (at, zeros)
}

/// The shells of a configuration key, `3d8_2p5`: the orbital angular
/// momentum `l` and the electrons of every shell, the key naming one
/// to three shells `n l^N`.
///
/// # Errors
///
/// Returns a `String` for a part of the key that names no shell, that does not
/// start with its main quantum number or does not end with its electrons, for
/// the main quantum number 0 and for a number of shells other than one to
/// three.
pub(super) fn shells_of(key: &str) -> Result<(Vec<usize>, Vec<usize>), String> {
    let mut orbitals = Vec::new();
    let mut occupations = Vec::new();
    for part in key.split('_') {
        let at = part
            .find(|c: char| c.is_ascii_alphabetic())
            .ok_or_else(|| format!("`{key}`: `{part}` names no shell"))?;
        let quantum: usize = part[..at]
            .parse()
            .map_err(|_| format!("`{key}`: `{part}` does not start with a number"))?;
        let l = match &part[at..at + 1] {
            "s" => 0,
            "p" => 1,
            "d" => 2,
            "f" => 3,
            "g" => 4,
            _ => return Err(format!("`{key}`: `{part}` names no shell")),
        };
        let count: usize = part[at + 1..]
            .parse()
            .map_err(|_| format!("`{key}`: `{part}` does not end with its electrons"))?;
        if quantum == 0 {
            return Err(format!("`{key}`: `{part}` has the main quantum number 0"));
        }
        orbitals.push(l);
        occupations.push(count);
    }
    if orbitals.is_empty() || orbitals.len() > 3 {
        return Err(format!("`{key}`: one to three shells"));
    }
    Ok((orbitals, occupations))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::atomic::data::atom_data;

    /// The largest distance between the elements of two tensors.
    fn distance(a: &CoulombTensor, b: &CoulombTensor) -> f64 {
        a.elements()
            .iter()
            .zip(b.elements())
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// The flat list is cut as `slater_integrals_name` orders it and
    /// completed with zeros: two shells, three shells, and a shell of
    /// `f` beside one of `p`.
    #[test]
    fn the_list_is_cut_as_the_rule_says() {
        let ni = atom_data("Ni", "3d8_2p5")
            .expect("Ni 3d8_2p5")
            .slater()
            .expect("the shells");
        assert_eq!(
            ni.shells,
            vec![
                SlaterShell {
                    l: 2,
                    f: vec![0.0, 14.021, 8.764]
                },
                SlaterShell {
                    l: 1,
                    f: vec![0.0, 0.0]
                },
            ]
        );
        assert_eq!(
            ni.pairs,
            vec![ShellPair {
                a: 0,
                b: 1,
                f: vec![0.0, 8.35],
                g: vec![6.332, 3.603],
            }]
        );

        let fe = atom_data("Fe", "3d0_4p1_2p5")
            .expect("Fe")
            .slater()
            .expect("the shells");
        assert_eq!(
            fe.shells,
            vec![
                SlaterShell {
                    l: 2,
                    f: vec![0.0, 16.224, 10.323]
                },
                SlaterShell {
                    l: 1,
                    f: vec![0.0, 0.0]
                },
                SlaterShell {
                    l: 1,
                    f: vec![0.0, 0.0]
                },
            ]
        );
        assert_eq!(
            fe.pairs,
            vec![
                ShellPair {
                    a: 0,
                    b: 1,
                    f: vec![0.0, 0.0],
                    g: vec![0.0, 0.0],
                },
                ShellPair {
                    a: 0,
                    b: 2,
                    f: vec![0.0, 0.0],
                    g: vec![0.0, 0.0],
                },
                ShellPair {
                    a: 1,
                    b: 2,
                    f: vec![0.0, 2.158],
                    g: vec![0.758, 0.854],
                },
            ]
        );

        let ce = atom_data("Ce", "4f2_2p5")
            .expect("Ce")
            .slater()
            .expect("the shells");
        assert_eq!(
            ce.shells,
            vec![
                SlaterShell {
                    l: 3,
                    f: vec![0.0, 12.436, 7.808, 5.619]
                },
                SlaterShell {
                    l: 1,
                    f: vec![0.0, 0.0]
                },
            ]
        );
        assert_eq!(
            ce.pairs,
            vec![ShellPair {
                a: 0,
                b: 1,
                f: vec![0.0, 1.408],
                g: vec![0.13, 0.083],
            }]
        );
    }

    /// `coulomb(0.8)` scales the `F^k` of `k >= 2` and the `G^k` and
    /// leaves the `F^0`; `with_f0` replaces the `F^0`; `zeta` scales
    /// the spin-orbit couplings.
    #[test]
    fn the_scale_leaves_f0_alone() {
        let ni = atom_data("Ni", "3d8_2p5").expect("Ni 3d8_2p5");
        let scaled = ni.coulomb(0.8).expect("the tensor");
        let by_hand = SlaterShells {
            shells: vec![
                SlaterShell {
                    l: 2,
                    f: vec![0.0, 14.021 * 0.8, 8.764 * 0.8],
                },
                SlaterShell {
                    l: 1,
                    f: vec![0.0, 0.0],
                },
            ],
            pairs: vec![ShellPair {
                a: 0,
                b: 1,
                f: vec![0.0, 8.35 * 0.8],
                g: vec![6.332 * 0.8, 3.603 * 0.8],
            }],
        };
        let expected = CoulombTensor::from_slater(&by_hand).expect("the tensor");
        let worst = distance(&scaled, &expected);
        assert!(worst <= 1e-14, "the scaled tensor: {worst}");

        // every `F^0` of the table is `0.0`: a record made by hand
        // tells that the scale leaves the `F^0` alone
        let made = ElementShells {
            element: "Ni".to_owned(),
            key: "3d8".to_owned(),
            orbitals: vec![2],
            occupations: vec![8],
            slater: vec![5.0, 4.0, 2.0],
            soc: vec![0.083],
        };
        let kept = made.coulomb(0.8).expect("the tensor");
        let expected = CoulombTensor::from_slater(&SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![5.0, 3.2, 1.6],
            }],
            pairs: vec![],
        })
        .expect("the tensor");
        assert!(distance(&kept, &expected) <= 1e-14);
        let scaled_too = CoulombTensor::from_slater(&SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![4.0, 3.2, 1.6],
            }],
            pairs: vec![],
        })
        .expect("the tensor");
        assert!(distance(&kept, &scaled_too) > 0.5);

        // the `F^0` replaced on the list completed to its full length
        let replaced = ni.with_f0(&[1.0, 2.0]).expect("with_f0");
        assert_eq!(
            replaced.slater,
            [1.0, 14.021, 8.764, 0.0, 8.35, 6.332, 3.603, 2.0, 0.0]
        );
        assert_eq!(replaced.element, ni.element);
        assert_eq!(replaced.orbitals, ni.orbitals);
        assert_eq!(ni.slater.len(), 7, "the record itself is not touched");
        let shells = replaced.slater().expect("the shells");
        assert_eq!(shells.shells[0].f[0], 1.0);
        assert_eq!(shells.shells[1].f, [2.0, 0.0]);

        assert_eq!(ni.zeta(1.0), [0.112, 11.505]);
        assert_eq!(ni.zeta(2.0), [0.224, 23.01]);
    }

    /// A list too long, more shells than the rule knows, and a wrong
    /// number of `F^0` give `Error::InvalidInput`.
    #[test]
    fn what_is_refused() {
        let ni = atom_data("Ni", "3d8_2p5").expect("Ni 3d8_2p5");
        assert!(matches!(ni.with_f0(&[1.0]), Err(Error::InvalidInput(_))));
        let too_long = ElementShells {
            slater: vec![0.0; 10],
            ..ni.clone()
        };
        assert!(matches!(too_long.slater(), Err(Error::InvalidInput(_))));
        assert!(matches!(too_long.coulomb(1.0), Err(Error::InvalidInput(_))));
        let four = ElementShells {
            orbitals: vec![0, 0, 0, 0],
            ..ni.clone()
        };
        assert!(matches!(four.slater(), Err(Error::InvalidInput(_))));
    }
}
