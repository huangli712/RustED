//
// Project : RustED (风荷)
// File    : src/atomic/wybourne.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the crystal field of an atomic shell in the real spherical harmonics,
//           in the form of Wybourne
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::atomic::angular::wigner_3j;
use crate::atomic::shell::to_real;

/// A crystal field in the form of Wybourne, `sum_{k q} B^k_q C^k_q`
/// with `C^k_q = sqrt(4 pi / (2 k + 1)) Y_kq`, over the shell `l`: a
/// real field gives the terms of `q >= 0` alone, a term of `q > 0`
/// standing with its partner `B^k_{-q} = (-1)^q conj(B^k_q)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Wybourne {
    /// The shell `l`: an `s`, a `p`, a `d` or an `f` shell.
    pub l: usize,

    /// The terms `(k, q, Re B^k_q, Im B^k_q)` of `q >= 0`.
    pub terms: Vec<(usize, isize, f64, f64)>,
}

/// The crystal field `w` in the form of Wybourne of an `s`, a `p`, a
/// `d` or an `f` shell, in the basis of the real spherical harmonics of
/// `real_order`, without the spin. In the complex harmonics
/// `(V)_{m' m} = (2 l + 1) sum_{k q} B^k_q (-1)^{m'} (l 0 k 0 | l 0)
/// (l -m' k q | l m)`, the integral of the three spherical harmonics,
/// then `to_real`. The field is Hermitian, real and of zero trace, its
/// terms of `k >= 2` having no scalar part.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shell beyond `f`, a `k` that is
/// not a positive even number at most `2 l`, a `q` outside `0 ..= k`, a
/// `B^k_q` that is not finite, a `B^k_0` with an imaginary part, and
/// for a matrix that is not Hermitian, real or of zero trace within
/// `1e-14`, with the deviations.
pub fn crystal_field_wybourne(w: &Wybourne) -> Result<Matrix, Error> {
    let l = w.l;
    let refuse = |what: String| Error::InvalidInput(format!("crystal_field_wybourne: {what}"));
    if l > 3 {
        return Err(refuse(format!(
            "the shell is at most an `f` shell, got l = {l}"
        )));
    }
    let n = 2 * l + 1;
    let mut complex = Matrix::zeros(n);
    for &(k, q, re, im) in &w.terms {
        if k == 0 || k % 2 != 0 || k > 2 * l {
            return Err(refuse(format!(
                "k is a positive even number at most {}, got {k}",
                2 * l
            )));
        }
        if q < 0 || q as usize > k {
            return Err(refuse(format!("q lies in 0 ..= {k}, got {q}")));
        }
        if !re.is_finite() || !im.is_finite() {
            return Err(refuse(format!("B^{k}_{q} is not finite")));
        }
        if q == 0 && im != 0.0 {
            return Err(refuse(format!(
                "B^{k}_0 is real, got an imaginary part of {im}"
            )));
        }
        // the term and, for `q > 0`, its partner of the opposite `q`,
        // `(-1)^q` and conjugated: `B^k_{-q} = (-1)^q conj(B^k_q)`
        let mut partners = vec![(q, Complex::new(re, im))];
        if q > 0 {
            let sign = if q % 2 == 0 { 1.0 } else { -1.0 };
            partners.push((-q, Complex::new(re * sign, -im * sign)));
        }
        let triangle = wigner_3j(2 * l as i64, 0, 2 * k as i64, 0, 2 * l as i64, 0);
        for &(qq, b) in &partners {
            for m in -(l as i64)..=l as i64 {
                for other in -(l as i64)..=l as i64 {
                    let three = wigner_3j(
                        2 * l as i64,
                        -2 * other,
                        2 * k as i64,
                        2 * qq as i64,
                        2 * l as i64,
                        2 * m,
                    );
                    // `(-1)^{m'}`
                    let factor = if other % 2 == 0 { 1.0 } else { -1.0 };
                    let value = b.scale((2 * l + 1) as f64 * triangle * three * factor);
                    complex.add_to((other + l as i64) as usize, (m + l as i64) as usize, value);
                }
            }
        }
    }
    let real = to_real(l, &complex);
    let (mut hermitian, mut imaginary, mut trace) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        for j in 0..n {
            hermitian = hermitian.max((real.get(i, j) - real.get(j, i).conj()).abs());
            imaginary = imaginary.max(real.get(i, j).im.abs());
        }
        trace += real.get(i, i).re;
    }
    if hermitian > 1e-14 || imaginary > 1e-14 || trace.abs() > 1e-14 {
        return Err(refuse(format!(
            "the field leaves the symmetry by {hermitian}, reality by {imaginary} \
             and the trace by {trace}"
        )));
    }
    Ok(real)
}

/// The cubic field of an `f` shell in the form of Wybourne, of the
/// quartic part `b4 = B^4_0` and the sextic one `b6 = B^6_0`:
/// `B^4_4 = sqrt(5 / 14) B^4_0` and `B^6_4 = - sqrt(7 / 2) B^6_0`, the
/// ratios of the cube; its levels are a triplet, a singlet and a
/// triplet, the trace zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for a parameter that is not finite.
pub fn cubic_f_wybourne(b4: f64, b6: f64) -> Result<Wybourne, Error> {
    for (name, value) in [("B^4_0", b4), ("B^6_0", b6)] {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "cubic_f_wybourne: {name} is not finite"
            )));
        }
    }
    Ok(Wybourne {
        l: 3,
        terms: vec![
            (4, 0, b4, 0.0),
            (4, 4, (5.0_f64 / 14.0).sqrt() * b4, 0.0),
            (6, 0, b6, 0.0),
            (6, 4, -(7.0_f64 / 2.0).sqrt() * b6, 0.0),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::{deviation, eigenvalues, values_close};

    use crate::atomic::shell::real_basis_transform;

    use crate::atomic::field::CrystalField;

    use crate::atomic::field::crystal_field;

    /// The reference of `ref_cf.py`.
    const REFERENCE: &str = include_str!("../../tests/fixtures/cf_f.json");

    /// The reference of the crystal field in the form of Wybourne.
    fn reference() -> serde_json::Value {
        serde_json::from_str(REFERENCE).expect("the reference parses")
    }

    /// The matrix of the `value`, the lists of its entries `[Re, Im]`.
    fn dense(value: &serde_json::Value) -> Matrix {
        let rows = value.as_array().expect("rows");
        let mut found = Matrix::zeros(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_array().expect("a row");
            assert_eq!(row.len(), rows.len());
            for (j, entry) in row.iter().enumerate() {
                let pair = entry.as_array().expect("an entry");
                found.set(
                    i,
                    j,
                    Complex::new(
                        pair[0].as_f64().expect("the real part"),
                        pair[1].as_f64().expect("the imaginary part"),
                    ),
                );
            }
        }
        found
    }

    /// The list of the `value`.
    fn list(value: &serde_json::Value) -> Vec<f64> {
        value
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    }

    /// The terms `(k, q, Re, Im)` of the `value` of the reference.
    fn terms(value: &serde_json::Value) -> Vec<(usize, isize, f64, f64)> {
        value
            .as_array()
            .expect("terms")
            .iter()
            .map(|term| {
                let term = list(term);
                (term[0] as usize, term[1] as isize, term[2], term[3])
            })
            .collect()
    }

    /// The largest `|a_ij - b_ij| - atol - rtol |b_ij|`: at most zero
    /// when `a` is `b` within the tolerances.
    fn miss(a: &Matrix, b: &Matrix, atol: f64, rtol: f64) -> f64 {
        let mut largest = f64::NEG_INFINITY;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                largest = largest
                    .max((a.get(i, j) - b.get(i, j)).abs() - atol - rtol * b.get(i, j).abs());
            }
        }
        largest
    }

    /// The mean of the diagonal of the square `h`.
    fn mean(h: &Matrix) -> f64 {
        (0..h.nrows()).map(|i| h.get(i, i).re).sum::<f64>() / h.nrows() as f64
    }

    /// `h` less its mean on the diagonal.
    fn centered(h: &Matrix) -> Matrix {
        let mut found = h.clone();
        for i in 0..h.nrows() {
            found.add_to(i, i, Complex::from(-mean(h)));
        }
        found
    }

    /// The numbers of the eigenvalues of one value, the levels of close
    /// eigenvalues counted together, in ascending order.
    fn degeneracies(levels: &[f64]) -> Vec<usize> {
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for &level in levels {
            match groups.last_mut() {
                Some(last) if (level - last.0).abs() <= 1e-10 => last.1 += 1,
                _ => groups.push((level, 1)),
            }
        }
        groups.into_iter().map(|(_, count)| count).collect()
    }

    /// The field in the form of Wybourne is the numerical integral over
    /// the sphere of the reference, for ten fields of the `f` shell of
    /// complex `B^k_q`: in the real harmonics and, by
    /// `real_basis_transform`, back in the complex ones, within the
    /// tolerances of the reference.
    #[test]
    fn the_wybourne_field_is_the_numerical_integral() {
        let reference = reference();
        let (atol, rtol) = (
            reference["atol"].as_f64().expect("atol"),
            reference["rtol"].as_f64().expect("rtol"),
        );
        let change = real_basis_transform(3);
        let mut worst = f64::NEG_INFINITY;
        let mut count = 0;
        for case in reference["cases"].as_array().expect("the cases") {
            let w = Wybourne {
                l: 3,
                terms: terms(&case["terms"]),
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let back = change.matmul(&found).matmul(&change.adjoint());
            for (a, b) in [(&found, &case["real"]), (&back, &case["complex"])] {
                let value = miss(a, &dense(b), atol, rtol);
                worst = worst.max(value);
                assert!(value <= 0.0, "the case {count}: {value}");
            }
            count += 1;
        }
        assert_eq!(count, 10);
    }

    /// The cubic fields split the shell as the cube does: for a `d`
    /// shell `t_2g` at `-4 / 21` and `e_g` at `6 / 21` when
    /// `B^4_0 = 21 Dq` with `B^4_4 = sqrt(5 / 14) B^4_0`, the
    /// degeneracies `{3, 2}`; for an `f` shell with `cubic_f_wybourne(1.0, 0.5)`
    /// a triplet, a singlet and a triplet, the trace zero.
    #[test]
    fn the_cubic_fields_split_as_the_cube_does() {
        let cubic = Wybourne {
            l: 2,
            terms: vec![(4, 0, 1.0, 0.0), (4, 4, (5.0_f64 / 14.0).sqrt(), 0.0)],
        };
        let h = crystal_field_wybourne(&cubic).expect("the field");
        let mut expected = vec![-4.0 / 21.0; 3];
        expected.extend(vec![6.0 / 21.0; 2]);
        assert!(values_close(&eigenvalues(&h), &expected));
        assert_eq!(degeneracies(&eigenvalues(&h)), vec![3, 2]);
        assert!((mean(&h)).abs() <= 1e-14);

        let cubic = cubic_f_wybourne(1.0, 0.5).expect("the parameters");
        let h = crystal_field_wybourne(&cubic).expect("the field");
        assert_eq!(h.nrows(), 7);
        let levels = eigenvalues(&h);
        // a triplet, a singlet and a triplet, whatever their order
        let mut counts = degeneracies(&levels);
        counts.sort_unstable();
        assert_eq!(counts, vec![1, 3, 3]);
        assert!((mean(&h)).abs() <= 1e-14);
        assert!(cubic_f_wybourne(f64::NAN, 0.5).is_err());
    }

    /// The field in the form of Wybourne is the field of a `d` shell of
    /// `crystal_field` under the conversion the reference script gives:
    /// a tetragonal field `10Dq, Ds, Dt` is `B^2_0 = -7 Ds`,
    /// `B^4_0 = 2.1 10Dq - 21 Dt` and `B^4_4 = sqrt(5 / 14) 2.1 10Dq`,
    /// the matrix of RustED being traceless; a trigonal field
    /// `Dq, Dsigma, Dtau` is, in the frame of its threefold axis turned
    /// to `z` by the rotation of the reference, `B^2_0 = -7 Dsigma`,
    /// `B^4_0 = -21 Dtau` and `B^4_3 = -2 sqrt(70) Dq`: `|q| <= k`
    /// leaves no `B^2_3` to a threefold axis, three parameters for
    /// three.
    #[test]
    fn the_wybourne_field_is_the_field_of_a_d_shell() {
        let reference = reference();
        // the linear form `parameters` of the reference, at the `values`
        let form = |part: &str, names: &[&str], values: &[f64]| -> Vec<f64> {
            let width = list(&reference[part]["parameters"][names[0]]).len();
            (0..width)
                .map(|k| {
                    names
                        .iter()
                        .zip(values)
                        .map(|(name, value)| list(&reference[part]["parameters"][name])[k] * value)
                        .sum()
                })
                .collect()
        };
        for (ten_dq, ds, dt) in [(1.0, 0.0, 0.0), (0.7, -0.3, 0.2), (-0.4, 0.5, -0.1)] {
            let b = form("d_tetragonal", &["ten_dq", "ds", "dt"], &[ten_dq, ds, dt]);
            let w = Wybourne {
                l: 2,
                terms: vec![(2, 0, b[0], 0.0), (4, 0, b[1], 0.0), (4, 4, b[2], 0.0)],
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let theirs = crystal_field(CrystalField::Tetragonal { ten_dq, ds, dt })
                .expect("the field of RustED");
            assert!(
                deviation(&found, &centered(&theirs)) <= 1e-12,
                "10Dq {ten_dq} Ds {ds} Dt {dt}"
            );
            // the shift of the reference: the mean of the matrix of RustED
            let shift: f64 = ["ten_dq", "ds", "dt"]
                .iter()
                .zip([ten_dq, ds, dt])
                .map(|(name, value)| {
                    reference["d_tetragonal"]["shift"][name]
                        .as_f64()
                        .expect("a shift")
                        * value
                })
                .sum();
            assert!((mean(&theirs) - shift).abs() <= 1e-12);
        }
        let rotation = dense(&reference["d_trigonal"]["rotation"]);
        let mut unit = rotation.adjoint().matmul(&rotation);
        for i in 0..5 {
            unit.add_to(i, i, Complex::from(-1.0));
        }
        assert!(deviation(&unit, &Matrix::zeros(5)) <= 1e-12);
        for (dq, dsigma, dtau) in [(1.0, 0.0, 0.0), (0.6, 0.3, -0.2), (0.5, -0.4, 0.1)] {
            let b = form("d_trigonal", &["dq", "dsigma", "dtau"], &[dq, dsigma, dtau]);
            let w = Wybourne {
                l: 2,
                terms: vec![(2, 0, b[0], 0.0), (4, 0, b[1], 0.0), (4, 3, b[2], 0.0)],
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let theirs = crystal_field(CrystalField::Trigonal { dq, dsigma, dtau })
                .expect("the field of RustED");
            let moved = rotation
                .adjoint()
                .matmul(&centered(&theirs))
                .matmul(&rotation);
            assert!(
                deviation(&found, &moved) <= 1e-12,
                "Dq {dq} Dsigma {dsigma} Dtau {dtau}"
            );
            // and the levels are the same, the rotation aside
            assert!(values_close(
                &eigenvalues(&found),
                &eigenvalues(&centered(&theirs))
            ));
        }
    }

    /// What cannot serve is refused: a shell beyond `f`, `k` of zero, odd
    /// or beyond `2 l`, `q` beyond `k` or negative, a `B^k_q` that is not
    /// finite, and an imaginary `B^k_0`.
    #[test]
    fn a_wybourne_field_out_of_place_is_refused() {
        let field = |l: usize, terms: Vec<(usize, isize, f64, f64)>| {
            crystal_field_wybourne(&Wybourne { l, terms })
        };
        let refused = |found: Result<Matrix, Error>| matches!(found, Err(Error::InvalidInput(_)));
        for bad in [
            Wybourne {
                l: 4,
                terms: vec![(4, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(0, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(3, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(6, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 5, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, -1, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 2, f64::NAN, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 2, 1.0, f64::INFINITY)],
            },
            Wybourne {
                l: 3,
                terms: vec![(6, 0, 1.0, 0.1)],
            },
            // one good term does not save a bad one
            Wybourne {
                l: 3,
                terms: vec![(4, 0, 1.0, 0.0), (2, 3, 1.0, 0.0)],
            },
        ] {
            assert!(refused(crystal_field_wybourne(&bad)), "{bad:?}");
        }
        assert!(field(3, vec![(4, 3, 1.0, 0.0), (2, 0, 1.0, 0.0)]).is_ok());
        assert!(field(2, vec![]).is_ok());
    }
}
