//
// Project : RustED (风荷)
// File    : src/atomic/atom_data.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the atomic data of EDRIXS built in, Slater integrals and edges
//

use std::sync::OnceLock;

use crate::atomic::coulomb::{CoulombTensor, InterShell, SlaterShell, SlaterShells};
use crate::error::Error;

use crate::atomic::atom_table::TEXT;

/// A configuration or an edge of an element: its key and the numbers
/// on both sides of the bar.
struct Record {
    key: &'static str,
    before: Vec<f64>,
    after: Vec<f64>,
}

/// An element of the table.
struct Element {
    name: &'static str,
    data: Vec<Record>,
    edges: Vec<Record>,
}

/// The table.
struct Table {
    symbols: Vec<&'static str>,
    elements: Vec<Element>,
}

impl Table {
    /// The element of the `symbol`, `None` if the table holds none.
    fn element(&self, symbol: &str) -> Option<&Element> {
        self.elements.iter().find(|element| element.name == symbol)
    }
}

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
    /// shells, as `CoulombTensor::from_shells` takes them.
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
    pub fn shells(&self) -> Result<SlaterShells, Error> {
        let (flat, _) = self.padded("shells")?;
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
        let mut inter = Vec::new();
        for b in 1..l.len() {
            for a in 0..b {
                let count = between(l[a], l[b]);
                inter.push(InterShell {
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
        Ok(SlaterShells { shells, inter })
    }

    /// The Coulomb interaction of the configuration, `scale` on the
    /// `F^k` of `k >= 2` and on every `G^k`, the `F^0` untouched: the
    /// value a model fixes otherwise, by `with_f0`.
    ///
    /// # Errors
    /// Returns the errors of `shells` and of `CoulombTensor::from_shells`.
    pub fn coulomb(&self, scale: f64) -> Result<CoulombTensor, Error> {
        let mut shells = self.shells()?;
        let direct = shells
            .shells
            .iter_mut()
            .map(|shell| &mut shell.f)
            .chain(shells.inter.iter_mut().map(|pair| &mut pair.f));
        for list in direct {
            for f in list.iter_mut().skip(1) {
                *f *= scale;
            }
        }
        for g in shells.inter.iter_mut().flat_map(|pair| &mut pair.g) {
            *g *= scale;
        }
        CoulombTensor::from_shells(&shells)
    }

    /// The configuration with the `F^0` of every shell replaced by a
    /// value of `f0`, one a shell; the list is completed to its full
    /// length first, the integrals missing being zeros.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a number of values other than
    /// the number of shells, and the errors of `shells` on the list.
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

/// The symbols of the elements of the table, in the order of the
/// alphabet.
pub fn atomic_elements() -> &'static [&'static str] {
    &table().symbols
}

/// The keys of the configurations of the `element`, the edges apart.
///
/// # Errors
/// Returns `Error::InvalidInput` for an element the table does not
/// hold.
pub fn atom_keys(element: &str) -> Result<Vec<&'static str>, Error> {
    let found = find(element, "atom_keys")?;
    Ok(found.data.iter().map(|record| record.key).collect())
}

/// The atomic data of the configuration `key` of the `element`, the
/// keys being those `atom_keys` gives.
///
/// # Errors
/// Returns `Error::InvalidInput` for an element or a configuration the
/// table does not hold.
pub fn atom_data(element: &str, key: &str) -> Result<ElementShells, Error> {
    let found = find(element, "atom_data")?;
    let record = found
        .data
        .iter()
        .find(|record| record.key == key)
        .ok_or_else(|| {
            Error::InvalidInput(format!("atom_data: {element} has no configuration `{key}`"))
        })?;
    let (orbitals, occupations) =
        shells_of(key).map_err(|what| Error::InvalidInput(format!("atom_data: {what}")))?;
    Ok(ElementShells {
        element: found.name.to_owned(),
        key: record.key.to_owned(),
        orbitals,
        occupations,
        slater: record.before.clone(),
        soc: record.after.clone(),
    })
}

/// The energy and the width of the `edge` of the `element`: the first
/// line of a merged edge, `edge_data_all` giving them all. The width
/// is the full width at half maximum, the `gamma` of EDRIXS: the half
/// width of the Lorentzian is half of it.
///
/// # Errors
/// Returns `Error::InvalidInput` for an element or an edge the table
/// does not hold.
pub fn edge_data(element: &str, edge: &str) -> Result<(f64, f64), Error> {
    edge_data_all(element, edge)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "edge_data: the edge `{edge}` of {element} holds no number"
            ))
        })
}

/// The energies and the widths of the `edge` of the `element`, one a
/// line: two for a merged edge, `L23` holding `L2` then `L3`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an element or an edge the table
/// does not hold, and for an edge whose energies and widths are not as
/// many: `O45` of `U` and of `Pu` hold two energies and one width in
/// the files, and no line of theirs is given.
pub fn edge_data_all(element: &str, edge: &str) -> Result<Vec<(f64, f64)>, Error> {
    let found = find(element, "edge_data_all")?;
    let record = found
        .edges
        .iter()
        .find(|record| record.key == edge)
        .ok_or_else(|| {
            Error::InvalidInput(format!("edge_data_all: {element} has no edge `{edge}`"))
        })?;
    let (energies, widths) = (record.before.len(), record.after.len());
    if energies != widths {
        return Err(Error::InvalidInput(format!(
            "edge_data_all: `{edge}` of {element}: energies {energies}, widths {widths}, no line"
        )));
    }
    Ok(record
        .before
        .iter()
        .zip(&record.after)
        .map(|(one, other)| (*one, *other))
        .collect())
}

/// The element of the `symbol`, the error of `caller` for an element
/// the table does not hold.
///
/// # Errors
///
/// Returns `Error::InvalidInput`, the message of `caller`, for an element the
/// table does not hold.
fn find(symbol: &str, caller: &str) -> Result<&'static Element, Error> {
    table().element(symbol).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{caller}: the element `{symbol}` is not in the table"
        ))
    })
}

/// The table, parsed at the first call and kept.
///
/// # Panics
/// Panics if the embedded table is malformed, which the tests of the
/// module rule out; the message gives the line, the element and the
/// key.
fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| parse(TEXT).expect("the table of the atomic data is malformed"))
}

/// The table read from its `text`: a record `element` begins an
/// element and a record `data` or `edge` adds to the last one, the key
/// and the numbers on both sides of the bar.
///
/// A line of another kind, a malformed key, a word that is not a
/// number, or a list of a length the key does not give `Err` with the
/// line, the element and the key.
///
/// # Errors
///
/// Returns a `String` that names the fault with the line, the element and the
/// key.
fn parse(text: &'static str) -> Result<Table, String> {
    let mut table = Table {
        symbols: Vec::new(),
        elements: Vec::new(),
    };
    // the element the next records belong to, told in the messages
    let mut open = "no element";
    for (number, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(kind) = words.first().copied() else {
            continue;
        };
        let place = format!("line {}: {open}: ", number + 1);
        match kind {
            "element" => {
                if words.len() != 2 {
                    return Err(format!("{place}`element` takes one symbol, got `{line}`"));
                }
                open = words[1];
                table.symbols.push(open);
                table.elements.push(Element {
                    name: open,
                    data: Vec::new(),
                    edges: Vec::new(),
                });
            }
            "data" => {
                let element = table
                    .elements
                    .last_mut()
                    .ok_or_else(|| format!("{place}`data` before any `element`"))?;
                let (key, before, after) = cut(&words).map_err(|what| format!("{place}{what}"))?;
                let (orbitals, _) = shells_of(key).map_err(|what| format!("{place}{what}"))?;
                let (full, _) = layout(&orbitals);
                let told = if before.is_empty() || before.len() > full {
                    Some(format!("{} Slater integrals, at most {full}", before.len()))
                } else if after.len() != orbitals.len() {
                    Some(format!(
                        "shells {}, spin-orbit couplings {}",
                        orbitals.len(),
                        after.len()
                    ))
                } else {
                    None
                };
                if let Some(told) = told {
                    return Err(format!("{place}`{key}`: {told}"));
                }
                element.data.push(Record { key, before, after });
            }
            "edge" => {
                let element = table
                    .elements
                    .last_mut()
                    .ok_or_else(|| format!("{place}`edge` before any `element`"))?;
                let (key, before, after) = cut(&words).map_err(|what| format!("{place}{what}"))?;
                if before.is_empty() || after.is_empty() {
                    return Err(format!(
                        "{place}`{key}`: energies {}, widths {}",
                        before.len(),
                        after.len()
                    ));
                }
                element.edges.push(Record { key, before, after });
            }
            other => {
                return Err(format!("{place}`{other}` is not a record of the table"));
            }
        }
    }
    Ok(table)
}

/// The key of a record `data` or `edge` and its numbers: the words
/// `<key> <numbers> | <numbers>` after the kind.
///
/// # Errors
///
/// Returns a `String` for a record without a key, without a bar or with a word
/// that is not a number.
fn cut(words: &[&'static str]) -> Result<(&'static str, Vec<f64>, Vec<f64>), String> {
    let key = words.get(1).copied().ok_or_else(|| "no key".to_owned())?;
    let bar = words[2..]
        .iter()
        .position(|word| *word == "|")
        .ok_or_else(|| format!("`{key}`: no bar"))?
        + 2;
    let numbers = |slice: &[&'static str]| -> Result<Vec<f64>, String> {
        slice
            .iter()
            .map(|word| {
                word.parse::<f64>()
                    .map_err(|_| format!("`{key}`: `{word}` is not a number"))
            })
            .collect()
    };
    Ok((key, numbers(&words[2..bar])?, numbers(&words[bar + 1..])?))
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
fn shells_of(key: &str) -> Result<(Vec<usize>, Vec<usize>), String> {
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

/// The number of the direct and of the exchange integrals of two
/// shells of the angular momenta `a` and `b`: as many `F^k` for
/// `k = 0, 2, ..., 2 min(a, b)` as `G^k` for `k = |a - b|`,
/// `|a - b| + 2, ..., a + b`.
fn between(a: usize, b: usize) -> usize {
    a.min(b) + 1
}

/// The full length of the flat list of the shells `l` and the position
/// of the `F^0` of every shell in it.
fn layout(l: &[usize]) -> (usize, Vec<usize>) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    /// The largest distance between the elements of two tensors.
    fn distance(a: &CoulombTensor, b: &CoulombTensor) -> f64 {
        a.u.iter()
            .zip(&b.u)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// The table parses whole: every entry is read back, the electrons
    /// of a key are those of its shells, and the counts are those of
    /// the files of EDRIXS.
    #[test]
    fn the_whole_table_parses() {
        let table = parse(TEXT).expect("the table is well formed");
        assert_eq!(table.elements.len(), 62);
        assert_eq!(atomic_elements(), table.symbols.as_slice());
        let (mut keys, mut edges, mut unpaired) = (0, 0, 0);
        for element in &table.elements {
            let found = atom_keys(element.name).expect("the keys");
            assert_eq!(found.len(), element.data.len(), "{}", element.name);
            keys += found.len();
            edges += element.edges.len();
            for record in &element.data {
                let found = atom_data(element.name, record.key)
                    .unwrap_or_else(|what| panic!("{} {}: {what}", element.name, record.key));
                assert_eq!(found.element, element.name);
                assert_eq!(found.key, record.key);
                assert_eq!(found.orbitals.len(), found.occupations.len());
                assert_eq!(found.soc.len(), found.orbitals.len(), "{}", record.key);
                assert_eq!(found.slater.len(), record.before.len());
                // the electrons the key writes, counted a second time
                let written: usize = record
                    .key
                    .split('_')
                    .map(|part| {
                        let at = part
                            .find(|c: char| c.is_ascii_alphabetic())
                            .expect("a shell");
                        part[at + 1..].parse::<usize>().expect("the electrons")
                    })
                    .sum();
                assert_eq!(
                    found.occupations.iter().sum::<usize>(),
                    written,
                    "{} {}",
                    element.name,
                    record.key
                );
                found.shells().expect("the shells");
            }
            for record in &element.edges {
                let paired = edge_data_all(element.name, record.key);
                if record.before.len() == record.after.len() {
                    let all = paired.expect("the edge");
                    assert_eq!(
                        all.len(),
                        record.before.len(),
                        "{} {}",
                        element.name,
                        record.key
                    );
                } else {
                    // two edges of the files hold two energies and one width
                    assert!(paired.is_err(), "{} {}", element.name, record.key);
                    unpaired += 1;
                }
            }
        }
        assert_eq!(keys, 11_876);
        assert_eq!(edges, 1_411);
        assert_eq!(unpaired, 2, "the edges that pair with nothing");
        let mut names: Vec<&str> = table
            .elements
            .iter()
            .flat_map(|element| element.edges.iter().map(|record| record.key))
            .collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 33);
        assert!(atom_keys("Ni").expect("Ni").contains(&"3d9_2p5"));
        assert_eq!(table.symbols.first(), Some(&"Ac"));
        assert_eq!(table.symbols.last(), Some(&"Zr"));
    }

    /// The records the plan named, read from the files of EDRIXS.
    #[test]
    fn the_records_of_the_files() {
        let ni = atom_data("Ni", "3d8").expect("Ni 3d8");
        assert_eq!(ni.element, "Ni");
        assert_eq!(ni.key, "3d8");
        assert_eq!(ni.slater, [0.0, 12.234, 7.598]);
        assert_eq!(ni.soc, [0.083]);
        assert_eq!(ni.orbitals, [2]);
        assert_eq!(ni.occupations, [8]);

        let ni = atom_data("Ni", "3d8_2p5").expect("Ni 3d8_2p5");
        assert_eq!(ni.slater, [0.0, 14.021, 8.764, 0.0, 8.35, 6.332, 3.603]);
        assert_eq!(ni.soc, [0.112, 11.505]);
        assert_eq!(ni.orbitals, [2, 1]);
        assert_eq!(ni.occupations, [8, 5]);

        let ni = atom_data("Ni", "3d9_2p5").expect("Ni 3d9_2p5");
        assert_eq!(ni.slater, [0.0, 13.006, 8.084, 0.0, 7.721, 5.787, 3.291]);
        assert_eq!(ni.soc, [0.102, 11.507]);
        assert_eq!(ni.occupations, [9, 5]);

        // a shell of fewer than two electrons borrows the record of the
        // two-electron one
        for key in ["4f0", "4f1"] {
            let ce = atom_data("Ce", key).expect("Ce");
            assert_eq!(ce.slater, [0.0, 10.223, 6.347, 4.548], "{key}");
            assert_eq!(ce.soc, [0.087], "{key}");
            assert_eq!(ce.orbitals, [3], "{key}");
        }

        let ce = atom_data("Ce", "4f2_2p5").expect("Ce 4f2_2p5");
        assert_eq!(
            ce.slater,
            [0.0, 12.436, 7.808, 5.619, 0.0, 1.408, 0.13, 0.083]
        );
        assert_eq!(ce.soc, [0.106, 304.694]);

        let u = atom_data("U", "5f0").expect("U 5f0");
        assert_eq!(u.soc, [0.287]);

        let fe = atom_data("Fe", "3d0_4p1_2p5").expect("Fe 3d0_4p1_2p5");
        assert_eq!(fe.slater.len(), 17);
        assert_eq!(fe.soc, [0.118, 0.305, 8.229]);
        assert_eq!(fe.orbitals, [2, 1, 1]);
        assert_eq!(fe.occupations, [0, 1, 5]);
    }

    /// The edges the plan named, and a merged edge in its two lines.
    #[test]
    fn the_edges_of_the_files() {
        assert_eq!(edge_data("Ni", "L3").expect("Ni L3"), (852.7, 0.55));
        assert_eq!(edge_data("Ni", "L2").expect("Ni L2"), (870.0, 1.4));
        assert_eq!(edge_data("Ce", "L3").expect("Ce L3"), (5723.0, 3.48));
        assert_eq!(edge_data("U", "M5").expect("U M5"), (3552.0, 3.94));
        assert_eq!(
            edge_data_all("Ni", "L23").expect("Ni L23"),
            [(870.0, 1.4), (852.7, 0.55)]
        );
        assert_eq!(edge_data("Ni", "L23").expect("Ni L23"), (870.0, 1.4));
    }

    /// The flat list is cut as `slater_integrals_name` orders it and
    /// completed with zeros: two shells, three shells, and a shell of
    /// `f` beside one of `p`.
    #[test]
    fn the_list_is_cut_as_the_rule_says() {
        let ni = atom_data("Ni", "3d8_2p5")
            .expect("Ni 3d8_2p5")
            .shells()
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
            ni.inter,
            vec![InterShell {
                a: 0,
                b: 1,
                f: vec![0.0, 8.35],
                g: vec![6.332, 3.603],
            }]
        );

        let fe = atom_data("Fe", "3d0_4p1_2p5")
            .expect("Fe")
            .shells()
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
            fe.inter,
            vec![
                InterShell {
                    a: 0,
                    b: 1,
                    f: vec![0.0, 0.0],
                    g: vec![0.0, 0.0],
                },
                InterShell {
                    a: 0,
                    b: 2,
                    f: vec![0.0, 0.0],
                    g: vec![0.0, 0.0],
                },
                InterShell {
                    a: 1,
                    b: 2,
                    f: vec![0.0, 2.158],
                    g: vec![0.758, 0.854],
                },
            ]
        );

        let ce = atom_data("Ce", "4f2_2p5")
            .expect("Ce")
            .shells()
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
            ce.inter,
            vec![InterShell {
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
            inter: vec![InterShell {
                a: 0,
                b: 1,
                f: vec![0.0, 8.35 * 0.8],
                g: vec![6.332 * 0.8, 3.603 * 0.8],
            }],
        };
        let expected = CoulombTensor::from_shells(&by_hand).expect("the tensor");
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
        let expected = CoulombTensor::from_shells(&SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![5.0, 3.2, 1.6],
            }],
            inter: vec![],
        })
        .expect("the tensor");
        assert!(distance(&kept, &expected) <= 1e-14);
        let scaled_too = CoulombTensor::from_shells(&SlaterShells {
            shells: vec![SlaterShell {
                l: 2,
                f: vec![4.0, 3.2, 1.6],
            }],
            inter: vec![],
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
        let shells = replaced.shells().expect("the shells");
        assert_eq!(shells.shells[0].f[0], 1.0);
        assert_eq!(shells.shells[1].f, [2.0, 0.0]);

        assert_eq!(ni.zeta(1.0), [0.112, 11.505]);
        assert_eq!(ni.zeta(2.0), [0.224, 23.01]);
    }

    /// The two edges of the files that hold two energies and one
    /// width, `O45` of `U` and of `Pu`: kept in the table as they are
    /// and refused by the reader, which pairs an energy with a width.
    #[test]
    fn the_edges_that_pair_with_nothing() {
        let table = parse(TEXT).expect("the table is well formed");
        for (element, energies) in [("Pu", [113.0, 102.0]), ("U", [102.8, 94.2])] {
            let found = table.element(element).expect("the element");
            let record = found
                .edges
                .iter()
                .find(|record| record.key == "O45")
                .expect("the edge");
            assert_eq!(record.before, energies, "{element}");
            assert_eq!(record.after, [0.1], "{element}");
            for refused in [
                edge_data_all(element, "O45").map(|_| ()),
                edge_data(element, "O45").map(|_| ()),
            ] {
                assert!(matches!(refused, Err(Error::InvalidInput(_))), "{element}");
            }
        }
    }

    /// An element, a configuration or an edge the table does not hold,
    /// a list too long, more shells than the rule knows, and a wrong
    /// number of `F^0` give `Error::InvalidInput`.
    #[test]
    fn what_is_refused() {
        for found in [
            atom_data("Xx", "3d8"),
            atom_data("Ni", "3p8"),
            atom_data("ni", "3d8"),
        ] {
            assert!(matches!(found, Err(Error::InvalidInput(_))));
        }
        for found in [edge_data("Ni", "Q7"), edge_data("Xx", "L3")] {
            assert!(matches!(found, Err(Error::InvalidInput(_))));
        }
        assert!(matches!(atom_keys("Xx"), Err(Error::InvalidInput(_))));
        assert!(matches!(
            edge_data_all("Ni", "Q7"),
            Err(Error::InvalidInput(_))
        ));

        let ni = atom_data("Ni", "3d8_2p5").expect("Ni 3d8_2p5");
        assert!(matches!(ni.with_f0(&[1.0]), Err(Error::InvalidInput(_))));
        let too_long = ElementShells {
            slater: vec![0.0; 10],
            ..ni.clone()
        };
        assert!(matches!(too_long.shells(), Err(Error::InvalidInput(_))));
        assert!(matches!(too_long.coulomb(1.0), Err(Error::InvalidInput(_))));
        let four = ElementShells {
            orbitals: vec![0, 0, 0, 0],
            ..ni.clone()
        };
        assert!(matches!(four.shells(), Err(Error::InvalidInput(_))));
    }

    /// A malformed line is refused with its line, its element and its
    /// key.
    #[test]
    fn the_parser_names_the_culprit() {
        let table = parse("element Ni\ndata 3d8 0.0 12.234 7.598 | 0.083\nedge L3 852.7 | 0.55\n")
            .expect("well formed");
        assert_eq!(table.symbols, ["Ni"]);
        assert_eq!(table.elements[0].data.len(), 1);
        assert_eq!(table.elements[0].edges.len(), 1);
        assert_eq!(table.elements[0].data[0].before, [0.0, 12.234, 7.598]);
        assert_eq!(table.elements[0].data[0].after, [0.083]);
        assert_eq!(table.elements[0].edges[0].key, "L3");

        let culprits: [(&str, &[&str]); 9] = [
            (
                "element Ni Fe\n",
                &["line 1: no element", "takes one symbol"],
            ),
            (
                "data 3d8 0.0 | 0.083\n",
                &["line 1: no element", "before any `element`"],
            ),
            (
                "element Ni\nnote L3 852.7\n",
                &["line 2: Ni", "`note` is not a record"],
            ),
            (
                "element Ni\ndata 3d8 0.0 x | 0.083\n",
                &["line 2: Ni", "`3d8`", "`x` is not a number"],
            ),
            (
                "element Ni\ndata 3d8 0.0 12.234 7.598 1.0 | 0.083\n",
                &["line 2: Ni", "`3d8`", "4 Slater integrals, at most 3"],
            ),
            (
                "element Ni\ndata 3d8 0.0 12.234 7.598 | 0.083 0.1\n",
                &["line 2: Ni", "`3d8`", "shells 1, spin-orbit couplings 2"],
            ),
            (
                "element Ni\ndata 3d8 0.0 12.234 7.598 0.083\n",
                &["line 2: Ni", "`3d8`", "no bar"],
            ),
            (
                "element Ni\ndata 3x8 0.0 | 0.083\n",
                &["line 2: Ni", "`3x8`", "names no shell"],
            ),
            (
                "element Ni\nedge L3 | 0.55 0.6\n",
                &["line 2: Ni", "`L3`", "energies 0, widths 2"],
            ),
        ];
        for (bad, told) in culprits {
            let Err(what) = parse(bad) else {
                panic!("`{bad}` was taken");
            };
            for expected in told {
                assert!(
                    what.contains(expected),
                    "`{bad}`: `{what}` lacks `{expected}`"
                );
            }
        }
    }
}
