//
// Project : RustED (风荷)
// File    : tests/common/fixture.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : loader and writer of the reference fixtures
//

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;

use rusted::Complex;

/// Metadata of a fixture (`meta.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    /// Code that produced the data.
    pub source: String,

    /// Version or commit of the source.
    pub version: String,

    /// Description of the case.
    pub hamiltonian: String,

    /// Factor identifiers in the mode order of the source.
    #[serde(default)]
    pub mode_order: Vec<usize>,

    /// Inverse temperature.
    #[serde(default)]
    pub beta: f64,

    /// Frequencies of the frequency-domain arrays.
    #[serde(default)]
    pub frequencies: Vec<f64>,

    /// The conventions of the source, as `name -> text`.
    #[serde(default)]
    pub conventions: BTreeMap<String, String>,

    /// Absolute tolerance of the comparison.
    pub atol: f64,

    /// Relative tolerance of the comparison.
    pub rtol: f64,
}

/// A reference case: the metadata and the named arrays of `data.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fixture {
    /// The metadata.
    pub meta: Meta,

    /// The named arrays.
    pub data: BTreeMap<String, Value>,
}

impl Fixture {
    /// Load the fixture of the directory `dir`.
    pub fn load(dir: &Path) -> Result<Fixture, String> {
        let meta: Meta = read_json(&dir.join("meta.json"))?;
        let data: BTreeMap<String, Value> = read_json(&dir.join("data.json"))?;
        Ok(Fixture { meta, data })
    }

    /// Write the fixture into the directory `dir`.
    pub fn write(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let meta = serde_json::to_string_pretty(&self.meta).map_err(|e| e.to_string())?;
        let data = serde_json::to_string_pretty(&self.data).map_err(|e| e.to_string())?;
        fs::write(dir.join("meta.json"), meta).map_err(|e| e.to_string())?;
        fs::write(dir.join("data.json"), data).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// The real array `name`.
    pub fn real(&self, name: &str) -> Result<Vec<f64>, String> {
        match self.data.get(name) {
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| item.as_f64().ok_or_else(|| format!("{name}: not a number")))
                .collect(),
            _ => Err(format!("{name}: not an array")),
        }
    }

    /// The complex array `name` of `[re, im]` pairs.
    pub fn complex(&self, name: &str) -> Result<Vec<Complex>, String> {
        match self.data.get(name) {
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| match item {
                    Value::Array(pair) if pair.len() == 2 => Ok(Complex::new(
                        pair[0]
                            .as_f64()
                            .ok_or_else(|| format!("{name}: bad real part"))?,
                        pair[1]
                            .as_f64()
                            .ok_or_else(|| format!("{name}: bad imaginary part"))?,
                    )),
                    _ => Err(format!("{name}: not an [re, im] pair")),
                })
                .collect(),
            _ => Err(format!("{name}: not an array")),
        }
    }

    /// The complex matrix `name` (a list of rows of `[re, im]` pairs).
    pub fn complex_matrix(&self, name: &str) -> Result<Vec<Vec<Complex>>, String> {
        match self.data.get(name) {
            Some(Value::Array(rows)) => rows
                .iter()
                .map(|row| match row {
                    Value::Array(pairs) => pairs.iter().map(|item| pair(item, name)).collect(),
                    _ => Err(format!("{name}: not a list of rows")),
                })
                .collect(),
            _ => Err(format!("{name}: not an array")),
        }
    }

    /// The complex matrix `name` stored as the rows `[i, j, re, im]` of
    /// its non-zero entries; `dim` is the dimension of the matrix.
    pub fn sparse_complex_matrix(
        &self,
        name: &str,
        dim: usize,
    ) -> Result<Vec<Vec<Complex>>, String> {
        match self.data.get(name) {
            Some(Value::Array(items)) => {
                let mut rows = vec![vec![Complex::ZERO; dim]; dim];
                for item in items {
                    let Value::Array(parts) = item else {
                        return Err(format!("{name}: not an [i, j, re, im] row"));
                    };
                    let [i, j, re, im] = parts.as_slice() else {
                        return Err(format!("{name}: not an [i, j, re, im] row"));
                    };
                    let index = |v: &Value, what: &str| {
                        v.as_u64()
                            .filter(|k| *k <= usize::MAX as u64)
                            .map(|k| k as usize)
                            .ok_or_else(|| format!("{name}: bad {what}"))
                    };
                    let (i, j) = (index(i, "row")?, index(j, "column")?);
                    if i >= dim || j >= dim {
                        return Err(format!("{name}: entry ({i}, {j}) outside {dim} x {dim}"));
                    }
                    rows[i][j] = Complex::new(
                        re.as_f64()
                            .ok_or_else(|| format!("{name}: bad real part"))?,
                        im.as_f64()
                            .ok_or_else(|| format!("{name}: bad imaginary part"))?,
                    );
                }
                Ok(rows)
            }
            _ => Err(format!("{name}: not an array")),
        }
    }

    /// The real matrix `name` (a list of rows).
    pub fn matrix(&self, name: &str) -> Result<Vec<Vec<f64>>, String> {
        match self.data.get(name) {
            Some(Value::Array(rows)) => rows
                .iter()
                .map(|row| match row {
                    Value::Array(items) => items
                        .iter()
                        .map(|item| item.as_f64().ok_or_else(|| format!("{name}: not a number")))
                        .collect(),
                    _ => Err(format!("{name}: not a list of rows")),
                })
                .collect(),
            _ => Err(format!("{name}: not an array")),
        }
    }
}

/// Decode one `[re, im]` pair.
fn pair(item: &Value, name: &str) -> Result<Complex, String> {
    match item {
        Value::Array(parts) if parts.len() == 2 => Ok(Complex::new(
            parts[0]
                .as_f64()
                .ok_or_else(|| format!("{name}: bad real part"))?,
            parts[1]
                .as_f64()
                .ok_or_else(|| format!("{name}: bad imaginary part"))?,
        )),
        _ => Err(format!("{name}: not an [re, im] pair")),
    }
}

/// Parse a JSON file of the type `T`.
fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Whether `a` and `b` agree within the tolerance of `meta`.
pub fn close(a: f64, b: f64, meta: &Meta) -> bool {
    (a - b).abs() <= meta.atol + meta.rtol * b.abs()
}
