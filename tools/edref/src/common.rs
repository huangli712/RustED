//
// Project : RustED (风荷)
// File    : tools/edref/src/common.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : helpers shared by the generators: fixture writing, host
//           versions and the deterministic random numbers
//

use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use serde_json::Value;
use serde_json::json;

/// The version of the checkout of the `host` (a sibling of the RustED
/// directory): its commit and, when dirty, a note.
pub fn source_version(host: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../")
        .join(host);
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(&dir)
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_owned());
    let shown = &commit[..12.min(commit.len())];
    match git(&["status", "--porcelain"]) {
        Some(state) if !state.is_empty() => format!("{shown}+dirty"),
        _ => shown.to_owned(),
    }
}

/// Write one fixture directory `dir/name` with `meta.json` and
/// `data.json`.
pub fn write(dir: &Path, name: &str, meta: &Value, data: &Value) -> PathBuf {
    let dir = dir.join(name);
    fs::create_dir_all(&dir).expect("create the case directory");
    fs::write(
        dir.join("meta.json"),
        serde_json::to_string_pretty(meta).expect("serialize meta"),
    )
    .expect("write meta.json");
    fs::write(
        dir.join("data.json"),
        serde_json::to_string_pretty(data).expect("serialize data"),
    )
    .expect("write data.json");
    dir
}

/// The metadata every fixture carries.
pub fn meta(source: &str, version: &str, hamiltonian: &str, mode_order: Vec<usize>) -> Value {
    json!({
        "source": source,
        "version": version,
        "hamiltonian": hamiltonian,
        "mode_order": mode_order,
        "beta": 0.0,
        "frequencies": [],
        "conventions": {
            "layout": "row-major, complex entries as [re, im]",
            "greens": "-<T c(tau) c^dag(0)>"
        },
        "atol": 1e-13,
        "rtol": 1e-13
    })
}

/// The real row-major matrix `m` of `n` columns as rows of numbers.
pub fn real_rows(m: &[f64], n: usize) -> Vec<Vec<f64>> {
    m.chunks(n).map(|row| row.to_vec()).collect()
}

/// The complex matrix `a` as rows of `[re, im]` pairs.
pub fn complex_rows(a: &DenseMat) -> Vec<Vec<Value>> {
    (0..a.nrows())
        .map(|i| {
            (0..a.ncols())
                .map(|j| json!([a.get(i, j).re, a.get(i, j).im]))
                .collect()
        })
        .collect()
}

/// Small deterministic xorshift generator.
pub struct Rng(pub u64);

impl Rng {
    /// The next number in `[0, 1)`.
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A random complex number with both parts in `[-0.5, 0.5)`.
    pub fn complex(&mut self) -> Complex {
        Complex::new(self.next() - 0.5, self.next() - 0.5)
    }
}
