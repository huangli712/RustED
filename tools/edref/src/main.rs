//
// Project : RustED (风荷)
// File    : tools/edref/src/main.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : reference-data generator: writes the fixtures under
//           tests/fixtures from the public APIs of the host codes
//

#![forbid(unsafe_code)]

mod common;
mod feynman_ref;
mod kb_ref;
mod nqist_ref;

use std::path::PathBuf;

/// The generators, run by name or all of them without an argument.
fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let wanted: Vec<String> = std::env::args().skip(1).collect();
    let all = wanted.is_empty();
    let mut written = Vec::new();
    if all || wanted.iter().any(|name| name == "kb") {
        written.extend(kb_ref::generate(&root.join("kb")));
    }
    if all || wanted.iter().any(|name| name == "feynman") {
        written.extend(feynman_ref::generate(&root.join("feynman")));
    }
    if all || wanted.iter().any(|name| name == "nqist") {
        written.extend(nqist_ref::generate(&root.join("nqist")));
    }
    for path in &written {
        println!("{}", path.display());
    }
}
