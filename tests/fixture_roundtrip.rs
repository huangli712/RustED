//
// Project : RustED (风荷)
// File    : tests/fixture_roundtrip.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a fixture survives a round trip through its JSON files
//

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;

use serde_json::json;

use common::fixture::Fixture;
use common::fixture::Meta;

use common::fixture::close;

/// A fixture written to disk loads back unchanged, and the arrays
/// decode to the typed accessors.
#[test]
fn fixture_round_trips_through_json() {
    let dir = std::env::temp_dir().join(format!("rusted-fixture-{}", std::process::id()));
    let fixture = Fixture {
        meta: Meta {
            source: "kadanoffbaym".to_owned(),
            version: "0.1.0".to_owned(),
            hamiltonian: "two-level atom".to_owned(),
            mode_order: vec![0, 1],
            beta: 10.0,
            frequencies: vec![0.5, 1.5],
            conventions: BTreeMap::from([("greens".to_owned(), "-<T c c^dag>".to_owned())]),
            atol: 1e-12,
            rtol: 1e-12,
        },
        data: BTreeMap::from([
            ("evals".to_owned(), json!([0.0, 1.0, 2.5])),
            ("greens".to_owned(), json!([[0.5, 0.0], [-0.25, 0.125]])),
            ("block".to_owned(), json!([[1.0, 0.0], [0.0, -1.0]])),
        ]),
    };
    fixture.write(&dir).expect("write");
    let back = Fixture::load(&dir).expect("load");
    assert_eq!(back, fixture);
    assert_eq!(back.real("evals").expect("real"), [0.0, 1.0, 2.5]);
    assert_eq!(
        back.complex("greens").expect("complex"),
        [
            rusted::Complex::new(0.5, 0.0),
            rusted::Complex::new(-0.25, 0.125)
        ]
    );
    assert_eq!(
        back.matrix("block").expect("matrix"),
        [[1.0, 0.0], [0.0, -1.0]]
    );
    assert!(back.real("greens").is_err());
    assert!(back.complex("missing").is_err());
    assert!(Fixture::load(&dir.join("missing")).is_err());
    assert!(close(1.0, 1.0 + 1e-13, &back.meta));
    assert!(!close(1.0, 1.1, &back.meta));
    std::fs::remove_dir_all(&dir).expect("cleanup");
}
