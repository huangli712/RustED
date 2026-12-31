//
// Project : RustED (风荷)
// File    : src/testing/fixtures.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fixtures of the unit tests read from their tables
//

use fir::toml::{Table, Value};

use fir::toml::parse;

/// The value of the key `name` of the table of a fixture: a fixture
/// without it is mistaken.
pub(crate) fn entry<'a>(table: &'a Table, name: &str) -> &'a Value {
    table
        .get(name)
        .unwrap_or_else(|| panic!("no {name} in the fixture"))
}

/// The value at the `path` of the table of a fixture, its keys one after
/// the other: a fixture without it is mistaken.
pub(crate) fn along<'a>(table: &'a Table, path: &[&str]) -> &'a Value {
    table
        .lookup(path)
        .unwrap_or_else(|| panic!("no {} in the fixture", path.join(".")))
}

/// The items of the list `value`.
pub(crate) fn list(value: &Value) -> &[Value] {
    match value {
        Value::Array(items) => items,
        other => panic!("a list, not {}", other.type_name()),
    }
}

/// The tables of the array of tables `value`.
pub(crate) fn tables(value: &Value) -> &[Table] {
    match value {
        Value::TableArray(found) => found,
        other => panic!("an array of tables, not {}", other.type_name()),
    }
}

/// The number `value`, a float or an integer.
pub(crate) fn number(value: &Value) -> f64 {
    match value {
        Value::Float(found) => *found,
        Value::Integer(found) => *found as f64,
        other => panic!("a number, not {}", other.type_name()),
    }
}

/// The numbers of a list of the fixture.
pub(crate) fn numbers(value: &Value) -> Vec<f64> {
    list(value).iter().map(number).collect()
}

/// The table of the `value`.
pub(crate) fn table(value: &Value) -> &Table {
    match value {
        Value::Table(found) => found,
        other => panic!("a table, not {}", other.type_name()),
    }
}

/// The text of the `value`.
pub(crate) fn text(value: &Value) -> &str {
    match value {
        Value::String(found) => found,
        other => panic!("a text, not {}", other.type_name()),
    }
}

/// The table of the fixture read as the `text`: a fixture that does
/// not parse is mistaken.
pub(crate) fn table_of(text: &str) -> Table {
    parse(text).expect("the fixture parses")
}

/// The table of the fixture `name` of `tests/fixtures`: the text is
/// embedded at the compile time, a fixture that does not parse is
/// mistaken.
macro_rules! fixture {
    ($name:literal) => {
        $crate::testing::table_of(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/",
            $name
        )))
    };
}
pub(crate) use fixture;
