//
// Project : RustED (风荷)
// File    : examples/screening/tables.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the tables of the study, one file per table, tab separated
//

//! The tables of the study: a directory of tab separated files with a
//! header, a row written at a time.

use std::fs::{DirBuilder, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The directory of the tables.
pub struct Tables {
    /// The directory.
    dir: PathBuf,
}

impl Tables {
    /// The directory `dir`, made when it does not exist.
    pub fn new(dir: &Path) -> std::io::Result<Tables> {
        DirBuilder::new().recursive(true).create(dir)?;
        Ok(Tables {
            dir: dir.to_path_buf(),
        })
    }

    /// The table `name.tsv` of the columns `header`, an empty file
    /// holding the header alone.
    pub fn open(&self, name: &str, header: &[&str]) -> std::io::Result<Table> {
        let file = File::create(self.dir.join(format!("{name}.tsv")))?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{}", header.join("\t"))?;
        Ok(Table { writer })
    }
}

/// An open table.
pub struct Table {
    writer: BufWriter<File>,
}

impl Table {
    /// Append the row of the `cells`.
    pub fn row(&mut self, cells: &[String]) -> std::io::Result<()> {
        writeln!(self.writer, "{}", cells.join("\t"))
    }
}

/// A floating point cell.
pub fn f(x: f64) -> String {
    format!("{x:.10e}")
}

/// A text cell.
pub fn s(text: &str) -> String {
    text.to_owned()
}

/// An integer cell.
pub fn u(x: usize) -> String {
    x.to_string()
}
