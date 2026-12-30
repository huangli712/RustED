//
// Project : RustED (风荷)
// File    : src/main.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the executable of RustED: one command line, five commands
//

//! The command line of RustED: `rusted <command> --key value ...`, the
//! commands `dmft`, `impurity`, `quench`, `spin` and `xas`.
//!
//! `rusted --help` lists the commands, `rusted <command> --help` the
//! keys of a command.

mod cli;

use std::process::ExitCode;

use std::env::args;

/// The commands of the executable, each with the line about it.
const COMMANDS: &[(&str, &str)] = &[
    ("dmft", "the dynamical mean-field loop of the Bethe lattice"),
    (
        "impurity",
        "the thermodynamics and the Green's function of an atom or a cluster",
    ),
    (
        "quench",
        "the expectation values after a quench of the Hubbard atom or dimer",
    ),
    (
        "spin",
        "the low-energy levels and the correlations of a Heisenberg chain or ring",
    ),
    (
        "xas",
        "the X-ray absorption and the resonant inelastic scattering",
    ),
];

/// The usage of the executable.
fn usage() -> String {
    let mut out = String::from("usage: rusted <command> [--key value ...]\n\ncommands:\n");
    for (name, about) in COMMANDS {
        out.push_str(&format!("  {name}  {about}\n"));
    }
    out.push_str(
        "\n  --help  this text\n\n`rusted <command> --help` lists the keys of a command.\n",
    );
    out
}

fn main() -> ExitCode {
    let mut words = args().skip(1);
    let Some(command) = words.next() else {
        print!("{}", usage());
        return ExitCode::from(2);
    };
    if command == "--help" || command == "-h" || command == "help" {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let args: Vec<String> = words.collect();
    let outcome = match command.as_str() {
        "dmft" => cli::dmft(&args),
        "impurity" => cli::impurity(&args),
        "quench" => cli::quench(&args),
        "spin" => cli::spin(&args),
        "xas" => cli::xas(&args),
        other => {
            let names: Vec<&str> = COMMANDS.iter().map(|(name, _)| *name).collect();
            eprintln!(
                "rusted: the command {other} is not one of {}",
                names.join(", ")
            );
            return ExitCode::from(2);
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted {command}: {message}");
            ExitCode::FAILURE
        }
    }
}
