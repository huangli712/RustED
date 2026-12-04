#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/export_pairing.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : convert the tables written by pairing into the reference
#           tests/fixtures/external/pomerol_pairing.json
#
# Usage: export_pairing.py --commit COMMIT --run DIR [--run DIR ...]
#        --output FILE
#
# Every directory given with `--run` is one case, named after the
# directory.

import argparse
import json
import pathlib

# the functions of the reference, by the name of their tables
FUNCTIONS = [
    "g_dn_dn",
    "f_up_dn",
    "f_dn_up",
    "f_up_up",
    "f_dn_dn",
    "fd_up_dn",
    "fd_dn_up",
]


def table(path):
    """The rows of a file of numbers: space separated."""
    return [
        [float(word) for word in line.split()]
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def parameters(path):
    """The `case.txt` of a run as a dictionary of floats."""
    found = {}
    for line in path.read_text().splitlines():
        if line.strip():
            name, value = line.split()
            found[name] = float(value)
    return found


def case(run):
    """One case: the parameters, the spectrum and the functions."""
    values = parameters(run / "case.txt")

    consistency = {}
    for line in (run / "consistency.txt").read_text().splitlines():
        if line.strip():
            name, distance = line.split()
            consistency[name] = float(distance)

    functions = {}
    for name in FUNCTIONS:
        functions[name] = {
            "matsubara": [
                [int(n), re, im] for n, re, im in table(run / f"{name}.dat")
            ],
            "tau": [
                [int(k), t, re, im] for k, t, re, im in table(run / f"{name}_tau.dat")
            ],
            "consistency": consistency[name],
        }

    return {
        "name": run.name,
        "U": values["U"],
        "mu": values["mu"],
        "Delta": values["Delta"],
        "beta": values["beta"],
        "n_min": int(values["n_min"]),
        "n_max": int(values["n_max"]),
        "ntau": int(values["ntau"]),
        "spectrum": [row[0] for row in table(run / "spectrum.dat")],
        "functions": functions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="the pinned commit of Pomerol")
    parser.add_argument(
        "--run",
        required=True,
        action="append",
        type=pathlib.Path,
        help="the directory of a reference run, once per case",
    )
    parser.add_argument(
        "--output", required=True, type=pathlib.Path, help="the JSON file to write"
    )
    options = parser.parse_args()

    document = {
        "meta": {
            "tool": "pomerol",
            "repository": "https://github.com/pomerol-ed/pomerol",
            "commit": options.commit,
            "program": "pairing",
            "conventions": {
                "hamiltonian": (
                    "U n_up n_down - mu (n_up + n_down) + "
                    "Delta (c^dag_up c^dag_down + h.c.) on one site"
                ),
                "definition": (
                    "every function is -<T F_1(t) F_2(0)>, F_1 and F_2 the operators "
                    "of its name: g_dn_dn the normal function of the spin down, "
                    "f_up_dn, f_dn_up, f_up_up and f_dn_dn the anomalous functions "
                    "of the annihilation operators, fd_up_dn and fd_dn_up those of "
                    "the creation operators"
                ),
                "matsubara": (
                    "(n, Re, Im) of the function at i w_n, w_n = (2 n + 1) pi / beta"
                ),
                "tau": (
                    "(k, t, Re, Im) of the function at t = k beta / ntau, "
                    "k = 0..ntau; the ends hold the limits of the interior"
                ),
                "consistency": (
                    "the largest distance of a function to its computation with "
                    "the pole resolution 1e-6"
                ),
            },
        },
        "cases": [case(run) for run in options.run],
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {options.output}: {len(document['cases'])} cases")


if __name__ == "__main__":
    main()
