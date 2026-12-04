#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/export_three_point.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : convert the tables written by three_point into the
#           reference tests/fixtures/external/pomerol_three_point.json
#
# Usage: export_three_point.py --commit COMMIT --run DIR [--run DIR ...]
#        --output FILE
#
# Every directory given with `--run` is one case, named after the
# directory.

import argparse
import json
import pathlib

# the channels of the reference, by the name of their tables
CHANNELS = ["PP", "PH", "xPH"]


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
    """One case: the parameters, the spectrum and the channels."""
    values = parameters(run / "case.txt")

    consistency = {}
    for line in (run / "consistency.txt").read_text().splitlines():
        if line.strip():
            name, distance = line.split()
            consistency[name] = float(distance)

    channels = {}
    for name in CHANNELS:
        channels[name] = {
            "points": [
                [int(n1), int(n2), re, im] for n1, n2, re, im in table(run / f"{name}.dat")
            ],
            "consistency": consistency[name],
        }

    return {
        "name": run.name,
        "sites": int(values["sites"]),
        "U": values["U"],
        "t": values["t"],
        "mu": values["mu"],
        "beta": values["beta"],
        "n_min": int(values["n_min"]),
        "n_max": int(values["n_max"]),
        "spectrum": [row[0] for row in table(run / "spectrum.dat")],
        "channels": channels,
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
            "program": "three_point",
            "conventions": {
                "operators": (
                    "c^dag_1 = c^dag_up, c_2 = c_up, c^dag_3 = c^dag_down and "
                    "c_4 = c_down of the site A"
                ),
                "definition": (
                    "chi(i w_1, i w_2) = int_0^beta dtau_1 dtau_2 "
                    "e^{-i w_1 tau_1} e^{s i w_2 tau_2} "
                    "Tr[T_tau rho c^dag_1(tau_1) c_2 c^dag_3 c_4]: PP s = -1 with the "
                    "operators at the times tau_1, 0^+, tau_2, 0; PH s = +1 at the "
                    "times tau_1, tau_2, 0^+, 0; xPH s = +1 at the times "
                    "tau_1, 0, 0^+, tau_2"
                ),
                "frequencies": (
                    "the fermionic ones, w_n = (2 n + 1) pi / beta; a point is "
                    "(n_1, n_2, Re, Im)"
                ),
                "hamiltonian": (
                    "one site: U n_up n_down - mu (n_up + n_down); two sites: both "
                    "sites of that kind, hybridizing by -t"
                ),
                "consistency": (
                    "the largest distance of a channel to its computation with the "
                    "pole resolution 1e-6"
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
