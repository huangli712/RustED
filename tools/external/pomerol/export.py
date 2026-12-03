#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/export.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : convert the tables written by the Pomerol programs into the
#           reference tests/fixtures/external/pomerol_gw_imfreq.json
#
# Usage: export.py --commit COMMIT --run DIR --output FILE
#
# Every subdirectory of DIR holding the `case.txt` written by gw_imfreq
# is one case.

import argparse
import json
import math
import pathlib

def table(path):
    """The rows of a file of `savetxt`: space separated numbers."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append([float(word) for word in line.split()])
    return rows


def channels(run):
    """The channels of a case: the index pair of every `gw_imfreq` file."""
    found = []
    for path in sorted(run.glob("gw_imfreq_*_*.dat")):
        first, second = path.stem[len("gw_imfreq_"):].split("_")
        found.append((int(first), int(second)))
    return found


def parameters(path):
    """The `case.txt` of a run as a dictionary of floats: one `name value`
    per line."""
    found = {}
    for line in path.read_text().splitlines():
        if line.strip():
            name, value = line.split()
            found[name] = float(value)
    return found


def case(run):
    """One case: the parameters, the spectrum and the Green's functions."""
    values = parameters(run / "case.txt")
    beta = values["beta"]
    pairs = channels(run)
    rows = table(run / f"gw_imfreq_{pairs[0][0]}_{pairs[0][1]}.dat")
    # the columns are the Matsubara index and the real and imaginary
    # parts of G at (2n+1) pi i / beta
    indices = []
    for row in rows:
        if row[0] != int(row[0]):
            raise SystemExit(f"{run}: {row[0]} is not a Matsubara index")
        indices.append(int(row[0]))
    # the columns of the retarded functions are the frequency and the
    # real and imaginary parts of G
    omega = [row[0] for row in table(run / f"gw_refreq_{pairs[0][0]}_{pairs[0][1]}.dat")]
    return {
        "name": run.name,
        "size_x": int(values["size_x"]),
        "size_y": int(values["size_y"]),
        "t": values["t"],
        "tp": values["tp"],
        "U": values["U"],
        "mu": values["mu"],
        "beta": beta,
        "eta": values["eta"],
        "channels": [list(pair) for pair in pairs],
        "n": indices,
        "imfreq": [
            [row[1:3] for row in table(run / f"gw_imfreq_{a}_{b}.dat")] for (a, b) in pairs
        ],
        "omega": omega,
        "refreq": [
            [row[1:3] for row in table(run / f"gw_refreq_{a}_{b}.dat")] for (a, b) in pairs
        ],
        "spectrum": [row[0] for row in table(run / "spectrum.dat")],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="the pinned commit of Pomerol")
    parser.add_argument("--run", required=True, type=pathlib.Path, help="the directory of the reference runs")
    parser.add_argument("--output", required=True, type=pathlib.Path, help="the JSON file to write")
    options = parser.parse_args()

    cases = [
        case(run)
        for run in sorted(options.run.resolve().iterdir())
        if run.is_dir() and (run / "case.txt").exists()
    ]
    if not cases:
        raise SystemExit(f"{options.run}: no run with a case.txt")
    document = {
        "meta": {
            "tool": "pomerol",
            "repository": "https://github.com/pomerol-ed/pomerol",
            "commit": options.commit,
            "program": "gw_imfreq",
            "conventions": {
                "index": "index = 2 * site + spin, spin 0 = down and 1 = up, site = y * size_x + x",
                "hamiltonian": (
                    "U n_up n_down - mu (n_up + n_down) on every site; "
                    "-t (c^dag_i c_j + h.c.) on every oriented pair of nearest "
                    "neighbours of the periodic cluster, so that each bond of the "
                    "2x2 cluster appears twice"
                ),
                "green_function": (
                    "G_ab(i omega_n) = int_0^beta dtau e^{i omega_n tau} G_ab(tau), "
                    "G_ab(tau) = -<T c_a(tau) c^dag_b(0)>, omega_n = (2n+1) pi / beta"
                ),
                "retarded": (
                    "G^R_ab(omega + i eta) = sum_{mn} <m|c_a|n><n|c^dag_b|m> "
                    "(w_m + w_n) / (omega + i eta - (E_n - E_m))"
                ),
            },
        },
        "cases": cases,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {options.output}: {len(cases)} cases")


if __name__ == "__main__":
    main()
