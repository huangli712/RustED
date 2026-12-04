#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/export_two_particle.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : convert the tables written by two_particle into the
#           reference tests/fixtures/external/pomerol_example2site.json
#
# Usage: export_two_particle.py --commit COMMIT --run DIR [--run DIR ...]
#        --output FILE
#
# Every directory given with `--run` is one case, named after the
# directory.

import argparse
import json
import pathlib


def table(path):
    """The rows of a file of numbers: space separated."""
    return [
        [float(word) for word in line.split()]
        for line in path.read_text().splitlines()
        if line.strip()
    ]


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
    """One case: the parameters, the spectrum and the channels."""
    values = parameters(run / "case.txt")
    consistency = {
        (int(i), int(j), int(k), int(l)): distance
        for i, j, k, l, distance in table(run / "consistency.txt")
    }

    channels = []
    for path in sorted(run.glob("chi_*.dat")):
        i, j, k, l = (int(word) for word in path.stem[len("chi_") :].split("_"))
        channels.append(
            {
                "indices": [i, j, k, l],
                "consistency": consistency[(i, j, k, l)],
                "points": [
                    [int(n1), int(n2), int(n3), re, im]
                    for n1, n2, n3, re, im in table(path)
                ],
            }
        )
    if not channels:
        raise SystemExit(f"{run}: no channel")

    return {
        "name": run.name,
        "size_x": int(values["size_x"]),
        "size_y": int(values["size_y"]),
        "t": values["t"],
        "tp": values["tp"],
        "U": values["U"],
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

    # the resolutions are the ones built into the program, the same in
    # every case
    values = parameters(options.run[0] / "case.txt")

    document = {
        "meta": {
            "tool": "pomerol",
            "repository": "https://github.com/pomerol-ed/pomerol",
            "commit": options.commit,
            "program": "two_particle",
            "conventions": {
                "index": "index = 2 * site + spin, spin 0 = down and 1 = up, site = y * size_x + x",
                "hamiltonian": (
                    "U n_up n_down - mu (n_up + n_down) on every site; "
                    "-t (c^dag_i c_j + h.c.) on every oriented pair of nearest "
                    "neighbours of the periodic cluster, so that the bond of the "
                    "2-site cluster appears twice"
                ),
                "two_particle": (
                    "chi_ijkl(n1, n2, n3) = int_0^beta Tr[T_tau rho c_i(t1) c_j(t2) "
                    "c^dag_k(t3) c^dag_l(0)] exp(i w_n1 t1 + i w_n2 t2 - i w_n3 t3) "
                    "dt1 dt2 dt3, w_n = (2n+1) pi / beta; the fourth frequency is "
                    "w_n1 + w_n2 - w_n3"
                ),
                "pole_resolution": values["pole_resolution"],
                "coefficient_tolerance": values["coefficient_tolerance"],
                "consistency": (
                    "the largest distance of a channel to its computation with "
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
