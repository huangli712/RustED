#!/usr/bin/env python3
"""Export the atomic data of EDRIXS into the table of RustED.

The data are the files `edrixs/atom_data/<Symbol>.json` of the EDRIXS
of the project environment, 62 elements: the Slater integrals and the
spin-orbit couplings of the configurations of one to three shells, and
the energies and the widths of the edges. The table written,
`src/models/atom_data/table.txt`, holds the record of an element, its
configurations and its edges, a line each:

    element Ni
    data 3d8 0.0 12.234 7.598 | 0.083
    edge L3 852.7 | 0.55

the numbers before the bar being the `slater` list of the configuration
and those after it its `soc`, or the `ene` of the edge and its `gamma`.
The lists are written as the files hold them, without the zeros EDRIXS
pads on the right, and every entry is kept: two edges, `O45` of `U`
and of `Pu`, hold two energies and one width. `--check` reads the table
back and compares it with the files value by value.

Run with the project environment, from the root of the repository:

    tools/edref/env-edrixs/bin/python -B tools/edref/python/atom_data_export.py
    tools/edref/env-edrixs/bin/python -B tools/edref/python/atom_data_export.py --check

The numbers are those of Cowan's code (`rcn31`), relativistic
Hartree-Fock values of the free ions in eV. EDRIXS 0.4.0 is free
software under GPL-3.0-or-later, https://github.com/anx_vm/edrixs .
"""

import argparse
import importlib.resources
import json
import pathlib
import sys

TABLE = pathlib.Path(__file__).resolve().parents[3] / "src/models/atom_data/table.txt"


def read_files():
    """The records of every element, `{symbol: [(kind, key, before, after)]}`,
    in the order of the symbols and of the files."""
    records = {}
    folder = importlib.resources.files("edrixs.atom_data")
    for path in sorted(folder.iterdir(), key=lambda path: path.name):
        if not path.name.endswith(".json"):
            continue
        symbol = path.name[:-5]
        entries = []
        for key, value in json.loads(path.read_text()).items():
            if "slater" in value:
                kind, before, after = "data", value["slater"], value["soc"]
            else:
                kind, before, after = "edge", value["ene"], value["gamma"]
            if not before or not after:
                raise SystemExit(f"{symbol} {key}: an empty list")
            entries.append(
                (kind, key, [float(x) for x in before], [float(x) for x in after])
            )
        records[symbol] = entries
    return records


def the_lines(records):
    """The lines of the table."""
    lines = []
    for symbol, entries in records.items():
        lines.append(f"element {symbol}")
        for kind, key, before, after in entries:
            head = " ".join(repr(x) for x in before)
            tail = " ".join(repr(x) for x in after)
            lines.append(f"{kind} {key} {head} | {tail}")
    return lines


def read_table(text):
    """The records of the table read back, in the shape of `read_files`."""
    records = {}
    symbol = None
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split()
        if not words:
            continue
        if words[0] == "element":
            if len(words) != 2 or words[1] in records:
                raise SystemExit(f"line {number}: one new element a record, got {line!r}")
            symbol = words[1]
            records[symbol] = []
            continue
        kind, key, numbers = words[0], words[1], words[2:]
        if kind not in ("data", "edge") or symbol is None or "|" not in numbers:
            raise SystemExit(f"line {number}: not a record of the table, got {line!r}")
        bar = numbers.index("|")
        before = [float(x) for x in numbers[:bar]]
        after = [float(x) for x in numbers[bar + 1 :]]
        if not before or not after:
            raise SystemExit(f"line {number}: an empty list, got {line!r}")
        records[symbol].append((kind, key, before, after))
    return records


def compare(files, table):
    """The number of the values and the entries by which the table differs from the files."""
    differences = 0
    if list(files) != list(table):
        print("the elements differ:", sorted(set(files) ^ set(table)))
        differences += 1
    for symbol in sorted(set(files) & set(table)):
        if len(files[symbol]) != len(table[symbol]):
            print(f"{symbol}: {len(files[symbol])} records in the files, {len(table[symbol])} in the table")
            differences += 1
        for found, read in zip(files[symbol], table[symbol]):
            if found[:2] != read[:2] or len(found[2]) != len(read[2]) or len(found[3]) != len(read[3]):
                print(f"{symbol} {found[1]}: the shape differs: {found[:2]} against {read[:2]}")
                differences += 1
                continue
            for written, back in zip(found[2] + found[3], read[2] + read[3]):
                if written != back:
                    print(f"{symbol} {found[1]}: {written!r} in the files, {back!r} in the table")
                    differences += 1
    return differences


def main():
    parser = argparse.ArgumentParser(
        description="Write the table of the atomic data, or check it against the files of EDRIXS."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="read the table back and compare it with the files instead of writing it",
    )
    args = parser.parse_args()
    files = read_files()
    data = sum(1 for entries in files.values() for entry in entries if entry[0] == "data")
    count = sum(len(entries) for entries in files.values())
    print(f"{len(files)} elements, {data} configurations, {count - data} edges in the files")
    if not args.check:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text("\n".join(the_lines(files)) + "\n")
        print(f"the table written, {len(TABLE.read_text().splitlines())} lines: {TABLE}")
        return
    differences = compare(files, read_table(TABLE.read_text()))
    print(f"{differences} differences between the files and the table: {TABLE}")
    sys.exit(0 if differences == 0 else 1)


if __name__ == "__main__":
    main()
