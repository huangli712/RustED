"""Read dimensionless static P and M intensity ratios from arXiv:2504.16653v1.

Usage: python3 examples/nio/readback.py /path/to/2504.16653v1.pdf
The input is the original article, not a scan or a reprinted edition.
Panels 2c and 3e repeat the P trace. Panel 2b is the M trace.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pymupdf

# Panel, incident energy, PDF page (one-based), segment count, left edge,
# and x positions of integer loss ticks through +3 eV in PDF points.
PANELS = [
    ("2b", 853.0, 12, 338, 239.64, [251.574, 280.813, 310.053, 339.293, 368.515]),
    ("2c", 851.8, 12, 339, 390.45, [402.391, 431.633, 460.873, 490.093, 519.333]),
    ("3e", 851.8, 13, 289, 388.48, [388.694, 418.711, 448.530, 478.561, 508.380, 538.394]),
]


def ratios(page, segments, left, ticks):
    candidates = [
        d
        for d in page.get_drawings()
        if d["color"] == (0, 0, 0)
        and len(d["items"]) == segments
        and abs(d["rect"].x0 - left) < 0.05
    ]
    if len(candidates) != 1:
        raise ValueError("Expected one black negative-delay trace in the original v1 PDF")
    lines = candidates[0]["items"]
    x, y = np.array([lines[0][1], *(line[-1] for line in lines)]).T
    scale, zero = np.polyfit(np.arange(4 - len(ticks), 4), ticks, 1)
    loss = (x - zero) / scale
    if np.any(np.diff(loss) <= 0) or abs(loss[y.argmin()] - 1.0) > 0.08:
        raise ValueError("Invalid loss calibration")
    grid = np.arange(-400, 401) * 0.005
    gain_partner = (grid >= 0.65) & (grid <= 0.85)
    dd = (grid >= 0.90) & (grid <= 1.20)
    for lo, hi in [(-1.35, -0.30), (-1.30, -0.90)]:
        background = np.median(y[(loss >= lo) & (loss <= hi)])
        signal = background - np.interp(grid, loss, y)
        point = np.interp(0.75, grid, signal) / signal[dd].max()
        area = np.trapezoid(signal[gain_partner], grid[gain_partner]) / np.trapezoid(
            signal[dd], grid[dd]
        )
        yield lo, hi, zero, scale, grid[signal.argmax()], point, area


def main():
    with pymupdf.open(sys.argv[1]) as paper:
        results = [
            [panel, incident, *(f"{v:.10g}" for v in row)]
            for panel, incident, n, segments, x, ticks in PANELS
            for row in ratios(paper[n - 1], segments, x, ticks)
        ]
    with (Path(__file__).parent / "data" / "merzoni_static.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "panel",
                "incident",
                "background lo",
                "background hi",
                "zero pt",
                "pt per eV",
                "dd peak",
                "point ratio",
                "area ratio",
            ]
        )
        writer.writerows(results)


if __name__ == "__main__":
    main()
