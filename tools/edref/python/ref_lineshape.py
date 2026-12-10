#!/usr/bin/env python3
"""The reference line shapes of RustED from SciPy.

`tests/fixtures/lineshape.json` holds what the tests of the Voigt
profile and of the Faddeeva function compare with, all of it computed
by `scipy.special.wofz`:

 * `w`: the Faddeeva function `w(z)` on the grid `x = -8 .. 8` (twenty
   points) and `y = 1e-3 .. 8` (ten points, geometric), two hundred
   points in all, `re[k]` and `im[k]` the value at `(x[k % 20],
   y[k // 20])`;
 * `probe`: `w` at `z = 1 + 0.02 i`;
 * `voigt`: the Voigt profile `Re w(z) / (sigma sqrt(2 pi))` with
   `z = (x + i gamma) / (sigma sqrt 2)`, for `(sigma, gamma)` equal to
   `(1, 1e-6)` and `(1, 1e-3)`, on `x = -8 .. 8` by `0.05`, 321 points;
 * `area`: the same profile for `(1, 1e-3)` and `(1, 1e-6)` on
   `x = -150 .. 150` by `0.1`, 3001 points, with its `area`: the
   trapezoid rule over the grid and the Lorentzian tail beyond it,
   which the script checks against one within `1e-9`.

A regular grid is written as its first point, its step and its number
of points.

Run with the project environment, from the root of the repository:

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_lineshape.py
"""

import json
import pathlib

import numpy as np
import scipy
from scipy.special import wofz

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "lineshape.json"
)


def voigt(x, sigma, gamma):
    """The Voigt profile of SciPy."""
    z = (np.asarray(x, dtype=float) + 1j * gamma) / (sigma * np.sqrt(2.0))
    return wofz(z).real / (sigma * np.sqrt(2.0 * np.pi))


def regular(start, step, count, values):
    """A regular grid and the values on it."""
    return {
        "start": float(start),
        "step": float(step),
        "count": int(count),
        "value": values.tolist(),
    }


def main():
    xs = np.linspace(-8.0, 8.0, 20)
    ys = np.geomspace(1e-3, 8.0, 10)
    grid = np.array([complex(x, y) for y in ys for x in xs])
    w = wofz(grid)
    probe = wofz(1.0 + 0.02j)

    profiles = []
    for sigma, gamma in [(1.0, 1e-6), (1.0, 1e-3)]:
        x = -8.0 + 0.05 * np.arange(321)
        entry = {"sigma": sigma, "gamma": gamma}
        entry.update(regular(-8.0, 0.05, 321, voigt(x, sigma, gamma)))
        profiles.append(entry)

    areas = []
    for sigma, gamma in [(1.0, 1e-3), (1.0, 1e-6)]:
        x = -150.0 + 0.1 * np.arange(3001)
        value = voigt(x, sigma, gamma)
        # the trapezoid rule, and the Lorentzian tail beyond the grid
        area = np.trapezoid(value, dx=0.1) + 1.0 - (2.0 / np.pi) * np.arctan(
            150.0 / gamma
        )
        assert abs(area - 1.0) <= 1e-9, f"sigma = {sigma}, gamma = {gamma}: the area {area}"
        entry = {"sigma": sigma, "gamma": gamma, "area": float(area)}
        entry.update(regular(-150.0, 0.1, 3001, value))
        areas.append(entry)

    data = {
        "source": "scipy",
        "version": scipy.__version__,
        "generator": "tools/edref/python/ref_lineshape.py",
        "w": {
            "x": xs.tolist(),
            "y": ys.tolist(),
            "re": w.real.tolist(),
            "im": w.imag.tolist(),
        },
        "probe": {"z": [1.0, 0.02], "w": [float(probe.real), float(probe.imag)]},
        "voigt": profiles,
        "area": areas,
    }
    FIXTURE.write_text(json.dumps(data) + "\n")
    told = ", ".join(f"{entry['area']:.12f}" for entry in areas)
    print(
        f"scipy {scipy.__version__}: the fixture written, {len(w)} points of w, "
        f"the areas {told}: {FIXTURE}"
    )


if __name__ == "__main__":
    main()
