#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/triqs/export.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : write the Slater interaction tensors of Table 1 of Seth et
#           al. with the unmodified U_matrix module of TRIQS
#
# U_matrix.py is loaded from the clone of TRIQS made by build.sh: the
# module imports nothing but numpy and scipy, so the C++ layer of TRIQS
# is not needed. The numbers of subspaces are the ones printed in Table 1
# of P. Seth, I. Krivenko, M. Ferrero and O. Parcollet, Comput. Phys.
# Commun. 200, 274 (2016), arXiv:1507.00175: the quantum numbers (QN) are
# N and Sz, the Hamiltonians are the rotationally invariant Slater
# Hamiltonians of the d and f shells, in the spherical and the cubic
# basis. The radial integrals are not printed in the paper; generic
# values are taken, the numbers of subspaces do not depend on them.

import importlib.util
import json
import pathlib
import subprocess
import sys

# no bytecode cache is written into the reference clone
sys.dont_write_bytecode = True

import numpy as np

here = pathlib.Path(__file__).resolve().parent
root = here.parents[2]

commit = subprocess.run(
    ["git", "-C", str(here / "src"), "rev-parse", "HEAD"],
    check=True, capture_output=True, text=True,
).stdout.strip()
dirty = bool(subprocess.run(
    ["git", "-C", str(here / "src"), "status", "--porcelain"],
    check=True, capture_output=True, text=True,
).stdout.strip())

spec = importlib.util.spec_from_file_location(
    "U_matrix", here / "src/python/triqs/operators/util/U_matrix.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# the radial integrals F^0, F^2, ... of the d and the f shell
radial = {2: [4.0, 1.7, 1.3], 3: [4.0, 1.7, 1.3, 0.9]}

# the numbers of (N, Sz) sectors and of Table 1
table = {
    (2, "spherical"): (36, 276),
    (2, "cubic"): (36, 132),
    (3, "spherical"): (64, 960),
    (3, "cubic"): (64, 244),
}

models = []
for (l, basis), (qn, subspaces) in table.items():
    tensor = module.U_matrix_slater(l, radial_integrals=radial[l], basis=basis)
    tensor = np.real_if_close(tensor, tol=12)
    assert not np.iscomplexobj(tensor), "U is not real in the cubic basis"
    models.append({
        "name": f"{'d' if l == 2 else 'f'}_{basis}",
        "l": l,
        "basis": basis,
        "f": radial[l],
        "u": tensor.tolist(),
        "qn": qn,
        "subspaces": subspaces,
    })

reference = {
    "meta": {
        "tool": "TRIQS python/triqs/operators/util/U_matrix.py: U_matrix_slater",
        "commit": commit + ("+dirty" if dirty else ""),
        "paper": "P. Seth, I. Krivenko, M. Ferrero, O. Parcollet, Comput. Phys. Commun. 200, 274 (2016), Table 1, arXiv:1507.00175",
    },
    "models": models,
}

out = root / "tests/fixtures/external/seth2016_slater.json"
out.write_text(json.dumps(reference, indent=1) + "\n")
print(f"{out.relative_to(root)}: {len(models)} models, TRIQS {reference['meta']['commit']}")
for model in models:
    tensor = np.asarray(model["u"])
    print(f"  {model['name']:12s} l={model['l']} non-zero entries {(abs(tensor) > 1e-12).sum()} of {tensor.size}, Table 1: QN {model['qn']}, automatic {model['subspaces']}")
