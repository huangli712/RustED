#!/usr/bin/env python
"""Low-memory assembly of a real symmetric matrix in CSR form.

A helper module of the reference scripts of the scale-up acceptance
(``ref_scale_thermal.py`` and ``ref_scale_restart.py`` import it): it is
not run on its own.

The Hamiltonians of the 1e7-dimensional sectors have 1.5e8 to 1.9e8
nonzero entries. Assembling them from per-term arrays that are
concatenated and then sorted needs about 60 bytes per entry at the peak
(11 to 13 GiB for these sectors). This module keeps at most 32 bytes per
entry: the entries are written straight into three preallocated arrays
in a second pass (`int32` rows and columns, `float64` values), then one
permutation sorts them by (row, column) and the CSR arrays are cut out
of it.
"""

import numpy as np
from scipy.sparse import csr_matrix


def assemble(n, pieces):
    """The `n x n` matrix whose entries the callables of `pieces` report.

    Every callable has the form `f(rows, cols, values, offset) -> count`:
    called with `None` in place of the arrays it only returns its number
    of entries; called with the arrays it writes its rows, columns and
    values into `[offset, offset + count)` and returns the count again.
    A pair (row, column) must occur in at most one piece.
    """
    producers = list(pieces)
    sizes = [f(None, None, None, 0) for f in producers]
    total = sum(sizes)
    rows = np.empty(total, dtype=np.int32)
    cols = np.empty(total, dtype=np.int32)
    values = np.empty(total, dtype=np.float64)
    offset = 0
    for f, size in zip(producers, sizes):
        moved = f(rows, cols, values, offset)
        if moved != size:
            raise RuntimeError("a piece changed its number of entries between the two passes")
        offset += size
    counts = np.bincount(rows, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    order = np.lexsort((cols, rows))
    data = values[order]
    del values
    indices = cols[order].astype(np.int32, copy=False)
    del order, cols, rows
    return csr_matrix((data, indices, indptr), shape=(n, n))
