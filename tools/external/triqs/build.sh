#!/bin/bash
#
# Project : RustED (风荷)
# File    : tools/external/triqs/build.sh
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : clone TRIQS at a pinned commit and produce the Slater
#           interaction tensors of tests/fixtures/external
#
# Everything stays inside tools/external/triqs: src/ (the clone) is
# gitignored.
# The reference repository is cloned at the pinned commit and never
# written to. Only python/triqs/operators/util is fetched (a blobless
# sparse clone), as U_matrix.py needs nothing but numpy and scipy.
#
# Usage: tools/external/triqs/build.sh

set -eo pipefail

here="$(cd "$(dirname "$0")" && pwd)"

# the commit of master of https://github.com/TRIQS/triqs
commit=1bf7660fb1cc0316b70e1c93e37680b71c890e7b
repository=https://github.com/TRIQS/triqs.git

# the python holding numpy and scipy
python="${PYTHON:-/opt/anaconda3/bin/python3}"

src="$here/src"
if [ ! -d "$src/.git" ]; then
    git clone --quiet --depth 1 --filter=blob:none --sparse "$repository" "$src"
fi
git -C "$src" sparse-checkout set python/triqs/operators/util
git -C "$src" checkout --quiet "$commit"

"$python" "$here/export.py"
