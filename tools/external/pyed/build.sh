#!/bin/bash
#
# Project : RustED (风荷)
# File    : tools/external/pyed/build.sh
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : fetch PyED at a pinned commit and produce the imaginary
#           time references of tests/fixtures/external
#
# Everything stays inside tools/external/pyed: src/ (the extracted
# source) is gitignored.
# The reference source is downloaded at the pinned commit and never
# written to.
#
# The archive comes from codeload.github.com, which answers where
# github.com does not, and its sha256 is checked against the pinned
# value: the check replaces the commit hash a git clone would give.
#
# Only numpy and scipy are needed: the benchmark of PyED drives the
# package through TRIQS, which is not installed, and export.py calls the
# class that does every calculation without it.
#
# Usage: tools/external/pyed/build.sh

set -eo pipefail

here="$(cd "$(dirname "$0")" && pwd)"

# the commit of master of https://github.com/HugoStrand/pyed
commit=248bd34aa1ba974dc77dad4d8004631fc83d5515
archive=https://codeload.github.com/HugoStrand/pyed/tar.gz/$commit
checksum=992132af7e8a54b7a18910d0e4ce2f20ffc6aa5569903f07567ca3d632759274

# the python holding numpy and scipy
python="${PYTHON:-/opt/anaconda3/bin/python3}"

src="$here/src"
if [ ! -f "$src/pyed/SparseExactDiagonalization.py" ]; then
    echo "== PyED $commit"
    mkdir -p "$src"
    curl --fail --silent --show-error --location --max-time 300 "$archive" \
        -o "$src/pyed.tar.gz"
    echo "$checksum  $src/pyed.tar.gz" | sha256sum --check --quiet
    tar xzf "$src/pyed.tar.gz" -C "$src" --strip-components=1
    rm "$src/pyed.tar.gz"
fi

"$python" "$here/export.py" "$commit" "$checksum"
