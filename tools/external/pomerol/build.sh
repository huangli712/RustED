#!/bin/bash
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/build.sh
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : build Pomerol at a pinned commit and run its Hubbard
#           cluster program to produce the reference of
#           tests/fixtures/external
#
# Everything stays inside tools/external/pomerol: src/ (the clone),
# build/ and run/ are gitignored.
# The reference repository is cloned at the pinned commit and never
# written to.
#
# The dependencies of Pomerol (an MPI 3 implementation, Eigen 3 and the
# Boost headers) are taken from the machine: Intel oneAPI, a source
# tree of Eigen and the headers of the anaconda distribution. Override
# them with ONEAPI_ROOT, EIGEN3_SOURCE_DIR and BOOST_ROOT.
#
# Usage: tools/external/pomerol/build.sh

set -eo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"

# the commit of tag 2.3 of https://github.com/pomerol-ed/pomerol
commit=20aaa129e8e4e0f0bbfe982f0350a917fea9a1f5
repository=https://github.com/pomerol-ed/pomerol.git

oneapi="${ONEAPI_ROOT:-/opt/intel/oneapi}"
eigen_src="${EIGEN3_SOURCE_DIR:-/home/yun/Working/working/testing/eigen3}"
boost="${BOOST_ROOT:-/opt/anaconda3}"
jobs="${JOBS:-8}"

src="$here/src"
build="$here/build"
run="$here/run"
mkdir -p "$build/logs" "$run"

echo "== MPI from Intel oneAPI: $oneapi"
# the environment of oneAPI (mpicxx, mpiexec); the wrapper drives the system compiler
set +u
source "$oneapi/setvars.sh" > /dev/null
set -u
export I_MPI_CXX=g++
mpicxx --version | head -1
mpiexec --version | head -1

echo "== Eigen 3 (header-only) from $eigen_src"
test -f "$eigen_src/signature_of_eigen3_matrix_library"

echo "== Pomerol $commit"
if [ ! -d "$src/.git" ]; then
    git clone "$repository" "$src"
fi
git -C "$src" checkout --detach --quiet "$commit"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$src" status --porcelain)"

echo "== configure and build (libcommute and gftools are fetched by CMake)"
# Pomerol finds Eigen with its own FindEigen3 module: EIGEN3_INCLUDE_DIR is the source tree itself
cmake -S "$src" -B "$build/pomerol" -DCMAKE_BUILD_TYPE=Release -DProgs=ON \
    -DBUILD_TESTING=OFF -DEIGEN3_INCLUDE_DIR="$eigen_src" -DBOOST_ROOT="$boost" \
    > "$build/logs/pomerol-configure.log" 2>&1
cmake --build "$build/pomerol" -j "$jobs" > "$build/logs/pomerol-build.log" 2>&1
program="$build/pomerol/bin/hubbard2d.pomerol"
test -x "$program"

echo "== reference runs"
# The programs write their tables into the working directory.
#   beta 10, U 4 (mu = U/2), t 1, 32 positive Matsubara frequencies.
for case in hubbard2d_3x1:"--x 3 --y 1" hubbard2d_2x2:"--x 2 --y 2"; do
    name="${case%%:*}"
    arguments="${case#*:}"
    mkdir -p "$run/$name"
    echo "-- $name"
    (cd "$run/$name" && mpiexec -n 1 "$program" $arguments --U 4 --t 1 --beta 10 \
        --calc_gf --wf_max 8 > pomerol.log 2>&1)
done

echo "== done: the tables are in $run"
