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
# deps/ (the installed Eigen headers), build/ and run/ are gitignored.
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

# tag 2.3 of https://github.com/pomerol-ed/pomerol
commit=7515efe8e28a7ff65f45ddb40ed9946bc944deba
repository=https://github.com/pomerol-ed/pomerol.git

oneapi="${ONEAPI_ROOT:-/opt/intel/oneapi}"
eigen_src="${EIGEN3_SOURCE_DIR:-/home/yun/Working/working/testing/eigen3}"
boost="${BOOST_ROOT:-/opt/anaconda3}"
jobs="${JOBS:-8}"

deps="$here/deps"
src="$here/src"
build="$here/build"
run="$here/run"
mkdir -p "$deps" "$build/logs" "$run"

echo "== MPI from Intel oneAPI: $oneapi"
# the environment of oneAPI (mpicxx, mpiexec); the wrapper drives the system compiler
set +u
source "$oneapi/setvars.sh" > /dev/null
set -u
export I_MPI_CXX=g++
mpicxx --version | head -1
mpiexec --version | head -1

echo "== Eigen 3 from $eigen_src"
# header-only: configuring and installing it only lays out the headers and the CMake configuration
if [ ! -f "$deps/share/eigen3/cmake/Eigen3Config.cmake" ]; then
    cmake -S "$eigen_src" -B "$build/eigen" -DCMAKE_INSTALL_PREFIX="$deps" \
        -DBUILD_TESTING=OFF > "$build/logs/eigen-configure.log" 2>&1
    cmake --install "$build/eigen" > "$build/logs/eigen-install.log" 2>&1
fi

echo "== Pomerol $commit"
if [ ! -d "$src/.git" ]; then
    git clone "$repository" "$src"
fi
git -C "$src" checkout --detach --quiet "$commit"
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$src" status --porcelain)"

echo "== configure and build (libcommute and gftools are fetched by CMake)"
cmake -S "$src" -B "$build/pomerol" -DCMAKE_BUILD_TYPE=Release -DProgs=ON \
    -DBUILD_TESTING=OFF -DEigen3_DIR="$deps/share/eigen3/cmake" -DBOOST_ROOT="$boost" \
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
