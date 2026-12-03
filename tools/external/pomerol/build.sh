#!/bin/bash
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/build.sh
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : build Pomerol at a pinned commit, build gw_imfreq against
#           it and produce the reference of tests/fixtures/external
#
# Everything stays inside tools/external/pomerol: src/ (the clone),
# build/ and run/ are gitignored.
# The reference repository is cloned at the pinned commit and never
# written to.
#
# The dependencies of Pomerol (an MPI 3 implementation, Eigen 3 and the
# Boost headers) are taken from the machine: Intel oneAPI, a source
# tree of Eigen and the headers of the anaconda distribution. Override
# them with ONEAPI_ROOT, EIGEN3_SOURCE_DIR and BOOST_ROOT, the latter
# holding the headers in BOOST_ROOT/include.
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

echo "== configure and build (libcommute is fetched by CMake)"
# Pomerol finds Eigen with its own FindEigen3 module: EIGEN3_INCLUDE_DIR is the source tree itself
cmake -S "$src" -B "$build/pomerol" -DCMAKE_BUILD_TYPE=Release -DProgs=OFF \
    -DBUILD_TESTING=OFF -DEIGEN3_INCLUDE_DIR="$eigen_src" -DBOOST_ROOT="$boost" \
    > "$build/logs/pomerol-configure.log" 2>&1
cmake --build "$build/pomerol" -j "$jobs" > "$build/logs/pomerol-build.log" 2>&1

echo "== gw_imfreq, built against the library"
# It keeps every Lehmann term, where the example programs merge and drop
# them at 1e-8.
mpicxx -O2 -std=gnu++11 -DPOMEROL_MPI_BOOL=MPI_CXX_BOOL \
    -DPOMEROL_MPI_DOUBLE_COMPLEX=MPI_CXX_DOUBLE_COMPLEX \
    -I"$src/include" -I"$build/pomerol/include" \
    -I"$build/pomerol/_deps/libcommute-src/include" -isystem "$eigen_src" -isystem "$boost/include" \
    "$here/gw_imfreq.cpp" -o "$build/gw_imfreq" -L"$build/pomerol/src" -lpomerol \
    -Wl,-rpath,"$build/pomerol/src" > "$build/logs/gw_imfreq-build.log" 2>&1
program="$build/gw_imfreq"
test -x "$program"

echo "== reference runs"
# The program writes its tables into the working directory.
#   beta 10, U 4 (mu = U/2), t 1, the Matsubara indices -20..32 and the
#   real axis from -6 to 6 by 0.05 with eta 0.05.
for case in hubbard2d_3x1:"--x 3 --y 1" hubbard2d_2x2:"--x 2 --y 2"; do
    name="${case%%:*}"
    arguments="${case#*:}"
    mkdir -p "$run/$name"
    echo "-- $name"
    (cd "$run/$name" && mpiexec -n 1 "$program" $arguments --U 4 --t 1 --beta 10 \
        --n-min -20 --n-max 32 --omega-max 6 --omega-step 0.05 > pomerol.log 2>&1)
done

echo "== export"
python3 "$here/export.py" --commit "$commit" --run "$run" \
    --output "$root/tests/fixtures/external/pomerol_gw_imfreq.json"

echo "== done: the tables are in $run and the reference in tests/fixtures/external"
