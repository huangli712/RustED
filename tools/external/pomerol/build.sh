#!/bin/bash
#
# Project : RustED (风荷)
# File    : tools/external/pomerol/build.sh
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : build Pomerol at a pinned commit, build the reference
#           programs against it and produce the references of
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
# them with ONEAPI_ROOT, EIGEN3_SOURCE_DIR and BOOST_ROOT, the latter
# holding the headers in BOOST_ROOT/include.
#
# Usage: tools/external/pomerol/build.sh [two_particle|pairing|three_point]
#
# Without an argument every reference is produced. `two_particle` builds
# the library and the two-particle Green's function reference alone,
# `pairing` the library and the pairing reference alone, `three_point`
# the library and the three-point susceptibility reference alone; the
# other references are left untouched.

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

stage="${1:-all}"
case "$stage" in
all | two_particle | pairing | three_point) ;;
*)
    echo "usage: $0 [two_particle|pairing|three_point]" >&2
    exit 2
    ;;
esac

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

# The flags of the reference programs, built against the library.
flags="-O2 -std=gnu++11 -DPOMEROL_MPI_BOOL=MPI_CXX_BOOL -DPOMEROL_MPI_DOUBLE_COMPLEX=MPI_CXX_DOUBLE_COMPLEX
    -I$src/include -I$build/pomerol/include -I$build/pomerol/_deps/libcommute-src/include
    -isystem $eigen_src -isystem $boost/include"
libraries="-L$build/pomerol/src -lpomerol -Wl,-rpath,$build/pomerol/src"

if [ "$stage" = all ]; then
    echo "== gw_imfreq, built against the library"
    # It keeps every Lehmann term, where the example programs merge and drop
    # them at 1e-8.
    # shellcheck disable=SC2086
    mpicxx $flags "$here/gw_imfreq.cpp" -o "$build/gw_imfreq" $libraries \
        > "$build/logs/gw_imfreq-build.log" 2>&1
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
fi

if [ "$stage" = all ] || [ "$stage" = two_particle ]; then
    echo "== two_particle, built against the library"
    # It keeps every Lehmann term and resolves the energy resonances at
    # 1e-14, where the example programs take 1e-5 and 1e-12.
    # shellcheck disable=SC2086
    mpicxx $flags "$here/two_particle.cpp" -o "$build/two_particle" $libraries \
        > "$build/logs/two_particle-build.log" 2>&1
    program="$build/two_particle"
    test -x "$program"

    echo "== the 2-site two-particle reference"
    # The program writes its tables into the working directory.
    #   beta 10, U 4, t 1, the Matsubara indices -2..2 of the three frequencies,
    #   seven channels: at half filling (mu = U/2), the particle-hole symmetric
    #   point, and away from it (mu 1.3), so that an error hidden by the
    #   symmetry of the first case shows.
    for setting in example2site:2.0 example2site_mu1.3:1.3; do
        name="${setting%%:*}"
        echo "-- $name"
        mkdir -p "$run/$name"
        (cd "$run/$name" && mpiexec -n 1 "$program" --x 2 --y 1 --U 4 --t 1 --beta 10 \
            --mu "${setting#*:}" --n-min -2 --n-max 2 > pomerol.log 2>&1)
    done

    echo "== export of the two-particle reference"
    python3 "$here/export_two_particle.py" --commit "$commit" \
        --run "$run/example2site" --run "$run/example2site_mu1.3" \
        --output "$root/tests/fixtures/external/pomerol_example2site.json"
fi

if [ "$stage" = all ] || [ "$stage" = pairing ]; then
    echo "== pairing, built against the library"
    # It keeps every Lehmann term and resolves the energy poles at 1e-14.
    # shellcheck disable=SC2086
    mpicxx $flags "$here/pairing.cpp" -o "$build/pairing" $libraries \
        > "$build/logs/pairing-build.log" 2>&1
    program="$build/pairing"
    test -x "$program"

    echo "== the pairing reference"
    # The program writes its tables into the working directory.
    #   The parameters of test/GF1siteAnomalousTest.cpp (U 1, mu 0.4,
    #   Delta 0.1, beta 10), and a second set away from them (U 2.3, mu 0.7,
    #   Delta 0.4, beta 6.5); the Matsubara indices -20..32 and 40 steps of
    #   the imaginary time.
    for setting in pairing:"--U 1.0 --mu 0.4 --Delta 0.1 --beta 10" \
        pairing_generic:"--U 2.3 --mu 0.7 --Delta 0.4 --beta 6.5"; do
        name="${setting%%:*}"
        arguments="${setting#*:}"
        echo "-- $name"
        mkdir -p "$run/$name"
        (cd "$run/$name" && mpiexec -n 1 "$program" $arguments --n-min -20 --n-max 32 \
            --ntau 40 > pomerol.log 2>&1)
    done

    echo "== export of the pairing reference"
    python3 "$here/export_pairing.py" --commit "$commit" \
        --run "$run/pairing" --run "$run/pairing_generic" \
        --output "$root/tests/fixtures/external/pomerol_pairing.json"
fi

if [ "$stage" = all ] || [ "$stage" = three_point ]; then
    echo "== three_point, built against the library"
    # It keeps every Lehmann term and resolves the energy poles at 1e-14.
    # shellcheck disable=SC2086
    mpicxx $flags "$here/three_point.cpp" -o "$build/three_point" $libraries \
        > "$build/logs/three_point-build.log" 2>&1
    program="$build/three_point"
    test -x "$program"

    echo "== the three-point reference"
    # The program writes its tables into the working directory.
    #   The Hubbard atom away from half filling, and the two-site cluster of
    #   the tutorial of Pomerol at half filling (mu = U/2) and away from it
    #   (mu 1.3); the fermionic Matsubara indices -2..2 of both frequencies.
    for setting in three_point_atom:"--sites 1 --U 1.3 --mu 0.5 --beta 7" \
        three_point_dimer:"--sites 2 --U 4 --t 1 --beta 10" \
        three_point_dimer_mu1.3:"--sites 2 --U 4 --t 1 --mu 1.3 --beta 10"; do
        name="${setting%%:*}"
        arguments="${setting#*:}"
        echo "-- $name"
        mkdir -p "$run/$name"
        (cd "$run/$name" && mpiexec -n 1 "$program" $arguments --n-min -2 --n-max 2 \
            > pomerol.log 2>&1)
    done

    echo "== export of the three-point reference"
    python3 "$here/export_three_point.py" --commit "$commit" \
        --run "$run/three_point_atom" --run "$run/three_point_dimer" \
        --run "$run/three_point_dimer_mu1.3" \
        --output "$root/tests/fixtures/external/pomerol_three_point.json"
fi

echo "== done: the tables are in $run and the references in tests/fixtures/external"
