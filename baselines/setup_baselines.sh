#!/bin/bash
# One-off setup for the optional real-HE Tiptoe and Coeus baselines (needs internet + C++ compiler).
#
#   ./baselines/setup_baselines.sh tiptoe   # SEAL 4.1.1 + pir_app_tiptoe (pir_app with -tags tiptoe)
#   ./baselines/setup_baselines.sh coeus    # SEAL 3.5.6 + Coeus matmult/bin/opt2 benchmark
#   ./baselines/setup_baselines.sh all
#
# Everything installs under $OPT (default $HOME/opt) without root.
# Tiptoe's underhood/rlwe/rlwe.go compiles with -std=c++20 -Werror -march=native, so GCC >= 10 is required.

set -euo pipefail
cd "$(dirname "$0")/.."

OPT="${OPT:-$HOME/opt}"
JOBS="${JOBS:-8}"
WHAT="${1:-all}"
mkdir -p "$OPT/src"

build_seal() {   # $1 = version tag, $2 = install prefix, rest = extra cmake flags
    local ver=$1 prefix=$2; shift 2
    if [[ -d "$prefix/lib" || -d "$prefix/lib64" ]]; then echo "SEAL $ver already in $prefix"; return; fi
    local src="$OPT/src/SEAL-$ver"
    [[ -d "$src" ]] || git clone --depth 1 -b "v$ver" https://github.com/microsoft/SEAL "$src"
    # SEAL 3.5 relies on <mutex> being pulled in transitively; GCC >= 11 requires it explicitly.
    local locks="$src/native/src/seal/util/locks.h"
    if [[ -f "$locks" ]] && ! grep -q '#include <mutex>' "$locks"; then
        sed -i 's|#include <shared_mutex>|#include <mutex>\n#include <shared_mutex>|' "$locks"
    fi
    # CMake >= 4 rejects projects declaring cmake_minimum_required < 3.5.
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF "$@"
    cmake --build "$src/build" -j "$JOBS"
    cmake --install "$src/build"
}

seal41_env() {
    local p="$OPT/seal-4.1"
    local lib="$p/lib"; [[ -d "$p/lib64" ]] && lib="$p/lib64"
    export CGO_CXXFLAGS="-I$p/include/SEAL-4.1 ${CGO_CXXFLAGS:-}"
    export CGO_LDFLAGS="-L$lib -Wl,-rpath,$lib ${CGO_LDFLAGS:-}"
}

if [[ "$WHAT" == "tiptoe" || "$WHAT" == "all" ]]; then
    gcc_major=$(g++ -dumpversion | cut -d. -f1)
    if (( gcc_major < 10 )); then
        echo "g++ $gcc_major is too old for Tiptoe's -std=c++20 (need >= 10)" >&2
        exit 1
    fi
    # Tiptoe requires SEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF.
    build_seal 4.1.1 "$OPT/seal-4.1" -DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF -DBUILD_SHARED_LIBS=ON
    # Tiptoe links -lseal-4.1; shared builds install libseal.so.
    for d in "$OPT/seal-4.1/lib" "$OPT/seal-4.1/lib64"; do
        [[ -e "$d/libseal.so" && ! -e "$d/libseal-4.1.so" ]] && ln -s libseal.so "$d/libseal-4.1.so"
    done

    export NGT_PREFIX="${NGT_PREFIX:-$HOME/opt/ngt-amd}"
    export CGO_CFLAGS="-I${NGT_PREFIX}/include ${CGO_CFLAGS:-}"
    export CGO_LDFLAGS="-L${NGT_PREFIX}/lib -Wl,-rpath,${NGT_PREFIX}/lib -lngt"
    seal41_env
    echo "Building pir_app_tiptoe ..."
    go build -tags tiptoe -o pir_app_tiptoe .
    echo "pir_app_tiptoe built (run with -t tiptoe)"
fi

if [[ "$WHAT" == "coeus" || "$WHAT" == "all" ]]; then
    build_seal 3.5.6 "$OPT/seal-3.5" -DBUILD_SHARED_LIBS=ON -DSEAL_BUILD_DEPS=ON
    src="$OPT/src/Coeus_artifact"
    [[ -d "$src" ]] || git clone --depth 1 https://github.com/ishtiyaque/Coeus_artifact "$src"
    cmake -S "$src/matmult" -B "$src/matmult/build" -DCMAKE_PREFIX_PATH="$OPT/seal-3.5" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$src/matmult/build" -j "$JOBS"
    echo "Coeus benchmark: $src/matmult/bin/opt2 (pass it as --opt2-bin to baselines/coeus/run_coeus.py)"
fi
