#!/bin/bash
# setup_pacmann.sh: build and install NGT (needed by Pacmann's gongt cgo bindings) without sudo.
# Installs into $NGT_PREFIX (default: $HOME/opt/ngt-amd) and writes $HOME/opt/pacmann_env.sh
# with the corresponding CGO flags.
#
# Needs: git, cmake, g++, make. (Debian/Ubuntu: sudo apt install git cmake g++ make)
set -euo pipefail

NGT_PREFIX="${NGT_PREFIX:-$HOME/opt/ngt-amd}"
BUILD_DIR="${BUILD_DIR:-$HOME/opt/src}"
JOBS="${JOBS:-$(nproc)}"
mkdir -p "$NGT_PREFIX" "$BUILD_DIR"

if [ ! -f "$NGT_PREFIX/lib/libngt.so" ]; then
  echo "==> Building NGT into $NGT_PREFIX"
  [ -d "$BUILD_DIR/NGT" ] || git clone --depth 1 https://github.com/yahoojapan/NGT.git "$BUILD_DIR/NGT"
  mkdir -p "$BUILD_DIR/NGT/build" && cd "$BUILD_DIR/NGT/build"
  # QBG needs BLAS/LAPACK and gongt doesn't use it, so disable it to keep deps minimal.
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$NGT_PREFIX" -DCMAKE_INSTALL_LIBDIR=lib -DNGT_QBG_DISABLED=ON
  make -j"$JOBS"
  make install
else
  echo "==> NGT already installed in $NGT_PREFIX"
fi
test -f "$NGT_PREFIX/include/NGT/Capi.h" || { echo "NGT/Capi.h missing after install"; exit 1; }

cat > "$HOME/opt/pacmann_env.sh" <<EOF
export NGT_PREFIX="$NGT_PREFIX"
export CGO_CXXFLAGS="-std=c++11"
export CGO_CFLAGS="-I$NGT_PREFIX/include"
export CGO_LDFLAGS="-L$NGT_PREFIX/lib -Wl,-rpath,$NGT_PREFIX/lib -lngt"
EOF

echo
echo "Done. Before building pir_app run:"
echo "  source go_env.sh && go build -o pir_app ./main.go"
