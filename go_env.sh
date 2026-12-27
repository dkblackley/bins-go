#!/bin/bash
# Shared Go + cgo environment for building pir_app: `source go_env.sh` (used by run_PILLAR.sh).
# Override defaults from the calling shell: GOROOT=..., NGT_PREFIX=...

# Native library for PACMANN (built by setup_pacmann.sh)
export NGT_PREFIX="${NGT_PREFIX:-$HOME/opt/ngt-amd}"
export CGO_CXXFLAGS="-std=c++11"
export CGO_CFLAGS="-I${NGT_PREFIX}/include"
export CGO_LDFLAGS="-L${NGT_PREFIX}/lib -Wl,-rpath,${NGT_PREFIX}/lib -lngt"
if [[ ! -f "$NGT_PREFIX/lib/libngt.so" ]]; then
    echo "go_env.sh: WARNING $NGT_PREFIX/lib/libngt.so missing, run setup_pacmann.sh (or set NGT_PREFIX)" >&2
fi

# Go >= 1.24 (go.mod): $GOROOT, $HOME/opt/go, cached 1.24+ toolchain, /usr/local/go, or `go` on PATH
go_ok() { [[ -x "$1/bin/go" ]] && "$1/bin/go" version 2>/dev/null | grep -qE 'go1\.(2[4-9]|[3-9][0-9])'; }
if ! go_ok "${GOROOT:-/nonexistent}"; then
    GOROOT=""
    for c in "$HOME/opt/go" \
             $(ls -d "$HOME"/go/pkg/mod/golang.org/toolchain@*go1.2[4-9]*.linux-amd64 2>/dev/null | sort -rV) \
             /usr/local/go "$(command -v go >/dev/null 2>&1 && go env GOROOT 2>/dev/null)"; do
        [[ -n "$c" ]] && go_ok "$c" && { GOROOT="$c"; break; }
    done
fi
if [[ -z "$GOROOT" ]]; then
    echo "go_env.sh: no Go >= 1.24 found; set GOROOT=<dir with bin/go>" >&2
    exit 1
fi
export GOROOT PATH="$GOROOT/bin:$PATH" GOTOOLCHAIN=local
echo "go_env.sh: $(go version) GOROOT=$GOROOT NGT=$NGT_PREFIX" >&2
