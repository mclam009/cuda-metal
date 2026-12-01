#!/usr/bin/env bash
# A Metal compile that fails while the toolchain is installed is no missing
# toolchain: the backend declined the module. cuModuleLoadData must answer
# CUDA_ERROR_INVALID_PTX, not CUDA_ERROR_JIT_COMPILER_NOT_FOUND, print no
# missing-toolchain warning, and say once that the Metal compiler rejected the
# lowering: always in strict typed mode, and for either backend with
# CUMETAL_DEBUG_ERRORS. CUMETAL_TOOL_XCRUN gives the emitter an xcrun that
# finds the installed Metal compiler (`xcrun --find metal`) and fails every
# compile. The driver asks the xcrun that the emitter runs: when that one finds
# no Metal compiler (as xcrun does with DEVELOPER_DIR pointing nowhere), the
# toolchain is missing, even if the xcrun on PATH has one.
set -euo pipefail

TEST_BINARY="$1"
PTX_PATH="$2"
if ! xcrun --find metal >/dev/null 2>&1; then
    echo "SKIP: the Metal toolchain is not installed"
    exit 77
fi
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
REAL_XCRUN="$(command -v xcrun)"
FAKE_XCRUN="$WORK_DIR/xcrun"
cat >"$FAKE_XCRUN" <<EOS
#!/bin/sh
if [ "\$1" = "--find" ]; then
    exec "$REAL_XCRUN" "\$@"
fi
echo "error: simulated Metal compiler rejection" >&2
exit 1
EOS
NO_METAL_XCRUN="$WORK_DIR/xcrun-without-metal"
cat >"$NO_METAL_XCRUN" <<EOS
#!/bin/sh
DEVELOPER_DIR=/nonexistent exec "$REAL_XCRUN" "\$@"
EOS
chmod +x "$FAKE_XCRUN" "$NO_METAL_XCRUN"

# load NAME XCRUN EXPECTATION [VAR=VALUE...]: cuModuleLoadData with a fresh
# cache and XCRUN as CUMETAL_TOOL_XCRUN; its stderr is left in $stderr.
load() {
    local name="$1" xcrun="$2" expectation="$3"
    shift 3
    mkdir "$WORK_DIR/cache-$name"
    local rc
    set +e
    stderr="$(env -u CUMETAL_PTX_BACKEND -u CUMETAL_DEBUG_ERRORS "$@" CUMETAL_TOOL_XCRUN="$xcrun" \
        CUMETAL_CACHE_DIR="$WORK_DIR/cache-$name" "$TEST_BINARY" "$PTX_PATH" "$expectation" 2>&1 >/dev/null)"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "FAIL ($name):"
        echo "$stderr"
        exit 1
    fi
}

# rejected NAME [VAR=VALUE...]: the compile fails, and the load must give
# CUDA_ERROR_INVALID_PTX without the missing-toolchain warning.
rejected() {
    local name="$1"
    shift
    load "$name" "$FAKE_XCRUN" expect-invalid-ptx "$@"
    if grep -qF "kernel JIT needs Apple's offline Metal compiler" <<<"$stderr"; then
        echo "FAIL ($name): a failed compile was reported as a missing Metal toolchain"
        echo "$stderr"
        exit 1
    fi
}

expect() {
    if ! grep -qF "$1" <<<"$stderr"; then
        echo "FAIL ($2): expected '$1' on stderr"
        echo "$stderr"
        exit 1
    fi
}

rejected strict CUMETAL_PTX_BACKEND=cumetal-ir
expect "CuMetal: the Metal compiler rejected the typed lowering of the module: " strict
expect "error: simulated Metal compiler rejection" strict
if [ "$(grep -o "simulated Metal compiler rejection" <<<"$stderr" | wc -l)" -ne 1 ]; then
    echo "FAIL (strict): the compiler's error is to be printed once"
    echo "$stderr"
    exit 1
fi

rejected debug CUMETAL_DEBUG_ERRORS=1
expect "CUMETAL_DEBUG_ERRORS: the Metal compiler rejected the typed lowering of the module: " debug
expect "CUMETAL_DEBUG_ERRORS: the Metal compiler rejected the legacy lowering of the module: " debug

rejected default
expect "cumetal: PTX module could not be compiled for the Apple GPU" default
if grep -qF "the Metal compiler rejected" <<<"$stderr"; then
    echo "FAIL (default): the compiler's errors are printed only in strict typed mode or with CUMETAL_DEBUG_ERRORS"
    echo "$stderr"
    exit 1
fi

load missing "$NO_METAL_XCRUN" expect-missing CUMETAL_DEBUG_ERRORS=1
expect "kernel JIT needs Apple's offline Metal compiler" missing
if grep -qF "the Metal compiler rejected" <<<"$stderr"; then
    echo "FAIL (missing): an xcrun without the Metal compiler was taken for one that rejected the code"
    echo "$stderr"
    exit 1
fi
echo "PASS: a Metal compile failure with the toolchain installed is CUDA_ERROR_INVALID_PTX"
