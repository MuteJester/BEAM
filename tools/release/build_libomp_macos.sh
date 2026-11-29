#!/usr/bin/env bash
# Build LLVM's OpenMP runtime for the macOS wheels, for a chosen macOS.
#
#     bash tools/release/build_libomp_macos.sh PREFIX DEPLOYMENT_TARGET
#
# Apple clang ships no OpenMP runtime, so the wheels bundle libomp. A library
# bundled into a wheel must run on every macOS the wheel claims, and a
# Homebrew bottle targets the macOS of the machine it is installed on: on a
# macOS 15 runner it needs macOS 15, and delocate rightly refuses to put it
# in a wheel tagged for 14. GitHub retired its macOS 14 image on 2 November
# 2026, so there is no longer a runner whose bottle targets 14.
#
# This builds the same library Homebrew builds, from the same source archive,
# with the deployment target named: the wheels keep installing on the macOS
# they always installed on, whatever the runner is. The archive is pinned by
# its SHA-256, which is the one GitHub publishes for the release asset.
#
# Only the directories the OpenMP runtime's build reads are unpacked (24 MB of
# a 2 GB tree). On Linux the script builds too, which is how its steps are
# checked without a Mac; the macOS-only steps are skipped there.
set -euo pipefail

PREFIX=${1:?usage: build_libomp_macos.sh PREFIX DEPLOYMENT_TARGET}
TARGET=${2:?usage: build_libomp_macos.sh PREFIX DEPLOYMENT_TARGET}

LLVM_VERSION=23.1.6
LLVM_SHA256=d3b86ab29cfb4445a6652e5c2642ccc75e04e38084dde3701d323320f35a31da

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

archive="$work/llvm-project.src.tar.xz"
curl --fail --location --silent --show-error --retry 3 --output "$archive" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/llvm-project-${LLVM_VERSION}.src.tar.xz"
if command -v shasum > /dev/null; then
    got=$(shasum -a 256 "$archive" | cut -d' ' -f1)
else
    got=$(sha256sum "$archive" | cut -d' ' -f1)
fi
if [ "$got" != "$LLVM_SHA256" ]; then
    echo "build_libomp_macos: the LLVM ${LLVM_VERSION} source archive has SHA-256" >&2
    echo "  $got" >&2
    echo "and $LLVM_SHA256 was expected; nothing was built." >&2
    exit 1
fi

root="llvm-project-${LLVM_VERSION}.src"
mkdir "$work/src"
tar -xJf "$archive" -C "$work/src" --strip-components=1 \
    "$root/runtimes" "$root/openmp" "$root/cmake" "$root/llvm/cmake" \
    "$root/llvm/utils/llvm-lit" "$root/third-party"

args=(
    -DCMAKE_BUILD_TYPE=Release
    -DLLVM_ENABLE_RUNTIMES=openmp
    -DLIBOMP_INSTALL_ALIASES=OFF        # no libgomp/libiomp5 aliases
    -DOPENMP_ENABLE_OMPT_TOOLS=OFF
    -DLIBOMP_OMPD_SUPPORT=OFF           # the debugger plug-in is not shipped
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
)
if [ "$(uname -s)" = Darwin ]; then
    args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$TARGET"
        # An absolute install name, as a Homebrew bottle has: the extension
        # then records where the library is, and delocate finds it there.
        -DCMAKE_INSTALL_NAME_DIR="$PREFIX/lib"
    )
else
    args+=(-DOPENMP_ENABLE_LIBOMPTARGET=OFF)
fi

cmake -S "$work/src/runtimes" -B "$work/build" "${args[@]}"
cmake --build "$work/build" --parallel
cmake --install "$work/build"

test -f "$PREFIX/include/omp.h" || { echo "build_libomp_macos: no omp.h was installed" >&2; exit 1; }

if [ "$(uname -s)" = Darwin ]; then
    lib="$PREFIX/lib/libomp.dylib"
    test -f "$lib" || { echo "build_libomp_macos: no libomp.dylib was installed" >&2; exit 1; }
    if [ "$(otool -D "$lib" | tail -n 1)" != "$lib" ]; then
        install_name_tool -id "$lib" "$lib"
        codesign --force --sign - "$lib"
    fi
    # The point of the whole script, checked: the library runs on the macOS
    # asked for, and says so.
    minos=$(vtool -show-build "$lib" | awk '$1 == "minos" { print $2; exit }')
    if [ "$minos" != "$TARGET" ]; then
        echo "build_libomp_macos: libomp.dylib needs macOS ${minos:-unknown}, and ${TARGET} was asked for" >&2
        exit 1
    fi
    echo "build_libomp_macos: libomp ${LLVM_VERSION} for macOS ${minos}, arm64, at $lib"
else
    test -f "$PREFIX/lib/libomp.so" || { echo "build_libomp_macos: no libomp.so was installed" >&2; exit 1; }
    echo "build_libomp_macos: libomp ${LLVM_VERSION} at $PREFIX/lib/libomp.so (not macOS: steps checked only)"
fi
