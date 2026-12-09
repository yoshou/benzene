#!/usr/bin/env bash
# Build dsp2x86 (translator + runtime), translate benzene's Hexagon DSP skel to x86_64, and build benzene_x86.
# Output: build/dsp2x86/{dsp2x86, libdsp2x86_rt.so, hexagon_libc_v75.so, libbenzene_skel_x86.so, libcdsprpc.so, benzene_x86}
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"

DSP_VERSION="${DSP_VERSION:-v75}"
BENZENE_SRC="${BENZENE_SRC:-$WS/benzene}"
BENZENE_OUT="${BENZENE_OUT:-$WS/build/benzene}"
OUT="${DSP2X86_OUT:-$WS/build/dsp2x86}"
IMAGE="$SNAPDRAGON_TOOLCHAIN_IMAGE"
HOST_WS="${LOCAL_WORKSPACE_FOLDER:-$WS}"

[[ "${1:-}" == --clean ]] && rm -rf "$OUT"
mkdir -p "$OUT"

SKEL="$BENZENE_OUT/pkg/lib/libbenzene_skel.so"
STUB="$BENZENE_OUT/build/benzene_stub.c"
if [[ ! -f "$SKEL" || ! -f "$STUB" ]]; then
  BENZENE_SRC="$BENZENE_SRC" BENZENE_OUT="$BENZENE_OUT" DSP_VERSION="$DSP_VERSION" "$WS/benzene/build.sh"
fi

HEXAGON_LIBC="$OUT/hexagon_libc_${DSP_VERSION}.so"
if [[ ! -f "$HEXAGON_LIBC" ]]; then
  docker run --rm --platform linux/amd64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
    --mount "type=bind,source=$HOST_WS,target=$WS" "$IMAGE" bash -c "
      set -euo pipefail
      cp \"\$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/${DSP_VERSION}/G0/pic/libc.so\" '$HEXAGON_LIBC'
    "
fi

CC_BIN="${CC:-$(command -v clang-20 || command -v clang || command -v cc)}"
CXX_BIN="${CXX:-$(command -v clang++-20 || command -v clang++ || command -v c++)}"
GEN=()
if command -v ninja >/dev/null 2>&1; then
  GEN=(-G Ninja)
fi

cmake -S "$WS/dsp2x86" -B "$OUT" "${GEN[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC_BIN" \
  -DCMAKE_CXX_COMPILER="$CXX_BIN" \
  -DBENZENE_ROOT="$BENZENE_SRC" \
  -DBENZENE_BUILD_DIR="$BENZENE_OUT/build" \
  -DBENZENE_SKEL="$SKEL" \
  -DHEXAGON_LIBC="$HEXAGON_LIBC" >/dev/null
cmake --build "$OUT" -j "$(nproc)"

for artifact in dsp2x86 libdsp2x86_rt.so "hexagon_libc_${DSP_VERSION}.so" libbenzene_skel_x86.so libcdsprpc.so benzene_x86; do
  printf '%s\n' "$artifact"
done
