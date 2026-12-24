#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CEC_SRC="${CEC2013_SRC_DIR:-$WORKSPACE_ROOT/dmolina_cec2013lsgo/cec2013lsgo}"

if [ ! -f "$CEC_SRC/Benchmarks.cpp" ]; then
  echo "CEC 2013 LSGO source not found at: $CEC_SRC" >&2
  exit 1
fi

OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Darwin" ]; then
  OUT_LIB="$SCRIPT_DIR/libcec2013_bridge.dylib"
  SHARED_FLAGS="-dynamiclib"
else
  OUT_LIB="$SCRIPT_DIR/libcec2013_bridge.so"
  SHARED_FLAGS="-shared"
fi

CXX="${CXX:-c++}"
"$CXX" -O3 -std=c++17 -fPIC $SHARED_FLAGS \
  -I"$CEC_SRC" \
  "$SCRIPT_DIR/cec2013_bridge.cpp" \
  "$CEC_SRC/Benchmarks.cpp" \
  "$CEC_SRC"/F{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}.cpp \
  -o "$OUT_LIB"

echo "Built $OUT_LIB"
