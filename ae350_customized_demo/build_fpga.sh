#!/usr/bin/env bash
# Headless Gowin EDA Synthesis + Place & Route + Bitstream (.fs) build script for macOS/Linux
# Preserves PLL_R[0] AE350 constraint and generates impl/pnr/ae350_customized_demo.fs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOWIN_RES="${GOWIN_RES:-/Applications/GowinIDE.app/Contents/Resources}"
GW_SH="${GW_SH:-$GOWIN_RES/Gowin_EDA/IDE/bin/gw_sh}"

if [ ! -x "$GW_SH" ]; then
    echo "ERROR: gw_sh not found at $GW_SH (set GOWIN_RES or GW_SH)" >&2
    exit 1
fi

export DYLD_FRAMEWORK_PATH="$GOWIN_RES/Gowin_EDA/IDE/lib:/Applications/GowinIDE.app/Contents/Frameworks:${DYLD_FRAMEWORK_PATH:-}"
export DYLD_LIBRARY_PATH="$GOWIN_RES/Gowin_EDA/IDE/lib:${DYLD_LIBRARY_PATH:-}"

TCL_FILE="$(mktemp /tmp/gowin_build_XXXXXX.tcl)"
trap 'rm -f "$TCL_FILE"' EXIT

cat > "$TCL_FILE" <<EOF
open_project "$SCRIPT_DIR/ae350_customized_demo.gprj"
set_option -use_mspi_as_gpio 1
set_option -use_sspi_as_gpio 1
set_option -use_cpu_as_gpio 1
set_option -timing_driven 1
set_option -place_option 1
set_option -route_option 2
run syn
run pnr
exit
EOF

echo "[build_fpga] Running GowinSynthesis + PnR on $SCRIPT_DIR/ae350_customized_demo.gprj ..."
"$GW_SH" "$TCL_FILE"
echo "[build_fpga] Done! Bitstream: $SCRIPT_DIR/impl/pnr/ae350_customized_demo.fs"
ls -lh "$SCRIPT_DIR/impl/pnr/ae350_customized_demo.fs"
