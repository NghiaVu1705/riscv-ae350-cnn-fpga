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
FS_OUT="$SCRIPT_DIR/impl/pnr/ae350_customized_demo.fs"
if [[ ! -s "$FS_OUT" || ! "$FS_OUT" -nt "$TCL_FILE" ]]; then
    echo "ERROR: no fresh bitstream from this build" >&2
    exit 1
fi
echo "[build_fpga] Done! Bitstream: $FS_OUT"
ls -lh "$FS_OUT"

python3 - "$SCRIPT_DIR" "$FS_OUT" <<'PY'
import gzip, hashlib, re, shutil, sys
from pathlib import Path

root = Path(sys.argv[1])
fs_path = Path(sys.argv[2])
rel = root / "release"
data = fs_path.read_bytes()
sha = hashlib.sha256(data).hexdigest()

if rel.is_dir():
    # Keep the uncompressed release file in sync with the bitstream archive.
    target = rel / fs_path.name
    if target.exists():
        target.chmod(0o644)
    target.write_bytes(data)
    with gzip.open(rel / "ae350_customized_demo.fs.gz", "wb", compresslevel=9) as gz:
        gz.write(data)
    up = rel / "unpack_bitstream.py"
    if up.exists():
        up.write_text(re.sub(r'EXP_SHA256 = "[0-9a-f]+"', f'EXP_SHA256 = "{sha}"', up.read_text()))
    sums = rel / "SHA256SUMS"
    if sums.exists():
        lines = [
            f"{sha}  ae350_customized_demo.fs" if ln.endswith("  ae350_customized_demo.fs") else ln
            for ln in sums.read_text().splitlines()
        ]
        sums.write_text("\n".join(lines) + "\n")
    print(f"[build_fpga] Updated release/ae350_customized_demo.fs.gz (SHA256={sha[:16]}...)")

desk = Path.home() / "Desktop" / "Nap_Board_LPR_AE350"
if desk.is_dir():
    dst = desk / "1_0x000000_ae350_customized_demo.fs"
    shutil.copy2(fs_path, dst)
    print(f"[build_fpga] Auto-copied new bitstream to {dst}")
PY
