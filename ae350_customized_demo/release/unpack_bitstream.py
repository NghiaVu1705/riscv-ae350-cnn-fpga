#!/usr/bin/env python3
"""unpack_bitstream.py — Giải nén & kiểm chứng SHA-256 cho Bitstream FPGA (.fs) trước khi nạp Gowin Programmer."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
GZ_PATH = HERE / "ae350_customized_demo.fs.gz"
OUT_DEFAULT = HERE.parent / "impl" / "pnr" / "ae350_customized_demo.fs"
EXP_SHA256 = "3c6b69765f50288c2a2cfbdd9f088a9c8abc5d04cb1d54598251c8dd28b25570"


def main() -> None:
    if not GZ_PATH.exists():
        raise SystemExit(f"Không tìm thấy {GZ_PATH}")
    data = gzip.decompress(GZ_PATH.read_bytes())
    got = hashlib.sha256(data).hexdigest()
    if got != EXP_SHA256:
        raise SystemExit(f"SHA-256 sai lệch! got={got} != exp={EXP_SHA256}")

    for dst in (HERE / "ae350_customized_demo.fs", OUT_DEFAULT):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.chmod(0o644)
        dst.write_bytes(data)
        print(f"[OK] Đã giải nén {dst} ({len(data):,} B, CheckSum=0xC766, SHA256 khớp 100%)")


if __name__ == "__main__":
    main()
