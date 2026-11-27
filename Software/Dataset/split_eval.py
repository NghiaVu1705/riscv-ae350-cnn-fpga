#!/usr/bin/env python3
"""Đo thuật toán tách ký tự (Otsu + chiếu cột) trên DỮ LIỆU THẬT đã gán: v1 (hiện tại) vs v2.

Với mỗi dòng biển đã gán (Data/OCR/boxes.tsv): cắt lại crop từ ảnh gốc (có thể nới box ra để
mô phỏng người gán / PlateNet vẽ box rộng hơn), chạy thuật toán mù, và so SỐ Ô tách được với số
ký tự đã gõ. Đây là chỉ số quyết định firmware có "đọc đúng cả dòng" được hay không, và cũng là
mức người gán phải tự kéo vạch.

Dùng:  .venv/bin/python split_eval.py [--grow 0,0.1,0.25]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common
import imutil
from common import DATA, read_tsv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--grow", default="0,0.1,0.25", help="nới box (phần trăm) để mô phỏng box rộng")
    a = ap.parse_args()
    plates = {p.stem: p for p in common.load_plate(a.data)}
    rows = [r for r in read_tsv(a.data / "OCR" / "boxes.tsv") if r["stem"] in plates and r.get("text")]
    if not rows:
        raise SystemExit("Chưa có dòng biển nào đã gán (Data/OCR/boxes.tsv trống).")
    print(f"{len(rows)} dòng biển đã gán — đúng = số ô tách được == số ký tự đã gõ\n")
    print(f"{'box nới':>8s} " + "".join(f"{k:>16s}" for k in imutil.SPLITTERS))
    for g in (float(x) for x in a.grow.split(",")):
        ok = {k: 0 for k in imutil.SPLITTERS}
        n = 0
        for r in rows:
            cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
            w, h = min(1.0, w * (1 + g)), min(1.0, h * (1 + g))
            crop = imutil.crop_norm(plates[r["stem"]].path, min(max(cx, w / 2), 1 - w / 2),
                                    min(max(cy, h / 2), 1 - h / 2), w, h)
            if crop is None:
                continue
            n += 1
            for k, fn in imutil.SPLITTERS.items():
                ok[k] += len(fn(crop)) - 1 == len(r["text"])
        print(f"{g * 100:7.0f}% " + "".join(f"{ok[k]:>9d}/{n:<3d} {ok[k] / n:>3.0%}" for k in imutil.SPLITTERS))


if __name__ == "__main__":
    main()
