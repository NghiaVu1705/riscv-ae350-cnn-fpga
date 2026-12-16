"""Replay board_capture folders through the live C code, including tracking and OSD.

The native ROI replaces its pixels in an upscaled thumbnail. Pixels outside
the ROI and captures without an ROI are approximate. Repeated inputs simulate
a stationary target, not independent validation photographs.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

from common import DATA, PROJECT


def compile_host(folder):
    source = PROJECT / "ae350_customized_demo/src_ae350"
    lib = folder / "live.so"
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-fno-strict-aliasing",
                    str(source / "host_live.c"), str(source / "lpr_core.c"), "-o", str(lib)], check=True)
    host = ct.CDLL(str(lib))
    ptr = ct.c_void_p
    host.host_live_frame.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ptr]
    host.host_live_frame.restype = ct.c_int
    host.lpr_rgb565_to_gray.argtypes = [ptr, ptr, ct.c_int, ct.c_int]
    host.lpr_rgb565_to_gray.restype = None
    return host


def gray_lut(host):
    # Preserve the measured luminance through RGB565 round trips.
    rgb = np.arange(65536, dtype=np.uint16)
    y = np.empty(65536, np.uint8)
    host.lpr_rgb565_to_gray(rgb.ctypes.data, y.ctypes.data, 256, 256)
    return np.array([np.abs(y.astype(int) - v).argmin() for v in range(256)], np.uint16)


def replay(host, package, lut, folder, jitter):
    info = json.loads((folder / "info.json").read_text())
    frame = cv2.resize(cv2.imread(str(folder / "thumb_320x180.png"), 0), (1280, 720))
    if info["roi_xyxy"]:
        x0, y0, x1, y1 = info["roi_xyxy"]
        frame[y0:y1, x0:x1] = cv2.imread(str(folder / "roi.png"), 0)
    # Deterministic small translations (pixels) and exposure changes (gray levels).
    shifts = [(0, 0, 0)] * 2
    if jitter:
        shifts = [(0, 0, 0), (1, 1, 2), (-1, -2, -2), (2, 0, 0), (-3, -4, 3), (0, 1, -6),
                  (5, 3, 2), (0, -1, 0), (0, 0, 0), (0, 0, 2), (0, 0, -2), (0, 0, 0)]
    readings = []
    desc, weights = struct.unpack_from("<II", package, 12)
    base = ct.addressof(package)
    for i, (dx, dy, bias) in enumerate(shifts):
        img = lut[np.clip(np.roll(frame, (dy, dx), (0, 1)).astype(int) + bias, 0, 255)]
        box, text = (ct.c_int * 4)(), ct.create_string_buffer(16)
        n = host.host_live_frame(img.ctypes.data, base + desc, base + weights, i == 0, box, text)
        readings.append((list(box) if n else None, text.value.decode("ascii")))
    return {"capture": folder.name, "source": "ROI + thumbnail" if info["roi_xyxy"] else "thumbnail",
            "original": [d["text"] for d in info["dets"]], "box": readings[0][0],
            "visible": sum(bool(box) for box, _ in readings), "display": [t for _, t in readings]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="captures/ or one board_* folder")
    parser.add_argument("--weights", type=Path, default=DATA / "Models/live/lpr_weights.bin")
    parser.add_argument("--jitter", action="store_true")
    args = parser.parse_args()
    raw = args.weights.read_bytes()
    if (struct.unpack_from("<4sHHIIII", raw) != (b"LPRW", 256, 2, 13, 64, 480, len(raw))
            or zlib.crc32(raw[32:]) != struct.unpack_from("<I", raw, 24)[0]):
        raise ValueError("Invalid LPRW package")
    package = ct.create_string_buffer(raw)
    captures = sorted(args.folder.rglob("info.json"))
    if not captures:
        parser.error("No captures found")
    with tempfile.TemporaryDirectory() as tmp:
        host = compile_host(Path(tmp))
        lut = gray_lut(host)
        for path in captures:
            print(json.dumps(replay(host, package, lut, path.parent, args.jitter)), flush=True)


if __name__ == "__main__":
    main()
