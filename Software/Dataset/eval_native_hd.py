#!/usr/bin/env python3
"""Evaluate live firmware image paths on labelled photographs, letterboxed to 720p.

Run with the dataset Python environment. A host C compiler builds lpr_core.c in
a temporary directory. Each fold starts at processed frame zero in stem order.
Frames are independent still images, so scan counts describe the scheduler on
this sequence rather than elapsed time or tracking performance on a video.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from camera import rect_from_norm, rect_iou
from common import DATA, PROJECT, PlateRec, load_ocr, load_plate


class Detection(ct.Structure):
    _fields_ = [
        ("x0", ct.c_int16), ("y0", ct.c_int16), ("x1", ct.c_int16), ("y1", ct.c_int16),
        ("score", ct.c_uint16), ("text_len", ct.c_uint16), ("text", ct.c_char * 16),
    ]


class Firmware:
    """Call the C firmware's CPU reference for preprocessing, CNNs, NMS and CTC."""

    def __init__(self, build_dir: Path):
        library = build_dir / "lpr_core.so"
        source = PROJECT / "ae350_customized_demo/src_ae350/lpr_core.c"
        subprocess.run(["cc", "-O3", "-fPIC", "-shared", str(source), "-o", str(library)], check=True)
        self.lib = ct.CDLL(str(library))
        ptr, integer = ct.c_void_p, ct.c_int
        bindings = [
            ("lpr_hd_detector_input", [ptr, ptr, integer], None),
            ("lpr_hd_map_center_dets", [ct.POINTER(Detection), integer], None),
            ("lpr_resize_320x240_to_160x128_int8", [ptr, ptr], None),
            ("lpr_hd_crop_160x48", [ptr, integer, integer, integer, integer, ptr], None),
            ("lpr_crop_resize_160x48_int8", [ptr, integer, integer, integer, integer, ptr], None),
            ("lpr_cnn_run_model_cpu", [ptr, ptr, integer, integer, ptr, ptr], None),
            ("lpr_decode_plate_nms", [ptr, ct.POINTER(Detection), integer], integer),
            ("lpr_ctc_greedy_decode", [ptr, ptr, integer], integer),
        ]
        for name, args, result in bindings:
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result

        package = (DATA / "Models/lpr_weights.bin").read_bytes()
        magic, version, models, layers, desc, weights, size, crc, _ = struct.unpack_from("<4sHHIIIIIf", package)
        if ((magic, version, models, layers, desc, weights) != (b"LPRW", 0x100, 2, 13, 64, 480)
                or size != len(package) or crc != zlib.crc32(package[32:])):
            raise ValueError("Expected the project's valid two-model LPRW package")
        self.package = ct.create_string_buffer(package)
        self.desc = ct.addressof(self.package) + desc
        self.weights = ct.addressof(self.package) + weights
        self.ping, self.pong = (np.empty(65536, dtype=np.int8) for _ in range(2))

    def run(self, first: int, count: int):
        self.lib.lpr_cnn_run_model_cpu(self.desc, self.weights, first, count,
                                       self.ping.ctypes.data, self.pong.ctypes.data)

    def detect(self, image, view):
        if view == "legacy":
            self.lib.lpr_resize_320x240_to_160x128_int8(image.ctypes.data, self.ping.ctypes.data)
        else:
            self.lib.lpr_hd_detector_input(image.ctypes.data, self.ping.ctypes.data, int(view == "center"))
        self.run(0, 6)
        out = (Detection * 8)()
        count = self.lib.lpr_decode_plate_nms(self.ping.ctypes.data, out, len(out))
        if view == "center":
            self.lib.lpr_hd_map_center_dets(out, count)
        return [(b.x0, b.y0, b.x1, b.y1) for b in out[:count]]

    def ocr(self, image, box, native):
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 320 and 0 <= y0 < y1 <= 240):
            raise ValueError(f"Invalid crop on the 320x240 grid: {box}")
        crop = self.lib.lpr_hd_crop_160x48 if native else self.lib.lpr_crop_resize_160x48_int8
        crop(image.ctypes.data, *box, self.ping.ctypes.data)
        self.run(6, 7)
        text = ct.create_string_buffer(16)
        self.lib.lpr_ctc_greedy_decode(self.pong.ctypes.data, text, len(text))
        return text.value.decode("ascii")


def inputs(photo: PlateRec):
    image = cv2.imread(str(photo.path))
    if image is None:
        raise ValueError(f"Cannot read {photo.path}")
    h, w = image.shape[:2]
    scale = min(1280 / w, 720 / h)
    fw, fh = round(w * scale), round(h * scale)
    ox, oy = (1280 - fw) // 2, (720 - fh) // 2
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[oy:oy + fh, ox:ox + fw] = cv2.resize(
        image, (fw, fh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    b, g, r = np.moveaxis(frame.astype(np.uint16), -1, 0)
    hd = np.ascontiguousarray(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3))
    r, g, b = r[::3, ::4] >> 5, g[::3, ::4] >> 5, b[::3, ::4] >> 6
    legacy = ((r * 36 + (r >> 1) + 2 * (g * 36 + (g >> 1)) + 85 * b) >> 2).astype(np.uint8)

    def box_on_firmware_grid(box):
        x0, y0, x1, y1 = rect_from_norm(box, fw, fh)
        return ((ox + x0) / 4, (oy + y0) / 3, (ox + x1) / 4, (oy + y1) / 3)

    return hd, np.ascontiguousarray(legacy), box_on_firmware_grid


def matches(predictions, truth):
    """Greedy one-to-one matching in descending IoU, with an inclusive 0.50 cutoff."""
    candidates = sorted(((rect_iou(a, b), i, j) for i, a in enumerate(predictions)
                         for j, b in enumerate(truth)), reverse=True)
    paired, used = {}, set()
    for overlap, i, j in candidates:
        if overlap < 0.5:
            break
        if i not in used and j not in paired:
            paired[j] = i
            used.add(i)
    return paired


@dataclass
class Scores:
    detector_passes: int = 0
    predictions: int = 0
    matched: int = 0
    end_to_end_exact: int = 0
    oracle_exact: int = 0


def evaluate(fw, photos, labels, include_single_views):
    totals = {name: Scores() for name in ("legacy", "native")}
    if include_single_views:
        totals.update({name: Scores() for name in ("center", "wide")})
    gt_count = label_count = center_count = 0

    for index, photo in enumerate(photos):
        hd, low, transform = inputs(photo)
        truth = [transform(box) for box in photo.boxes]
        annotated = [(transform(row.box), row.text) for row in labels[photo.stem]]
        gt_count += len(truth)
        label_count += len(annotated)
        center_count += sum(80 <= (x0 + x1) / 2 < 240 and 60 <= (y0 + y1) / 2 < 180
                            for x0, y0, x1, y1 in truth)
        candidates, reads = {}, {}

        def detect(view):
            if view not in candidates:
                candidates[view] = fw.detect(low if view == "legacy" else hd, view)
            return candidates[view]

        def read(box, native):
            key = (box, native)
            if key not in reads:
                reads[key] = fw.ocr(hd if native else low, box, native)
            return reads[key]

        for name, score in totals.items():
            view = ("wide" if index % 4 == 3 else "center") if name == "native" else name
            found = detect(view)
            score.detector_passes += 1
            if name == "native" and not found:
                found = detect("center" if view == "wide" else "wide")
                score.detector_passes += 1
            score.predictions += len(found)
            score.matched += len(matches(found, truth))
            native = name != "legacy"
            for j, i in matches(found, [box for box, _ in annotated]).items():
                score.end_to_end_exact += read(found[i], native) == annotated[j][1]
            for (x0, y0, x1, y1), label in annotated:
                bounds = (max(0, math.floor(x0)), max(0, math.floor(y0)),
                          min(320, math.ceil(x1)), min(240, math.ceil(y1)))
                score.oracle_exact += read(bounds, native) == label
    return {"photos": len(photos), "boxes": gt_count, "labelled": label_count,
            "plate_centers_in_center_view": center_count,
            "methods": {name: asdict(score) for name, score in totals.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1), nargs="+", default=[1, 0],
                        help="1 for validation, 0 for test")
    parser.add_argument("--single-views", action="store_true", help="also report each native view by itself")
    args = parser.parse_args()
    plates = load_plate()
    labels = defaultdict(list)
    for ann in load_ocr(plates=plates):
        labels[ann.stem].append(ann)
    with tempfile.TemporaryDirectory(prefix="lpr_native_eval_") as folder:
        firmware = Firmware(Path(folder))
        for fold in args.fold:
            photos = sorted((p for p in plates if p.fold == fold), key=lambda p: p.stem)
            if not photos:
                raise ValueError(f"No annotated photos found in fold {fold}")
            print(json.dumps({"fold": fold, **evaluate(firmware, photos, labels, args.single_views)}), flush=True)


if __name__ == "__main__":
    main()
