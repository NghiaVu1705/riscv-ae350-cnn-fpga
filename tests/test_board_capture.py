"""PC diagnostics and firmware decoder parity. Uses the repository's public vectors."""
from __future__ import annotations

import contextlib
import ctypes as ct
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("Compilation_Tools", "Software/Dataset", "Software/Demo")]

import board_capture as bc
from common import ALPHABET
from ctc_vn import decode_vn
from lpr_engine import LPREngine, load_lprw

LIVE = ROOT / "Data/Models/live/lpr_weights.bin"
BASE = ROOT / "Data/Models/lpr_weights.bin"


def frame(raw):
    class Link:
        def __init__(self):
            self.incoming = bytearray(b"boot\r\n" + raw)

        def write(self, packet):
            self.last = packet

        def flush(self):
            pass

        @property
        def in_waiting(self):
            return min(len(self.incoming), 7)

        def read(self, n):
            chunk = self.incoming[:min(n, 7)]
            del self.incoming[:len(chunk)]
            return bytes(chunk)
    return Link()


class CaptureTest(unittest.TestCase):
    def test_models(self):
        for filename, sizes in [("model_det.bin", (6, 0)), ("model_ocr.bin", (0, 7))]:
            det, ocr, _ = load_lprw(BASE.parent / filename)
            self.assertEqual((len(det), len(ocr)), sizes)
            with self.assertRaises(ValueError):
                bc.package_crc(BASE.parent / filename)
        self.assertEqual(bc.package_crc(BASE), 0xEE7101F3)
        self.assertEqual(bc.package_crc(LIVE), 0x33D52956)
        self.assertEqual(bc.select_packages(0x33D52956, None), [(0x33D52956, LIVE)])
        self.assertEqual(bc.select_packages(None, BASE), [(0xEE7101F3, BASE)])
        self.assertEqual(len(bc.select_packages(None, None)), 2)
        self.assertEqual(len(bc.select_packages(0, None)), 2)  # UART-replaced model
        with self.assertRaises(ValueError):
            bc.select_packages(0x33D52956, BASE)
        with self.assertRaises(ValueError):
            bc.select_packages(0x12345678, None)
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "weights.bin"
            bad.write_bytes(LIVE.read_bytes()[:-1] + bytes([LIVE.read_bytes()[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "CRC32"):
                bc.select_packages(None, bad)

    def test_packet_layout(self):
        header = struct.pack("<5I", 1, 96, 93, 34, 165260)
        record = struct.pack("<8H16s", 351, 265, 611, 428, 228, 545, 9, 3, b"43AB22985")
        packet = header + record + bytes(bc.PIXELS)
        old, _ = bc.parse_snapshot(packet)
        self.assertIsNone(old["lprw_crc32"])
        self.assertIsNone(old["ocr_logits_crc16"])
        self.assertTrue(old["dets"][0]["rotated"])
        self.assertEqual(old["dets"][0]["view"], "center640")
        bc.read_profile(frame(bc.pack(0xff, struct.pack("<I", 0xEEEE0002))), old)
        self.assertNotIn("timing_ms", old)
        with self.assertRaises(bc.BoardError):
            bc.read_profile(frame(bc.pack(0xff, struct.pack("<I", 0xEEEE0004))), old)
        new, tensor = bc.parse_snapshot(packet + struct.pack("<II", 0x4352787D, 0x33D52956))
        self.assertEqual(new["ocr_logits_crc16"], 0x787D)
        self.assertEqual(new["lprw_crc32"], 0x33D52956)
        self.assertEqual(tensor.shape, (48, 160))
        profile = struct.pack("<12I", 0x20001, 0x33D52956, 400000, 50000, 800000, 1113749,
                              1000, 480000, 1800352, 12000, 40960, 1)
        bc.read_profile(frame(bc.pack(12, profile)), new)
        self.assertEqual(new["timing_ms"]["det_pre"], 2.0)
        self.assertAlmostEqual(new["timing_ms"]["ocr_cnn"], 36.00704)
        for corrupt in (packet[:-1], packet + b"12345678", packet + b"1234", header[:5]):
            with self.assertRaises(ValueError):
                bc.parse_snapshot(corrupt)
        empty, tensor = bc.parse_snapshot(struct.pack("<5I", 0, 9, 1, 0, 122880))
        self.assertIsNone(tensor)
        self.assertEqual(empty["dets"], [])

    def test_raw_and_crc(self):
        self.assertEqual(bc.crc16(b"123456789"), 0x29B1)
        img = np.arange(bc.PIXELS, dtype=np.uint8).reshape(48, 160)
        raw = bytes(range(256)) * 15
        reply = bc.pack(7, struct.pack("<I", 1800352) + raw)
        ser = frame(reply)
        self.assertEqual(bc.repeat_ocr(ser, img), (1800352, raw))
        self.assertEqual(ser.last, bc.pack(7, struct.pack("<4I", 6, 7, 1, 3840) + (img ^ 128).tobytes()))
        with self.assertRaisesRegex(RuntimeError, "CRC16"):
            bc.repeat_ocr(frame(reply[:-1] + bytes([reply[-1] ^ 1])), img)

    def test_legacy_zip_and_full_compare(self):
        gold = LIVE.parent / "rtl_hex"
        image = np.frombuffer(bytes.fromhex((gold / "golden_ocr_in.hex").read_text()), np.uint8).reshape(48, 160) ^ 128
        raw = bytes.fromhex((gold / "golden_ocr_out.hex").read_text())
        result = bc.compare_tensor(LPREngine(LIVE, int8_only=True), image, raw)
        self.assertEqual((result["diff"], result["vn"]), (0, "47A54453"))
        info = {"n_det": 1, "seq": 12, "dets": [{"text": result["vn"], "margin_q4": result["margin_q4"],
                "view": "center640", "box": [320, 180, 480, 228]}]}
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as log:
            path = Path(td) / "ảnh.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("board/info.json", json.dumps(info))
                z.writestr("board/ocr_in_160x48.pgm", b"P5\n160 48\n255\n" + image.tobytes())
            reports = bc.analyze_path(path, "unrelated")
            self.assertEqual({r["package"] for r in reports}, {0xEE7101F3, 0x33D52956})
            self.assertIn("Chưa xác nhận", log.getvalue())
            self.assertNotIn("lỗi RTL khối CNN", log.getvalue())
            mutated = bytes([raw[0] ^ 1]) + raw[1:]
            self.assertEqual(bc.compare_tensor(LPREngine(LIVE, int8_only=True), image, mutated)["diff"], 1)


class DecoderTest(unittest.TestCase):
    def test_c_parity(self):
        src = ROOT / "ae350_customized_demo/src_ae350"
        with tempfile.TemporaryDirectory() as td:
            so = Path(td) / "core.so"
            subprocess.run(["cc", "-O2", "-fPIC", "-shared", str(src / "lpr_core.c"), "-o", str(so)], check=True)
            decoder = ct.CDLL(str(so)).lpr_ctc_decode_vn
            decoder.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
            rng = np.random.default_rng(21)
            for i in range(300):
                raw = rng.integers(-128, 128, size=(64, 2, 30), dtype=np.int8)
                if i < 250:
                    raw.fill(-50)
                    raw[31, 0] = raw[63, 1] = 0
                    text = ("29A1234", "51F97022", "43AB22985", "99E122268", "29MD112345")[i % 5]
                    split = (len(text) - 5) if i % 2 else len(text)
                    for j, char in enumerate(text):
                        part = int(j >= split)
                        col = 2 * (j - (split if part else 0))
                        raw[part * 32 + ALPHABET.index(char), part, col] = 60
                    if i < 10:
                        self.assertEqual(decode_vn(raw)[0], text)
                    else:
                        for _ in range(i % 10):
                            raw[rng.integers(64), rng.integers(2), rng.integers(30)] = rng.integers(0, 65)
                out, margin = ct.create_string_buffer(16), ct.c_uint16()
                decoder(raw.ctypes.data, out, len(out), ct.byref(margin))
                self.assertEqual(decode_vn(raw), (out.value.decode(), margin.value), i)


if __name__ == "__main__":
    unittest.main()
