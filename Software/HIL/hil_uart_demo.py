#!/usr/bin/env python3
"""
hil_uart_demo.py — Công cụ kiểm thử Hardware-in-the-Loop (HIL) PC <-> Board AE350 qua UART2.

Hỗ trợ 2 chế độ:
  1. Board thật qua cổng USB-UART2 (TXD=P15, RXD=N16 qua USB-C BL616, 115200 bps):
       python Software/HIL/hil_uart_demo.py --port /dev/cu.usbserial-0001 --baud 115200 --n 20
  2. Chế độ mô phỏng thực thi trực tiếp file nhị phân RV32IM (.bin) biên dịch từ Python:
       python Software/HIL/hil_uart_demo.py --sim --n 20

Chức năng:
  - PING kiểm tra phiên bản phần cứng CNN 16x9 PE (0x01001009) & mcycle
  - Kiểm tra toàn vẹn DDR3 256 KB (0 lỗi)
  - Nạp mô tả lớp + trọng số Data/Models/lpr_weights.bin vào FPGA BSRAM (tùy chọn --load-weights)
  - Gửi tự động N ảnh 320x240 từ Data/Aug/plate/test_cam/ -> nhận box + chuỗi biển số + chu kỳ đo
  - Vẽ khung + chuỗi biển số (preview) và xuất báo cáo JSON + CSV chi tiết.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMP_DIR = PROJECT_ROOT / "Compilation_Tools"
if str(COMP_DIR) not in sys.path:
    sys.path.insert(0, str(COMP_DIR))

from sim_rv32 import AE350Simulator, crc16_ccitt, pack_proto, unpack_proto  # noqa: E402

CMD_PING         = 0x01
CMD_DDR_TEST     = 0x02
CMD_LOAD_DESC    = 0x03
CMD_LOAD_WEIGHTS = 0x04
CMD_RUN_LPR      = 0x05
CMD_CRC_MEM      = 0x06
CMD_RUN_CNN_RAW  = 0x07


class SerialLink:
    """Giao tiếp nhị phân CRC16 với board AE350 thật qua pyserial."""

    def __init__(self, port: str, baud: int, timeout: float = 20.0) -> None:
        import serial  # type: ignore
        self.ser = serial.Serial(port, baudrate=baud, timeout=timeout)
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if not chunk:
                raise TimeoutError(f"UART2 timeout ({len(buf)}/{n} B)")
            buf.extend(chunk)
        return bytes(buf)

    def send_and_recv(self, cmd: int, payload: bytes = b"") -> Tuple[int, bytes]:
        self.ser.write(pack_proto(cmd, payload))
        self.ser.flush()
        # Đồng bộ header 0xAA 0x55
        while True:
            b = self._read_exact(1)
            if b == b"\xAA":
                b2 = self._read_exact(1)
                if b2 == b"\x55":
                    break
        hdr = self._read_exact(5)
        rcmd, rlen = struct.unpack("<BI", hdr)
        rpay = self._read_exact(rlen)
        rx_crc, = struct.unpack("<H", self._read_exact(2))
        exp_crc = crc16_ccitt(hdr + rpay)
        if rx_crc != exp_crc:
            raise RuntimeError(f"UART2 CRC mismatch: rx=0x{rx_crc:04x} exp=0x{exp_crc:04x}")
        return rcmd, rpay

    def close(self) -> None:
        self.ser.close()


def upload_lprw(link, lprw_path: Path, chunk_words: int = 1024) -> None:
    """Nạp file Data/Models/lpr_weights.bin vào Desc RAM và Weight BSRAM qua UART2."""
    raw = lprw_path.read_bytes()
    magic, ver, n_mod, n_lay, desc_off, data_off, total_b, crc, thr = struct.unpack_from("<4sHHIIIIIf", raw, 0)
    assert magic == b"LPRW"
    desc_b = raw[desc_off:data_off]
    weight_b = raw[data_off:]

    rcmd, _ = link.send_and_recv(CMD_LOAD_DESC, struct.pack("<I", 0) + desc_b)
    assert rcmd == CMD_LOAD_DESC
    chunk_bytes = chunk_words * 4
    total_chunks = (len(weight_b) + chunk_bytes - 1) // chunk_bytes
    for ci, off in enumerate(range(0, len(weight_b), chunk_bytes), 1):
        part = weight_b[off:off + chunk_bytes]
        rcmd, _ = link.send_and_recv(CMD_LOAD_WEIGHTS, struct.pack("<I", off // 4) + part)
        assert rcmd == CMD_LOAD_WEIGHTS
        if ci % 10 == 0 or ci == total_chunks:
            print(f"  [HIL] Nạp weights: {ci}/{total_chunks} gói ({100.0 * ci / total_chunks:.0f}%)")
    print(f"[HIL] Đã nạp {len(desc_b)} B descriptors + {len(weight_b):,} B weights qua UART2!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default="", help="Cổng serial USB-UART2 (vd /dev/cu.usbserial-0001)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--sim", action="store_true", help="Chạy mô phỏng trực tiếp file .bin RV32IM")
    ap.add_argument("--bin", type=Path, default=PROJECT_ROOT / "Compilation_Tools" / "out" / "lpr_ae350_app.bin")
    ap.add_argument("--weights", type=Path, default=PROJECT_ROOT / "Data" / "Models" / "lpr_weights.bin")
    ap.add_argument("--load-weights", action="store_true", help="Nạp lpr_weights.bin qua UART2 sau khi PING OK")
    ap.add_argument("--ping-only", action="store_true", help="Chỉ kiểm tra PING + DDR3 256 KB rồi thoát")
    ap.add_argument("--split", choices=["clean", "cam"], default="clean")
    ap.add_argument("--n", type=int, default=20, help="Số khung test liên tiếp")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "Data" / "Models" / "hil_report")
    ap.add_argument("--hw-mhz", type=float, default=50.0, help="Xung nhịp DDR_HCLK của CNN Accel trên board (MHz)")
    args = ap.parse_args()

    if not args.sim and not args.port:
        raise SystemExit("Hãy truyền --port <serial> cho board thật hoặc --sim để chạy mô phỏng RV32IM.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.sim:
        print(f"[HIL-SIM] Khởi động mô phỏng RV32IM với binary: {args.bin}")
        link = AE350Simulator(args.bin)
        link.preload_lprw(args.weights)
        link.run_until_uart_idle(max_steps=100_000)
    else:
        print(f"[HIL-UART] Kết nối board AE350 tại {args.port} @ {args.baud} bps...")
        link = SerialLink(args.port, args.baud)

    # 1. PING + DDR3 256 KB self-test (chạy trước khi nạp weights để phát hiện lỗi UART sớm)
    try:
        rcmd, rpay = link.send_and_recv(CMD_PING)
    except TimeoutError as exc:
        raise SystemExit(
            f"[HIL] Không nhận phản hồi PING qua {args.port} @ {args.baud} ({exc}).\n"
            "  Kiểm tra: (1) LED5 DDR3_INIT sáng & LED3(N21) boot sáng; "
            "(2) Đúng cổng USB-C JTAG|UART2 (TXD=P15, RXD=N16); "
            "(3) Thử đổi --baud 57600 nếu UCLK = APB_CLK/2."
        )
    ver, st, cyc = struct.unpack("<III", rpay)
    assert rcmd == CMD_PING and ver == 0x01001009, f"Unexpected HW version: 0x{ver:08x}"
    print(f"[HIL] PING OK · HW_VERSION=0x{ver:08x} (v1.0, 16x9 PE) · STATUS=0x{st:08x}")

    rcmd, rpay = link.send_and_recv(CMD_DDR_TEST)
    ddr_errs, ddr_cyc = struct.unpack("<II", rpay)
    assert rcmd == CMD_DDR_TEST and ddr_errs == 0, f"DDR3 errors: {ddr_errs}"
    print(f"[HIL] DDR3 256 KB Self-Test OK · errors={ddr_errs} · cpu_cycles={ddr_cyc:,}")

    if args.ping_only:
        if not args.sim:
            link.close()
        return

    if (not args.sim) and args.load_weights:
        upload_lprw(link, args.weights)

    # 2. Chạy liên tục N khung ảnh test_cam 320x240 (tự động fallback sang Data/Samples/test_cam khi clone từ Git)
    te_dir = PROJECT_ROOT / "Data" / "Aug" / "plate" / "test_cam"
    if not (te_dir / f"{args.split}.txt").exists():
        te_dir = PROJECT_ROOT / "Data" / "Samples" / "test_cam"
    rels = [ln.strip() for ln in (te_dir / f"{args.split}.txt").read_text().splitlines() if ln.strip()]
    # Chọn đều trên toàn bộ tập test để đa dạng xe & tỷ lệ cỡ biển (15/25/35%)
    step = max(1, len(rels) // args.n)
    selected = rels[::step][:args.n]

    records: List[Dict] = []
    tiles_vis: List[np.ndarray] = []
    t_wall0 = time.time()

    for idx, rel in enumerate(selected):
        im_p = te_dir / rel
        gray = cv2.imread(str(im_p), cv2.IMREAD_GRAYSCALE)
        assert gray is not None and gray.shape == (240, 320)
        rcmd, rpay = link.send_and_recv(CMD_RUN_LPR, gray.tobytes())
        assert rcmd == CMD_RUN_LPR

        n_det, t_pre_c, det_cyc, ocr_cyc, t_post_c = struct.unpack_from("<5I", rpay, 0)
        plates = []
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i in range(n_det):
            x0, y0, x1, y1, sc, tlen = struct.unpack_from("<6H", rpay, 20 + i * 28)
            txt = rpay[20 + i * 28 + 12:20 + i * 28 + 12 + tlen].decode("ascii", errors="replace")
            plates.append({"box": [x0, y0, x1, y1], "score": sc, "text": txt})
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 230, 60), 2)
            cv2.putText(vis, f"{txt} ({sc})", (x0, max(14, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        det_ms = det_cyc / (args.hw_mhz * 1000.0)
        ocr_ms = ocr_cyc / (args.hw_mhz * 1000.0)
        total_ms = det_ms + ocr_ms + (t_pre_c + t_post_c) / 800_000.0
        rec = {
            "idx": idx,
            "image": rel,
            "n_det": n_det,
            "plates": plates,
            "det_cyc": det_cyc,
            "ocr_cyc": ocr_cyc,
            "det_ms": round(det_ms, 2),
            "ocr_ms": round(ocr_ms, 2),
            "est_total_ms": round(total_ms, 2),
        }
        records.append(rec)
        if len(tiles_vis) < 12:
            tiles_vis.append(vis)
        p_str = ", ".join(f"{p['text']}@{p['box']}" for p in plates) if plates else "(no plate)"
        print(f"  [{idx + 1:02d}/{len(selected)}] {Path(rel).name:16s} -> n={n_det} | {p_str:38s} | det={det_ms:.1f}ms ocr={ocr_ms:.1f}ms")

    # Lưu ảnh ghép trực quan + JSON + CSV
    if tiles_vis:
        cols = 4
        rows_n = (len(tiles_vis) + cols - 1) // cols
        while len(tiles_vis) < rows_n * cols:
            tiles_vis.append(np.zeros((240, 320, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(tiles_vis[r * cols:(r + 1) * cols]) for r in range(rows_n)])
        cv2.imwrite(str(args.out_dir / "hil_preview_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    with open(args.out_dir / "hil_results.csv", "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "image", "n_det", "texts", "det_cyc", "ocr_cyc", "det_ms", "ocr_ms", "est_total_ms"])
        for r in records:
            w.writerow([r["idx"], r["image"], r["n_det"], ";".join(p["text"] for p in r["plates"]),
                        r["det_cyc"], r["ocr_cyc"], r["det_ms"], r["ocr_ms"], r["est_total_ms"]])

    avg_ms = float(np.mean([r["est_total_ms"] for r in records])) if records else 0.0
    det_rate = sum(1 for r in records if r["n_det"] > 0) / max(1, len(records))
    summary = {
        "mode": "rv32im_sim" if args.sim else f"uart:{args.port}",
        "binary": str(args.bin.name) if args.sim else "board_flash",
        "hw_version": f"0x{ver:08x}",
        "ddr3_256kb_errors": ddr_errs,
        "frames_tested": len(records),
        "frames_with_detection": sum(1 for r in records if r["n_det"] > 0),
        "detection_hit_rate": round(det_rate, 4),
        "hw_clk_mhz": args.hw_mhz,
        "avg_total_ms": round(avg_ms, 2),
        "est_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "wall_seconds": round(time.time() - t_wall0, 2),
        "records": records,
    }
    (args.out_dir / "hil_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[HIL] HOÀN TẤT {len(records)} khung (0 lỗi giao thức) · hit={det_rate*100:.1f}% · "
          f"avg={avg_ms:.2f} ms (~{summary['est_fps']} FPS @ {args.hw_mhz:.0f} MHz)")
    print(f"      Báo cáo: {args.out_dir / 'hil_summary.json'} · Ảnh: {args.out_dir / 'hil_preview_grid.jpg'}")
    if not args.sim:
        link.close()


if __name__ == "__main__":
    main()
