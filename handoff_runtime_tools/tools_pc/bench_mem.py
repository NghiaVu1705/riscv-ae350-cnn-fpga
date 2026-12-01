"""bench_mem.py - doc ket qua app_bench: chi phi doc DDR3 so voi DLM (don vi: chu ky CPU / lan doc).

Chay:
  python bench_mem.py COM12
  python bench_mem.py --port COM12
"""
import argparse
import struct
import sys
import serial
from uart_link_test import build_frame, read_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port_pos", nargs="?", default=None, help="Cong COM (vd COM12)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=115200)
    a = ap.parse_args()
    port = a.port or a.port_pos or "COM12"

    ser = serial.Serial(port, a.baud, timeout=0.2)
    ser.reset_input_buffer()
    ser.write(build_frame(0x50, b""))
    cmd, pl = read_frame(ser, 120.0)
    if cmd != 0xD0 or len(pl) != 20:
        sys.exit(f"Tra loi la: cmd={cmd:#x} len={len(pl)} (board co chay app_bench?)")
    n, c0, c1, c2, c3 = struct.unpack("<5I", pl)
    print(f"n = {n} lan doc moi phep do")
    print(f"  vong rong (khong doc bo nho)      : {c0 / n:8.1f} chu ky/lan")
    print(f"  DDR3 doc lien tiep (buoc 1 byte)  : {c1 / n:8.1f} chu ky/lan -> do tre doc ~ {(c1 - c0) / n:7.1f}")
    print(f"  DDR3 doc cach 64 byte             : {c2 / n:8.1f} chu ky/lan -> do tre doc ~ {(c2 - c0) / n:7.1f}")
    print(f"  DLM  doc cung mot dia chi         : {c3 / n:8.1f} chu ky/lan -> do tre doc ~ {(c3 - c0) / n:7.1f}")


if __name__ == "__main__":
    main()
