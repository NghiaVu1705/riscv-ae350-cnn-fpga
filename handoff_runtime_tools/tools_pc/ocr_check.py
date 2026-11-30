"""ocr_check.py - thu post_ocr (giai ma CTC) tren board bang app_ocr.

Can board dang chay app_ocr (py2bin.py uart_proto.py post_ops.py app_ocr.py). Dong miniterm truoc.
Moi ca: PC sinh logits int8 [64][2][30], gui cmd 3, board tra chuoi; so voi ban tham chieu ref_ops.ocr_decode
(khop models.ctc_decode). Chay:  python ocr_check.py --port COM12 --n 20
Dat ref_ops.py va uart_link_test.py cung thu muc voi file nay.
"""
import argparse, sys, time
import numpy as np
import serial
from uart_link_test import build_frame, read_frame
import ref_ops as R

def make_case(rng, kind):
    if kind == 0:                                   # nhieu ngau nhien
        t = rng.integers(-128, 128, (64, 2, 30))
    elif kind == 1:                                 # nhieu gia tri bang nhau (kiem tra quy tac hoa: chon kenh dau)
        t = rng.integers(-3, 4, (64, 2, 30))
    elif kind == 2:                                 # chuoi co cau truc: lap ky tu, xen blank
        t = rng.integers(-40, 40, (64, 2, 30))
        seq = rng.integers(0, 31, 60)
        seq[rng.random(60) < 0.35] = 31
        for s, c in enumerate(seq):
            if s < 30: t[c, 0, s] = 120
            else: t[32 + c, 1, s - 30] = 120
    else:                                           # ky tu lap o ranh gioi hang tren/hang duoi (phai bi gop)
        t = rng.integers(-40, 40, (64, 2, 30))
        c = int(rng.integers(0, 31))
        t[c, 0, 29] = 120
        t[32 + c, 1, 0] = 120
    return t.astype(np.int8)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n", type=int, default=20, help="so ca thu")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=10)
    rng = np.random.default_rng(a.seed)
    bad = 0
    def xchg(frame, timeout=10.0):
        ser.reset_input_buffer()
        ser.write(frame)
        return read_frame(ser, timeout)
    # 1) kiem tra song: echo
    cmd, pl = xchg(build_frame(0x10, b"hi"))
    ok = cmd == 0x11 and pl == b"hi"
    print(f"[{'PASS' if ok else 'FAIL'}] echo (board co dang chay app_ocr khong?)  cmd={cmd:#x}", flush=True)
    bad += not ok
    # 2) do dai sai -> 0xEE
    cmd, pl = xchg(build_frame(3, bytes(100)))
    ok = cmd == 0xEE
    print(f"[{'PASS' if ok else 'FAIL'}] payload sai do dai -> 0xEE  cmd={cmd:#x}", flush=True)
    bad += not ok
    # 3) cac ca giai ma
    t0 = time.time()
    for i in range(a.n):
        t = make_case(rng, i % 4)
        exp = R.ocr_decode(t)
        try:
            cmd, pl = xchg(build_frame(3, t.tobytes()))     # CHW lien tuc, int8
        except Exception as e:
            print(f"[FAIL] ca {i}: {type(e).__name__}: {e}", flush=True); bad += 1; continue
        got = pl.decode("ascii", "replace")
        ok = cmd == 0x83 and got == exp
        bad += not ok
        if not ok or i < 4:
            print(f"[{'PASS' if ok else 'FAIL'}] ca {i} (loai {i % 4}): board={got!r} tham chieu={exp!r}", flush=True)
    print(f"\nTONG KET: {a.n} ca giai ma, thoi gian {time.time() - t0:.1f}s")
    print("post_ocr TREN BOARD: " + ("DAT" if bad == 0 else f"CHUA DAT ({bad} loi)"))
    return 0 if bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())