"""m2_check.py - nghiem thu Moc 2 (tien xu ly anh + hau xu ly) PC <-> AE350.

Board chay app_m2:  python py2bin.py uart_proto.py img_ops.py post_ops.py det_ops.py app_m2.py -o out\\app_m2.bin
Chay:   python m2_check.py --port COM12 [--images thu_muc_anh] [--n 5]
        python m2_check.py --offline            (khong can board: do lech so nguyen vs cv2 / vs cong thuc float)
Dat ref_ops.py, ocr_check.py, uart_link_test.py cung thu muc voi file nay.
"""
import argparse, sys, time
import numpy as np
from uart_link_test import build_frame, read_frame
from ocr_check import make_case
import ref_ops as R

try:
    import cv2
except ImportError:
    cv2 = None

# ---------------------------------------------------------------- du lieu thu ----
def load_frames(folder, n, rng):
    frames = []
    if folder and cv2 is not None:
        import glob, os
        for p in sorted(glob.glob(os.path.join(folder, "*.*")))[: n * 3]:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                frames.append(cv2.resize(g, (R.FRAME_W, R.FRAME_H), interpolation=cv2.INTER_AREA))
            if len(frames) == n:
                break
    while len(frames) < n:                          # anh tong hop: nen min + vien + "bien so" co soc
        base = rng.integers(0, 256, (60, 80)).astype(np.float32)
        img = np.kron(base, np.ones((4, 4), np.float32))
        yy, xx = np.mgrid[0:R.FRAME_H, 0:R.FRAME_W]
        img = 0.55 * img + 0.45 * (xx * 255 / R.FRAME_W)
        x0, y0 = int(rng.integers(20, 120)), int(rng.integers(20, 120))
        img[y0:y0 + 50, x0:x0 + 150] = 230
        img[y0 + 8:y0 + 42:6, x0 + 10:x0 + 140] = 30
        img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255)
        frames.append(img.astype(np.uint8))
    return frames

def boxes_for(rng):
    return [(100, 80, 300, 150, 5),        # rong 200 > 160 -> AREA
            (40, 60, 150, 110, 3),         # rong 110 <= 160 -> bilinear
            (0, 0, 120, 50, 5),            # sat goc tren trai: kiem tra kep bien
            (250, 200, 330, 250, 4),       # tran ra ngoai khung
            (150, 100, 150, 120, 5)]       # box hong (x1 == x0): board bao ok = 0

def det_case(rng):
    """1..3 'vat' (cum o ke nhau co w/h gan giong nhau -> box chong len nhau nhieu) + vai o nhieu roi rac."""
    t = rng.integers(-90, -6, (5, 8, 10))
    t[1:] = rng.integers(-25, 25, (4, 8, 10))
    for _ in range(int(rng.integers(1, 4))):
        gy, gx = int(rng.integers(0, 7)), int(rng.integers(0, 9))
        bw, bh = int(rng.integers(5, 45)), int(rng.integers(-10, 30))
        for dy in (0, 1):
            for dx in (0, 1):
                if rng.random() < 0.85:
                    t[0, gy + dy, gx + dx] = rng.integers(1, 110)
                    t[3, gy + dy, gx + dx] = bw + rng.integers(-5, 6)
                    t[4, gy + dy, gx + dx] = bh + rng.integers(-5, 6)
    for _ in range(int(rng.integers(0, 3))):
        t[0, int(rng.integers(0, 8)), int(rng.integers(0, 10))] = rng.integers(1, 60)
    return t.astype(np.int8)

# ------------------------------------------------------------------- offline ----
def offline(rng):
    print("== Do lech so nguyen (firmware) vs cong thuc goc, khong can board ==")
    frames = load_frames(None, 3, rng)
    for fi, f in enumerate(frames):
        a = R.resize_area(f, 160, 128, 2).astype(int)
        if cv2 is not None:
            b = cv2.resize(f, (160, 128), interpolation=cv2.INTER_AREA).astype(int)
            d = np.abs(a - b)
            print(f"  khung {fi}: 320x240->160x128 AREA nguyen vs cv2.INTER_AREA: max|d|={d.max()}, khac o {100 * (d > 0).mean():.2f}% diem")
        q = R.det_input(f, 1).astype(float) / 127.0
        ref = f.astype(float) / 255.0
        small = R.resize_area(f, 160, 128, 2).astype(float) / 255.0
        print(f"  khung {fi}: dau vao U7 so voi x/255: sai so lon nhat {np.abs(q - small).max():.4f} (1 buoc luong tu = {1/127:.4f})")
    if cv2 is not None:
        for (sw, sh) in ((200, 70), (110, 50), (90, 30)):
            g = cv2.GaussianBlur(rng.integers(0, 256, (sh, sw)).astype(np.uint8), (0, 0), 1.2)
            if sw > 160:
                a, b = R.resize_area(g, 160, 48, 2), cv2.resize(g, (160, 48), interpolation=cv2.INTER_AREA)
                nm = "AREA"
            else:
                a, b = R.resize_bilinear(g, 160, 48, 2), cv2.resize(g, (160, 48), interpolation=cv2.INTER_LINEAR)
                nm = "LINEAR"
            d = np.abs(a.astype(int) - b.astype(int))
            print(f"  crop {sw}x{sh}->160x48 {nm}: max|d|={d.max()}, khac o {100 * (d > 0).mean():.2f}% diem")
    worst = 0.0
    for _ in range(200):
        t = det_case(rng)
        lut = R.make_det_lut()
        ints = R.post_det(lut, t)
        flt = R.det_float(R.DET_SCALES_DEFAULT, t)
        if len(ints) != len(flt[:4]):
            continue
        for bi, bf in zip(ints, flt):
            worst = max(worst, max(abs(bi[k] / 32.0 - bf[k - 1]) for k in range(1, 5)))
    print(f"  post_det: lech lon nhat giua LUT nguyen va cong thuc float: {worst:.3f} px (khung 160x128)")
    words = rng.integers(0, 65536, (R.FRAME_H, R.FRAME_W), dtype=np.uint16)
    g_int = R.rgb565_to_gray(words).astype(int)
    r5, g6, b5 = (words >> 11) & 31, (words >> 5) & 63, words & 31
    r8 = ((r5 << 3) | (r5 >> 2)).astype(float)
    g8 = ((g6 << 2) | (g6 >> 4)).astype(float)
    b8 = ((b5 << 3) | (b5 >> 2)).astype(float)
    g_flt = np.round(0.299 * r8 + 0.587 * g8 + 0.114 * b8)
    print(f"  rgb565_to_gray: lech toi da so voi 0.299R+0.587G+0.114B: {int(np.abs(g_int - g_flt).max())} LSB")

# --------------------------------------------------------------------- board ----
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--images", default=None, help="thu muc anh that (can opencv); mac dinh dung anh tong hop")
    ap.add_argument("--n", type=int, default=5, help="so khung thu PREP (mac dinh 5 theo README)")
    ap.add_argument("--mode", type=int, default=1, help="che do dau vao PlateNet-T: 1 = U7 (x/255), 0 = zero-centered")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    if a.offline:
        offline(rng)
        return 0
    import serial
    ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=60)
    bad = 0

    def xchg(cmd, payload, timeout=30.0):
        ser.reset_input_buffer()
        ser.write(build_frame(cmd, payload))
        return read_frame(ser, timeout)

    def report(name, ok, note=""):
        nonlocal bad
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {note}", flush=True)

    cmd, pl = xchg(0x10, b"hi")
    report("echo (board co chay app_m2?)", cmd == 0x11 and pl == b"hi", f"cmd={cmd:#x}")

    # ---- PREP: resize khung -> DET_IN, crop -> OCR_IN ----
    for fi, frame in enumerate(load_frames(a.images, a.n, rng)):
        for bi, (x0, y0, x1, y1, pad) in enumerate(boxes_for(rng)):
            payload = frame.tobytes() + np.array([x0, y0, x1, y1, pad, a.mode], "<u2").tobytes()
            t0 = time.time()
            cmd, pl = xchg(0x30, payload)
            if cmd != 0xB0 or len(pl) != 13:
                report(f"PREP khung {fi} box {bi}", False, f"tra loi cmd={cmd:#x} len={len(pl)}")
                continue
            crc_det, crc_ocr = int.from_bytes(pl[0:2], "little"), int.from_bytes(pl[2:4], "little")
            cyc_det, cyc_crop, ok = int.from_bytes(pl[4:8], "little"), int.from_bytes(pl[8:12], "little"), pl[12]
            ref_det = R.crc16(R.det_input(frame, a.mode).tobytes())
            ref_o = R.crop_ocr(frame, x0, y0, x1, y1, pad)
            good = crc_det == ref_det
            note = f"DET crc {crc_det:#06x}/{ref_det:#06x}, {cyc_det / 800e3:.1f} ms"
            if ref_o is None:
                good = good and ok == 0
                note += ", box hong -> board bao ok=0" if ok == 0 else ", BOARD KHONG BAO LOI"
            else:
                ref_ocr = R.crc16(ref_o.tobytes())
                good = good and ok == 1 and crc_ocr == ref_ocr
                note += f"; OCR crc {crc_ocr:#06x}/{ref_ocr:#06x}, {cyc_crop / 800e3:.1f} ms"
            report(f"PREP khung {fi} box {bi} {(x0, y0, x1, y1, pad)}", good, note)

    # ---- POST_OCR ----
    for i in range(8):
        t = make_case(rng, i % 4)
        cmd, pl = xchg(0x31, t.tobytes())
        got, exp = pl[4:].decode("ascii", "replace"), R.ocr_decode(t)
        report(f"POST_OCR ca {i}", cmd == 0xB1 and got == exp, f"{got!r}" if got == exp else f"board={got!r} tham chieu={exp!r}")

    # ---- POST_DET ----
    lut = R.make_det_lut()
    for i in range(10):
        t = det_case(rng)
        cmd, pl = xchg(0x32, lut.astype("<u2").tobytes() + t.tobytes())
        if cmd != 0xB2:
            report(f"POST_DET ca {i}", False, f"cmd={cmd:#x}")
            continue
        k = int.from_bytes(pl[4:6], "little")
        exp = R.post_det(lut, t)
        got, gotf = [], []
        for j in range(k):
            s16 = np.frombuffer(pl[6 + 10 * j: 16 + 10 * j], "<i2")
            got.append((int(s16[0]) & 0xFFFF,) + tuple(int(v) for v in s16[1:]))
            gotf.append(tuple(int(v) for v in np.frombuffer(pl[6 + 10 * k + 8 * j: 14 + 10 * k + 8 * j], "<u2")))
        expf = [R.box_to_frame(b) for b in exp]
        report(f"POST_DET ca {i}", got == exp and gotf == expf, f"{k} box" + ("" if got == exp and gotf == expf else f"  board={got} tham chieu={exp}"))

    # ---- RGB565 -> GRAY ----
    rgb_cases = [
        ("bien 16x16", np.array([[0x0000, 0xFFFF, 0xF800, 0x07E0, 0x001F] + list(rng.integers(0, 65536, 251))], dtype=np.uint16).reshape(16, 16)),
        ("khung 320x240", rng.integers(0, 65536, (R.FRAME_H, R.FRAME_W), dtype=np.uint16)),
    ]
    for name, words in rgb_cases:
        h, w = words.shape
        payload = words.astype("<u2").tobytes() + np.array([w, h], "<u2").tobytes()
        cmd, pl = xchg(0x33, payload, timeout=45.0)
        if cmd != 0xB3 or len(pl) != 6:
            report(f"RGB565 {name}", False, f"cmd={cmd:#x} len={len(pl)}")
            continue
        cyc = int.from_bytes(pl[0:4], "little")
        crc_got = int.from_bytes(pl[4:6], "little")
        crc_ref = R.crc16(R.rgb565_to_gray(words).tobytes())
        report(f"RGB565 {name}", crc_got == crc_ref, f"GRAY crc {crc_got:#06x}/{crc_ref:#06x}, {cyc / 800e3:.1f} ms")

    print(f"\nMOC 2 (img_ops + post_det + post_ocr) TREN BOARD: " + ("DAT" if bad == 0 else f"CHUA DAT ({bad} loi)"))
    return 0 if bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())