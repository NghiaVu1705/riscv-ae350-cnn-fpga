"""measure_mcycle.py - do tan so thuc cua bo dem mcycle (= xung nhip CPU AE350).

Can board dang chay proto.py ban moi (co cmd 2). Dong miniterm truoc khi chay.
Cach do: hoi mcycle (64 bit) nhieu lan cach nhau --gap giay, lay thoi gian PC o giua
luc gui va luc nhan, tinh chu ky / giay. Do tre UART (~1 ms) lech khoang 0,05% voi gap = 2 s.

Chay:  python measure_mcycle.py --port COM12
"""
import argparse, statistics, time
import serial
from uart_link_test import build_frame, read_frame

def sample(ser):
    ser.reset_input_buffer()
    t0 = time.perf_counter()
    ser.write(build_frame(2))
    cmd, pl = read_frame(ser, 3.0)
    t1 = time.perf_counter()
    if cmd != 0x82 or len(pl) != 8:
        raise SystemExit(f"Board tra cmd={cmd:#x}, len={len(pl)}: can nap proto.py ban moi (co cmd 2)")
    return int.from_bytes(pl, "little"), (t0 + t1) / 2

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--gap", type=float, default=2.0, help="giay giua hai lan hoi")
    ap.add_argument("--n", type=int, default=5, help="so lan hoi (n-1 khoang do)")
    a = ap.parse_args(argv)
    ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=5)
    pts = []
    for i in range(a.n):
        if i: time.sleep(a.gap)
        pts.append(sample(ser))
    fs = []
    for (c0, t0), (c1, t1) in zip(pts, pts[1:]):
        f = (c1 - c0) / (t1 - t0)
        fs.append(f)
        print(f"khoang {len(fs)}: {c1 - c0} chu ky / {t1 - t0:.4f} s = {f / 1e6:.3f} MHz", flush=True)
    med = statistics.median(fs)
    spread = (max(fs) - min(fs)) / med * 100
    print(f"\nTan so mcycle trung vi: {med / 1e6:.3f} MHz  (chenh lech giua cac lan: {spread:.2f}%)")
    print(f"Goi y dat trong firmware:  CPU_HZ = {round(med / 1e6) * 1000000}")
    if spread > 1:
        print("CANH BAO: chenh lech > 1%, do lai (dong cac chuong trinh khac dung cong COM).")

if __name__ == "__main__":
    main()