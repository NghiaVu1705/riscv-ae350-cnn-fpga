"""log_check.py - nghiem thu Moc 1 (log + ticks qua UART2) phia PC.

Can board dang chay app_log (uart_proto.py + app_log.py). Dong miniterm truoc khi chay.
Doc --lines dong log (moi giay mot dong), kiem tra:
  - khong mat dong (n tang dung 1), khong ky tu rac
  - hex lon hon ms 0..10 ms (hai lan doc ticks_ms cach nhau luc in), dt_us 998.000..1.002.000
    (delay_ms(1000) chi chinh xac trong +-1 ms vi ticks_ms lam tron theo ms)
  - chenh ms giua 2 dong khop dong ho PC (sai so <= --tol ms)

Chay:  python log_check.py --port COM12 --lines 20
"""
import argparse, re, sys, time
import serial

PAT = re.compile(r"^n=(\d+) ms=(\d+) dt_us=(\d+) hex=0x([0-9A-F]{8})$")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--lines", type=int, default=20)
    ap.add_argument("--tol", type=float, default=15.0, help="sai so cho phep (ms) giua dong ho board va PC")
    a = ap.parse_args()
    ser = serial.Serial(a.port, a.baud, timeout=0.5)
    ser.reset_input_buffer()
    print(f"doc {a.lines} dong log tu {a.port} (khoang {a.lines + 3} giay)...", flush=True)
    rows, junk = [], 0
    deadline = time.time() + a.lines + 10
    ser.readline()                      # bo dong dang do (neu co)
    while len(rows) < a.lines and time.time() < deadline:
        raw = ser.readline()
        t = time.perf_counter()
        if not raw:
            continue
        line = raw.decode("ascii", errors="replace").strip()
        m = PAT.match(line)
        if m:
            rows.append((t, int(m[1]), int(m[2]), int(m[3]), m[4]))
            print("  " + line, flush=True)
        elif line:
            junk += 1
            print("  ?? dong la:", repr(line))
    ok = True
    def chk(name, cond, note=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {note}")
    chk("nhan du so dong", len(rows) == a.lines, f"({len(rows)}/{a.lines})")
    chk("khong co dong rac/hong", junk == 0, f"({junk} dong la)")
    if len(rows) >= 2:
        chk("khong mat dong (n lien tuc)", all(b[1] == a_[1] + 1 for a_, b in zip(rows, rows[1:])))
        chk("hex la ticks_ms doc sau ms (0..10 ms)", all(0 <= int(r[4], 16) - r[2] <= 10 for r in rows))
        bad = [r[3] for r in rows if not 998_000 <= r[3] <= 1_002_000]
        chk("dt_us quanh 1.000.000", not bad, f"(min {min(r[3] for r in rows)}, max {max(r[3] for r in rows)})")
        errs = [abs((b[2] - a_[2]) - (b[0] - a_[0]) * 1000) for a_, b in zip(rows, rows[1:])]
        chk(f"ms board khop dong ho PC (<= {a.tol} ms)", max(errs) <= a.tol,
            f"(lech lon nhat {max(errs):.1f} ms, trung binh {sum(errs)/len(errs):.1f} ms)")
        span_b = rows[-1][2] - rows[0][2]; span_p = (rows[-1][0] - rows[0][0]) * 1000
        print(f"tong: board {span_b} ms, PC {span_p:.0f} ms, ti le {span_b / span_p:.5f}")
    print("\nMOC 1 (log + ticks): " + ("DAT" if ok else "CHUA DAT"))
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()