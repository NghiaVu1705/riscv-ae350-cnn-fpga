"""uart_link_test.py - kiem thu duong truyen PC <-> AE350 cho proto.py (Moc 1).
Khung: AA 55 | cmd | len(4B LE) | payload | CRC16 (lo, hi)
CRC16: CCITT-FALSE (poly 0x1021, init 0xFFFF), tinh tren cmd + len + payload.
"""
import argparse, random, sys, time
import serial

def crc16(data, crc=0xFFFF):
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc

def build_frame(cmd, payload=b""):
    body = bytes([cmd]) + len(payload).to_bytes(4, "little") + payload
    return b"\xAA\x55" + body + crc16(body).to_bytes(2, "little")

def read_exact(ser, n, deadline):
    buf = b""
    while len(buf) < n:
        if time.time() > deadline:
            raise TimeoutError(f"het gio: nhan {len(buf)}/{n} byte")
        buf += ser.read(n - len(buf))
    return buf

def read_frame(ser, timeout):
    deadline = time.time() + timeout
    state = 0
    while True:
        b = read_exact(ser, 1, deadline)[0]
        if state == 0:
            state = 1 if b == 0xAA else 0
        elif b == 0x55:
            break
        elif b != 0xAA:
            state = 0
    head = read_exact(ser, 5, deadline)
    cmd, ln = head[0], int.from_bytes(head[1:5], "little")
    if ln > (1 << 20):
        raise ValueError(f"len vo ly: {ln}")
    payload = read_exact(ser, ln, deadline)
    rx = int.from_bytes(read_exact(ser, 2, deadline), "little")
    if crc16(head + payload) != rx:
        raise ValueError("CRC khung tra ve sai")
    return cmd, payload

def exchange(ser, frame, timeout=5.0):
    ser.reset_input_buffer()
    ser.write(frame)
    return read_frame(ser, timeout)

results = []

def run(name, fn):
    t0 = time.time()
    try:
        ok, note = fn()
    except Exception as e:
        ok, note = False, f"{type(e).__name__}: {e}"
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {note}  ({time.time()-t0:.2f}s)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--rounds", type=int, default=3, help="so lan gui anh 320x240")
    ap.add_argument("--mcycle-mhz", type=float, default=800.0,
                    help="gia dinh tan so mcycle de doi chu ky ra ms (chua do)")
    a = ap.parse_args()
    print("dang mo cong", a.port, flush=True)
    ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=60)
    print("da mo cong, bat dau test", flush=True)
    rng = random.Random(1234)

    def t_echo():
        p = b"hello AE350"
        cmd, pl = exchange(ser, build_frame(0x10, p))
        return (cmd == 0x11 and pl == p), f"cmd={cmd:#x} payload_khop={pl == p}"
    run("echo 11 byte (cmd 0x10 -> 0x11)", t_echo)

    def t_empty():
        cmd, pl = exchange(ser, build_frame(0x20))
        return (cmd == 0x21 and pl == b""), f"cmd={cmd:#x} len={len(pl)}"
    run("echo payload rong (0x20 -> 0x21)", t_empty)

    def t_garbage():
        ser.reset_input_buffer()
        ser.write(b"\x00\xAA\xAA\x13" + build_frame(0x30, b"xyz"))
        cmd, pl = read_frame(ser, 5.0)
        return (cmd == 0x31 and pl == b"xyz"), f"cmd={cmd:#x} (tu dong bo lai sau rac)"
    run("dong bo lai sau byte rac", t_garbage)

    def t_badcrc():
        f = bytearray(build_frame(0x40, b"abc"))
        f[-1] ^= 0xFF
        cmd, pl = exchange(ser, bytes(f))
        return (cmd == 0xEE and pl == b""), f"cmd={cmd:#x} (ky vong 0xEE)"
    run("sai CRC -> board tra 0xEE", t_badcrc)

    def crc_test(n):
        data = bytes(rng.getrandbits(8) for _ in range(n))
        cmd, pl = exchange(ser, build_frame(0x01, data), timeout=20 + n / 5000)
        if cmd != 0x81 or len(pl) != 6:
            return False, f"tra loi la cmd={cmd:#x} len={len(pl)}"
        board = int.from_bytes(pl[:2], "little")
        cyc = int.from_bytes(pl[2:6], "little")
        pc = crc16(data)
        ms = cyc / (a.mcycle_mhz * 1e3)
        return board == pc, (f"CRC board={board:#06x} PC={pc:#06x}, "
                             f"{cyc} chu ky (~{ms:.2f} ms neu {a.mcycle_mhz:.0f} MHz)")

    run("CRC tren DDR3, 1000 byte", lambda: crc_test(1000))
    for i in range(a.rounds):
        run(f"anh 320x240 (76800 B), lan {i+1}/{a.rounds}", lambda: crc_test(76800))

    print(f"\nTONG KET: {sum(results)}/{len(results)} PASS", flush=True)
    sys.exit(0 if all(results) else 1)

if __name__ == "__main__":
    main()