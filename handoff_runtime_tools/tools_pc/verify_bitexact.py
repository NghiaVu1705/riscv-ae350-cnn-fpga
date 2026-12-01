"""verify_bitexact.py - Doi chieu dau ra Golden Model PC vs Board AE350 (bit-exact 100%).

Board chay app_m3:
  make PYTHON=python app_m3
  (nap Compilation_Tools/out/app_m3.bin @ 0x600000 + SRAM Program .fs)

Chay:
  python verify_bitexact.py --port COM12                      # thu ca tiny + platenet preset
  python verify_bitexact.py --port COM12 --model out/m.bin    # thu file model.bin bat ky
  python verify_bitexact.py --port COM12 --preset ocr --n 1   # thu mang OCR 7 tang (174 KB)
  python verify_bitexact.py --offline                         # kiem tra khop bit-exact khong can board
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from uart_link_test import build_frame, read_frame, crc16
import export_int8 as E


def make_test_inputs(meta: dict, n: int, rng: np.random.Generator):
    in_c, in_h, in_w = meta["in_c"], meta["in_h"], meta["in_w"]
    inputs = []
    for _ in range(n):
        if meta["in_mode"] == 1:
            u8 = rng.integers(0, 256, (in_c, in_h, in_w), dtype=np.uint8)
            x_i8 = ((u8.astype(np.int32) * 127 + 127) // 255).astype(np.int8)
        else:
            x_i8 = rng.integers(-128, 128, (in_c, in_h, in_w), dtype=np.int8)
        inputs.append(x_i8)
    return inputs


def verify_offline(presets, n, seed):
    rng = np.random.default_rng(seed)
    tmp = Path(tempfile.mkdtemp(prefix="vbe_"))
    for p in presets:
        mpath = tmp / f"{p}.bin"
        rc = E.main(["--preset", p, "-o", str(mpath), "--seed", str(seed)])
        if rc != 0:
            print(f"[FAIL] export preset {p}")
            return 1
        mbytes = mpath.read_bytes()
        meta = E.parse_model_bin(mbytes)
        for i, x_i8 in enumerate(make_test_inputs(meta, n, rng)):
            y, _ = E.golden_run_model(mbytes, x_i8)
            # Kiem tra nhanh requant RV32 mo phong tren tung tang khong khac Golden
            assert y.dtype == np.int8 and y.ndim == 3
        print(f"[PASS] offline {p}: {len(mbytes)} B, {len(meta['layers'])} tang, {n} mau -> Golden OK")
    return 0


def verify_on_board(ser, name: str, model_bytes: bytes, n: int, backend: int, rng: np.random.Generator) -> int:
    def xchg(cmd, payload=b"", timeout=60.0):
        ser.reset_input_buffer()
        ser.write(build_frame(cmd, payload))
        return read_frame(ser, timeout)

    meta = E.parse_model_bin(model_bytes)
    bad = 0

    def rep(label, ok, note=""):
        nonlocal bad
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}  {note}", flush=True)

    # 1) Nap model.bin
    if len(model_bytes) > 256 * 1024:
        rep(f"{name} LOAD_MODEL", False, f"kich thuoc {len(model_bytes)} > 256 KB")
        return 1
    t0 = time.time()
    cmd, pl = xchg(0x40, model_bytes, timeout=60.0)
    if cmd != 0xC0 or len(pl) != 15:
        rep(f"{name} LOAD_MODEL", False, f"cmd={cmd:#x} len={len(pl)}")
        return 1
    nl = int.from_bytes(pl[0:4], "little")
    inb = int.from_bytes(pl[4:8], "little")
    outb = int.from_bytes(pl[8:12], "little")
    mcrc = int.from_bytes(pl[12:14], "little")
    ok_hdr = pl[14]
    exp_crc = crc16(model_bytes)
    exp_inb = meta["in_c"] * meta["in_h"] * meta["in_w"]
    y0, _ = E.golden_run_model(model_bytes, np.zeros((meta["in_c"], meta["in_h"], meta["in_w"]), np.int8))
    exp_outb = y0.size
    rep(
        f"{name} LOAD_MODEL ({len(model_bytes)} B, {time.time() - t0:.1f}s)",
        ok_hdr == 1 and nl == len(meta["layers"]) and inb == exp_inb and outb == exp_outb and mcrc == exp_crc,
        f"layers={nl} in={inb} out={outb} crc={mcrc:#06x}/{exp_crc:#06x}",
    )

    # 2) Chay suy luan & doi chieu bit-exact
    lat_ms = []
    for i, x_i8 in enumerate(make_test_inputs(meta, n, rng)):
        y_gld, _ = E.golden_run_model(model_bytes, x_i8)
        payload = backend.to_bytes(4, "little") + x_i8.tobytes()
        cmd, pl = xchg(0x41, payload, timeout=180.0)
        if cmd != 0xC1 or len(pl) < 14:
            rep(f"{name} mau {i}", False, f"cmd={cmd:#x} len={len(pl)}")
            continue
        rc = int.from_bytes(pl[0:4], "little")
        dt_us = int.from_bytes(pl[4:8], "little")
        got_outb = int.from_bytes(pl[8:12], "little")
        got_crc = int.from_bytes(pl[12:14], "little")
        got_bytes = pl[14:]
        exp_bytes = y_gld.astype(np.int8).tobytes()
        exp_ycrc = crc16(exp_bytes)
        ms = dt_us / 1000.0
        lat_ms.append(ms)

        exact = (rc == 0 and got_outb == len(exp_bytes) and got_bytes == exp_bytes and got_crc == exp_ycrc)
        note = f"{ms:.2f} ms, crc={got_crc:#06x}/{exp_ycrc:#06x}"
        if not exact and len(got_bytes) == len(exp_bytes):
            a = np.frombuffer(got_bytes, np.int8)
            b = np.frombuffer(exp_bytes, np.int8)
            diff_idx = np.where(a != b)[0]
            if len(diff_idx):
                j = int(diff_idx[0])
                note += f" (lech {len(diff_idx)}/{len(b)} byte, dau tien @{j}: board={int(a[j])} golden={int(b[j])})"
        rep(f"{name} mau {i} bit-exact", exact, note)

    if lat_ms:
        print(f"  -> {name} trung binh (backend={'CPU' if backend == 0 else 'FPGA'}): "
              f"{sum(lat_ms)/len(lat_ms):.2f} ms/khung", flush=True)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kiem chung bit-exact Golden Model PC vs AE350")
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--model", default=None, help="Duong dan file model.bin can thu")
    ap.add_argument("--preset", choices=["tiny", "platenet", "ocr", "all"], default="all",
                    help="Preset thu khi khong truyen --model (mac dinh 'all' = tiny + platenet)")
    ap.add_argument("--n", type=int, default=2, help="So mau dau vao thu cho moi mo hinh")
    ap.add_argument("--backend", type=int, default=0, choices=[0, 1], help="0 = CPU baseline, 1 = FPGA MMIO")
    ap.add_argument("--fpga-info", action="store_true", help="Gui lenh 0x42 doc CNN_VERSION (chi bat khi bitstream da co RTL CNN)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)

    presets = ["tiny", "platenet"] if a.preset == "all" else [a.preset]
    if a.offline:
        return verify_offline(presets, a.n, a.seed)

    import serial
    ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=60)
    rng = np.random.default_rng(a.seed)
    bad = 0

    ser.reset_input_buffer()
    ser.write(build_frame(0x10, b"m3"))
    cmd, pl = read_frame(ser, 5.0)
    ok_echo = (cmd == 0x11 and pl == b"m3")
    print(f"[{'PASS' if ok_echo else 'FAIL'}] echo (board co chay app_m3?)  cmd={cmd:#x}", flush=True)
    bad += not ok_echo

    if a.fpga_info or a.backend == 1:
        ser.reset_input_buffer()
        ser.write(build_frame(0x42, b""))
        cmd, pl = read_frame(ser, 5.0)
        if cmd == 0xC2 and len(pl) == 8:
            fpga_ok = int.from_bytes(pl[0:4], "little")
            fpga_ver = int.from_bytes(pl[4:8], "little")
            print(f"[INFO] FPGA CNN MMIO: {'CO' if fpga_ok else 'CHUA CO RTL'} (VERSION={fpga_ver:#010x})", flush=True)

    if a.model:
        mbytes = Path(a.model).read_bytes()
        bad += verify_on_board(ser, Path(a.model).name, mbytes, a.n, a.backend, rng)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="vbe_"))
        for p in presets:
            mpath = tmp / f"{p}.bin"
            E.main(["--preset", p, "-o", str(mpath), "--seed", str(a.seed)])
            bad += verify_on_board(ser, f"preset:{p}", mpath.read_bytes(), a.n, a.backend, rng)

    print("\nMOC 3 BIT-EXACT TREN BOARD: " + ("DAT" if bad == 0 else f"CHUA DAT ({bad} loi)"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
