"""check_progress.py - kiem chung tien do du an AE350 bang bang chung that.

Chay:  python check_progress.py --root C:\\Users\\Admin\\riscv-ae350-cnn-fpga --port COM12
Moi muc in PASS / FAIL / SKIP kem ly do. Khong sua gi trong repo (chi ghi vao thu muc out_check).
"""
import argparse, hashlib, subprocess, sys, time
from pathlib import Path

results = []

def rec(name, status, note=""):
    results.append((name, status, note))
    print(f"[{status:4}] {name}  {note}")

def check_files(root):
    wanted = ["Compilation_Tools/py2bin.py",
              "Data/Models/platenet_t.pt",
              "Data/Aug/plate/test_cam",
              "ae350_customized_demo/ae350_customized_demo.gprj",
              "ae350_customized_demo/src/ae350_customized_demo.cst"]
    for w in wanted:
        rec(f"ton tai: {w}", "PASS" if (root / w).exists() else "FAIL")
    h = list(root.rglob("handoff_runtime_tools"))
    rec("co handoff_runtime_tools/", "PASS" if h else "FAIL")
    for d in ["docs/MEMORY_MAP.md", "docs/MODEL_FORMAT.md", "docs/FPGA_MMIO_SPEC.md",
              "firmware_py/uart_proto.py", "firmware_py/img_ops.py", "firmware_py/post_ops.py",
              "firmware_py/cnn_runtime.py", "tools_pc/export_int8.py",
              "tools_pc/verify_bitexact.py", "tools_pc/hil_uart_demo.py"]:
        ok = h and (h[0] / d).exists()
        rec(f"handoff: {d}", "PASS" if ok else "FAIL")

def check_pll(root):
    cst = root / "ae350_customized_demo/src/ae350_customized_demo.cst"
    if not cst.exists():
        return rec("cst giu PLL_R[0]", "SKIP", "khong thay file .cst")
    txt = cst.read_text(errors="ignore")
    ok = 'INS_LOC "u_Gowin_PLL_AE350/PLL_inst" PLL_R[0]' in txt
    rec("cst giu PLL_R[0]", "PASS" if ok else "FAIL")
    for pin in ("UART2_TXD", "UART2_RXD"):
        rec(f"cst co {pin}", "PASS" if pin in txt else "FAIL")

def compile_all(root):
    tools = root / "Compilation_Tools"
    py2bin = tools / "py2bin.py"
    if not py2bin.exists():
        return rec("bien dich", "SKIP", "khong co py2bin.py")
    import tempfile
    out = Path(tempfile.mkdtemp(prefix="check_"))
    # kich thuoc da biet tu cac lan bien dich truoc (None = chua biet)
    known = {"led_blink": 666, "uart_test": 450, "proto": 2162, "mul_test": 638,
             "t_call": 870, "test_read": 218, "app_log": 3214, "app_link": 3202, "app_ocr": 3494,
             "app_m2": 9790, "app_m3": 7722, "app_bench": 3358, "main_lpr": 14374}
    srcs = sorted(p for p in list(tools.glob("*.py")) + list((tools / "bringup").glob("*.py"))
                  if p.name not in ("py2bin.py", "check_progress.py"))
    srcs += sorted((root).rglob("firmware_py/*.py"))
    for s in srcs:
        o = out / (s.stem + ".bin")
        files = [str(s)]
        if s.parent.name == "firmware_py":
            lib = s.parent / "uart_proto.py"
            if (s.name.startswith("app_") or s.name == "main_lpr.py") and lib.exists():
                extra = {
                    "app_ocr": ["post_ops.py"],
                    "app_m2": ["img_ops.py", "post_ops.py", "det_ops.py"],
                    "app_m3": ["cnn_runtime.py"],
                    "main_lpr": ["img_ops.py", "post_ops.py", "det_ops.py", "cnn_runtime.py"],
                }.get(s.stem, [])      # thu vien phu cua tung app
                files = [str(lib)] + [str(s.parent / e) for e in extra] + [str(s)]
            elif not (s.name.startswith("app_") or s.name == "main_lpr.py"):
                rec(f"bien dich {s.name}", "SKIP", "thu vien, bien dich cung app_*.py")
                continue
        r = subprocess.run([sys.executable, str(py2bin)] + files + ["-o", str(o)],
                           capture_output=True, text=True, cwd=tools)
        if r.returncode == 0 and o.exists():
            b = o.read_bytes()
            note = f"{len(b)} byte, sha256={hashlib.sha256(b).hexdigest()[:8]}"
            exp = known.get(s.stem)
            if exp is not None and exp != len(b):
                note += f"  (LECH: ky vong {exp})"
            rec(f"bien dich {s.name}" + (" (+uart_proto)" if len(files) > 1 else ""), "PASS", note)
        else:
            rec(f"bien dich {s.name}", "FAIL", (r.stderr or r.stdout).strip()[-120:])

def check_uart(port, baud):
    try:
        import serial
    except ImportError:
        return rec("UART tren board", "SKIP", "chua pip install pyserial")
    try:
        with serial.Serial(port, baud, timeout=0.5) as s:
            s.reset_input_buffer()
            end, buf = time.time() + 5, b""
            while time.time() < end:
                buf += s.read(256)
    except Exception as e:
        hint = ("cong khong ton tai: kiem tra cap USB/nguon board, chay list_ports de xem so cong moi"
                if isinstance(e, FileNotFoundError) or "FileNotFound" in str(e)
                else "cong dang bi giu: dong miniterm/PuTTY/Arduino IDE")
        return rec("UART tren board", "FAIL", f"{port}: {hint}")
    if not buf:
        return rec("UART tren board", "FAIL", "5 giay khong nhan byte nao (chua nap/chua SRAM Program?)")
    clean = sum(1 for c in buf if c in b"A\r\n")
    ratio = clean / len(buf)
    rec("UART tren board", "PASS" if ratio > 0.95 else "FAIL",
        f"nhan {len(buf)} byte, {ratio:.0%} la 'A'/xuong dong @ {baud}")

def check_bitstream(root):
    import datetime
    pnr = root / "ae350_customized_demo/impl/pnr"
    fs = pnr / "ae350_customized_demo.fs"
    cst = root / "ae350_customized_demo/src/ae350_customized_demo.cst"
    if not fs.exists():
        return rec("bitstream .fs", "FAIL", "chua co file .fs")
    t = lambda p: datetime.datetime.fromtimestamp(p.stat().st_mtime)
    note = f"{fs.stat().st_size} byte, build luc {t(fs):%Y-%m-%d %H:%M}"
    if cst.exists():
        newer = fs.stat().st_mtime >= cst.stat().st_mtime
        note += f"; .cst sua luc {t(cst):%Y-%m-%d %H:%M} -> " + \
                ("bitstream moi hon .cst" if newer else "bitstream CU hon .cst, can build lai")
    rec("bitstream .fs", "PASS", note)

def check_uart_clk(root):
    f = root / "Compilation_Tools/bringup/uart_test.py"
    if not f.exists():
        return rec("uart_test.py CLK", "SKIP", "khong co file")
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("CLK"):
            val = line.split("=")[1].split("#")[0].strip()
            ok = val == "50000000"
            return rec("uart_test.py CLK", "PASS" if ok else "FAIL",
                       f"CLK = {val}" + ("" if ok else "  (nen la 50000000, do duoc tu baud 57600)"))
    rec("uart_test.py CLK", "FAIL", "khong thay dong CLK")

def check_model(root):
    pt = root / "Data/Models/platenet_t.pt"
    if not pt.exists():
        return rec("doc platenet_t.pt", "SKIP", "khong co file")
    try:
        import torch
    except ImportError:
        return rec("doc platenet_t.pt", "SKIP", "chua cai torch")
    try:
        obj = torch.load(pt, map_location="cpu", weights_only=False)
        sd = obj.state_dict() if hasattr(obj, "state_dict") else obj
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        convs = [k for k, v in sd.items() if hasattr(v, "ndim") and v.ndim == 4]
        n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
        rec("doc platenet_t.pt", "PASS", f"{len(convs)} lop conv, {n} tham so (~{n/1024:.0f} KB neu int8)")
    except Exception as e:
        rec("doc platenet_t.pt", "FAIL", str(e)[:120])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\Users\Admin\riscv-ae350-cnn-fpga")
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--skip-uart", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    check_files(root); check_pll(root); check_bitstream(root)
    check_uart_clk(root); compile_all(root); check_model(root)
    if not a.skip_uart:
        check_uart(a.port, a.baud)
    print("\n=== TONG KET ===")
    for st in ("PASS", "FAIL", "SKIP"):
        print(st, sum(1 for r in results if r[1] == st))
    print("FAIL can xu ly:")
    for n, s, note in results:
        if s == "FAIL":
            print(" -", n, note)

if __name__ == "__main__":
    main()