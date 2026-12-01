"""hil_uart_demo.py - Kiem thu Hardware-in-the-Loop (HIL) end-to-end PC <-> Board AE350 (Moc 4).

Luong:
  1. Doc >= 20 anh tu Data/Aug/plate/test_cam/ (hoac --images <thu_muc>, hoac tu sinh anh tong hop 320x240).
  2. Nap model_det.bin + model_ocr.bin + LUT post_det xuong AE350 (neu khong truyen --det-model/--ocr-model se dung --preset).
  3. Gui tung khung 320x240 qua UART2 (0x53 RUN_LPR) -> nhan box, chuoi bien so va thoi gian chi tiet
     (t_pre, t_det, t_ocr, t_post, t_total ms).
  4. Doi chieu bit-exact tung box & chuoi voi mo phong Golden Model tren PC, ve overlay PNG va luu CSV/JSON.

Chay:
  python hil_uart_demo.py --port COM12
  python hil_uart_demo.py --port COM12 --images ../../Data/Aug/plate/test_cam --n 20
  python hil_uart_demo.py --offline --n 20
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uart_link_test import build_frame, read_frame, crc16
import ref_ops as R
import export_int8 as E


# ------------------------------------------------------------------ Nap anh / tao anh thu ----
def _make_synth_frames(n: int, rng: np.random.Generator):
    """Tao n khung 320x240 gia lap bien so 1 dong va 2 dong (dung khi chua co thu muc anh that)."""
    frames = []
    font_s = ImageFont.load_default()
    sample_plates = [
        ("51F", "889.12"), ("30A12345", None), ("29B", "456.78"), ("61A67890", None),
        ("43C", "112.34"), ("59A", "853.68"), ("79D99881", None), ("92A", "305.44"),
    ]
    for idx in range(n):
        bg = rng.integers(35, 110, (60, 80), dtype=np.uint8)
        bg = np.kron(bg, np.ones((4, 4), dtype=np.uint8))
        xx = np.tile(np.linspace(0, 40, R.FRAME_W, dtype=np.int16), (R.FRAME_H, 1))
        arr = np.clip(bg.astype(np.int16) + xx - 20, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="L")
        draw = ImageDraw.Draw(im)

        # Dat 1..2 khung "bien so" trang chu den
        n_plates = 2 if (idx % 3 == 0) else 1
        for p_i in range(n_plates):
            t1, t2 = sample_plates[(idx + p_i) % len(sample_plates)]
            pw = int(rng.integers(75, 115))
            ph = int(rng.integers(42, 62)) if t2 else int(rng.integers(24, 34))
            x0 = int(rng.integers(15 + p_i * 130, max(20 + p_i * 130, R.FRAME_W - pw - 15)))
            y0 = int(rng.integers(25, R.FRAME_H - ph - 25))
            draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=225, outline=40, width=2)
            if t2:
                draw.text((x0 + 8, y0 + 6), t1, fill=20, font=font_s)
                draw.text((x0 + 8, y0 + ph // 2 + 2), t2, fill=20, font=font_s)
            else:
                draw.text((x0 + 8, y0 + ph // 3), t1, fill=20, font=font_s)

        noisy = np.clip(np.asarray(im, dtype=np.int16) + rng.normal(0, 4, (R.FRAME_H, R.FRAME_W)), 0, 255).astype(np.uint8)
        frames.append((f"synth_{idx:03d}.png", noisy))
    return frames


def load_test_frames(images_dir: str | None, n: int, rng: np.random.Generator):
    default_dir = Path(__file__).resolve().parents[2] / "Data" / "Aug" / "plate" / "test_cam"
    folder = Path(images_dir) if images_dir else (default_dir if default_dir.exists() else None)
    out = []
    if folder is not None and folder.exists():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts)
        for f in files[:n]:
            g = np.asarray(Image.open(f).convert("L"), dtype=np.uint8)
            if g.shape != (R.FRAME_H, R.FRAME_W):
                g = R.resize_area(g, R.FRAME_W, R.FRAME_H, 2)
            out.append((f.name, g))
    if len(out) < n:
        if folder is not None and images_dir:
            print(f"[CANH BAO] Thu muc {folder} chi co {len(out)} anh (< {n}), bo sung anh tong hop cho du {n} khung.")
        out.extend(_make_synth_frames(n - len(out), rng))
    return out[:n]


# ------------------------------------------------------------------ Mo phong Golden PC ----
def pc_golden_lpr(frame_u8: np.ndarray, det_bytes: bytes, det_meta: dict, ocr_bytes: bytes,
                  lut: np.ndarray, kmax: int, pad: int):
    det_hdr = E.parse_model_bin(det_bytes)
    det_in_u8 = R.det_input(frame_u8, det_hdr["in_mode"])
    det_in_i8 = det_in_u8.view(np.int8)[None, :, :]
    det_logits, _ = E.golden_run_model(det_bytes, det_in_i8)
    boxes_q5 = R.post_det(lut, det_logits, kmax=kmax)

    results = []
    for b in boxes_q5:
        score = int(b[0])
        fx0, fy0, fx1, fy1 = R.box_to_frame(b)
        roi = R.crop_ocr(frame_u8, fx0, fy0, fx1, fy1, pad)
        if roi is None:
            txt = ""
        else:
            ocr_logits, _ = E.golden_run_model(ocr_bytes, roi.view(np.int8)[None, :, :])
            txt = R.ocr_decode(ocr_logits)
        results.append({"score": score, "box": (fx0, fy0, fx1, fy1), "text": txt})
    return results


# ------------------------------------------------------------------ Ve overlay ----
def save_overlay(path: Path, frame_u8: np.ndarray, preds: list, title: str):
    rgb = Image.fromarray(frame_u8, mode="L").convert("RGB")
    draw = ImageDraw.Draw(rgb)
    font = ImageFont.load_default()
    for p in preds:
        x0, y0, x1, y1 = p["box"]
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 80), width=2)
        label = f"{p['text'] or '-'} ({p['score']/65535:.2f})"
        ty = max(0, y0 - 12)
        draw.rectangle([x0, ty, min(R.FRAME_W - 1, x0 + len(label) * 6 + 6), ty + 12], fill=(0, 140, 40))
        draw.text((x0 + 3, ty + 1), label, fill=(255, 255, 255), font=font)
    draw.text((4, 2), title, fill=(255, 220, 0), font=font)
    rgb.save(path)


def decode_d3(pl: bytes):
    rc, t_pre, t_det, t_ocr, t_post, t_tot = [int.from_bytes(pl[4 * i:4 * (i + 1)], "little") for i in range(6)]
    k = int.from_bytes(pl[24:26], "little")
    pos = 26
    preds = []
    for _ in range(k):
        score = int.from_bytes(pl[pos:pos + 2], "little")
        fx0 = int.from_bytes(pl[pos + 2:pos + 4], "little")
        fy0 = int.from_bytes(pl[pos + 4:pos + 6], "little")
        fx1 = int.from_bytes(pl[pos + 6:pos + 8], "little")
        fy1 = int.from_bytes(pl[pos + 8:pos + 10], "little")
        slen = pl[pos + 10]
        pos += 11
        txt = pl[pos:pos + slen].decode("ascii", "replace")
        pos += slen
        preds.append({"score": score, "box": (fx0, fy0, fx1, fy1), "text": txt})
    return {
        "rc": rc,
        "t_pre_ms": t_pre / 1000.0,
        "t_det_ms": t_det / 1000.0,
        "t_ocr_ms": t_ocr / 1000.0,
        "t_post_ms": t_post / 1000.0,
        "t_total_ms": t_tot / 1000.0,
        "preds": preds,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="HIL demo PC <-> AE350 qua UART2 (Moc 4)")
    ap.add_argument("--port", default="COM12")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--images", default=None, help="Thu muc anh dau vao (mac dinh Data/Aug/plate/test_cam hoac tu sinh)")
    ap.add_argument("--n", type=int, default=20, help="So anh chay lien tuc (mac dinh >= 20)")
    ap.add_argument("--det-model", default=None, help="Duong dan model_det.bin (bo trong se tu export preset platenet)")
    ap.add_argument("--ocr-model", default=None, help="Duong dan model_ocr.bin (bo trong se tu export preset ocr)")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "out_hil"))
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--pad", type=int, default=5, help="Noi bien % khi crop OCR (3..8%)")
    ap.add_argument("--backend", type=int, default=0, choices=[0, 1], help="0 = CPU baseline, 1 = FPGA MMIO")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--offline", action="store_true", help="Chi chay mo phong PC + ve overlay + xuat CSV/JSON")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    ov_dir = out_dir / "overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # 1) Chuan bi model_det.bin & model_ocr.bin
    det_path = Path(a.det_model) if a.det_model else (out_dir / "model_det.bin")
    ocr_path = Path(a.ocr_model) if a.ocr_model else (out_dir / "model_ocr.bin")
    if not a.det_model:
        assert E.main(["--preset", "platenet", "-o", str(det_path), "--seed", str(a.seed)]) == 0
    if not a.ocr_model:
        assert E.main(["--preset", "ocr", "-o", str(ocr_path), "--seed", str(a.seed + 1)]) == 0

    det_bytes = det_path.read_bytes()
    ocr_bytes = ocr_path.read_bytes()
    det_meta = json.loads(det_path.with_suffix(".meta.json").read_text(encoding="utf-8")) if det_path.with_suffix(".meta.json").exists() else {}
    s_out = float(det_meta.get("out_scale", 0.03))
    lut = R.make_det_lut((s_out, s_out, s_out, s_out, s_out))
    lut_bytes = lut.astype("<u2").tobytes()

    frames = load_test_frames(a.images, a.n, rng)
    print(f"[HIL] Chuan bi {len(frames)} anh, det={det_path.name} ({len(det_bytes)} B), ocr={ocr_path.name} ({len(ocr_bytes)} B)")

    ser = None
    if not a.offline:
        import serial
        ser = serial.Serial(a.port, a.baud, timeout=0.2, write_timeout=60)

        def xchg(cmd, payload=b"", timeout=90.0):
            raw = build_frame(cmd, payload)
            last_err = None
            for attempt in range(3):
                ser.reset_input_buffer()
                for off in range(0, len(raw), 1024):
                    ser.write(raw[off:off + 1024])
                    ser.flush()
                    time.sleep(0.001)
                try:
                    c, p = read_frame(ser, timeout)
                    if c != 0xEE:
                        return c, p
                    last_err = f"cmd=0xEE (attempt {attempt + 1})"
                except (TimeoutError, ValueError) as e:
                    last_err = f"{type(e).__name__}: {e} (attempt {attempt + 1})"
                    time.sleep(0.6)
                print(f"  [RETRY] {last_err}", flush=True)
            raise TimeoutError(last_err or "UART retry failed")

        cmd, pl = xchg(0x10, b"lpr", timeout=5.0)
        if cmd != 0x11 or pl != b"lpr":
            raise SystemExit(f"Board khong tra loi echo main_lpr (cmd={cmd:#x})")
        print("[PASS] echo main_lpr OK")

        for name_m, cmd_id, r_cmd, mb in (("DET", 0x50, 0xD0, det_bytes), ("OCR", 0x51, 0xD1, ocr_bytes)):
            t0 = time.time()
            c, p = xchg(cmd_id, mb, timeout=60.0)
            ok = (c == r_cmd and len(p) == 15 and p[14] == 1 and int.from_bytes(p[12:14], "little") == crc16(mb))
            if not ok:
                raise SystemExit(f"Nap {name_m} that bai: cmd={c:#x} len={len(p)}")
            print(f"[PASS] Nap {name_m} ({len(mb)} B, {time.time() - t0:.1f}s)")

        c, p = xchg(0x52, lut_bytes, timeout=15.0)
        if c != 0xD2 or len(p) != 2 or int.from_bytes(p, "little") != crc16(lut_bytes):
            raise SystemExit(f"Nap LUT that bai: cmd={c:#x}")
        print("[PASS] Nap DET LUT (2560 B)")

    rows = []
    bad = 0
    hdr_cfg = a.backend.to_bytes(4, "little") + a.kmax.to_bytes(2, "little") + a.pad.to_bytes(2, "little")

    for idx, (fname, frame_u8) in enumerate(frames):
        t_pc0 = time.time()
        gld = pc_golden_lpr(frame_u8, det_bytes, det_meta, ocr_bytes, lut, a.kmax, a.pad)
        if a.offline:
            res = {
                "rc": 0, "t_pre_ms": 0.0, "t_det_ms": 0.0, "t_ocr_ms": 0.0, "t_post_ms": 0.0,
                "t_total_ms": (time.time() - t_pc0) * 1000.0, "preds": gld,
            }
            match = True
        else:
            c, p = xchg(0x53, hdr_cfg + frame_u8.tobytes(), timeout=90.0)
            if c != 0xD3 or len(p) < 26:
                bad += 1
                print(f"[FAIL] {idx:02d} {fname}: cmd={c:#x} len={len(p)}")
                continue
            res = decode_d3(p)
            match = (res["rc"] == 0 and res["preds"] == gld)
            bad += not match

        texts = ";".join(x["text"] for x in res["preds"])
        boxes = ";".join(str(x["box"]) for x in res["preds"])
        tag = "PASS" if match else "FAIL"
        print(f"[{tag}] {idx + 1:02d}/{len(frames)} {fname:14s} k={len(res['preds'])} "
              f"pre={res['t_pre_ms']:.1f} det={res['t_det_ms']:.1f} ocr={res['t_ocr_ms']:.1f} "
              f"post={res['t_post_ms']:.1f} tot={res['t_total_ms']:.1f} ms  text={texts!r}", flush=True)

        save_overlay(ov_dir / f"{idx:03d}_{Path(fname).stem}.png", frame_u8, res["preds"],
                     f"{fname} | {res['t_total_ms']:.0f}ms")
        rows.append({
            "idx": idx, "image": fname, "match_golden": match,
            "n_boxes": len(res["preds"]), "boxes": boxes, "texts": texts,
            "t_pre_ms": round(res["t_pre_ms"], 3), "t_det_ms": round(res["t_det_ms"], 3),
            "t_ocr_ms": round(res["t_ocr_ms"], 3), "t_post_ms": round(res["t_post_ms"], 3),
            "t_total_ms": round(res["t_total_ms"], 3),
        })

    if rows:
        with (out_dir / "report.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summary = {
            "n_frames": len(frames), "n_ok": len(rows) - bad, "n_fail": bad,
            "backend": "cpu" if a.backend == 0 else "fpga",
            "avg_t_pre_ms": round(sum(r["t_pre_ms"] for r in rows) / len(rows), 2),
            "avg_t_det_ms": round(sum(r["t_det_ms"] for r in rows) / len(rows), 2),
            "avg_t_ocr_ms": round(sum(r["t_ocr_ms"] for r in rows) / len(rows), 2),
            "avg_t_post_ms": round(sum(r["t_post_ms"] for r in rows) / len(rows), 2),
            "avg_t_total_ms": round(sum(r["t_total_ms"] for r in rows) / len(rows), 2),
            "fps": round(1000.0 / max(1e-3, sum(r["t_total_ms"] for r in rows) / len(rows)), 3),
            "frames": rows,
        }
        (out_dir / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[BAO CAO] {out_dir / 'report.csv'} & report.json | Trung binh: {summary['avg_t_total_ms']:.1f} ms/anh ({summary['fps']:.2f} FPS)")

    mode_str = "OFFLINE" if a.offline else "TREN BOARD"
    print(f"MOC 4 HIL ({len(frames)} anh) {mode_str}: " + ("DAT" if bad == 0 else f"CHUA DAT ({bad} loi)"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
