#!/usr/bin/env python3
"""board_capture.py — Chụp ĐÚNG ảnh mà bo AE350 đang nhìn thấy và tìm lỗi nằm ở đâu.

Cần: firmware C có lệnh 0x09/0x0A/0x0B (lpr_firmware_c.bin bản 15/12 trở đi).

Chạy trên máy nối COM của bo (Windows/macOS/Linux), chỉ cần `pip install pyserial numpy`:
    python Compilation_Tools/board_capture.py --port COM12 --truth 59A85353

Kết quả lưu trong captures/board_<giờ>/ :
    thumb_320x180.png  toàn khung camera (thu nhỏ 4 lần)
    roi.png            vùng quanh biển số, độ phân giải gốc 1280x720
    ocr_in_160x48.png  ĐÚNG tensor 160x48 bo đã đưa vào CNN OCR
    info.json          hộp, chuỗi bo đọc được, độ tin cậy, thời gian

Nếu máy có đủ môi trường Software/Dataset (torch, opencv) thì phân tích ngay; nếu không,
chép thư mục sang MacBook và chạy:
    python Compilation_Tools/board_capture.py --analyze captures/board_<giờ> --truth 59A85353

Phần phân tích trả lời 3 câu hỏi để biết lỗi ở RTL hay Firmware:
  [A] Khối CNN FPGA trên bo có tính đúng không?  (chạy golden INT8 trên tensor bo gửi về)
  [B] Bo cắt/thu nhỏ biển số có giống MacBook không? (so tensor của bo với cv2.resize)
  [C] Ảnh camera có đủ rõ không? (chạy nguyên pipeline MacBook trên chính điểm ảnh của bo)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CMD_SNAP_RUN, CMD_SNAP_ROI, CMD_SNAP_RELEASE = 0x09, 0x0A, 0x0B


# ----------------------------------------------------------------------------- UART protocol
def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def pack(cmd: int, payload: bytes = b"") -> bytes:
    hdr = struct.pack("<BI", cmd, len(payload))
    return b"\xAA\x55" + hdr + payload + struct.pack("<H", crc16(hdr + payload))


def transact(ser, cmd: int, payload: bytes = b"", timeout: float = 120.0, label: str = "") -> bytes:
    ser.write(pack(cmd, payload))
    ser.flush()
    t_end = time.time() + timeout
    buf = bytearray()
    text_echo = bytearray()
    while time.time() < t_end:
        chunk = ser.read(ser.in_waiting or 1)
        if not chunk:
            continue
        buf += chunk
        idx = buf.find(b"\xAA\x55")
        if idx < 0:
            text_echo += buf[:-1]
            del buf[:-1]
            continue
        text_echo += buf[:idx]
        del buf[:idx]
        if len(buf) < 7:
            continue
        rcmd, length = struct.unpack_from("<BI", buf, 2)
        if length > 4_000_000:
            del buf[:2]
            continue
        need = 7 + length + 2
        last_pct = -1
        while len(buf) < need and time.time() < t_end:
            buf += ser.read(min(65536, max(1, need - len(buf))))
            pct = int(100 * len(buf) / need)
            if label and pct // 10 != last_pct // 10:
                print(f"\r    {label}: {pct:3d}% ({len(buf):,}/{need:,} B)", end="", flush=True)
                last_pct = pct
        if label:
            print()
        if len(buf) < need:
            break
        payload = bytes(buf[7:7 + length])
        (rx_crc,) = struct.unpack_from("<H", buf, 7 + length)
        if rx_crc != crc16(bytes(buf[2:7 + length])):
            raise RuntimeError("CRC16 sai — thử lại (cáp/ nhiễu UART)")
        if rcmd == 0xFF:
            raise RuntimeError(f"Bo trả lỗi 0x{struct.unpack_from('<I', payload)[0]:08X} "
                               "(firmware cũ chưa có lệnh chụp? hãy nạp lpr_firmware_c.bin mới)")
        if rcmd != cmd:
            raise RuntimeError(f"Bo trả lệnh 0x{rcmd:02X}, chờ 0x{cmd:02X}")
        return payload
    raise TimeoutError("Bo không trả lời. Kiểm tra cổng COM, đóng miniterm trước khi chạy script.")


# ----------------------------------------------------------------------------- image save
def save_gray(path: Path, img: np.ndarray) -> Path:
    try:
        import cv2  # noqa: F401
        cv2.imwrite(str(path), img)
        return path
    except Exception:
        p = path.with_suffix(".pgm")
        with open(p, "wb") as f:
            f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
            f.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        return p


def load_gray(path_base: Path) -> np.ndarray:
    for ext in (".png", ".pgm"):
        p = path_base.with_suffix(ext)
        if p.exists():
            if ext == ".png":
                import cv2
                return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            raw = p.read_bytes()
            parts = raw.split(b"\n", 3)
            w, h = map(int, parts[1].split())
            return np.frombuffer(parts[3], dtype=np.uint8)[: w * h].reshape(h, w)
    raise FileNotFoundError(path_base)


# ----------------------------------------------------------------------------- capture
def capture(port: str, baud: int, out_root: Path) -> Path:
    import serial

    ser = serial.Serial(port, baud, timeout=0.2)
    time.sleep(0.2)
    ser.reset_input_buffer()
    out = out_root / time.strftime("board_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    try:
        print("[0/4] Kiểm tra đường CPU<->DDR3 thường (256 KB ghi/đọc lại)...")
        p = transact(ser, 0x02, timeout=60)
        ddr_errs, _ = struct.unpack_from("<II", p, 0)
        print(f"      DDR3 self-test: {ddr_errs:,} / 65,536 word sai "
              + ("-> OK" if ddr_errs == 0 else
                 "-> LỖI RTL gw_ahb_ddr3.v (bitstream cũ): cần nạp bitstream mới. "
                 "Đường live/capture không dùng DDR thường nên vẫn đo được."))
        print("[1/4] Bo chụp 1 khung HD, chạy dò + OCR (không qua bộ ổn định)...")
        p = transact(ser, CMD_SNAP_RUN, timeout=20)
        n_det, seq, t_det_ms, t_ocr_ms, reads = struct.unpack_from("<IIIII", p, 0)
        if seq == 0xFFFFFFFF:
            raise RuntimeError("Chưa có khung HD hoàn chỉnh để chụp. Kiểm tra cờ cam, hd và drop.")
        pos = 20
        dets = []
        for _ in range(n_det):
            x0, y0, x1, y1, sc, conf, tlen, view = struct.unpack_from("<hhhhHHHH", p, pos)
            txt = p[pos + 16:pos + 32].split(b"\0")[0][:tlen].decode("ascii", "replace")
            dets.append({"box": [x0, y0, x1, y1], "score": sc, "margin_q4": conf, "text": txt,
                         "view": "center640" if view & 1 else "wide1280", "rotated": bool(view & 2)})
            pos += 32
        ocr_in = None
        output_crc = package_crc = None
        if len(p) == pos + 7680 + 8:
            tag, package_crc = struct.unpack_from("<II", p, pos + 7680)
            if tag >> 16 == 0x4352:
                output_crc = tag & 0xFFFF
        if n_det:
            ocr_in = np.frombuffer(p[pos:pos + 7680], dtype=np.uint8).reshape(48, 160)
            save_gray(out / "ocr_in_160x48.png", ocr_in)
        print(f"      n_det={n_det} seq={seq} snapshot_reads={reads:,} det={t_det_ms}ms ocr={t_ocr_ms}ms")
        if package_crc is not None:
            print(f"      LPRW CRC32={package_crc:08X}")
        for d in dets:
            print(f"      -> '{d['text']}' box={d['box']} score={d['score']} view={d['view']} rotate180={d['rotated']}")

        print("[2/4] Tải ảnh toàn khung (thu nhỏ 4x, ~57 KB)...")
        p = transact(ser, CMD_SNAP_ROI, struct.pack("<HHHHH", 0, 0, 1280, 720, 4), timeout=60, label="thumb")
        thumb = np.frombuffer(p, dtype=np.uint8).reshape(180, 320)
        save_gray(out / "thumb_320x180.png", thumb)

        roi = None
        if dets:
            x0, y0, x1, y1 = dets[0]["box"]
            mx, my = max(48, (x1 - x0) // 3), max(32, (y1 - y0) // 3)
            rx0, ry0 = max(0, x0 - mx), max(0, y0 - my)
            rx1, ry1 = min(1280, x1 + mx), min(720, y1 + my)
            rx0 &= ~1
            w, h = rx1 - rx0, ry1 - ry0
            print(f"[3/4] Tải vùng biển số độ phân giải gốc {w}x{h} (~{w*h//1024} KB)...")
            p = transact(ser, CMD_SNAP_ROI, struct.pack("<HHHHH", rx0, ry0, w, h, 1),
                         timeout=60 + w * h / 8000, label="roi")
            roi = np.frombuffer(p, dtype=np.uint8).reshape(h, w)
            save_gray(out / "roi.png", roi)
            info_roi = [rx0, ry0, rx1, ry1]
        else:
            info_roi = None
    finally:
        try:
            transact(ser, CMD_SNAP_RELEASE, timeout=5)
        except Exception:
            pass
        ser.close()
    print("[4/4] Đã thả khung, bo chạy live trở lại.")
    (out / "info.json").write_text(json.dumps(
        {"n_det": n_det, "seq": seq, "snapshot_reads": reads, "det_ms": t_det_ms, "ocr_ms": t_ocr_ms,
         "lprw_crc32": package_crc, "ocr_logits_crc16": output_crc,
         "ddr_selftest_errors": ddr_errs, "dets": dets, "roi_xyxy": info_roi}, indent=2, ensure_ascii=False))
    print(f"      Lưu tại: {out}")
    return out


# ----------------------------------------------------------------------------- analysis
def analyze(folder: Path, truth: str | None) -> None:
    sys.path.insert(0, str(ROOT / "Software/Demo"))
    sys.path.insert(0, str(ROOT / "Software/Dataset"))
    try:
        import cv2
        from lpr_engine import LPREngine, _ctc_decode_with_conf
        from export_int8 import golden_run_model
    except Exception as e:  # pragma: no cover
        print(f"\n[PHÂN TÍCH] Máy này thiếu môi trường ({e}).")
        print("  Chép thư mục kết quả sang MacBook rồi chạy lại với --analyze.")
        return

    info = json.loads((folder / "info.json").read_text())
    models = ROOT / "Data/Models"
    pkg = info.get("lprw_crc32")
    if pkg is not None:
        paths = [models / "live", models, ROOT]
        models = next((p for p in paths if (p / "lpr_weights.bin").is_file() and
                       struct.unpack_from("<I", (p / "lpr_weights.bin").read_bytes(), 24)[0] == pkg), None)
        if not models:
            print(f"Không tìm thấy trọng số khớp CRC32 {pkg:08X}. Chưa thể so sánh với bo.")
            return
    else:
        print("Bản chụp cũ không có CRC32 trọng số. Tạm dùng Data/Models gốc.")
    eng = LPREngine(models / "lpr_weights.bin", models / "platenet_t.pt", models / "plateocr_ctc.pt")
    print("\n================= PHÂN TÍCH LỖI =================")
    if not info["dets"]:
        thumb = load_gray(folder / "thumb_320x180")
        big = cv2.resize(thumb, (1280, 720), interpolation=cv2.INTER_LINEAR)
        res = eng.run_image(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR), backend="int8")
        print("Bo KHÔNG dò thấy biển. MacBook trên ảnh thu nhỏ của bo:",
              [(d.raw_text, d.box_xyxy) for d in res.detections] or "cũng không thấy")
        return
    d0 = info["dets"][0]
    board_txt = d0["text"]
    ocr_in = load_gray(folder / "ocr_in_160x48")

    # [A] FPGA CNN vs golden INT8 on identical tensor
    golden_txt, _ = _ctc_decode_with_conf(eng._run_ocr(ocr_in, "int8"))
    print(f"[A] Firmware VN-CTC: '{board_txt}' | INT8 greedy cùng tensor: '{golden_txt}'")
    crc_ok = None
    if info.get("ocr_logits_crc16") is not None:
        raw, _ = golden_run_model(ocr_in, eng.ocr_q)
        crc_ok = crc16(raw.tobytes()) == info["ocr_logits_crc16"]
        print("    CRC16 của 3.840 byte đầu ra CNN:", "KHỚP" if crc_ok else "LỆCH")
    else:
        print("    Thiếu CRC đầu ra. Hai bộ giải mã có thể trả chuỗi khác nhau từ cùng logits.")

    # [B] board crop vs MacBook-style crop on board pixels
    roi = load_gray(folder / "roi")
    rx0, ry0, _, _ = info["roi_xyxy"]
    x0, y0, x1, y1 = d0["box"]
    crop = roi[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
    interp = cv2.INTER_AREA if crop.shape[1] >= 160 else cv2.INTER_LINEAR
    mac_in = cv2.resize(crop, (160, 48), interpolation=interp)
    if d0.get("rotated"):
        mac_in = cv2.rotate(mac_in, cv2.ROTATE_180)
    mac_box_txt, _ = _ctc_decode_with_conf(eng._run_ocr(mac_in, "int8"))
    mad = float(np.abs(mac_in.astype(int) - ocr_in.astype(int)).mean())
    print(f"[B] Cắt theo hộp của bo: bo='{board_txt}' MacBook-resize='{mac_box_txt}' "
          f"(chênh lệch điểm ảnh trung bình {mad:.1f}/255)")

    # [C] full MacBook pipeline on board pixels (ROI pasted into a 1280x720 frame)
    thumb = load_gray(folder / "thumb_320x180")
    canvas = cv2.resize(thumb, (1280, 720), interpolation=cv2.INTER_LINEAR)
    canvas[ry0:ry0 + roi.shape[0], rx0:rx0 + roi.shape[1]] = roi
    res = eng.run_image(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), backend="int8")
    mac_full = res.detections[0].raw_text if res.detections else ""
    mac_box = res.detections[0].box_xyxy if res.detections else None
    print(f"[C] Nguyên pipeline MacBook trên điểm ảnh của bo: '{mac_full}' box={mac_box} "
          f"(hộp của bo={d0['box']})")
    gray_lo, gray_hi = np.percentile(crop, 5), np.percentile(crop, 95)
    sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    print(f"    Ảnh biển trên bo: {crop.shape[1]}x{crop.shape[0]} px, xám p5..p95 = "
          f"{gray_lo:.0f}..{gray_hi:.0f}, độ nét (Laplacian var) = {sharp:.0f}")

    print("\n---------------- KẾT LUẬN ----------------")
    if crc_ok is False:
        print("=> Đầu ra CNN khác mô phỏng. Kiểm tra truyền tensor, BSRAM và trọng số trước khi kết luận.")
        return
    if truth:
        t = truth.upper().replace("-", "").replace(".", "").replace(" ", "")
        if board_txt == t:
            print("=> Bo đọc đúng khung này. Cần chuỗi nhiều khung để đánh giá độ ổn định.")
        elif mac_full == t or mac_box_txt == t:
            print("=> Thử đối chiếu hộp, tensor sau resize và hai cách giải mã.")
        else:
            print("=> Cả hai đường đều đọc sai. Kiểm tra độ khít của hộp, hướng chữ, dữ liệu huấn luyện "
                  "và chất lượng ảnh. Chỉ một khung chưa đủ để kết luận nguyên nhân.")
            if sharp < 60:
                print("   Độ nét rất thấp: ống kính OV5640 bị mờ ở khoảng cách này — đưa biển xa hơn"
                      " (~30-60 cm) hoặc chỉnh lấy nét.")
            if gray_hi - gray_lo < 80:
                print("   Tương phản thấp: bị lóa/ thiếu sáng — tránh màn hình điện thoại phản sáng.")
            if crop.shape[1] < 120:
                print("   Biển quá nhỏ trong khung (<120 px rộng): đưa biển lại gần camera hơn.")
    else:
        print("Thêm --truth <biển đúng> để script tự kết luận RTL / firmware / camera.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="COM12 (Windows) hoặc /dev/tty.usbserial-xxx")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--truth", help="biển số thật đang đưa trước camera, vd 59A85353")
    ap.add_argument("--analyze", type=Path, help="chỉ phân tích thư mục đã chụp")
    ap.add_argument("--out", type=Path, default=ROOT / "captures")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze, args.truth)
        return
    if not args.port:
        ap.error("cần --port (vd --port COM12) hoặc --analyze <thư mục>")
    folder = capture(args.port, args.baud, args.out)
    analyze(folder, args.truth)


if __name__ == "__main__":
    main()
