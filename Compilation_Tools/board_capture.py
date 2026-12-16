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

Với bản chụp cũ thiếu CRC32, đối chiếu các bộ trọng số tìm thấy.
Dùng --weights FILE để chọn thủ công và --verify-raw khi chụp để chạy
lại tensor trên FPGA rồi so sánh từng byte. Không ghi flash.
"""
from __future__ import annotations

import argparse
import binascii
import json
import struct
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CMD_RUN_CNN_RAW = 0x07
CMD_SNAP_RUN, CMD_SNAP_ROI, CMD_SNAP_RELEASE, CMD_SNAP_INFO = 0x09, 0x0A, 0x0B, 0x0C
PIXELS, OUTPUT_BYTES = 160 * 48, 64 * 2 * 30
TOOL_VERSION = "2.1"


class BoardError(RuntimeError):
    def __init__(self, code):
        self.code = code
        reason = {
            0xEEEE0001: "CRC16 gói lệnh sai",
            0xEEEE0002: "Firmware chưa hỗ trợ lệnh này",
            0xEEEE0003: "Độ dài hoặc tham số lệnh sai",
            0xEEEE0004: "CNN quá thời gian chờ",
            0xEEEE0005: "Chưa có khung HD hoàn chỉnh",
            0xEEEE0006: "Chưa nạp được trọng số hợp lệ",
        }.get(code, "Lỗi chưa xác định")
        super().__init__(f"Bo trả lỗi 0x{code:08X} – {reason}")


# ----------------------------------------------------------------------------- UART protocol
def crc16(data: bytes, crc: int = 0xFFFF) -> int:
    return binascii.crc_hqx(data, crc)


def pack(cmd: int, payload: bytes = b"") -> bytes:
    hdr = struct.pack("<BI", cmd, len(payload))
    return b"\xAA\x55" + hdr + payload + struct.pack("<H", crc16(hdr + payload))


def transact(ser, cmd: int, payload: bytes = b"", timeout: float = 120.0, label: str = "") -> bytes:
    ser.write(pack(cmd, payload))
    ser.flush()
    t_end = time.time() + timeout
    buf = bytearray()
    while time.time() < t_end:
        chunk = ser.read(ser.in_waiting or 1)
        if not chunk:
            continue
        buf += chunk
        idx = buf.find(b"\xAA\x55")
        if idx < 0:
            del buf[:-1]
            continue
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
            if len(payload) != 4:
                raise RuntimeError("Gói báo lỗi UART sai kích thước")
            raise BoardError(struct.unpack("<I", payload)[0])
        if rcmd != cmd:
            raise RuntimeError(f"Bo trả lệnh 0x{rcmd:02X}, chờ 0x{cmd:02X}")
        return payload
    raise TimeoutError("Bo không trả lời. Kiểm tra cổng COM, đóng miniterm trước khi chạy script.")


# ----------------------------------------------------------------------------- image save
def save_gray(path: Path, img: np.ndarray) -> Path:
    try:
        import cv2  # noqa: F401
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("PNG encoding failed")
        path.write_bytes(encoded.tobytes())
        return path
    except (ImportError, ValueError):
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
                img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"Không đọc được ảnh {p}")
                return img
            raw = p.read_bytes()
            parts = raw.split(b"\n", 3)
            w, h = map(int, parts[1].split())
            return np.frombuffer(parts[3], dtype=np.uint8)[: w * h].reshape(h, w)
    raise FileNotFoundError(path_base)


def parse_snapshot(packet: bytes) -> tuple[dict, np.ndarray | None]:
    """Decode the original response and the v2 extension without guessing its layout."""
    if len(packet) < 20:
        raise ValueError("Thiếu header SNAP_RUN")
    n, seq, det_ms, ocr_ms, reads = struct.unpack_from("<5I", packet)
    if seq == 0xFFFFFFFF:
        raise RuntimeError("Chưa có khung HD hoàn chỉnh. Kiểm tra cam, hd và drop.")
    end = 20 + 32 * n + (PIXELS if n else 0)
    if n > 4 or len(packet) not in (end, end + 8):
        raise ValueError(f"SNAP_RUN sai kích thước ({len(packet)} B, {n} hộp)")
    output_crc = package_crc = None
    if len(packet) == end + 8:
        tag, package_crc = struct.unpack_from("<II", packet, end)
        if tag >> 16 != 0x4352 or not n:
            raise ValueError("Phần CRC của SNAP_RUN không hợp lệ")
        output_crc = tag & 0xFFFF
    dets = []
    for pos in range(20, 20 + 32 * n, 32):
        x0, y0, x1, y1, score, margin, length, flags = struct.unpack_from("<8H", packet, pos)
        if not (0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720 and length <= 15):
            raise ValueError("SNAP_RUN có hộp hoặc độ dài chuỗi không hợp lệ")
        text = packet[pos + 16:pos + 16 + length].decode("ascii")
        dets.append({"box": [x0, y0, x1, y1], "score": score, "margin_q4": margin, "text": text,
                     "view": "center640" if flags & 1 else "wide1280", "rotated": bool(flags & 2)})
    tensor = np.frombuffer(packet, np.uint8, PIXELS, end - PIXELS).reshape(48, 160) if n else None
    info = {"n_det": n, "seq": seq, "snapshot_reads": reads, "det_ms": det_ms, "ocr_ms": ocr_ms,
            "lprw_crc32": package_crc, "ocr_logits_crc16": output_crc, "dets": dets,
            "tool_version": TOOL_VERSION, "firmware": "v2+" if output_crc is not None else "unknown"}
    return info, tensor


def read_profile(ser, info: dict) -> None:
    try:
        reply = transact(ser, CMD_SNAP_INFO, timeout=3)
    except BoardError as error:
        if error.code == 0xEEEE0002:  # v2 and older implement SNAP_RUN only
            return
        raise
    if len(reply) != 48:
        raise ValueError("Sai kích thước SNAP_INFO")
    ver, pkg, cpu, cnn, pre, det, post, crop, ocr, decode, reads, passes = struct.unpack("<12I", reply)
    if ver != 0x20001 or not cpu or not cnn or info["lprw_crc32"] not in (None, pkg):
        raise ValueError("SNAP_INFO không khớp phiên bản, clock hoặc trọng số của SNAP_RUN")
    info.update(firmware="v2.1", lprw_crc32=pkg, detector_passes=passes, detector_reads=reads)
    info["timing_ms"] = {
        "det_pre": pre / cpu, "det_cnn": det / cnn, "det_decode": post / cpu,
        "crop": crop / cpu, "ocr_cnn": ocr / cnn, "ocr_decode": decode / cpu,
    }


def repeat_ocr(ser, tensor: np.ndarray) -> tuple[int, bytes]:
    """0x07 expects signed input in ping and returns cycle count + raw CHW pong."""
    payload = struct.pack("<4I", 6, 7, 1, OUTPUT_BYTES) + (tensor ^ 128).tobytes()
    reply = transact(ser, CMD_RUN_CNN_RAW, payload, timeout=15)
    if len(reply) != OUTPUT_BYTES + 4:
        raise ValueError("Gói CNN_RAW không có đủ 3.840 byte OCR")
    return struct.unpack_from("<I", reply)[0], reply[4:]


def capture(port: str, baud: int, out_root: Path, verify_raw: bool = False) -> Path:
    import serial

    out = out_root / time.strftime("board_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    ser = serial.Serial(port, baud, timeout=0.2)
    try:
        time.sleep(0.2)
        ser.reset_input_buffer()
        print("[0/4] Kiểm tra DDR3 thường (256 KB)...")
        errors, _ = struct.unpack("<II", transact(ser, 0x02, timeout=60))
        print(f"      DDR3: {errors:,}/65.536 từ sai")
        if errors:
            print("Cảnh báo DDR3. Không dùng đường truyền DDR thường để đối chiếu CNN_RAW.")
        print("[1/4] Dò và đọc một khung HD trước bỏ phiếu...")
        info, tensor = parse_snapshot(transact(ser, CMD_SNAP_RUN, timeout=20))
        info.update(ddr_selftest_errors=errors, roi_xyxy=None)
        read_profile(ser, info)
        print(f"      Firmware {info['firmware']}  seq={info['seq']}  n_det={info['n_det']}  "
              f"det={info['det_ms']}ms  ocr={info['ocr_ms']}ms  pixels={info['snapshot_reads']:,}")
        if "timing_ms" in info:
            print(f"      {info['detector_passes']} lượt detector – " +
                  " ".join(f"{k}={v:.2f}ms" for k, v in info["timing_ms"].items()))
        for det in info["dets"]:
            print(f"      {det['text']!r}  box={det['box']}  score={det['score']}  "
                  f"view={det['view']}  rotate180={det['rotated']}")
        if tensor is not None:
            save_gray(out / "ocr_in_160x48.png", tensor)

        print("[2/4] Tải ảnh thu nhỏ...")
        start = time.monotonic()
        p = transact(ser, CMD_SNAP_ROI, struct.pack("<5H", 0, 0, 1280, 720, 4), 60, "thumb")
        save_gray(out / "thumb_320x180.png", np.frombuffer(p, np.uint8).reshape(180, 320))
        if info["dets"]:
            x0, y0, x1, y1 = info["dets"][0]["box"]
            mx, my = max(48, (x1 - x0) // 3), max(32, (y1 - y0) // 3)
            rx0, ry0 = max(0, x0 - mx) & ~1, max(0, y0 - my)
            rx1, ry1 = min(1280, x1 + mx), min(720, y1 + my)
            w, h = rx1 - rx0, ry1 - ry0
            print(f"[3/4] Tải ROI gốc {w}×{h}...")
            p = transact(ser, CMD_SNAP_ROI, struct.pack("<5H", rx0, ry0, w, h, 1), 60 + w*h/8000, "roi")
            save_gray(out / "roi.png", np.frombuffer(p, np.uint8).reshape(h, w))
            info["roi_xyxy"] = [rx0, ry0, rx1, ry1]
        info["image_transfer_s"] = round(time.monotonic() - start, 3)
        if verify_raw and tensor is not None and not errors:
            print("      Chạy lại tensor trên FPGA để lấy đủ 3.840 byte...")
            cycles, raw = repeat_ocr(ser, tensor)
            (out / "ocr_repeat.bin").write_bytes(raw)
            info.update(repeat_cycles=cycles, repeat_crc16=crc16(raw))
        (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        try:
            transact(ser, CMD_SNAP_RELEASE, timeout=5)
            print("[4/4] Bo đã xác nhận nhả khung.")
        except (TimeoutError, RuntimeError, OSError) as error:
            print(f"Chưa xác nhận nhả khung ({error}). Nếu bo chưa trở lại live, nhấn x trên UART.")
        finally:
            ser.close()
    print(f"      Lưu tại {out}")
    return out


def package_crc(path: Path) -> int:
    raw = path.read_bytes()
    if len(raw) < 480 or struct.unpack_from("<4sHHIIII", raw) != (b"LPRW", 0x100, 2, 13, 64, 480, len(raw)):
        raise ValueError(f"{path} không phải gói LPRW hai mạng hoàn chỉnh")
    crc = zlib.crc32(raw[32:])
    if crc != struct.unpack_from("<I", raw, 24)[0]:
        raise ValueError(f"CRC32 dữ liệu trọng số sai trong {path}")
    return crc


def select_packages(board_crc: int | None, weights: Path | None, root: Path = ROOT) -> list:
    """Only a package checksum can select the board model. Never use --truth."""
    folder = root / "Data/Models"
    paths = [weights] if weights else [
        folder / "live/lpr_weights.bin", root / "lpr_weights.bin", folder / "lpr_weights.bin",
        root / "reference/original.lprw",
    ]
    packages = {}
    for path in paths:
        if not weights and not path.is_file():
            continue
        try:
            crc = package_crc(path)
        except (OSError, ValueError) as exc:
            if weights:
                raise
            print(f"Bỏ qua tệp không hợp lệ – {exc}")
            continue
        if board_crc and crc != board_crc:
            if weights:
                raise ValueError(f"--weights {path} có CRC32=0x{crc:08X}, bo báo 0x{board_crc:08X}. "
                                 "Dừng đối chiếu vì khác trọng số.")
            continue
        packages.setdefault(crc, path.resolve())
    if not packages:
        expected = f" CRC32=0x{board_crc:08X}" if board_crc else ""
        raise ValueError(f"Không tìm thấy LPRW{expected}. Chỉ định tệp bằng --weights.")
    return list(packages.items())


def read_repeat(folder: Path, info: dict) -> bytes | None:
    path = folder / "ocr_repeat.bin"
    if not path.exists() and "repeat_crc16" not in info:
        return None
    repeat = path.read_bytes()
    if len(repeat) != OUTPUT_BYTES or crc16(repeat) != info.get("repeat_crc16"):
        raise ValueError("Tệp ocr_repeat.bin bị thiếu dữ liệu hoặc sai CRC16")
    return repeat


def compare_tensor(engine, tensor, repeat):
    from ctc_vn import decode_vn, unpack
    from export_int8 import golden_run_model
    from lpr_engine import _ctc_decode_with_conf

    raw, _ = golden_run_model(tensor, engine.ocr_q)
    data = raw.tobytes()
    vn, margin = decode_vn(raw)
    greedy, _ = _ctc_decode_with_conf(unpack(raw).astype(np.float32) * (engine.ocr_q[-1].s_y / 16))
    diff = None if repeat is None else sum(x != y for x, y in zip(data, repeat))
    return {"greedy": greedy, "vn": vn, "margin_q4": margin, "crc16": crc16(data), "diff": diff}


def reference_images(folder, info, tensor):
    """The thumbnail only approximates the scene outside the measured ROI."""
    import cv2

    thumb = load_gray(folder / "thumb_320x180")
    if thumb.shape != (180, 320):
        raise ValueError("Ảnh thu nhỏ phải có kích thước 320×180")
    canvas = cv2.resize(thumb, (1280, 720), interpolation=cv2.INTER_LINEAR)
    resized = None
    if tensor is not None:
        roi = load_gray(folder / "roi")
        rx, ry, right, bottom = info["roi_xyxy"]
        det = info["dets"][0]
        x0, y0, x1, y1 = det["box"]
        if not (0 <= rx <= x0 < x1 <= right <= 1280 and 0 <= ry <= y0 < y1 <= bottom <= 720
                and roi.shape == (bottom - ry, right - rx)):
            raise ValueError("Kích thước ROI hoặc tọa độ hộp không khớp info.json")
        canvas[ry:bottom, rx:right] = roi
        crop = roi[y0-ry:y1-ry, x0-rx:x1-rx]
        interp = cv2.INTER_AREA if crop.shape[1] >= 160 else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (160, 48), interpolation=interp)
        if det.get("rotated"):
            resized = cv2.rotate(resized, cv2.ROTATE_180)
        mad = np.abs(resized.astype(float) - tensor).mean()
        lo, hi = np.percentile(crop, [5, 95])
        sharp = cv2.Laplacian(crop, cv2.CV_64F).var()
        print(f"ROI {x1-x0}×{y1-y0}, p5..p95={lo:.0f}..{hi:.0f}, Laplacian={sharp:.0f}, "
              f"sai khác resize trung bình={mad:.1f}/255")
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), resized


def analyze(folder: Path, truth: str | None, weights: Path | None = None) -> list:
    info = json.loads((folder / "info.json").read_text(encoding="utf-8-sig"))
    board_crc = info.get("lprw_crc32")
    board_output = info.get("ocr_logits_crc16")
    det = info["dets"][0] if info["dets"] else None
    if len(info["dets"]) != info["n_det"] or (det is None and board_output is not None):
        raise ValueError("Số hộp hoặc CRC đầu ra trong info.json không hợp lệ")
    print(f"\nBản chụp {folder.name} | firmware {info.get('firmware', 'chưa rõ')} | seq={info['seq']}")
    if board_crc:
        print(f"LPRW CRC32 trên bo = 0x{board_crc:08X}")
    else:
        print("Thiếu CRC32 trọng số trên bo. Các mô hình dưới đây chỉ dùng để đối chiếu.")
    if det:
        print(f"Bo đọc {det['text']!r}, margin_q4={det.get('margin_q4')}, hộp={det['box']}, {det['view']}")
        if truth:
            target = truth.upper().replace("-", "").replace(".", "").replace(" ", "")
            print("Bo đọc đúng khung này." if det["text"] == target else f"Bo đọc khác nhãn {target!r}.")
    else:
        print("Bo không dò thấy biển. Không có tensor OCR để kiểm tra.")
    packages = select_packages(board_crc, weights)
    for crc, path in packages:
        print(f"PC 0x{crc:08X}  {path}")
    if board_output is not None:
        print(f"CRC16 logits lúc chụp = 0x{board_output:04X}")
    elif det:
        print("Thiếu CRC16 logits lúc chụp. Không thể xác minh CNN từ chuỗi OCR.")
    sys.path[:0] = [str(ROOT / "Software/Demo"), str(ROOT / "Software/Dataset")]
    try:
        import cv2
        from lpr_engine import LPREngine, _ctc_decode_with_conf
    except ImportError as exc:
        print(f"Chưa chạy tham chiếu INT8 ({exc}). Cài torch, opencv-python và dùng đủ thư mục công cụ.")
        return []
    tensor = load_gray(folder / "ocr_in_160x48") if det else None
    if tensor is not None and tensor.shape != (48, 160):
        raise ValueError("Tensor OCR phải có kích thước 160×48")
    repeat = read_repeat(folder, info)
    if repeat is not None and board_output is not None and crc16(repeat) != board_output:
        print("CẢNH BÁO: CRC16 lần chạy lại trên bo khác lần chụp. Kiểm tra truyền lại và độ ổn định.")
    try:
        canvas, resized = reference_images(folder, info, tensor)
    except (OSError, ValueError, cv2.error) as error:
        print(f"Không dựng được toàn cảnh ({error}). Vẫn kiểm tra tensor nếu có.")
        canvas, resized = None, None
    results = []
    for crc, path in packages:
        engine = LPREngine(path, int8_only=True)
        print(f"\nMô hình 0x{crc:08X} ({path})")
        if det:
            result = compare_tensor(engine, tensor, repeat)
            results.append(dict(result, package=crc))
            print(f"[A] Cùng tensor: VN-CTC={result['vn']!r}, greedy={result['greedy']!r}, "
                  f"margin_q4={result['margin_q4']}, CRC16=0x{result['crc16']:04X}")
            if board_output is not None:
                print("    CRC16 logits KHỚP." if board_output == result["crc16"] else "    CRC16 logits LỆCH.")
            if result["diff"] is not None:
                print(f"    Chạy lại CNN_RAW trên FPGA: {result['diff']}/3840 byte khác PC.")
            if resized is not None:
                text, _ = _ctc_decode_with_conf(engine._run_ocr(resized, "int8"))
                print(f"[B] Cùng hộp, resize OpenCV, greedy={text!r}")
        if canvas is not None:
            full = engine.run_image(canvas, backend="int8")
            print("[C] PC quét toàn cảnh dựng lại từ thumbnail và ROI (tham khảo):",
                  [(d.raw_text, d.box_xyxy) for d in full.detections] or "không thấy biển")
    if not det:
        return results
    if not board_crc:
        matches = [r for r in results if r["vn"] == det["text"] and r["margin_q4"] == det.get("margin_q4")]
        if len(matches) == 1:
            print(f"\nChỉ 0x{matches[0]['package']:08X} tái hiện cả chữ và margin_q4 trong các tệp đã thử.")
        print("Chưa xác nhận phiên bản trọng số trên bo. Chụp mới với --verify-raw để kiểm tra.")
    else:
        result = results[0]
        if result["diff"] or (board_output is not None and board_output != result["crc16"]):
            print("Cần kiểm tra tensor, tính lặp lại, trọng số trong BSRAM và CNN. Chưa xác định nguyên nhân.")
        elif result["vn"] != det["text"] or result["margin_q4"] != det.get("margin_q4"):
            print("Kiểm tra phiên bản giải mã và hậu xử lý. Chuỗi khác nhau chưa đủ để kết luận lỗi RTL.")
        elif result["diff"] == 0 or board_output is not None:
            print("Kết quả VN-CTC và phép đối chiếu đầu ra CNN đều khớp.")
    return results


def analyze_path(path: Path, truth: str | None, weights: Path | None = None):
    if path.is_dir():
        return analyze(path, truth, weights)
    # Extract only expected capture members to generated paths, never ZIP paths.
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as tmp:
        names = [n for n in archive.namelist() if n == "info.json" or n.endswith("/info.json")]
        if not names:
            raise ValueError("ZIP không chứa info.json")
        reports = []
        for index, name in enumerate(names):
            prefix = name[:-len("info.json")]
            print(f"\n{path.name} / {prefix}")
            folder = Path(tmp) / f"capture_{index+1}"
            folder.mkdir()
            images = [f"{kind}.{ext}" for kind in ("thumb_320x180", "roi", "ocr_in_160x48")
                      for ext in ("png", "pgm")]
            for filename in ["info.json", "ocr_repeat.bin", *images]:
                try:
                    member = archive.getinfo(prefix + filename)
                except KeyError:
                    continue
                if member.file_size > 4 * 1024 * 1024:
                    raise ValueError(f"Tệp quá lớn: {filename}")
                (folder / filename).write_bytes(archive.read(member))
            reports.extend(analyze(folder, truth, weights))
        return reports


def main() -> None:
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"board_capture {TOOL_VERSION}")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", help="COM12 (Windows) hoặc /dev/tty.usbserial-xxx")
    mode.add_argument("--analyze", type=Path, help="phân tích thư mục hoặc ZIP đã chụp")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--truth", help="biển số thật, chỉ dùng để đánh giá")
    ap.add_argument("--weights", type=Path, help="tệp LPRW .bin để đối chiếu")
    ap.add_argument("--verify-raw", action="store_true", help="đối chiếu 3.840 byte của lượt chạy lại trên bo")
    ap.add_argument("--out", type=Path, default=ROOT / "captures")
    args = ap.parse_args()
    if args.verify_raw and not args.port:
        ap.error("--verify-raw cần --port để yêu cầu bo chạy lại CNN")
    print(f"AE350 board_capture v{TOOL_VERSION}")
    try:
        if args.weights:
            package_crc(args.weights)
        path = args.analyze or capture(args.port, args.baud, args.out, args.verify_raw)
        analyze_path(path, args.truth, args.weights)
    except (OSError, ValueError, RuntimeError, ImportError, struct.error, zipfile.BadZipFile) as exc:
        ap.exit(1, f"Lỗi: {exc}\n")


if __name__ == "__main__":
    main()
