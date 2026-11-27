#!/usr/bin/env python3
"""Thu thập dữ liệu chữ & số (31 lớp CharNet/CTC) từ nguồn mở vào Data/External/.

1. Bắt buộc: Chars74K EnglishFnt (University of Surrey, ~62k chữ in -> lọc 31 lớp
   0-9 + 21 chữ hoa, loại nhiễu dingbat, đóng gói Data/External/chars74k_31.npz).
2. Tuỳ chọn: Bộ VN License Plate OCR (winter2897 YOLO OCR trên Google Drive) nếu tải
   và đọc được file định nghĩa lớp rõ ràng; nếu Drive chặn/lỗi thì bỏ qua an toàn.

Dùng:
    .venv/bin/python fetch_external.py
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import ALPHABET, CLASS_OF, DATA, OCR_H, OCR_W

CHARS74K_URL = "https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/EnglishFnt.tgz"
WINTER_GDRIVE_ID = "1Mdtfn39Jt53u9Y81jhoM-7pdQT7B_dF6"

EXT_DIR = DATA / "External"
LABELING_PY = Path(__file__).resolve().parents[1] / "Labeling" / ".venv" / "bin" / "python"


def _sample_to_char(sample_idx: int) -> Optional[str]:
    if 1 <= sample_idx <= 10:
        ch = chr(ord("0") + sample_idx - 1)
    elif 11 <= sample_idx <= 36:
        ch = chr(ord("A") + sample_idx - 11)
    else:
        return None
    return ch if ch in CLASS_OF else None


def _normalize_glyph(gray: np.ndarray) -> Optional[np.ndarray]:
    """Lọc nhiễu dingbat/trống và căn giữa ký tự trên nền trắng 32x32 (chữ tối)."""
    if gray.ndim != 2 or gray.size == 0:
        return None
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.median(border)) < 128.0:
        gray = 255 - gray

    mask = gray < 200
    if not mask.any():
        mask = gray < 220
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw < 6 or bh < 10:
        return None
    ar = bw / bh
    if ar > 2.2 or ar < 0.12:
        return None
    density = float(mask[y0 : y1 + 1, x0 : x1 + 1].mean())
    if density < 0.04 or density > 0.85:
        return None

    H, W = gray.shape
    pad = max(1, int(round(0.08 * max(bw, bh))))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, x1 + 1 + pad), min(H, y1 + 1 + pad)
    crop = gray[cy0:cy1, cx0:cx1]

    target = 28
    ch, cw = crop.shape
    scale = target / max(ch, cw)
    nw, nh = max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)

    canvas = np.full((32, 32), 255, dtype=np.uint8)
    ox = (32 - nw) // 2
    oy = (32 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def fetch_chars74k(out_dir: Path, tmp_dir: Path, force: bool = False) -> dict:
    npz_path = out_dir / "chars74k_31.npz"
    preview_path = out_dir / "preview_chars74k.png"
    if npz_path.exists() and preview_path.exists() and not force:
        z = np.load(npz_path)
        counts = Counter(int(v) for v in z["y"])
        print(f"[chars74k] đã có {npz_path} ({len(z['x'])} mẫu, {len(counts)}/31 lớp)")
        return {
            "path": str(npz_path),
            "samples": int(len(z["x"])),
            "classes": len(counts),
            "per_class": {ALPHABET[i]: int(counts.get(i, 0)) for i in range(len(ALPHABET))},
        }

    tgz_path = tmp_dir / "EnglishFnt.tgz"
    print(f"[chars74k] Đang tải {CHARS74K_URL} ...")
    req = urllib.request.Request(CHARS74K_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tgz_path, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    print(f"[chars74k] Đã tải {tgz_path.stat().st_size / 1024 / 1024:.1f} MB, đang lọc & đóng gói 31 lớp...")

    xs_list: List[np.ndarray] = []
    ys_list: List[int] = []
    fids_list: List[int] = []
    skipped = 0

    sample_re = re.compile(r"Sample(\d{3})/")
    fid_re = re.compile(r"img\d+-(\d+)")

    with tarfile.open(tgz_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            sm = sample_re.search(m.name)
            if not sm:
                continue
            ch = _sample_to_char(int(sm.group(1)))
            if ch is None:
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            buf = np.frombuffer(fobj.read(), np.uint8)
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                skipped += 1
                continue
            norm = _normalize_glyph(gray)
            if norm is None:
                skipped += 1
                continue
            fm = fid_re.search(Path(m.name).name)
            fid = int(fm.group(1)) if fm else -1
            xs_list.append(norm)
            ys_list.append(CLASS_OF[ch])
            fids_list.append(fid)

    if not xs_list:
        raise RuntimeError("Không đọc được mẫu nào từ EnglishFnt.tgz")

    X = np.stack(xs_list).astype(np.uint8)
    y = np.array(ys_list, dtype=np.int8)
    fids = np.array(fids_list, dtype=np.int16)

    order = np.lexsort((fids, y))
    X, y, fids = X[order], y[order], fids[order]
    np.savez_compressed(npz_path, x=X, y=y, font_id=fids, alphabet=np.array(ALPHABET))

    rng = np.random.default_rng(42)
    cell = 40
    cols = 10
    label_w = 56
    grid = Image.new("RGB", (label_w + cols * cell, len(ALPHABET) * cell), (245, 245, 245))
    draw = ImageDraw.Draw(grid)
    counts = Counter(int(v) for v in y)
    for ci, ch in enumerate(ALPHABET):
        y0 = ci * cell
        draw.text((6, y0 + 12), f"{ch} ({counts.get(ci, 0)})", fill=(20, 20, 180))
        idxs = np.nonzero(y == ci)[0]
        if len(idxs):
            picks = rng.choice(idxs, size=min(cols, len(idxs)), replace=False)
            for j, idx in enumerate(picks):
                im = Image.fromarray(X[idx]).resize((36, 36), Image.NEAREST).convert("RGB")
                grid.paste(im, (label_w + j * cell + 2, y0 + 2))
    grid.save(preview_path)
    print(f"[chars74k] Đóng gói {len(X)} mẫu ({len(counts)}/31 lớp, bỏ lọc {skipped}) -> {npz_path}")

    return {
        "path": str(npz_path),
        "samples": int(len(X)),
        "skipped_outliers": int(skipped),
        "classes": len(counts),
        "per_class": {ALPHABET[i]: int(counts.get(i, 0)) for i in range(len(ALPHABET))},
    }


def _find_class_names(root: Path) -> Optional[List[str]]:
    """Tìm file định nghĩa lớp rõ ràng (classes.txt, obj.names, data.yaml)."""
    for name in ("classes.txt", "obj.names", "_darknet.labels"):
        for p in root.rglob(name):
            lines = [ln.strip() for ln in p.read_text(encoding="utf8", errors="ignore").splitlines() if ln.strip()]
            if len(lines) >= 30:
                return lines
    for p in root.rglob("*.yaml"):
        txt = p.read_text(encoding="utf8", errors="ignore")
        m = re.search(r"names:\s*\[([^\]]+)\]", txt)
        if m:
            items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
            if len(items) >= 30:
                return items
    return None


def _sort_plate_chars(items: List[Tuple[float, float, float, float, str]]) -> str:
    """Sắp ký tự (cx, cy, w, h, ch) theo 1 dòng hoặc 2 dòng đọc từ trái sang phải."""
    if not items:
        return ""
    ys = np.array([it[1] for it in items])
    hs = np.array([it[3] for it in items])
    med_h = float(np.median(hs)) if len(hs) else 0.3
    if len(items) >= 4 and (ys.max() - ys.min()) > 0.45 * med_h:
        ymid = 0.5 * (float(ys.min()) + float(ys.max()))
        top = sorted([it for it in items if it[1] <= ymid], key=lambda x: x[0])
        bot = sorted([it for it in items if it[1] > ymid], key=lambda x: x[0])
        return "".join(it[4] for it in top + bot)
    return "".join(it[4] for it in sorted(items, key=lambda x: x[0]))


def fetch_winter_vn_ocr(out_dir: Path, tmp_dir: Path) -> dict:
    """Thử tải bộ VN LP OCR của winter2897 từ Google Drive; thất bại thì bỏ qua an toàn."""
    zip_path = tmp_dir / "winter_vn_ocr.zip"
    py = str(LABELING_PY) if LABELING_PY.exists() else sys.executable
    cmd = [py, "-m", "gdown", "--id", WINTER_GDRIVE_ID, "-O", str(zip_path)]
    print(f"[vn_lp] Thử tải bộ VN LP OCR từ Google Drive ({WINTER_GDRIVE_ID})...")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except Exception as ex:
        print(f"[vn_lp] Bỏ qua (lỗi chạy gdown: {ex})")
        return {"status": "skipped", "reason": str(ex)}

    if proc.returncode != 0 or not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        msg = (proc.stderr or proc.stdout or "không phải file zip hợp lệ").strip().splitlines()[-1:] or ["unknown"]
        print(f"[vn_lp] Bỏ qua (Drive chặn/không phải zip): {msg[0]}")
        return {"status": "skipped", "reason": msg[0]}

    ex_dir = tmp_dir / "winter_extract"
    ex_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(ex_dir)

    names = _find_class_names(ex_dir)
    if not names:
        print("[vn_lp] Bỏ qua: không thấy file ánh xạ lớp (classes.txt/obj.names/yaml) rõ ràng.")
        return {"status": "skipped", "reason": "missing_class_names"}

    id_to_ch = {}
    for idx, nm in enumerate(names):
        u = nm.strip().upper()
        if len(u) == 1 and u in CLASS_OF:
            id_to_ch[idx] = u
    if len(id_to_ch) < 25:
        print(f"[vn_lp] Bỏ qua: mapping lớp không khớp ký tự đơn ({names[:10]}).")
        return {"status": "skipped", "reason": "ambiguous_class_names"}

    imgs = {p.stem: p for p in ex_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    lbls = [p for p in ex_dir.rglob("*.txt") if p.name not in ("classes.txt", "train.txt", "val.txt", "test.txt")]

    plate_xs, plate_texts = [], []
    char_xs, char_ys = [], []
    for lp in sorted(lbls):
        img_p = imgs.get(lp.stem)
        if img_p is None:
            continue
        im = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        H, W = im.shape
        items = []
        ok_all = True
        for ln in lp.read_text(encoding="utf8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) != 5:
                continue
            try:
                cid = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                ok_all = False
                break
            ch = id_to_ch.get(cid)
            if ch is None:
                ok_all = False
                break
            items.append((cx, cy, w, h, ch))
            x0, y0 = max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H))
            x1, y1 = min(W, int(np.ceil((cx + w / 2) * W))), min(H, int(np.ceil((cy + h / 2) * H)))
            if x1 - x0 >= 4 and y1 - y0 >= 6:
                ch_crop = im[y0:y1, x0:x1]
                sc = 28 / max(ch_crop.shape)
                nw, nh = max(2, int(round(ch_crop.shape[1] * sc))), max(2, int(round(ch_crop.shape[0] * sc)))
                rz = cv2.resize(ch_crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
                canv = np.full((32, 32), int(np.median(ch_crop)), dtype=np.uint8)
                ox, oy = (32 - nw) // 2, (32 - nh) // 2
                canv[oy : oy + nh, ox : ox + nw] = rz
                char_xs.append(canv)
                char_ys.append(CLASS_OF[ch])
        if not ok_all or not (7 <= len(items) <= 9):
            continue
        text = _sort_plate_chars(items)
        if not (7 <= len(text) <= 9) or any(c not in CLASS_OF for c in text):
            continue
        roi = cv2.resize(im, (OCR_W, OCR_H), interpolation=cv2.INTER_AREA if W > OCR_W else cv2.INTER_LINEAR)
        plate_xs.append(roi)
        plate_texts.append(text)

    if not plate_xs:
        print("[vn_lp] Bỏ qua: không trích xuất được biển hợp lệ nào.")
        return {"status": "skipped", "reason": "no_valid_plates"}

    px = np.stack(plate_xs).astype(np.uint8)
    pt = np.array(plate_texts)
    np.savez_compressed(out_dir / "vn_lp_plates_160x32.npz", x=px, text=pt, alphabet=np.array(ALPHABET))

    if char_xs:
        cx_arr = np.stack(char_xs).astype(np.uint8)
        cy_arr = np.array(char_ys, dtype=np.int8)
        np.savez_compressed(out_dir / "vn_lp_chars_31.npz", x=cx_arr, y=cy_arr, alphabet=np.array(ALPHABET))

    n_prev = min(24, len(px))
    rows_im = []
    for i in range(n_prev):
        big = cv2.cvtColor(cv2.resize(px[i], (OCR_W * 2, OCR_H * 2), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        cv2.putText(big, pt[i], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
        rows_im.append(big)
    while len(rows_im) % 2:
        rows_im.append(np.zeros_like(rows_im[0]))
    grid = np.vstack([np.hstack(rows_im[i : i + 2]) for i in range(0, len(rows_im), 2)])
    cv2.imwrite(str(out_dir / "preview_vn_lp.png"), grid)
    print(f"[vn_lp] Đóng gói {len(px)} biển VN + {len(char_xs)} ô ký tự -> {out_dir}")
    return {"status": "ok", "plates": int(len(px)), "chars": int(len(char_xs))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=EXT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-vn", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lpr_ext_") as tmp:
        tmp_dir = Path(tmp)
        c74 = fetch_chars74k(args.out, tmp_dir, force=args.force)
        vn = {"status": "skipped", "reason": "flag"} if args.skip_vn else fetch_winter_vn_ocr(args.out, tmp_dir)

    summary = {"alphabet": ALPHABET, "chars74k": c74, "vn_lp": vn}
    (args.out / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    (args.out / "README.txt").write_text(
        "Dữ liệu ký tự & biển số ngoài (31 lớp 0-9 + A-Z bỏ I,J,O,Q,W)\n"
        f"- chars74k_31.npz: {c74['samples']} ký tự chữ in 32x32 xám ({c74['classes']}/31 lớp) từ Chars74K EnglishFnt.\n"
        f"- vn_lp: {vn}\n"
        "Kiểm tra preview_chars74k.png (và preview_vn_lp.png nếu có) trước khi train.\n",
        encoding="utf8",
    )
    print("\n=== TÓM TẮT Data/External ===")
    print(f"Chars74K: {c74['samples']} mẫu · {c74['classes']}/31 lớp · min/class={min(c74['per_class'].values())}")
    print(f"VN LP   : {vn}")


if __name__ == "__main__":
    main()
