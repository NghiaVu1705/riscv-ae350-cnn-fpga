#!/usr/bin/env python3
"""Tăng cường dữ liệu LPR: ảnh thật -> 10.000 khung PlateNet-T + 10.000 crop OCR CTC 160×48.

Mỗi mẫu là một "lần chụp ảo" bằng camera DVP của board (xem camera.py):
  PlateNet-T    10.000 khung 4:3 (320×240) quanh biển, box biến đổi chính xác theo
                homography, kèm ~6% khung âm tính (không biển) làm hard negative.
  PlateOCR_CTC  10.000 crop biển 160×48 xám (hộp phát hiện lệch -> xoay/phối cảnh ->
                suy giảm camera -> resize 160×48), đóng gói plates_ctc.npz để train CTC
                trực tiếp cả biển 1 dòng & 2 dòng mà không cần tách ô ký tự.

Nguyên tắc chống tự lừa mình:
  * chỉ dùng ảnh thuộc các fold được chọn (mặc định fold 2-4 = train); fold test/val tuyệt
    đối không được dùng để sinh mẫu — có kiểm tra rò rỉ sau khi sinh;
  * tất định: mỗi mẫu có seed = md5(seed|loại|id) -> chạy lại ra đúng từng điểm ảnh;
  * không lật ngang, không xoay lớn, biển không bao giờ bị cắt dở.

Dùng:
    .venv/bin/python augment.py --overwrite           # 10.000 khung + 10.000 crop OCR (fold 2-4)
    .venv/bin/python augment.py --folds 0,1,2,3,4     # huấn luyện sản phẩm: dùng TẤT CẢ ảnh
Kết quả: Data/Aug/ (plate/, ocr/plates_ctc.npz, preview_*, _report.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import camera as C
from camera import (Source, apply_h, degrade, group_rects, logu, make_rng, quad_inside,
                    rect_from_norm, rect_h, rect_iou, rect_w, transform_rect, warp_quad,
                    window_quad)
from common import (ALPHABET, CLASS_OF, CTC_BLANK, DATA, N_CTC_CLASS, OCR_H, OCR_T, OCR_W,
                    OcrRec, PlateRec, load_ocr, load_plate, parse_folds)

import imutil                                         # dùng khi bật tuỳ chọn --cut-tiles

VERSION = "aug-3.1-ctc48"


@dataclass
class AugCfg:
    seed: int = 2601
    target: int = 10000                # số khung PlateNet-T
    ocr_target: int = 10000            # số crop OCR 160×48 cho PlateOCR_CTC
    neg_frac: float = 0.06             # tỉ lệ khung không có biển
    sev_lo: float = 0.0                # độ nặng suy giảm: U(sev_lo, sev_hi)
    sev_hi: float = 1.0
    h_min: float = 18.0                # chiều cao hộp biển trong khung (px)
    h_max: float = 52.0
    roi_w: int = OCR_W                 # 160
    roi_h: int = OCR_H                 # 48
    det_jitter: float = 1.0            # độ lệch hộp phát hiện (0 = hộp đúng; dùng cho test)
    geo_jitter: float = 1.0            # xoay/phối cảnh cửa sổ OCR
    min_corr: float = 0.60             # cổng "còn đọc được": tương quan nét chữ tối thiểu
    min_energy: float = 0.25           # ... và tỉ lệ năng lượng nét tối thiểu
    min_edge: float = 30.0             # crop OCR 160×48: độ mạnh biên tối thiểu
    min_contrast: float = 50.0         # ... và tương phản p95-p5
    min_tile_edge: float = 40.0
    min_tile_contrast: float = 45.0
    jpeg_quality: int = 95
    splitter: str = "v1"
    cut_tiles: bool = False            # chỉ bật khi muốn xuất thêm tiles 24×24 cũ
    view: C.ViewCfg = field(default_factory=C.ViewCfg)


def _cut_tiles(roi: np.ndarray, xs: np.ndarray, rng) -> List[np.ndarray]:
    interp = [cv2.INTER_LANCZOS4, cv2.INTER_LINEAR, cv2.INTER_AREA][
        int(rng.choice(3, p=[0.5, 0.3, 0.2]))]
    tiles = []
    for a, b in zip(xs[:-1], xs[1:]):
        x0 = int(math.floor(a))
        x1 = max(x0 + 1, int(math.ceil(b)))
        tiles.append(cv2.resize(roi[:, x0:x1], (24, 24), interpolation=interp))
    return tiles


def tile_ok(tile: np.ndarray, cfg: AugCfg) -> bool:
    g = tile.astype(np.float32)
    contrast = float(np.percentile(g, 95) - np.percentile(g, 5))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.mean(np.hypot(gx, gy))) >= cfg.min_tile_edge and contrast >= cfg.min_tile_contrast


def make_roi(src: Source, rec: dict, rng, cfg: AugCfg) -> Optional[dict]:
    """1 biển -> ROI 160×48 xám cho PlateOCR_CTC (giữ cả 1 dòng & 2 dòng)."""
    W, H = src.W, src.H
    bx0, by0, bx1, by1 = rect_from_norm(rec["box"], W, H)
    bw, bh = bx1 - bx0, by1 - by0
    if bw < 6 or bh < 4:
        return None
    is2 = (bw / max(1.0, bh)) < 1.65
    if cfg.h_min < cfg.h_max:
        h_lo = max(cfg.h_min, 26.0) if is2 else cfg.h_min
        h_hi = max(cfg.h_max, h_lo + 4.0)
        hpx = logu(rng, h_lo, h_hi)
    else:
        hpx = cfg.h_min
    scale = min(hpx / bh, 1.0)
    quad = None
    for attempt in range(14):
        k = 0.8 ** attempt
        mx, my = rng.uniform(0.25, 0.65) * bw * k, rng.uniform(0.35, 1.00) * bh * k
        ww, wh = bw + 2 * mx, bh + 2 * my
        cx = (bx0 + bx1) / 2 + rng.uniform(-0.15, 0.15) * mx
        cy = (by0 + by1) / 2 + rng.uniform(-0.15, 0.15) * my
        gj = cfg.geo_jitter if attempt < 10 else 0.0
        if gj <= 0:
            theta = 0.0
        elif rng.random() < 0.85:
            theta = float(np.clip(rng.normal(0.0, 4.0 * gj), -12.0 * gj, 12.0 * gj))
        else:
            theta = float(rng.uniform(-22.0 * gj, 22.0 * gj))
        persp = np.clip(rng.normal(0, 0.015 * gj + 1e-9, (4, 2)), -0.035 * gj, 0.035 * gj)
        q = window_quad(cx, cy, ww, wh, theta, persp)
        if quad_inside(q, W, H):
            quad = q
            break
    if quad is None:
        ml, mr = min(0.3 * bw, bx0), min(0.3 * bw, W - bx1)
        mt, mb = min(0.4 * bh, by0), min(0.4 * bh, H - by1)
        x0, x1, y0, y1 = bx0 - ml, bx1 + mr, by0 - mt, by1 + mb
        ww, wh, theta = x1 - x0, y1 - y0, 0.0
        quad = window_quad((x0 + x1) / 2, (y0 + y1) / 2, ww, wh, 0.0, np.zeros((4, 2)))
    out_w, out_h = max(24, int(round(ww * scale))), max(16, int(round(wh * scale)))
    clean_bgr, Hm = warp_quad(src, quad, out_w, out_h)
    T = transform_rect(Hm, (bx0, by0, bx1, by1))
    tw, th = rect_w(T), rect_h(T)
    det, j = T, cfg.det_jitter
    for _ in range(8):
        sx, sy = 1 + j * rng.uniform(-0.06, 0.12), 1 + j * rng.uniform(-0.06, 0.14)
        ccx = (T[0] + T[2]) / 2 + j * rng.uniform(-0.05, 0.05) * tw
        ccy = (T[1] + T[3]) / 2 + j * rng.uniform(-0.06, 0.06) * th
        cand = (ccx - tw * sx / 2, ccy - th * sy / 2, ccx + tw * sx / 2, ccy + th * sy / 2)
        if rect_iou(cand, T) >= 0.65:
            det = cand
            break
    dx0, dy0 = max(0, int(math.floor(det[0]))), max(0, int(math.floor(det[1])))
    dx1, dy1 = min(out_w, int(math.ceil(det[2]))), min(out_h, int(math.ceil(det[3])))
    if dx1 - dx0 < 6 or dy1 - dy0 < 4:
        return None
    sev0 = float(rng.uniform(cfg.sev_lo, cfg.sev_hi))
    interp = [cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_NEAREST][
        int(rng.choice(4, p=[0.45, 0.25, 0.20, 0.10]))]
    roi = None
    corr = 1.0
    sev = 0.0
    k = 0
    for k in range(4):
        sev = sev0 * (0.7 ** k) if sev0 > 0 else 0.0
        deg = degrade(clean_bgr, rng, sev) if sev > 0 else clean_bgr
        corr, en = C.retain_score(deg, clean_bgr, (dx0, dy0, dx1, dy1), pad=0)
        if sev > 0 and not (corr >= cfg.min_corr and en >= cfg.min_energy):
            continue
        cand = cv2.resize(cv2.cvtColor(deg, cv2.COLOR_BGR2GRAY)[dy0:dy1, dx0:dx1],
                          (cfg.roi_w, cfg.roi_h), interpolation=interp)
        g32 = cand.astype(np.float32)
        gx, gy = cv2.Sobel(g32, cv2.CV_32F, 1, 0), cv2.Sobel(g32, cv2.CV_32F, 0, 1)
        edge = float(np.mean(np.hypot(gx, gy)))
        contrast = float(np.percentile(g32, 95) - np.percentile(g32, 5))
        if sev <= 0 or (edge >= cfg.min_edge and contrast >= cfg.min_contrast):
            roi = cand
            break
    if roi is None:
        return None

    gt = auto = None
    if cfg.cut_tiles:
        text = rec["text"]
        sp = np.asarray(rec.get("splits") or [], np.float64)
        if len(sp) == len(text) + 1:
            uv = apply_h(Hm, np.c_[bx0 + sp * bw, np.full(len(sp), (by0 + by1) / 2)])
            u = np.clip((uv[:, 0] - dx0) / (dx1 - dx0) * cfg.roi_w, 0.0, float(cfg.roi_w))
            if np.all(np.diff(u) >= 1.5):
                gt = _cut_tiles(roi, u, rng)
        auto_sp = imutil.SPLITTERS[cfg.splitter](Image.fromarray(roi))
        if len(auto_sp) - 1 == len(text):
            auto = _cut_tiles(roi, np.asarray(auto_sp, np.float64) * cfg.roi_w, rng)

    return {"roi": roi, "gt": gt, "auto": auto, "sev": sev, "hpx": float(bh * scale),
            "theta": theta, "det_iou": rect_iou(det, T), "retain": corr, "relaxed": int(k > 0)}


def build_tasks(plates: List[PlateRec], ocr: List[OcrRec], folds: List[int],
                cfg: AugCfg, only_stems=None) -> Tuple[List[dict], dict]:
    sel = [p for p in plates if p.fold in folds and p.boxes
           and (only_stems is None or p.stem in only_stems)]
    if not sel:
        raise SystemExit(f"Không có ảnh đã gán nào trong fold {folds}. "
                         f"Hãy gán nhãn trước (hoặc chọn --folds khác).")
    sel.sort(key=lambda p: p.stem)
    rng = make_rng(cfg.seed, "plan")
    order = [int(i) for i in rng.permutation(len(sel))]
    base, rem = divmod(cfg.target, len(sel))
    neg_ids = set(int(i) for i in rng.choice(
        cfg.target, size=min(cfg.target, int(round(cfg.neg_frac * cfg.target))), replace=False))
    tasks: Dict[str, dict] = {}
    cur = 0
    for rank, idx in enumerate(order):
        p, n = sel[idx], base + (1 if rank < rem else 0)
        ids = list(range(cur, cur + n))
        cur += n
        tasks[p.stem] = {"stem": p.stem, "path": str(p.path), "fold": p.fold,
                         "boxes": p.boxes, "ids": ids,
                         "neg": [i for i in ids if i in neg_ids], "ocr": []}
    osel = sorted([o for o in ocr if o.stem in tasks], key=lambda o: o.plate_file)
    if osel and cfg.ocr_target > 0:
        orng = make_rng(cfg.seed, "plan-ocr")
        oorder = [int(i) for i in orng.permutation(len(osel))]
        ob, orem = divmod(cfg.ocr_target, len(osel))
        cur = 0
        for rank, idx in enumerate(oorder):
            o, n = osel[idx], ob + (1 if rank < orem else 0)
            tasks[o.stem]["ocr"].append({"plate_file": o.plate_file, "box": o.box,
                                         "text": o.text, "splits": o.splits,
                                         "ids": list(range(cur, cur + n))})
            cur += n
    info = {"n_src": len(sel), "n_ocr_rec": len(osel), "n_neg": len(neg_ids),
            "src_digest": hashlib.md5("|".join(f"{p.stem}:{p.fold}" for p in sel).encode()).hexdigest()[:12]}
    return list(tasks.values()), info


def degrade_gated(clean, rects, sev0: float, seed, key: tuple, cfg: AugCfg):
    relaxed = 0
    for k in range(4):
        sev = sev0 * (0.7 ** k)
        frame = C.degrade(clean, make_rng(seed, "deg", *key, k), sev) if sev > 0 else clean
        rs = [C.retain_score(frame, clean, r) for r in rects]
        if sev <= 0 or all(c >= cfg.min_corr * 0.8 and e >= cfg.min_energy for c, e in rs):
            return frame, sev, relaxed
        relaxed = 1
    return None if rects else (frame, sev, relaxed)


def _gen_frame(src: Source, rects, groups, is_neg: bool, fid: int, cfg: AugCfg):
    view, attempt = None, 0
    while view is None and attempt < 12:
        rng = make_rng(cfg.seed, "frame", fid, attempt)
        view = (C.sample_negative if is_neg else C.sample_view)(
            rng, src.W, src.H, rects, groups, cfg.view)
        attempt += 1
    if view is None and is_neg:
        return _gen_frame(src, rects, groups, False, fid, cfg)
    if view is None:
        return None
    clean = C.render_view(src, view, None, 0.0)
    sev0 = float(make_rng(cfg.seed, "sev", fid).uniform(cfg.sev_lo, cfg.sev_hi))
    g = degrade_gated(clean, [view.rects_frame[i] for i in view.kept], sev0, cfg.seed, (fid,), cfg)
    if g is None:
        return None
    return view, g[0], g[1], g[2]


def process_source(args) -> dict:
    task, cfg_d, out_dir = args
    cfg = AugCfg(**{**cfg_d, "view": C.ViewCfg(**cfg_d["view"])})
    out = Path(out_dir)
    src = Source(Path(task["path"]))
    rects = [rect_from_norm(b, src.W, src.H) for b in task["boxes"]]
    groups = group_rects(rects)
    neg = set(task["neg"])
    res = {"stem": task["stem"], "fold": task["fold"], "frames": [], "rois": [],
           "ctc": [], "gt": [], "auto": [], "fail_frames": 0, "fail_rois": 0, "tiles_dropped": 0}
    for fid in task["ids"]:
        g = _gen_frame(src, rects, groups, fid in neg, fid, cfg)
        if g is None:
            res["fail_frames"] += 1
            continue
        view, frame, sev, relaxed = g
        boxes = view.boxes_norm()
        name = f"aug_{fid:06d}"
        cv2.imwrite(str(out / "plate" / "images" / f"{name}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        (out / "plate" / "labels" / f"{name}.txt").write_text(
            "".join("0 %.6f %.6f %.6f %.6f\n" % b for b in boxes))
        mw = min((b[2] * C.FRAME_W for b in boxes), default=0.0)
        mh = min((b[3] * C.FRAME_H for b in boxes), default=0.0)
        res["frames"].append((fid, task["stem"], task["fold"], int(view.negative),
                              round(view.f, 4), round(view.theta, 2), round(sev, 3),
                              len(boxes), round(mw, 1), round(mh, 1), relaxed))
    for rec in task["ocr"]:
        for rid in rec["ids"]:
            r = None
            for attempt in range(8):
                r = make_roi(src, rec, make_rng(cfg.seed, "roi", rid, attempt), cfg)
                if r is not None:
                    break
            if r is None:
                res["fail_rois"] += 1
                continue
            cv2.imwrite(str(out / "ocr" / "rois" / f"roi_{rid:06d}.png"), r["roi"])
            text = rec["text"]
            res["ctc"].append((rid, r["roi"], text, task["fold"], rec["plate_file"]))
            if cfg.cut_tiles:
                for kind, key in (("gt", "gt"), ("auto", "auto")):
                    if r[key] is not None:
                        for pos, tile in enumerate(r[key]):
                            if not tile_ok(tile, cfg):
                                res["tiles_dropped"] += 1
                                continue
                            res[kind].append((tile, CLASS_OF[text[pos]], rid, pos, task["fold"]))
            res["rois"].append((rid, rec["plate_file"], text, task["fold"], round(r["hpx"], 1),
                                round(r["sev"], 3), round(r["theta"], 2),
                                round(r["det_iou"], 3), int(r["gt"] is not None),
                                int(r["auto"] is not None), r["relaxed"], round(r["retain"], 3)))
    return res


def _preview_frames(out: Path, rows, n: int) -> None:
    tiles = []
    for r in rows[:: max(1, len(rows) // n)][:n]:
        fid = r[0]
        im = cv2.imread(str(out / "plate" / "images" / f"aug_{fid:06d}.jpg"))
        for ln in (out / "plate" / "labels" / f"aug_{fid:06d}.txt").read_text().splitlines():
            _, cx, cy, w, h = (float(x) for x in ln.split())
            cv2.rectangle(im, (int((cx - w / 2) * C.FRAME_W), int((cy - h / 2) * C.FRAME_H)),
                          (int((cx + w / 2) * C.FRAME_W), int((cy + h / 2) * C.FRAME_H)),
                          (60, 230, 90), 1)
        cv2.putText(im, f"#{fid}{' NEG' if r[3] else ''} f={r[4]:.2f} sev={r[6]:.1f}", (4, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(im)
    if not tiles:
        return
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows_ = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out / "preview_frames.jpg"), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _preview_rois(out: Path, rows, n: int) -> None:
    ims = []
    for r in rows[:: max(1, len(rows) // n)][:n]:
        roi = cv2.imread(str(out / "ocr" / "rois" / f"roi_{r[0]:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if roi is None:
            continue
        big = cv2.cvtColor(cv2.resize(roi, (OCR_W * 3, OCR_H * 3), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)
        tag = f"{r[2]} · h={r[4]} · sev={r[5]:.1f}"
        cv2.rectangle(big, (0, 0), (len(tag) * 8 + 8, 18), (0, 0, 0), -1)
        cv2.putText(big, tag, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1)
        ims.append(big)
    if not ims:
        return
    while len(ims) % 2:
        ims.append(np.zeros_like(ims[0]))
    grid = np.vstack([np.hstack(ims[i:i + 2]) for i in range(0, len(ims), 2)])
    cv2.imwrite(str(out / "preview_rois.png"), grid)


def qa_gates(out: Path, cfg: AugCfg, frame_rows, roi_rows, folds, plates, fails) -> dict:
    problems = []
    bad_lab = n_box = 0
    for r in frame_rows:
        lab = out / "plate" / "labels" / f"aug_{r[0]:06d}.txt"
        lines = [ln for ln in lab.read_text().splitlines() if ln.strip()]
        n_box += len(lines)
        if int(r[3]) and lines:
            problems.append(f"khung âm tính #{r[0]} lại có nhãn")
        if not int(r[3]) and not lines:
            problems.append(f"khung dương #{r[0]} không có nhãn")
        for ln in lines:
            _, cx, cy, w, h = (float(x) for x in ln.split())
            if not (w > 0 and h > 0 and cx - w / 2 >= -1e-5 and cy - h / 2 >= -1e-5
                    and cx + w / 2 <= 1 + 1e-5 and cy + h / 2 <= 1 + 1e-5):
                bad_lab += 1
    if bad_lab:
        problems.append(f"{bad_lab} box nằm ngoài khung / suy biến")
    leaked = sorted({r[1] for r in frame_rows if r[2] not in folds})
    leaked_rois = sorted({r[1] for r in roi_rows if r[3] not in folds})
    if leaked or leaked_rois:
        problems.append(f"RÒ RỈ: mẫu sinh từ fold ngoài {folds}: {leaked[:5]} {leaked_rois[:5]}")
    allowed = {p.stem for p in plates if p.fold in folds}
    if any(r[1] not in allowed for r in frame_rows):
        problems.append("có khung sinh từ ảnh không thuộc fold được chọn")
    if fails["frames"] > 0.01 * cfg.target:
        problems.append(f"{fails['frames']} khung không dựng được (>1%)")
    repro_ok = True
    rng = np.random.default_rng(0)
    pos = [r for r in frame_rows if True]
    for r in [pos[int(i)] for i in rng.choice(len(pos), size=min(4, len(pos)), replace=False)]:
        fid, stem = r[0], r[1]
        p = next((q for q in plates if q.stem == stem), None)
        if p is None:
            continue
        src = Source(p.path)
        rects = [rect_from_norm(b, src.W, src.H) for b in p.boxes]
        g = _gen_frame(src, rects, group_rects(rects), bool(r[3]), fid, cfg)
        if g is None:
            repro_ok = False
            continue
        ok_, buf = cv2.imencode(".jpg", g[1], [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        if buf.tobytes() != (out / "plate" / "images" / f"aug_{fid:06d}.jpg").read_bytes():
            repro_ok = False
    if not repro_ok:
        problems.append("KHÔNG tái lập được (dựng lại khác file đã ghi)")
    return {"problems": problems, "boxes": n_box, "reproducible": repro_ok,
            "leaked_sources": leaked + leaked_rois}


def export_real_eval_npz(data_root: Path, out: Path) -> Dict[str, int]:
    """Đóng gói các crop thật nguyên bản (không tăng cường) theo từng split train/val/test."""
    plates = load_plate(data_root)
    p_by_stem = {p.stem: p for p in plates}
    ocr = load_ocr(data_root, plates)
    buckets: Dict[str, list] = {"train": [], "val": [], "test": []}
    for o in ocr:
        p = p_by_stem.get(o.stem)
        if p is None:
            continue
        crop_p = data_root / "OCR" / "plates" / o.plate_file
        if crop_p.exists():
            im = cv2.imread(str(crop_p), cv2.IMREAD_GRAYSCALE)
        else:
            pil = imutil.crop_norm(p.path, *o.box)
            im = np.asarray(pil.convert("L"), np.uint8) if pil is not None else None
        if im is None or im.size == 0:
            continue
        interp = cv2.INTER_AREA if im.shape[1] > OCR_W else cv2.INTER_LINEAR
        roi = cv2.resize(im, (OCR_W, OCR_H), interpolation=interp)
        ar = (o.box[2] * p.width) / max(1.0, o.box[3] * p.height) if p.width and p.height else (im.shape[1] / max(1, im.shape[0]))
        is2 = int(ar < 1.65)
        buckets[p.split].append((roi, o.text, o.stem, o.plate_file, o.fold, is2))

    (out / "ocr").mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for sp, items in buckets.items():
        X = np.stack([it[0] for it in items]).astype(np.uint8) if items else np.zeros((0, OCR_H, OCR_W), np.uint8)
        np.savez_compressed(
            out / "ocr" / f"{sp}_real_160x48.npz",
            x=X,
            text=np.array([it[1] for it in items]),
            stem=np.array([it[2] for it in items]),
            plate_file=np.array([it[3] for it in items]),
            fold=np.array([it[4] for it in items], dtype=np.int8),
            is_2line_est=np.array([it[5] for it in items], dtype=np.uint8),
            alphabet=np.array(ALPHABET),
            blank=np.int8(CTC_BLANK),
        )
        counts[sp] = len(items)
    return counts


def export_plate_cam_eval(
    data_root: Path,
    out: Path,
    seed: int = 7,
    scales: Tuple[float, ...] = (0.15, 0.25, 0.35),
    sevs: Tuple[float, ...] = (0.0, 0.8),
) -> Dict[str, dict]:
    """Xuất val_cam (fold 1) & test_cam (fold 0) dạng khung 4:3 (320×240) khớp camera DVP thật.

    Tránh bẫy resize trực tiếp ảnh điện thoại dọc 3:4/9:16 về 160×128 (làm dẹt biển 2,5x).
    """
    plates = load_plate(data_root)
    acfg = AugCfg(seed=seed)
    summary: Dict[str, dict] = {}
    for split_name, fold_id in (("val_cam", 1), ("test_cam", 0)):
        sub = sorted([p for p in plates if p.fold == fold_id and p.boxes], key=lambda p: p.stem)
        sdir = out / "plate" / split_name
        if sdir.exists():
            shutil.rmtree(sdir)
        (sdir / "images").mkdir(parents=True, exist_ok=True)
        (sdir / "labels").mkdir(parents=True, exist_ok=True)
        clean_list: List[str] = []
        cam_list: List[str] = []
        rows: List[tuple] = []
        idx_map = {"clean": 0, "cam": 0}

        for p in sub:
            src = Source(p.path)
            rects = [rect_from_norm(b, src.W, src.H) for b in p.boxes]
            groups = group_rects(rects)
            for gi in range(len(groups)):
                for f in scales:
                    v = C.fixed_view(src.W, src.H, rects, groups, gi, f)
                    if v is None or not v.kept:
                        continue
                    clean = C.render_view(src, v, None, 0.0)
                    boxes = v.boxes_norm()
                    for sev in sevs:
                        if sev <= 0:
                            frame, tag = clean, "clean"
                        else:
                            g = degrade_gated(
                                clean,
                                [v.rects_frame[i] for i in v.kept],
                                sev,
                                seed,
                                ("cameval", p.stem, gi, f),
                                acfg,
                            )
                            if g is None:
                                continue
                            frame, tag = g[0], "cam"
                        idx = idx_map[tag]
                        idx_map[tag] += 1
                        fname = f"{tag}_{idx:05d}"
                        cv2.imwrite(
                            str(sdir / "images" / f"{fname}.jpg"),
                            frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95],
                        )
                        (sdir / "labels" / f"{fname}.txt").write_text(
                            "".join("0 %.6f %.6f %.6f %.6f\n" % b for b in boxes)
                        )
                        rel = f"images/{fname}.jpg"
                        if tag == "clean":
                            clean_list.append(rel)
                        else:
                            cam_list.append(rel)
                        rows.append((fname, tag, p.stem, p.fold, p.session or p.stem, round(v.f, 4), sev, len(boxes)))

        (sdir / "clean.txt").write_text("".join(f"{r}\n" for r in clean_list))
        (sdir / "cam.txt").write_text("".join(f"{r}\n" for r in cam_list))
        (sdir / "manifest.tsv").write_text(
            "id\ttag\tsrc_stem\tfold\tsession\tf\tsev\tn_boxes\n"
            + "".join("\t".join(str(x) for x in r) + "\n" for r in rows)
        )
        (sdir / "dataset.yaml").write_text(
            "path: .\nval: clean.txt\ntest: cam.txt\nnc: 1\nnames:\n  - plate\n"
        )
        summary[split_name] = {"clean": len(clean_list), "cam": len(cam_list)}
    return summary


def run(data_root: Path, out: Path, folds: List[int], cfg: AugCfg, workers: int,
        preview: int, overwrite: bool, do_plate: bool = True, do_ocr: bool = True,
        only_stems=None, quiet: bool = False) -> dict:
    t0 = time.time()
    plates = load_plate(data_root)
    ocr = load_ocr(data_root, plates)
    synth_backup = None
    if out.exists():
        if not overwrite:
            raise SystemExit(f"{out} đã tồn tại — thêm --overwrite để ghi đè.")
        # Giữ lại ocr_synth/ nếu có khi chạy lại augment.py --overwrite
        sd = out / "ocr_synth"
        if sd.exists():
            synth_backup = out.parent / f"._tmp_ocr_synth_{os.getpid()}"
            if synth_backup.exists():
                shutil.rmtree(synth_backup)
            shutil.move(str(sd), str(synth_backup))
        shutil.rmtree(out)
    for sub in ("plate/images", "plate/labels", "ocr/rois"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if synth_backup is not None and synth_backup.exists():
        shutil.move(str(synth_backup), str(out / "ocr_synth"))

    if not do_plate:
        cfg.target = 0
    if not do_ocr:
        cfg.ocr_target = 0
    tasks, info = build_tasks(plates, ocr, folds, cfg, only_stems)
    if not quiet:
        print(f"[plan] {info['n_src']} ảnh nguồn (fold {folds}) -> {cfg.target} khung "
              f"({info['n_neg']} âm tính) + {cfg.ocr_target} crop OCR {cfg.roi_w}×{cfg.roi_h} từ {info['n_ocr_rec']} biển "
              f"· {workers} tiến trình")
    cfg_d = asdict(cfg)
    jobs = [(t, cfg_d, str(out)) for t in tasks]
    frame_rows, roi_rows, ctc_rows, gt, auto = [], [], [], [], []
    fails = {"frames": 0, "rois": 0}
    dropped = 0
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(process_source, jobs, chunksize=1):
            frame_rows += res["frames"]
            roi_rows += res["rois"]
            ctc_rows += res["ctc"]
            gt += res["gt"]
            auto += res["auto"]
            fails["frames"] += res["fail_frames"]
            fails["rois"] += res["fail_rois"]
            dropped += res["tiles_dropped"]
            done += 1
            if not quiet and (done % 25 == 0 or done == len(jobs)):
                print(f"  ... {done}/{len(jobs)} ảnh nguồn · {len(frame_rows)} khung · "
                      f"{len(roi_rows)} crop · {time.time() - t0:.0f}s", flush=True)
    frame_rows.sort()
    roi_rows.sort()
    ctc_rows.sort(key=lambda t: t[0])

    # ---- ghi chỉ mục ----
    (out / "plate" / "manifest.tsv").write_text(
        "id\tsrc_stem\tfold\tneg\tf\ttheta\tsev\tn_boxes\tmin_w\tmin_h\trelaxed\n" +
        "".join("\t".join(str(v) for v in r) + "\n" for r in frame_rows))
    (out / "plate" / "train.txt").write_text(
        "".join(f"images/aug_{r[0]:06d}.jpg\n" for r in frame_rows))
    (out / "plate" / "dataset.yaml").write_text(
        "path: .\ntrain: train.txt\nval: train.txt\nnc: 1\nnames:\n  - plate\n")
    (out / "ocr" / "manifest.tsv").write_text(
        "id\tplate_file\ttext\tfold\thpx\tsev\ttheta\tdet_iou\tgt_ok\tauto_ok\trelaxed\tretain\n" +
        "".join("\t".join(str(v) for v in r) + "\n" for r in roi_rows))

    # Đóng gói plates_ctc.npz để nạp thẳng vào PlateOCR_CTC
    X_ctc = np.stack([t[1] for t in ctc_rows]).astype(np.uint8) if ctc_rows else np.zeros((0, cfg.roi_h, cfg.roi_w), np.uint8)
    np.savez_compressed(
        out / "ocr" / "plates_ctc.npz",
        x=X_ctc,
        text=np.array([t[2] for t in ctc_rows]),
        fold=np.array([t[3] for t in ctc_rows], dtype=np.int8),
        plate_file=np.array([t[4] for t in ctc_rows]),
        rid=np.array([t[0] for t in ctc_rows], dtype=np.int32),
        alphabet=np.array(ALPHABET),
        blank=np.int8(CTC_BLANK),
    )

    if cfg.cut_tiles:
        for name, lst in (("gt", gt), ("auto", auto)):
            lst.sort(key=lambda t: (t[2], t[3]))
            np.savez_compressed(
                out / "ocr" / f"tiles_{name}.npz",
                x=np.stack([t[0] for t in lst]) if lst else np.zeros((0, 24, 24), np.uint8),
                y=np.array([t[1] for t in lst], np.int16),
                roi=np.array([t[2] for t in lst], np.int32),
                pos=np.array([t[3] for t in lst], np.int8),
                fold=np.array([t[4] for t in lst], np.int8),
                alphabet=np.array(ALPHABET))

    (out / "ocr" / "alphabet.json").write_text(json.dumps({
        "chars": ALPHABET, "n_class": len(ALPHABET), "ctc_blank": CTC_BLANK,
        "n_ctc_class": N_CTC_CLASS, "input_size": [cfg.roi_w, cfg.roi_h], "output_steps": OCR_T,
    }, indent=2))

    # ---- xem trước + QA ----
    if preview:
        if frame_rows:
            _preview_frames(out, frame_rows, preview)
        if roi_rows:
            _preview_rois(out, roi_rows, min(preview, 20))
    qa = qa_gates(out, cfg, frame_rows, roi_rows, folds, plates, fails) if frame_rows else {
        "problems": [], "boxes": 0, "reproducible": True, "leaked_sources": []}
    roi_ok = len(roi_rows)
    char_cnt = Counter(ch for r in roi_rows for ch in r[2])
    report = {
        "version": VERSION, "seconds": round(time.time() - t0, 1), "folds": folds,
        "cfg": {**asdict(cfg)}, "source": info,
        "frames": {"written": len(frame_rows), "negatives": sum(int(r[3]) for r in frame_rows),
                   "boxes": qa["boxes"], "failed": fails["frames"],
                   "severity_relaxed": round(sum(r[10] for r in frame_rows) / max(1, len(frame_rows)), 4),
                   "min_box_w_px": min((r[8] for r in frame_rows if not r[3]), default=None),
                   "plate_width_frac_median": float(np.median([r[4] for r in frame_rows if not r[3]]))
                   if any(not r[3] for r in frame_rows) else None},
        "ocr": {"rois": roi_ok, "plates_ctc": len(ctc_rows), "failed": fails["rois"],
                "severity_relaxed": round(sum(r[10] for r in roi_rows) / max(1, roi_ok), 4),
                "classes_covered": len(char_cnt),
                "class_counts_ctc": {c: int(char_cnt.get(c, 0)) for c in ALPHABET if char_cnt.get(c, 0) > 0}},
        "qa": qa,
    }
    (out / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out / "README.txt").write_text(
        f"Dữ liệu tăng cường ({VERSION}) — tạo bởi Software/Dataset/augment.py\n"
        f"Nguồn: ảnh thật fold {folds}. Seed {cfg.seed} (chạy lại ra đúng từng điểm ảnh).\n"
        "plate/               khung 320x240 + nhãn YOLO (0 cx cy w h) cho PlateNet-T\n"
        "plate/val_cam/       khung 4:3 (320x240) dựng từ fold 1 (clean.txt + cam.txt)\n"
        "plate/test_cam/      khung 4:3 (320x240) dựng từ fold 0 (clean.txt + cam.txt)\n"
        "ocr/rois/            crop biển 160x48 xám cho PlateOCR_CTC (1 dòng & 2 dòng)\n"
        "ocr/plates_ctc.npz   x[N,48,160] uint8, text[N], fold[N] — nạp thẳng train CTC\n"
        "ocr/*_real_160x48.npz ảnh crop thật nguyên bản chia theo train/val/test\n"
        "ocr_synth/           biển tổng hợp 31 lớp (bổ sung 17 chữ cái thiếu)\n"
        "KHÔNG dùng plate/ hay plates_ctc.npz làm tập test — test là ảnh thật ở fold 0.\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA, help="thư mục Data/ (có Plate/ và OCR/)")
    ap.add_argument("--out", type=Path, default=None, help="mặc định <data>/Aug")
    ap.add_argument("--folds", default="2,3,4", help="fold nguồn (2,3,4 = train; 0,1,2,3,4 = tất cả)")
    ap.add_argument("--target", type=int, default=10000, help="số khung PlateNet-T")
    ap.add_argument("--ocr-target", type=int, default=10000, help="số crop OCR PlateOCR_CTC")
    ap.add_argument("--neg-frac", type=float, default=0.06)
    ap.add_argument("--splitter", choices=["v1", "v2"], default="v1")
    ap.add_argument("--cut-tiles", action="store_true", help="xuất thêm tiles 24x24 cũ")
    ap.add_argument("--h-min", type=float, default=18.0)
    ap.add_argument("--h-max", type=float, default=52.0)
    ap.add_argument("--sev-lo", type=float, default=0.0)
    ap.add_argument("--sev-hi", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2601)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--preview", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-plate", action="store_true")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--only-cam-eval", action="store_true", help="chỉ tạo/cập nhật plate/{val_cam,test_cam}")
    a = ap.parse_args()
    out = a.out or (a.data / "Aug")
    if a.only_cam_eval:
        cam_cnts = export_plate_cam_eval(a.data, out)
        print(f"[cam_eval] {cam_cnts}")
        return
    cfg = AugCfg(seed=a.seed, target=a.target, ocr_target=a.ocr_target, neg_frac=a.neg_frac,
                 sev_lo=a.sev_lo, sev_hi=a.sev_hi, splitter=a.splitter, cut_tiles=a.cut_tiles,
                 h_min=a.h_min, h_max=a.h_max)
    rep = run(a.data, out, parse_folds(a.folds), cfg, a.workers, a.preview, a.overwrite,
              do_plate=not a.no_plate, do_ocr=not a.no_ocr)
    if not a.no_plate:
        cam_cnts = export_plate_cam_eval(a.data, out)
        rep["frames"]["cam_eval"] = cam_cnts
        print(f"[cam_eval] {cam_cnts}")
    if not a.no_ocr:
        real_cnts = export_real_eval_npz(a.data, out)
        rep["ocr"]["real_160x48"] = real_cnts
        print(f"[real_160x48] train={real_cnts['train']} · val={real_cnts['val']} · test={real_cnts['test']}")
    (out / "_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print("\n=== TÓM TẮT ===")
    print(json.dumps({k: rep[k] for k in ("seconds", "frames", "ocr")}, ensure_ascii=False, indent=1))
    if rep["qa"]["problems"]:
        print("\n!!! QA CÓ VẤN ĐỀ:")
        for p in rep["qa"]["problems"]:
            print("  -", p)
        sys.exit(2)
    print(f"\nQA OK (tái lập: {rep['qa']['reproducible']}, rò rỉ: 0). Ghi vào {out}")


if __name__ == "__main__":
    main()
