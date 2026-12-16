#!/usr/bin/env python3
"""Sinh biển số tổng hợp 160x48 (1 dòng & 2 dòng) phủ đều ĐỦ 31 LỚP cho PlateOCR_CTC.

Kết hợp 2 nguồn ký tự:
  * 65% font chữ in sạch trên hệ thống (Arial, Helvetica, Avenir, SFNS...) khớp tem biển thật;
  * 35% ký tự thật đã lọc font trang trí từ Chars74K EnglishFnt (Data/External/chars74k_31.npz),
    chia tách font_id (font_id % 5 == 0 dành riêng cho val_synth31, phần còn lại cho train).

Mỗi biển dựng trên nền thân xe tối + cản dưới + tem giấy có viền an toàn (không cắt mất chữ
khi xoay tới ±36°), qua suy giảm camera có cổng retain_score, rồi resize về đúng 160x48 xám.

Dùng:
    .venv/bin/python synth_plates.py --n-train 20000 --n-val 1000 --overwrite
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import camera as C
from common import ALPHABET, CLASS_OF, CTC_BLANK, DATA, OCR_H, OCR_W

LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"
DIGITS = "0123456789"

ALL_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/Avenir Next Condensed.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Optima.ttc",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def discover_fonts() -> Tuple[List[str], List[str]]:
    ok = []
    for p in ALL_FONT_CANDIDATES:
        if not Path(p).exists():
            continue
        try:
            ImageFont.truetype(p, 48, index=0)
            ok.append(p)
        except Exception:
            continue
    if not ok:
        raise RuntimeError("Không tìm thấy font hệ thống nào.")
    if len(ok) >= 5:
        val_fonts = [p for i, p in enumerate(ok) if i % 5 == 0]
        train_fonts = [p for i, p in enumerate(ok) if i % 5 != 0]
        return train_fonts, val_fonts
    return ok, ok


def sample_plate_spec(rng: np.random.Generator) -> Tuple[str, str, str, bool]:
    """Trả (text_clean, line1_disp, line2_disp, is_2line) phủ đều 31 lớp."""
    # Biển xe máy có 4 ký tự hàng trên và 5 số hàng dưới. Trộn cả
    # DD-LL và DD-LD, có dấu gạch hoặc khoảng trống và cặp số lặp.
    if rng.random() < 0.35:
        province = str(int(rng.integers(10, 100)))
        series = str(rng.choice(list(LETTERS)))
        series += str(rng.choice(list(LETTERS if rng.random() < 0.65 else DIGITS)))
        digits = rng.integers(0, 10, size=5)
        if rng.random() < 0.22:
            k = int(rng.integers(4))
            digits[k + 1] = digits[k]
        tail = "".join(map(str, digits))
        sep = "-" if rng.random() < 0.70 else ""
        return province + series + tail, province + sep + series, tail[:3] + "." + tail[3:], True
    is_2line = bool(rng.random() < 0.50)
    if rng.random() < 0.70:
        # Biển VN: 2 số + 1 chữ (trong 21 chữ) + 4 hoặc 5 số
        d = [DIGITS[int(rng.integers(10))] for _ in range(7)]
        if rng.random() < 0.22:
            c = DIGITS[int(rng.integers(10))]
            pos = int(rng.integers(2, 6))
            d[pos] = c
            d[pos + 1] = c
            if rng.random() < 0.4 and pos + 2 < 7:
                d[pos + 2] = c
        let = LETTERS[int(rng.integers(len(LETTERS)))]
        n_tail = 4 if rng.random() < 0.12 else 5
        tail = "".join(d[2 : 2 + n_tail])
        clean = f"{d[0]}{d[1]}{let}{tail}"
        if is_2line:
            l1 = f"{d[0]}{d[1]}{let}"
            l2 = f"{tail[:3]}.{tail[3:]}" if n_tail == 5 else f"{tail[:2]}.{tail[2:]}"
            return clean, l1, l2, True
        sep = "-" if rng.random() < 0.85 else ""
        dot = "." if rng.random() < 0.85 else ""
        tail_d = f"{tail[:3]}{dot}{tail[3:]}" if n_tail == 5 else f"{tail[:2]}{dot}{tail[2:]}"
        return clean, f"{d[0]}{d[1]}{let}{sep}{tail_d}", "", False

    ln = int(rng.integers(3, 9))
    chars = [ALPHABET[int(rng.integers(len(ALPHABET)))] for _ in range(ln)]
    if ln >= 4 and rng.random() < 0.25:
        k = int(rng.integers(ln - 1))
        chars[k + 1] = chars[k]
    clean = "".join(chars)
    if is_2line and ln >= 5:
        split = int(rng.integers(2, ln - 1))
        return clean, clean[:split], clean[split:], True
    return clean, clean, "", False


def _filter_clean_c74_fonts(x: np.ndarray, fids: np.ndarray) -> set[int]:
    """Loại bỏ các font rỗng nét, quá mảnh hoặc vỡ mảnh bất thường khỏi Chars74K."""
    good: set[int] = set()
    by_fid: Dict[int, List[int]] = {}
    for idx, fid in enumerate(fids.tolist()):
        by_fid.setdefault(int(fid), []).append(idx)
    for fid, idxs in by_fid.items():
        inks: List[float] = []
        ccs: List[int] = []
        for idx in idxs:
            bw = (x[idx] < 180).astype(np.uint8)
            inks.append(float(bw.mean()))
            ncc, _ = cv2.connectedComponents(bw, connectivity=8)
            ccs.append(int(ncc - 1))
        med_ink = float(np.median(inks))
        med_cc = float(np.median(ccs))
        if 0.12 <= med_ink <= 0.58 and med_cc <= 2.5:
            good.add(fid)
    return good


def _load_c74(c74_path: Optional[Path], is_val: bool):
    if c74_path is None or not c74_path.exists():
        return None
    z = np.load(c74_path)
    x_all, y_all, fids_all = z["x"], z["y"], z["font_id"]
    split_mask = (fids_all % 5 == 0) if is_val else (fids_all % 5 != 0)
    if not split_mask.any():
        split_mask = np.ones(len(y_all), dtype=bool)
    x_sp, y_sp, fids_sp = x_all[split_mask], y_all[split_mask], fids_all[split_mask]
    total_fonts = len(np.unique(fids_sp))

    good_fids = _filter_clean_c74_fonts(x_sp, fids_sp)
    filt_mask = np.isin(fids_sp, list(good_fids))
    # Đảm bảo mỗi lớp đều giữ đủ ít nhất 100 ký tự; nếu thiếu thì giữ lại từ toàn split
    use_fids = fids_sp[filt_mask]
    x_f, y_f = x_sp[filt_mask], y_sp[filt_mask]
    min_cls = min(int((y_f == c).sum()) for c in range(len(ALPHABET))) if len(y_f) else 0
    if min_cls < 100:
        x, y, fids = x_sp, y_sp, fids_sp
        kept_fonts = total_fonts
    else:
        x, y, fids = x_f, y_f, use_fids
        kept_fonts = len(good_fids)

    by_cls: Dict[int, List[int]] = {i: [] for i in range(len(ALPHABET))}
    for idx, c in enumerate(y.tolist()):
        by_cls[int(c)].append(idx)
    return x, fids, by_cls, kept_fonts, total_fonts


def _tight_glyph(g32: np.ndarray) -> np.ndarray:
    m = g32 < 200
    ys, xs = np.nonzero(m)
    if not len(xs):
        return g32
    return g32[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _render_c74_line(text: str, c74, rng: np.random.Generator, char_h: int) -> Image.Image:
    x_arr, fids, by_cls = c74[0], c74[1], c74[2]
    glyph_imgs = []
    anchor_fid = None
    for ch in text:
        if ch in ("-", "."):
            w_sep = max(6, int(round(char_h * (0.28 if ch == "-" else 0.16))))
            im = Image.new("L", (w_sep, char_h), 255)
            d = ImageDraw.Draw(im)
            if ch == "-":
                y0 = int(char_h * 0.48)
                t = max(2, char_h // 10)
                d.rectangle([1, y0, w_sep - 2, y0 + t], fill=0)
            else:
                r = max(2, char_h // 12)
                d.ellipse([w_sep // 2 - r, char_h - 2 * r - 1, w_sep // 2 + r, char_h - 1], fill=0)
            glyph_imgs.append(im)
            continue
        ci = CLASS_OF[ch]
        pool = by_cls[ci]
        if anchor_fid is None:
            idx = int(pool[int(rng.integers(len(pool)))])
            anchor_fid = int(fids[idx])
        else:
            same = [i for i in pool if int(fids[i]) == anchor_fid]
            idx = int(same[0]) if same and rng.random() < 0.7 else int(pool[int(rng.integers(len(pool)))])
        tg = _tight_glyph(x_arr[idx])
        gh, gw = tg.shape
        sc = char_h / max(1, gh)
        nw = max(4, int(round(gw * sc)))
        rz = cv2.resize(tg, (nw, char_h), interpolation=cv2.INTER_LINEAR)
        glyph_imgs.append(Image.fromarray(rz))
    gap = max(2, int(round(char_h * rng.uniform(0.10, 0.24))))
    tot_w = sum(g.width for g in glyph_imgs) + gap * max(0, len(glyph_imgs) - 1)
    line_im = Image.new("L", (max(8, tot_w), char_h), 255)
    cx = 0
    for g in glyph_imgs:
        line_im.paste(g, (cx, 0))
        cx += g.width + gap
    return line_im


def _render_pil_line(text: str, font: ImageFont.FreeTypeFont, ink_v: int, bg_rgb: tuple) -> Image.Image:
    tmp = Image.new("RGB", (10, 10))
    d = ImageDraw.Draw(tmp)
    bb = d.textbbox((0, 0), text, font=font)
    w, h = max(8, bb[2] - bb[0] + 6), max(8, bb[3] - bb[1] + 6)
    im = Image.new("RGB", (w, h), bg_rgb)
    d = ImageDraw.Draw(im)
    d.text((3 - bb[0], 3 - bb[1]), text, font=font, fill=(ink_v, ink_v, ink_v))
    return im


def _make_one_sample(
    sid: int,
    split: str,
    seed: int,
    fonts: List[str],
    c74,
) -> Optional[Tuple[np.ndarray, str, int, str]]:
    rng = C.make_rng(seed, split, sid)
    clean, l1, l2, is_2line = sample_plate_spec(rng)
    use_c74 = (c74 is not None) and (rng.random() < 0.35)
    src_tag = "chars74k" if use_c74 else "font"

    ink_v = int(rng.integers(10, 50))
    paper_base = int(rng.integers(175, 240))
    paper = (paper_base, paper_base - int(rng.integers(0, 8)), paper_base - int(rng.integers(0, 14)))

    if use_c74:
        unit_h = int(rng.integers(42, 62))
        l1_m = _render_c74_line(l1, c74, rng, unit_h)
        lines_m = [l1_m]
        if is_2line and l2:
            lines_m.append(_render_c74_line(l2, c74, rng, unit_h))
        gap_y = int(round(unit_h * rng.uniform(0.20, 0.42)))
        tw = max(m.width for m in lines_m)
        th = sum(m.height for m in lines_m) + (gap_y if len(lines_m) > 1 else 0)
        pad_x = int(rng.uniform(0.18, 0.45) * unit_h)
        if not is_2line and rng.random() < 0.40:
            pad_t_s = int(rng.uniform(0.18, 0.55) * unit_h)
            pad_b_s = int(rng.uniform(0.12, 0.35) * unit_h)
        else:
            pad_t_s = int(rng.uniform(0.14, 0.38) * unit_h)
            pad_b_s = int(rng.uniform(0.14, 0.38) * unit_h)
        sw, sh = tw + 2 * pad_x, th + pad_t_s + pad_b_s
        sticker = Image.new("RGB", (sw, sh), paper)
        cy = pad_t_s
        for m in lines_m:
            ox = (sw - m.width) // 2
            arr_m = np.asarray(m, dtype=np.float32) / 255.0
            arr_s = np.asarray(sticker, dtype=np.float32)
            patch = arr_s[cy : cy + m.height, ox : ox + m.width]
            ink_rgb = np.array([ink_v, ink_v, ink_v], dtype=np.float32)
            alpha = 1.0 - arr_m[..., None]
            arr_s[cy : cy + m.height, ox : ox + m.width] = patch * (1.0 - alpha) + ink_rgb * alpha
            sticker = Image.fromarray(np.clip(arr_s, 0, 255).astype(np.uint8))
            cy += m.height + gap_y
    else:
        fpath = fonts[int(rng.integers(len(fonts)))]
        unit_h = int(rng.integers(44, 68))
        font = ImageFont.truetype(fpath, unit_h, index=0)
        m1 = _render_pil_line(l1, font, ink_v, paper)
        lines_m = [m1]
        if is_2line and l2:
            lines_m.append(_render_pil_line(l2, font, ink_v, paper))
        gap_y = int(round(unit_h * rng.uniform(0.14, 0.36)))
        tw = max(m.width for m in lines_m)
        th = sum(m.height for m in lines_m) + (gap_y if len(lines_m) > 1 else 0)
        pad_x = int(rng.uniform(0.18, 0.48) * unit_h)
        if not is_2line and rng.random() < 0.40:
            pad_t_s = int(rng.uniform(0.18, 0.55) * unit_h)
            pad_b_s = int(rng.uniform(0.12, 0.35) * unit_h)
        else:
            pad_t_s = int(rng.uniform(0.14, 0.38) * unit_h)
            pad_b_s = int(rng.uniform(0.14, 0.38) * unit_h)
        sw, sh = tw + 2 * pad_x, th + pad_t_s + pad_b_s
        sticker = Image.new("RGB", (sw, sh), paper)
        cy = pad_t_s
        for m in lines_m:
            sticker.paste(m, ((sw - m.width) // 2, cy))
            cy += m.height + gap_y

    # Dựng nền thân xe rộng để khi xoay ±36° toàn bộ cửa sổ vẫn nằm gọn trong thân xe thật
    bg_pad = int(rng.uniform(0.85, 1.30) * max(sw, sh))
    pad_l = pad_r = bg_pad
    pad_t = pad_b = bg_pad
    CW, CH = sw + pad_l + pad_r, sh + pad_t + pad_b
    body_palettes = [
        (38, 40, 44), (150, 32, 34), (28, 82, 148), (35, 112, 56),
        (135, 138, 145), (28, 112, 108), (195, 140, 35), (200, 200, 205),
    ]
    bc = body_palettes[int(rng.integers(len(body_palettes)))]
    bc = tuple(int(np.clip(v + rng.integers(-18, 19), 0, 255)) for v in bc)
    scene = Image.new("RGB", (CW, CH), bc)
    draw = ImageDraw.Draw(scene)

    # Sọc decal / tản nhiệt / cản dưới giống ảnh xe mô hình thật
    if rng.random() < 0.45:
        stripe_c = body_palettes[int(rng.integers(len(body_palettes)))]
        sx0 = int(rng.uniform(0.15, 0.55) * CW)
        sw_st = max(8, int(rng.uniform(0.06, 0.20) * sw))
        draw.rectangle([sx0, 0, min(CW, sx0 + sw_st), pad_t + sh], fill=stripe_c)
    if rng.random() < 0.72:
        bumper_y = pad_t + sh + int(rng.uniform(0.0, 0.14) * sh)
        bv = int(rng.integers(12, 42))
        draw.rectangle([0, bumper_y, CW, CH], fill=(bv, bv, bv))
    if rng.random() < 0.60:
        grille_h = max(8, int(rng.uniform(0.25, 0.80) * sh))
        gv = int(rng.integers(14, 48))
        draw.rectangle([pad_l - int(0.15 * sw), max(0, pad_t - grille_h),
                        pad_l + int(1.15 * sw), pad_t], fill=(gv, gv, gv))
    scene.paste(sticker, (pad_l, pad_t))
    if rng.random() < 0.55:
        ev = int(rng.integers(45, 120))
        draw.rectangle([pad_l, pad_t, pad_l + sw - 1, pad_t + sh - 1], outline=(ev, ev, ev), width=1)
    scene_bgr = cv2.cvtColor(np.asarray(scene), cv2.COLOR_RGB2BGR)

    # Xoay + phối cảnh quanh tâm tem, rồi tính đúng AABB sau biến đổi để KHÔNG BAO GIỜ cắt chữ
    r_ang = rng.random()
    if r_ang < 0.65:
        theta = float(np.clip(rng.normal(0.0, 5.5), -14.0, 14.0))
    elif r_ang < 0.93:
        theta = float(rng.uniform(-28.0, 28.0))
    else:
        theta = float(rng.uniform(-36.0, 36.0))
    persp = np.clip(rng.normal(0.0, 0.025, (4, 2)), -0.06, 0.06)

    scx, scy = pad_l + sw * 0.5, pad_t + sh * 0.5
    src_ref = np.float64([[pad_l, pad_t], [pad_l + sw, pad_t],
                          [pad_l + sw, pad_t + sh], [pad_l, pad_t + sh]])
    dst_ref = C.window_quad(scx, scy, sw, sh, theta, persp)
    M_geo = cv2.getPerspectiveTransform(src_ref.astype(np.float32), dst_ref.astype(np.float32)).astype(np.float64)

    wx0, wy0 = float(dst_ref[:, 0].min()), float(dst_ref[:, 1].min())
    wx1, wy1 = float(dst_ref[:, 0].max()), float(dst_ref[:, 1].max())
    ww0, wh0 = max(1.0, wx1 - wx0), max(1.0, wy1 - wy0)

    cx0 = max(0.0, wx0 - rng.uniform(0.02, 0.22) * ww0)
    cx1 = min(float(CW), wx1 + rng.uniform(0.02, 0.22) * ww0)
    cy0 = max(0.0, wy0 - rng.uniform(0.02, 0.25) * wh0)
    cy1 = min(float(CH), wy1 + rng.uniform(0.02, 0.25) * wh0)
    cw_crop, ch_crop = max(8.0, cx1 - cx0), max(8.0, cy1 - cy0)

    hpx = C.logu(rng, 28.0, 56.0) if is_2line else C.logu(rng, 20.0, 48.0)
    if len(clean) == 9 and rng.random() < 0.6:
        # Close-up plates are downsampled from a much taller camera crop.
        hpx = C.logu(rng, 64.0, 180.0)
    sc = min(hpx / wh0, 1.0)
    out_w = max(24, int(round(cw_crop * sc)))
    out_h = max(16, int(round(ch_crop * sc)))

    S_crop = (np.diag([out_w / cw_crop, out_h / ch_crop, 1.0])
              @ np.array([[1.0, 0.0, -cx0], [0.0, 1.0, -cy0], [0.0, 0.0, 1.0]]))
    M_total = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]]) \
        @ S_crop @ M_geo @ np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    downscaled = cv2.warpPerspective(
        scene_bgr, M_total, (out_w, out_h),
        flags=cv2.INTER_AREA if sc < 0.8 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if split == "train":
        sev0 = float(rng.uniform(0.0, 0.20)) if rng.random() < 0.20 else float(rng.uniform(0.20, 0.90))
    else:
        sev0 = float(rng.uniform(0.0, 0.15)) if rng.random() < 0.20 else float(rng.uniform(0.15, 0.75))

    interp = [cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_NEAREST][
        int(rng.choice(4, p=[0.45, 0.25, 0.20, 0.10]))]

    for k in range(4):
        s_cur = sev0 * (0.7 ** k) if sev0 > 0 else 0.0
        deg = C.degrade(downscaled, rng, s_cur) if s_cur > 0 else downscaled
        if s_cur > 0:
            corr, en = C.retain_score(deg, downscaled, (0, 0, out_w, out_h), pad=0)
            if corr < 0.62 or en < 0.28:
                continue
        gray = cv2.cvtColor(deg, cv2.COLOR_BGR2GRAY)
        roi = cv2.resize(gray, (OCR_W, OCR_H), interpolation=interp)
        g32 = roi.astype(np.float32)
        gx, gy = cv2.Sobel(g32, cv2.CV_32F, 1, 0), cv2.Sobel(g32, cv2.CV_32F, 0, 1)
        edge = float(np.mean(np.hypot(gx, gy)))
        contrast = float(np.percentile(g32, 95) - np.percentile(g32, 5))
        if edge >= 28.0 and contrast >= 45.0:
            return roi, clean, int(is_2line), src_tag
    return None


def _worker(args):
    sid, split, seed, fonts, c74_path = args
    global _C74_CACHE
    key = (str(c74_path), split == "val")
    if key not in _C74_CACHE:
        _C74_CACHE[key] = _load_c74(Path(c74_path) if c74_path else None, is_val=(split == "val"))
    c74 = _C74_CACHE[key]
    for attempt in range(5):
        res = _make_one_sample(sid * 10 + attempt, split, seed, fonts, c74)
        if res is not None:
            return res
    return None


_C74_CACHE: dict = {}


def generate_split(n: int, split: str, seed: int, fonts: List[str], c74_path: Optional[Path],
                   workers: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c74_str = str(c74_path) if (c74_path and c74_path.exists()) else ""
    jobs = [(i, split, seed, fonts, c74_str) for i in range(n)]
    xs, texts, two_lines, srcs = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker, jobs, chunksize=64):
            if res is None:
                continue
            roi, txt, i2, src = res
            xs.append(roi)
            texts.append(txt)
            two_lines.append(i2)
            srcs.append(src)
    return (
        np.stack(xs).astype(np.uint8),
        np.array(texts),
        np.array(two_lines, dtype=np.uint8),
        np.array(srcs),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=None, help="mặc định <data>/Aug/ocr_synth")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=4201)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = args.out or (args.data / "Aug" / "ocr_synth")
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} đã tồn tại — thêm --overwrite để ghi đè.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    train_fonts, val_fonts = discover_fonts()
    c74_path = args.data / "External" / "chars74k_31.npz"
    c74_tr_meta = _load_c74(c74_path, is_val=False)
    c74_va_meta = _load_c74(c74_path, is_val=True)
    c74_info = {
        "train": {"kept": c74_tr_meta[3], "total": c74_tr_meta[4]} if c74_tr_meta else None,
        "val": {"kept": c74_va_meta[3], "total": c74_va_meta[4]} if c74_va_meta else None,
    }
    print(f"[synth] Fonts train={len(train_fonts)}, val={len(val_fonts)} · Chars74K={c74_info}")

    t0 = time.time()
    tx, tt, t2, ts = generate_split(args.n_train, "train", args.seed, train_fonts, c74_path, args.workers)
    vx, vt, v2, vs = generate_split(args.n_val, "val", args.seed + 999, val_fonts, c74_path, args.workers)

    np.savez_compressed(out / "train_synth_160x48.npz", x=tx, text=tt, is_2line=t2, source=ts,
                        alphabet=np.array(ALPHABET), blank=np.array(CTC_BLANK, dtype=np.int32))
    np.savez_compressed(out / "val_synth31_160x48.npz", x=vx, text=vt, is_2line=v2, source=vs,
                        alphabet=np.array(ALPHABET), blank=np.array(CTC_BLANK, dtype=np.int32))

    # Preview 24 mẫu (12 dòng đơn + 12 hai dòng)
    idx1 = [i for i, v in enumerate(t2.tolist()) if v == 0][:12]
    idx2 = [i for i, v in enumerate(t2.tolist()) if v == 1][:12]
    picks = idx1 + idx2
    cells = []
    for i in picks:
        big = cv2.cvtColor(cv2.resize(tx[i], (OCR_W * 3, OCR_H * 3), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)
        tag = f"{tt[i]} ({'2L' if t2[i] else '1L'}/{ts[i]})"
        cv2.rectangle(big, (0, 0), (len(tag) * 9 + 10, 20), (0, 0, 0), -1)
        cv2.putText(big, tag, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 240), 1)
        cells.append(big)
    while len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    if cells:
        grid = np.vstack([np.hstack(cells[i : i + 2]) for i in range(0, len(cells), 2)])
        cv2.imwrite(str(out / "preview_synth_ocr.png"), grid)

    tr_cnt = Counter(ch for t in tt.tolist() for ch in t)
    va_cnt = Counter(ch for t in vt.tolist() for ch in t)
    report = {
        "seconds": round(time.time() - t0, 1),
        "image_size": [OCR_W, OCR_H],
        "train_samples": int(len(tx)),
        "val_samples": int(len(vx)),
        "train_classes_covered": len(tr_cnt),
        "val_classes_covered": len(va_cnt),
        "train_min_per_class": min(tr_cnt.get(c, 0) for c in ALPHABET),
        "train_per_class": {c: int(tr_cnt.get(c, 0)) for c in ALPHABET},
        "val_per_class": {c: int(va_cnt.get(c, 0)) for c in ALPHABET},
        "train_sources": dict(Counter(ts.tolist())),
        "train_2line_frac": round(float(t2.mean()), 3),
        "train_lengths": dict(Counter(map(len, tt))),
        "val_lengths": dict(Counter(map(len, vt))),
        "mean_brightness": {"train": round(float(tx.mean()), 1), "val": round(float(vx.mean()), 1)},
        "filtered_c74_fonts": c74_info,
    }
    (out / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"[synth] Xong {len(tx)} train + {len(vx)} val ({OCR_W}x{OCR_H}) trong {report['seconds']}s · "
          f"31/31 lớp (min/lớp train = {report['train_min_per_class']}) · mean={report['mean_brightness']} -> {out}")


if __name__ == "__main__":
    main()
