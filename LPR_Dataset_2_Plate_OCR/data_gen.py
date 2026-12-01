#!/usr/bin/env python3
"""Leak-free training data generator for Plate OCR V2.

Generates two cached packs inside ready_160x48/generated_train/:
  1. train_chars74k_extra.npz (20,000 plates from external/chars74k_31.npz, STRICTLY font_id % 5 != 0)
  2. train_real_raw_aug.npz   (8,000 camera/tilt-augmented crops from real_raw/plates/, STRICTLY fold in {2, 3, 4})

Anti-leakage guarantees:
  - NEVER touches font_id % 5 == 0 (reserved for val_synth31).
  - NEVER touches fold 0 (test_real) or fold 1 (val_real).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from model import ALPHABET

ROOT = Path(__file__).resolve().parent
DIGITS = list("0123456789")
LETTERS = list(ALPHABET[10:])  # 21 valid letters
# Slightly emphasize historically harder letters while keeping all 21 well covered
HARD_LETTERS = {"V", "R", "N", "A", "H", "B", "U", "F", "K", "M", "X", "Y", "Z"}
LETTER_PROBS = np.array([1.35 if c in HARD_LETTERS else 1.0 for c in LETTERS], dtype=np.float64)
LETTER_PROBS /= LETTER_PROBS.sum()
CLASS_OF = {c: i for i, c in enumerate(ALPHABET)}


def crop_tight_glyph(g_u8: np.ndarray) -> np.ndarray:
    """Crop white border from 32x32 Chars74K glyph (dark ink on white 255 background)."""
    ink = g_u8 < 235
    ys, xs = np.where(ink)
    if len(ys) == 0:
        return g_u8
    y0, y1 = max(0, int(ys.min()) - 1), min(g_u8.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(g_u8.shape[1], int(xs.max()) + 2)
    return g_u8[y0:y1, x0:x1]


def build_glyph_bank(chars74k_path: Path) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, Dict[int, np.ndarray]]]:
    """Load strictly train-split Chars74K glyphs (font_id % 5 != 0)."""
    z = np.load(chars74k_path)
    x = z["x"]
    y = z["y"]
    fids = z["font_id"]

    mask = (fids % 5) != 0
    assert np.all(fids[mask] % 5 != 0), "Leakage detected: font_id % 5 == 0 in train glyphs!"
    assert int(mask.sum()) > 20000

    by_class: Dict[int, List[np.ndarray]] = {c: [] for c in range(31)}
    by_font: Dict[int, Dict[int, np.ndarray]] = {}

    for g, cls, fid in zip(x[mask], y[mask], fids[mask]):
        cls_i = int(cls)
        fid_i = int(fid)
        cropped = crop_tight_glyph(g)
        by_class[cls_i].append(cropped)
        by_font.setdefault(fid_i, {})[cls_i] = cropped

    # Keep fonts that have at least 20 distinct classes for coherent plate rendering
    good_fonts = {fid: cmap for fid, cmap in by_font.items() if len(cmap) >= 20}
    print(f"Loaded {int(mask.sum())} train Chars74K glyphs (font_id % 5 != 0), {len(good_fonts)} coherent fonts")
    return by_class, good_fonts


def sample_plate_string(rng: np.random.Generator) -> Tuple[str, int, str, str]:
    """Sample (clean_text, is_2line, top_render_str, bot_render_str)."""
    r = float(rng.random())
    is_2line = 1 if rng.random() < 0.48 else 0

    if r < 0.52:
        # Standard 8-char VN plate: DDLDDDDD
        d1, d2 = rng.choice(DIGITS, size=2)
        ltr = str(rng.choice(LETTERS, p=LETTER_PROBS))
        d3, d4, d5, d6, d7 = rng.choice(DIGITS, size=5)
        text = f"{d1}{d2}{ltr}{d3}{d4}{d5}{d6}{d7}"
        if is_2line:
            top = f"{d1}{d2}{ltr}" if rng.random() < 0.7 else f"{d1}{d2}-{ltr}"
            bot = f"{d3}{d4}{d5}.{d6}{d7}" if rng.random() < 0.75 else f"{d3}{d4}{d5}{d6}{d7}"
        else:
            sep = "-" if rng.random() < 0.65 else (" " if rng.random() < 0.5 else "")
            dot = "." if rng.random() < 0.65 else ""
            top = f"{d1}{d2}{ltr}{sep}{d3}{d4}{d5}{dot}{d6}{d7}"
            bot = ""
        return text, is_2line, top, bot

    if r < 0.68:
        # 7-char VN plate: DDLDDDD
        d1, d2 = rng.choice(DIGITS, size=2)
        ltr = str(rng.choice(LETTERS, p=LETTER_PROBS))
        d3, d4, d5, d6 = rng.choice(DIGITS, size=4)
        text = f"{d1}{d2}{ltr}{d3}{d4}{d5}{d6}"
        if is_2line:
            top = f"{d1}{d2}{ltr}"
            bot = f"{d3}{d4}.{d5}{d6}" if rng.random() < 0.6 else f"{d3}{d4}{d5}{d6}"
        else:
            sep = "-" if rng.random() < 0.65 else ""
            dot = "." if rng.random() < 0.5 else ""
            top = f"{d1}{d2}{ltr}{sep}{d3}{d4}{dot}{d5}{d6}"
            bot = ""
        return text, is_2line, top, bot

    # Letter-heavy arbitrary 3..8 char strings (trains all 21 letters in every position!)
    length = int(rng.choice([3, 4, 5, 6, 7, 8], p=[0.10, 0.12, 0.13, 0.15, 0.20, 0.30]))
    chars = []
    for _ in range(length):
        if rng.random() < 0.68:
            chars.append(str(rng.choice(LETTERS, p=LETTER_PROBS)))
        else:
            chars.append(str(rng.choice(DIGITS)))
    text = "".join(chars)
    if is_2line and length >= 4:
        split = max(2, min(length - 2, int(round(length * 0.42))))
        top = text[:split]
        bot = text[split:]
    else:
        is_2line = 0
        top = text
        bot = ""
    return text, is_2line, top, bot


def render_row(
    row_str: str,
    target_h: int,
    target_w: int,
    font_map: Dict[int, np.ndarray],
    by_class: Dict[int, List[np.ndarray]],
    rng: np.random.Generator,
    plate_bg: float,
    ink_val: float,
) -> np.ndarray:
    """Render a row of glyphs + optional '-' / '.' onto a plate strip [target_h, target_w]."""
    canvas = np.full((target_h, target_w), plate_bg, dtype=np.float32)
    n = len(row_str)
    if n == 0:
        return canvas

    # Relative widths: punctuation is narrower
    rel_w = [0.35 if ch in "-. " else 1.0 for ch in row_str]
    gap = float(rng.uniform(0.10, 0.24))
    pad_x = float(rng.uniform(0.03, 0.12)) * target_w
    avail_w = max(8.0, target_w - 2.0 * pad_x)
    total_units = sum(rel_w) + gap * max(0, n - 1)
    unit_w = avail_w / max(total_units, 1e-3)
    ch_h = int(round(target_h * float(rng.uniform(0.68, 0.90))))
    ch_h = max(8, min(target_h - 2, ch_h))
    y_base = (target_h - ch_h) // 2

    cur_x = pad_x
    for ch, rw in zip(row_str, rel_w):
        cw = max(2, int(round(unit_w * rw)))
        x0 = int(round(cur_x))
        x1 = min(target_w, x0 + cw)
        actual_w = x1 - x0
        if actual_w >= 2:
            if ch == "-":
                ym = target_h // 2
                th = max(1, ch_h // 8)
                canvas[max(0, ym - th) : min(target_h, ym + th), x0 : x1] = ink_val
            elif ch == ".":
                yb = min(target_h - 1, y_base + ch_h)
                r_dot = max(1, ch_h // 7)
                canvas[max(0, yb - 2 * r_dot) : yb, x0 : min(target_w, x0 + max(2, r_dot * 2))] = ink_val
            elif ch in CLASS_OF:
                cls_i = CLASS_OF[ch]
                if cls_i in font_map and rng.random() < 0.85:
                    g = font_map[cls_i]
                else:
                    lst = by_class[cls_i]
                    g = lst[int(rng.integers(0, len(lst)))]
                # Slight stroke dilation/erosion for font thickness diversity
                if rng.random() < 0.25:
                    k = np.ones((2, 2), np.uint8)
                    g = cv2.erode(g, k, iterations=1) if rng.random() < 0.5 else cv2.dilate(g, k, iterations=1)
                g_res = cv2.resize(g, (actual_w, ch_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                # Alpha blend ink onto plate_bg (g_res=0 is ink, 1 is bg)
                patch = ink_val + (plate_bg - ink_val) * g_res
                jitter_y = int(rng.integers(-1, 2))
                yy0 = max(0, min(target_h - ch_h, y_base + jitter_y))
                canvas[yy0 : yy0 + ch_h, x0:x1] = np.minimum(canvas[yy0 : yy0 + ch_h, x0:x1], patch)
        cur_x += unit_w * (rw + gap)
    return canvas


def warp_and_degrade_plate(
    plate_img: np.ndarray,
    rng: np.random.Generator,
    outer_bg: float,
    max_angle: float = 28.0,
) -> np.ndarray:
    """Embed plate onto outer background, apply realistic tilt/perspective/blur/lighting/pixelation."""
    h, w = plate_img.shape  # 48, 160
    # Optional dark border frame around plate
    if rng.random() < 0.55:
        bval = float(rng.uniform(15.0, 95.0))
        bw = int(rng.integers(1, 3))
        plate_img[:bw, :] = bval
        plate_img[-bw:, :] = bval
        plate_img[:, :bw] = bval
        plate_img[:, -bw:] = bval

    # Place on padded canvas so large rotations don't clip letters
    pad_y, pad_x = 24, 36
    H, W = h + 2 * pad_y, w + 2 * pad_x
    big = np.full((H, W), outer_bg, dtype=np.float32)
    big[pad_y : pad_y + h, pad_x : pad_x + w] = plate_img

    # Random perspective + rotation (heavier tail up to +-28 deg matching tilted bumper plates)
    if rng.random() < 0.85:
        if rng.random() < 0.25:
            ang = float(rng.uniform(-max_angle, max_angle))
        else:
            ang = float(rng.uniform(-10.0, 10.0))
        sx = float(rng.uniform(0.84, 1.06))
        sy = float(rng.uniform(0.84, 1.06))
        cx, cy = W * 0.5, H * 0.5
        m_rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        m_rot[0, 0] *= sx
        m_rot[0, 1] *= sx
        m_rot[1, 0] *= sy
        m_rot[1, 1] *= sy
        m_rot[0, 2] += float(rng.uniform(-8.0, 8.0))
        m_rot[1, 2] += float(rng.uniform(-5.0, 5.0))

        # Add perspective tilt on top of affine
        src_pts = np.float32([[pad_x, pad_y], [pad_x + w, pad_y], [pad_x + w, pad_y + h], [pad_x, pad_y + h]])
        ones = np.ones((4, 1), dtype=np.float32)
        dst_pts = (np.hstack([src_pts, ones]) @ m_rot.T).astype(np.float32)
        dst_pts[:, 0] += rng.uniform(-7.0, 7.0, size=4).astype(np.float32)
        dst_pts[:, 1] += rng.uniform(-4.5, 4.5, size=4).astype(np.float32)
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            big,
            H_mat,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=outer_bg,
        )
        # Tight crop around warped plate + random detection box margin jitter
        xs, ys = dst_pts[:, 0], dst_pts[:, 1]
        x0 = max(0, int(np.floor(xs.min())) - int(rng.integers(0, 10)))
        x1 = min(W, int(np.ceil(xs.max())) + int(rng.integers(0, 10)))
        y0 = max(0, int(np.floor(ys.min())) - int(rng.integers(0, 8)))
        y1 = min(H, int(np.ceil(ys.max())) + int(rng.integers(0, 8)))
        if (x1 - x0) >= 24 and (y1 - y0) >= 14:
            crop = warped[y0:y1, x0:x1]
        else:
            crop = warped[pad_y : pad_y + h, pad_x : pad_x + w]
        out = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_AREA)
    else:
        out = plate_img.copy()

    # Lighting gradient (shadow across plate)
    if rng.random() < 0.7:
        gx = np.linspace(float(rng.uniform(-28, 28)), float(rng.uniform(-28, 28)), 160, dtype=np.float32)[None, :]
        gy = np.linspace(float(rng.uniform(-18, 18)), float(rng.uniform(-18, 18)), 48, dtype=np.float32)[:, None]
        out = out + gx + gy

    # Downscale-upscale pixelation (matches low-res distant camera plates)
    if rng.random() < 0.45:
        dh = int(rng.integers(16, 40))
        dw = int(round(dh * (160.0 / 48.0)))
        small = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (160, 48), interpolation=cv2.INTER_LINEAR)

    # Mild Gaussian or horizontal motion blur
    br = float(rng.random())
    if br < 0.25:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=float(rng.uniform(0.5, 1.3)))
    elif br < 0.40:
        kl = int(rng.choice([3, 5]))
        ker = np.zeros((kl, kl), dtype=np.float32)
        ker[kl // 2, :] = 1.0 / kl
        out = cv2.filter2D(out, -1, ker)

    # Sensor noise
    if rng.random() < 0.65:
        out = out + rng.normal(0.0, float(rng.uniform(1.5, 7.5)), size=out.shape).astype(np.float32)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def generate_chars74k_pack(out_path: Path, n_samples: int, seed: int) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    by_class, good_fonts = build_glyph_bank(ROOT / "external" / "chars74k_31.npz")
    font_ids = sorted(good_fonts.keys())

    xs = np.empty((n_samples, 48, 160), dtype=np.uint8)
    texts: List[str] = []
    is_2lines = np.empty(n_samples, dtype=np.uint8)

    for i in range(n_samples):
        text, is_2l, top_s, bot_s = sample_plate_string(rng)
        fid = font_ids[int(rng.integers(0, len(font_ids)))]
        fmap = good_fonts[fid]

        plate_bg = float(rng.uniform(140.0, 242.0))
        ink_val = float(rng.uniform(5.0, max(35.0, plate_bg - 75.0)))
        outer_bg = float(rng.uniform(15.0, 155.0))

        if is_2l == 0:
            plate = render_row(top_s, 48, 160, fmap, by_class, rng, plate_bg, ink_val)
        else:
            top_h = int(rng.integers(21, 26))
            bot_h = 48 - top_h
            # Top row of 2-line plate is often centered slightly narrower
            top_w = int(rng.integers(100, 152)) if len(top_s) <= 4 else 160
            top_strip = render_row(top_s, top_h, top_w, fmap, by_class, rng, plate_bg, ink_val)
            top_full = np.full((top_h, 160), plate_bg, dtype=np.float32)
            ox = (160 - top_w) // 2 + int(rng.integers(-6, 7))
            ox = max(0, min(160 - top_w, ox))
            top_full[:, ox : ox + top_w] = top_strip
            bot_full = render_row(bot_s, bot_h, 160, fmap, by_class, rng, plate_bg, ink_val)
            plate = np.vstack([top_full, bot_full])

        xs[i] = warp_and_degrade_plate(plate, rng, outer_bg=outer_bg, max_angle=28.0)
        texts.append(text)
        is_2lines[i] = is_2l

    np.savez_compressed(
        out_path,
        x=xs,
        text=np.array(texts),
        is_2line=is_2lines,
    )
    print(f"Saved {out_path.name}: {xs.shape} in {time.perf_counter()-t0:.1f}s (2-line={is_2lines.mean()*100:.1f}%)")


def generate_real_raw_aug_pack(out_path: Path, n_samples: int, seed: int) -> None:
    """Generate clean-to-tilted realistic crops from high-res real_raw/plates/ (folds 2,3,4 ONLY)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    manifest_path = ROOT / "real_raw" / "split_manifest.tsv"
    with open(manifest_path, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    train_rows = [r for r in rows if int(r["fold"]) in {2, 3, 4}]
    assert len(train_rows) == 653, f"Expected 653 train_raw rows, got {len(train_rows)}"
    assert all(int(r["fold"]) in {2, 3, 4} for r in train_rows), "Fold leakage in real_raw!"

    # Load all 653 high-res grayscale images into memory (using np.fromfile for Unicode path safety)
    plates_dir = ROOT / "real_raw" / "plates"
    raw_imgs: List[np.ndarray] = []
    raw_texts: List[str] = []
    raw_folds: List[int] = []
    for r in train_rows:
        p = plates_dir / r["plate_file"]
        im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        assert im is not None, f"Failed to decode {p}"
        # Downscale very large crops to max side 320 for fast warping while keeping crisp detail
        h0, w0 = im.shape
        if max(h0, w0) > 320:
            sc = 320.0 / max(h0, w0)
            im = cv2.resize(im, (max(32, int(round(w0 * sc))), max(24, int(round(h0 * sc)))), interpolation=cv2.INTER_AREA)
        raw_imgs.append(im)
        raw_texts.append(str(r["text"]))
        raw_folds.append(int(r["fold"]))

    xs = np.empty((n_samples, 48, 160), dtype=np.uint8)
    texts: List[str] = []
    folds = np.empty(n_samples, dtype=np.int32)

    for i in range(n_samples):
        idx = int(rng.integers(0, len(raw_imgs)))
        im = raw_imgs[idx].astype(np.float32)
        h, w = im.shape

        # Random rotation up to +-40 deg (15% steep tail matching angled bumper plates!)
        if rng.random() < 0.85:
            r_ang = float(rng.random())
            if r_ang < 0.15:
                ang = float(rng.uniform(-40.0, 40.0))
            elif r_ang < 0.40:
                ang = float(rng.uniform(-26.0, 26.0))
            else:
                ang = float(rng.uniform(-10.0, 10.0))
            cx, cy = w * 0.5, h * 0.5
            M = cv2.getRotationMatrix2D((cx, cy), ang, float(rng.uniform(0.88, 1.06)))
            # Compute bounding box so rotated plate isn't cut off
            cos_v, sin_v = abs(M[0, 0]), abs(M[0, 1])
            nw = int(round(h * sin_v + w * cos_v))
            nh = int(round(h * cos_v + w * sin_v))
            M[0, 2] += (nw - w) * 0.5
            M[1, 2] += (nh - h) * 0.5
            border_val = float(np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])))
            im = cv2.warpAffine(im, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)
            h, w = im.shape

        # Random loose-box padding or mild tight-crop jitter (-5%..+12%)
        pad_l = int(round(w * float(rng.uniform(-0.04, 0.10))))
        pad_r = int(round(w * float(rng.uniform(-0.04, 0.10))))
        pad_t = int(round(h * float(rng.uniform(-0.04, 0.14))))
        pad_b = int(round(h * float(rng.uniform(-0.04, 0.10))))
        border_val = float(np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])))

        x0, x1 = max(0, -pad_l), min(w, w + pad_r)
        y0, y1 = max(0, -pad_t), min(h, h + pad_b)
        im = im[y0:y1, x0:x1]
        pl, pr, pt, pb = max(0, pad_l), max(0, pad_r), max(0, pad_t), max(0, pad_b)
        if pl or pr or pt or pb:
            im = cv2.copyMakeBorder(im, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=border_val)

        out = cv2.resize(im, (160, 48), interpolation=cv2.INTER_AREA)

        # Mild lighting/contrast/blur/noise jitter
        if rng.random() < 0.7:
            a = float(rng.uniform(0.75, 1.25))
            b = float(rng.uniform(-25.0, 25.0))
            out = out * a + b
        if rng.random() < 0.30:
            dh = int(rng.integers(20, 42))
            dw = int(round(dh * (160.0 / 48.0)))
            out = cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (160, 48), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.25:
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.4, 1.0)))
        if rng.random() < 0.5:
            out = out + rng.normal(0.0, float(rng.uniform(1.0, 5.5)), size=out.shape).astype(np.float32)

        xs[i] = np.clip(np.round(out), 0, 255).astype(np.uint8)
        texts.append(raw_texts[idx])
        folds[i] = raw_folds[idx]

    np.savez_compressed(out_path, x=xs, text=np.array(texts), fold=folds)
    print(f"Saved {out_path.name}: {xs.shape} in {time.perf_counter()-t0:.1f}s (folds={sorted(set(folds.tolist()))})")


def generate_chars74k_hard_pack(out_path: Path, n_samples: int, seed: int) -> None:
    """Generate targeted hard Chars74K plates (STRICTLY font_id % 5 != 0):
    - Thin tilted 1-line strips on wide dark/light backgrounds (matching hardest val_synth31 1L errors)
    - Repeated character runs (99, BB, DD, NN, 55, 44, 77, 88) to prevent CTC collapse
    - Extra emphasis on confusable letters (S/5, B/8, K, H, N, F, V, T, R, A)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    by_class, good_fonts = build_glyph_bank(ROOT / "external" / "chars74k_31.npz")
    font_ids = sorted(good_fonts.keys())

    hard_chars = list("SHKFVBNTRA0123456789")
    xs = np.empty((n_samples, 48, 160), dtype=np.uint8)
    texts: List[str] = []
    is_2lines = np.empty(n_samples, dtype=np.uint8)

    for i in range(n_samples):
        # 75% 1-line (closing 1-line synth gap), 25% 2-line
        is_2l = 1 if rng.random() < 0.25 else 0
        mode = float(rng.random())
        if mode < 0.45:
            # Repeated-char stress test (e.g. 99DD, BBACDD73, 55S8844, H3NNCH)
            length = int(rng.choice([4, 5, 6, 7, 8], p=[0.12, 0.12, 0.16, 0.20, 0.40]))
            chars: List[str] = []
            while len(chars) < length:
                ch = str(rng.choice(hard_chars))
                chars.append(ch)
                if len(chars) < length and rng.random() < 0.35:
                    chars.append(ch)  # forced repeat
            text = "".join(chars[:length])
            if is_2l and length >= 5:
                sp = max(2, min(length - 2, length // 2))
                top_s, bot_s = text[:sp], text[sp:]
            else:
                is_2l = 0
                top_s, bot_s = text, ""
        else:
            text, _, top_s, bot_s = sample_plate_string(rng)
            if is_2l == 0:
                if len(text) == 8:
                    sep = "-" if rng.random() < 0.6 else ""
                    dot = "." if rng.random() < 0.6 else ""
                    top_s = f"{text[:3]}{sep}{text[3:6]}{dot}{text[6:]}"
                elif len(text) == 7:
                    sep = "-" if rng.random() < 0.6 else ""
                    dot = "." if rng.random() < 0.5 else ""
                    top_s = f"{text[:3]}{sep}{text[3:5]}{dot}{text[5:]}"
                else:
                    top_s = text
                bot_s = ""
            else:
                if len(text) >= 5:
                    sp = 3 if len(text) in (7, 8) else max(2, len(text) // 2)
                    top_s, bot_s = text[:sp], text[sp:]
                else:
                    is_2l = 0
                    top_s, bot_s = text, ""

        fid = font_ids[int(rng.integers(0, len(font_ids)))]
        fmap = good_fonts[fid]
        plate_bg = float(rng.uniform(155.0, 248.0))
        ink_val = float(rng.uniform(5.0, max(35.0, plate_bg - 80.0)))
        outer_bg = float(rng.uniform(20.0, 200.0))

        if is_2l == 0:
            plate = render_row(top_s, 48, 160, fmap, by_class, rng, plate_bg, ink_val)
        else:
            top_h = int(rng.integers(21, 26))
            bot_h = 48 - top_h
            top_w = int(rng.integers(104, 152)) if len(top_s) <= 4 else 160
            top_strip = render_row(top_s, top_h, top_w, fmap, by_class, rng, plate_bg, ink_val)
            top_full = np.full((top_h, 160), plate_bg, dtype=np.float32)
            ox = max(0, min(160 - top_w, (160 - top_w) // 2))
            top_full[:, ox : ox + top_w] = top_strip
            bot_full = render_row(bot_s, bot_h, 160, fmap, by_class, rng, plate_bg, ink_val)
            plate = np.vstack([top_full, bot_full])

        # 55% thin tilted strip inside wide background (centered so rotation never clips text)
        if is_2l == 0 and rng.random() < 0.55:
            strip_h = int(rng.integers(14, 26))
            strip_w = int(rng.integers(90, 136))
            small_plate = cv2.resize(plate, (strip_w, strip_h), interpolation=cv2.INTER_AREA)
            canvas = np.full((48, 160), outer_bg, dtype=np.float32)
            ox = (160 - strip_w) // 2 + int(rng.integers(-6, 7))
            oy = (48 - strip_h) // 2 + int(rng.integers(-3, 4))
            ox = max(2, min(160 - strip_w - 2, ox))
            oy = max(2, min(48 - strip_h - 2, oy))
            canvas[oy : oy + strip_h, ox : ox + strip_w] = small_plate
            ang = float(rng.uniform(-13.0, 13.0))
            M = cv2.getRotationMatrix2D((ox + strip_w * 0.5, oy + strip_h * 0.5), ang, 1.0)
            out = cv2.warpAffine(canvas, M, (160, 48), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=outer_bg)
            if rng.random() < 0.35:
                out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.4, 1.0)))
            if rng.random() < 0.6:
                out = out + rng.normal(0.0, float(rng.uniform(1.5, 6.0)), size=out.shape).astype(np.float32)
            xs[i] = np.clip(np.round(out), 0, 255).astype(np.uint8)
        else:
            xs[i] = warp_and_degrade_plate(plate, rng, outer_bg=outer_bg, max_angle=25.0)

        texts.append(text)
        is_2lines[i] = is_2l

    np.savez_compressed(out_path, x=xs, text=np.array(texts), is_2line=is_2lines)
    print(f"Saved {out_path.name}: {xs.shape} in {time.perf_counter()-t0:.1f}s (2-line={is_2lines.mean()*100:.1f}%)")


def generate_chars74k_blur_keystone_pack(out_path: Path, n_samples: int, seed: int) -> None:
    """Generate targeted hard Chars74K plates (STRICTLY font_id % 5 != 0) matching common_synth_errs:
    - 50% steep 3D keystone/perspective thin 1-line strips (12..24px tall, hairline & bold fonts)
    - 50% heavy horizontal motion blur (k=5,7,9) & low-res pixelation on 1-line & 2-line plates
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    by_class, good_fonts = build_glyph_bank(ROOT / "external" / "chars74k_31.npz")
    font_ids = sorted(good_fonts.keys())

    xs = np.empty((n_samples, 48, 160), dtype=np.uint8)
    texts: List[str] = []
    is_2lines = np.empty(n_samples, dtype=np.uint8)

    for i in range(n_samples):
        is_keystone_1l = (i % 2 == 0)
        text, is_2l, top_s, bot_s = sample_plate_string(rng)
        if is_keystone_1l:
            is_2l = 0
            if len(text) == 8:
                sep = "-" if rng.random() < 0.65 else ""
                dot = "." if rng.random() < 0.65 else ""
                top_s = f"{text[:3]}{sep}{text[3:6]}{dot}{text[6:]}"
            elif len(text) == 7:
                sep = "-" if rng.random() < 0.65 else ""
                dot = "." if rng.random() < 0.55 else ""
                top_s = f"{text[:3]}{sep}{text[3:5]}{dot}{text[5:]}"
            else:
                top_s = text
            bot_s = ""

        fid = font_ids[int(rng.integers(0, len(font_ids)))]
        fmap = good_fonts[fid]
        plate_bg = float(rng.uniform(180.0, 252.0))
        ink_val = float(rng.uniform(5.0, max(45.0, plate_bg - 85.0)))
        outer_bg = float(rng.uniform(15.0, 195.0))

        if is_2l == 0:
            plate = render_row(top_s, 48, 160, fmap, by_class, rng, plate_bg, ink_val)
        else:
            top_h = int(rng.integers(21, 26))
            bot_h = 48 - top_h
            top_w = int(rng.integers(100, 152)) if len(top_s) <= 4 else 160
            top_strip = render_row(top_s, top_h, top_w, fmap, by_class, rng, plate_bg, ink_val)
            top_full = np.full((top_h, 160), plate_bg, dtype=np.float32)
            ox = max(0, min(160 - top_w, (160 - top_w) // 2))
            top_full[:, ox : ox + top_w] = top_strip
            bot_full = render_row(bot_s, bot_h, 160, fmap, by_class, rng, plate_bg, ink_val)
            plate = np.vstack([top_full, bot_full])

        if is_keystone_1l:
            # Steep 3D perspective keystone thin strip centered inside 160x48 canvas
            strip_h = float(rng.uniform(13.0, 24.0))
            strip_w = float(rng.uniform(96.0, 138.0))
            cx = 80.0 + float(rng.uniform(-6.0, 6.0))
            cy = 24.0 + float(rng.uniform(-3.0, 3.0))
            ang = float(rng.uniform(-22.0, 22.0)) * (np.pi / 180.0)
            # Foreshortening / keystone ratio (left taller/shorter than right)
            k_left = float(rng.uniform(0.78, 1.22))
            k_right = float(rng.uniform(0.78, 1.22))
            hw, hh = strip_w * 0.5, strip_h * 0.5
            pts = np.float32([
                [-hw, -hh * k_left],
                [ hw, -hh * k_right],
                [ hw,  hh * k_right],
                [-hw,  hh * k_left],
            ])
            ca, sa = np.cos(ang), np.sin(ang)
            rot = np.float32([[ca, -sa], [sa, ca]])
            dst = pts @ rot.T + np.float32([cx, cy])
            # Clamp slightly inside frame if corners approach edge
            scale_in = 1.0
            for px, py in dst:
                if px < 2: scale_in = min(scale_in, (cx - 2) / max(1e-3, cx - px))
                if px > 157: scale_in = min(scale_in, (157 - cx) / max(1e-3, px - cx))
                if py < 2: scale_in = min(scale_in, (cy - 2) / max(1e-3, cy - py))
                if py > 45: scale_in = min(scale_in, (45 - cy) / max(1e-3, py - cy))
            if scale_in < 1.0:
                dst = (dst - np.float32([cx, cy])) * scale_in + np.float32([cx, cy])
            src = np.float32([[0, 0], [159, 0], [159, 47], [0, 47]])
            H_mat = cv2.getPerspectiveTransform(src, dst)
            out = cv2.warpPerspective(
                plate, H_mat, (160, 48), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=outer_bg
            )
            if rng.random() < 0.40:
                dh = int(rng.integers(18, 34))
                dw = int(round(dh * (160.0 / 48.0)))
                out = cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (160, 48), interpolation=cv2.INTER_LINEAR)
            if rng.random() < 0.30:
                kl = int(rng.choice([3, 5]))
                ker = np.zeros((kl, kl), dtype=np.float32); ker[kl // 2, :] = 1.0 / kl
                out = cv2.filter2D(out, -1, ker)
            if rng.random() < 0.60:
                out = out + rng.normal(0.0, float(rng.uniform(1.5, 6.0)), size=out.shape).astype(np.float32)
            xs[i] = np.clip(np.round(out), 0, 255).astype(np.uint8)
        else:
            # Heavy motion blur & low-res pixelation stress pack
            out = warp_and_degrade_plate(plate, rng, outer_bg=outer_bg, max_angle=20.0).astype(np.float32)
            kl = int(rng.choice([5, 7, 9], p=[0.45, 0.35, 0.20]))
            ker = np.zeros((kl, kl), dtype=np.float32)
            ker[kl // 2, :] = 1.0 / kl
            out = cv2.filter2D(out, -1, ker)
            if rng.random() < 0.50:
                dh = int(rng.integers(16, 30))
                dw = int(round(dh * (160.0 / 48.0)))
                out = cv2.resize(cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA), (160, 48), interpolation=cv2.INTER_LINEAR)
            xs[i] = np.clip(np.round(out), 0, 255).astype(np.uint8)

        texts.append(text)
        is_2lines[i] = is_2l

    np.savez_compressed(out_path, x=xs, text=np.array(texts), is_2line=is_2lines)
    print(f"Saved {out_path.name}: {xs.shape} in {time.perf_counter()-t0:.1f}s (2-line={is_2lines.mean()*100:.1f}%)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-synth", type=int, default=20000)
    parser.add_argument("--n-hard", type=int, default=12000)
    parser.add_argument("--n-real", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--only-hard-and-real", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "ready_160x48" / "generated_train"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.only_hard_and_real:
        generate_chars74k_pack(out_dir / "train_chars74k_extra.npz", args.n_synth, seed=args.seed)
    generate_chars74k_hard_pack(out_dir / "train_chars74k_hard.npz", args.n_hard, seed=args.seed + 100)
    generate_real_raw_aug_pack(out_dir / "train_real_raw_aug.npz", args.n_real, seed=args.seed + 200)


if __name__ == "__main__":
    main()
