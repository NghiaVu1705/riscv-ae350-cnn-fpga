"""Xử lý ảnh: EXIF, crop chuẩn hoá, Otsu + chiếu cột tách ký tự.

Cùng một thuật toán tách được viết song song bằng JS ở phía trình duyệt
(static/label.js), để vạch chia gợi ý khi gán nhãn **giống hệt** vạch
dùng lúc xuất dataset cho CharNet-T.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

MIN_INK = 2       # cột phải có >= 2 px mực mới tính là có ký tự
MIN_RUN = 2       # bỏ nét cột < 2 px (nhiễu JPEG)


def load_oriented(path: Path) -> Image.Image:
    """Mở ảnh và bù xoay EXIF (ảnh điện thoại)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def image_dims(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    return w, h


def make_display(path: Path, out: Path, max_side: int = 1600,
                 quality: int = 85) -> Tuple[int, int]:
    """Bản xem trên web: co dài cạnh lớn nhất về max_side."""
    im = load_oriented(path)
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "JPEG", quality=quality)
    return im.size


def crop_norm(path: Path, cx: float, cy: float, w: float, h: float,
              min_px: int = 8) -> Optional[Image.Image]:
    """Cắt box (cx,cy,w,h chuẩn hoá) từ ảnh gốc (bù EXIF trước)."""
    try:
        im = load_oriented(path)
    except Exception:
        return None
    W, H = im.size
    L = max(0.0, cx - w / 2); T = max(0.0, cy - h / 2)
    R = min(1.0, cx + w / 2); B = min(1.0, cy + h / 2)
    x0, y0 = int(L * W), int(T * H)
    x1, y1 = int(np.ceil(R * W)), int(np.ceil(B * H))
    if x1 - x0 < min_px or y1 - y0 < min_px:
        return None
    return im.crop((x0, y0, x1, y1))


def otsu(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b = 0.0; w_b = 0.0; best = 0.0; thresh = 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best = between; thresh = t
    return thresh


def projection_splits(img: Image.Image, min_ink: int = MIN_INK,
                      min_run: int = MIN_RUN) -> List[float]:
    """Trả về vạch chia ký tự (tỉ lệ 0..1, phần tử đầu 0, cuối 1).

    1) Otsu nhị phân hoá; chọn "mực ký tự" là lớp THIỂU SỐ (chữ thường
       ít điểm ảnh hơn nền).
    2) Chiếu số điểm mực theo cột; khoảng trống >=1 cột -> 1 vạch chia
       đặt giữa khoảng trống. Cột/nét mảnh < min_run bị coi là nhiễu.
    """
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    t = otsu(g)
    dark = g < t
    fg = dark if dark.sum() <= g.size - dark.sum() else ~dark
    cols = fg.sum(axis=0)
    ink = cols >= min_ink
    runs: List[Tuple[int, int]] = []
    i = 0
    W = len(ink)
    while i < W:
        if ink[i]:
            j = i
            while j < W and ink[j]:
                j += 1
            if j - i >= min_run:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return [0.0, 1.0]
    bounds = [0.0]
    for a, b in zip(runs, runs[1:]):
        bounds.append((a[1] + b[0]) / 2 / W)
    bounds.append(1.0)
    return [round(x, 4) for x in bounds]


def split_cells(img: Image.Image, splits: List[float]) -> List[Image.Image]:
    """Cắt ảnh crop thành từng ô ký tự theo vạch (tỉ lệ 0..1)."""
    W = img.width
    xs = sorted(set([0.0, 1.0] + [max(0.0, min(1.0, s)) for s in splits]))
    cells = []
    for a, b in zip(xs, xs[1:]):
        x0 = int(a * W); x1 = max(x0 + 1, int(np.ceil(b * W)))
        cells.append(img.crop((x0, 0, x1, img.height)))
    return cells
