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


# ------------------------------------------------------------------ v2 ----
def _drop_frame_components(ink: np.ndarray) -> np.ndarray:
    """Xoá thành phần liên thông (8-lân cận) DÍNH MÉP crop mà trông như khung chứ không phải
    chữ: viền biển, cản xe, thân xe tối. Trên ảnh thật các vệt này làm MỌI cột đều có mực nên
    thuật toán v1 không thấy khe nào."""
    H, W = ink.shape
    parent: List[int] = []
    info: List[Tuple[int, int, int]] = []           # mỗi run ngang: (y, x0, x1)
    prev: List[int] = []
    for y in range(H):
        row = ink[y].astype(np.int8)
        d = np.diff(np.concatenate(([0], row, [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        cur: List[int] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            parent.append(len(parent))
            info.append((y, s, e))
            a = len(parent) - 1
            cur.append(a)
            for b in prev:                           # chồng/chạm hàng trên (8-lân cận)
                _, ps, pe = info[b]
                if ps < e + 1 and s < pe + 1:
                    ra, rb = _find(parent, a), _find(parent, b)
                    if ra != rb:
                        parent[ra] = rb
        prev = cur
    comp: dict = {}
    for i, (y, s, e) in enumerate(info):
        c = comp.setdefault(_find(parent, i), [W, H, -1, -1, 0, []])
        c[0], c[1] = min(c[0], s), min(c[1], y)
        c[2], c[3] = max(c[2], e - 1), max(c[3], y)
        c[4] += e - s
        c[5].append(i)
    out = ink.copy()
    for x0, y0, x1, y1, area, members in comp.values():
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (x0 <= 0 or y0 <= 0 or x1 >= W - 1 or y1 >= H - 1):
            continue
        fill = area / (bw * bh)
        if (bw >= 0.5 * W or (bh >= 0.9 * H and bw <= 0.08 * W)
                or (fill >= 0.6 and bw * bh >= 0.08 * W * H)):
            for i in members:
                y, s, e = info[i]
                out[y, s:e] = False
    return out


def _find(parent: List[int], a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def _text_band(img: Image.Image, band_frac: float = 0.2):
    """Nhị phân Otsu -> bỏ thành phần dính mép -> chọn DẢI HÀNG chứa chữ.
    Trả (ink_band[bh, W] bool, W) hoặc (None, W) nếu không có mực."""
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    H, W = g.shape
    t = otsu(g)
    dark = g < t
    ink = _drop_frame_components(dark if dark.sum() <= g.size - dark.sum() else ~dark)
    rowc = ink.sum(axis=1)
    if rowc.max() == 0:
        return None, W
    keep = rowc >= band_frac * rowc.max()
    best, y = (0, 0), 0
    while y < H:                                     # dải hàng liền dài nhất (cho hở <= 2 hàng)
        if keep[y]:
            s0, gap, e = y, 0, y
            while y < H and (keep[y] or gap < 2):
                if keep[y]:
                    e, gap = y, 0
                else:
                    gap += 1
                y += 1
            if e - s0 > best[1] - best[0]:
                best = (s0, e)
        else:
            y += 1
    return ink[best[0]:best[1] + 1], W


def projection_splits_v2(img: Image.Image, min_ink: int = MIN_INK, min_run: int = MIN_RUN,
                         band_frac: float = 0.2, col_frac: float = 0.12,
                         sep_h: float = 0.45) -> List[float]:
    """Tách ký tự bền hơn v1 trên ảnh THẬT (đo trên 23 crop thật tự gán: đúng số ô 65% so với
    22% của v1; xem Software/Dataset/README.md). Khác v1 ở 3 điểm:
      1) loại thành phần dính mép (viền biển, cản xe) trước khi chiếu cột;
      2) chiếu cột chỉ trong DẢI HÀNG chứa chữ (bỏ phần dòng kế bên lọt vào box);
      3) dấu '.' '-' nhận ra theo CHIỀU CAO (<45% dải chữ) và không tính là ký tự — vạch chia
         đặt giữa dấu đó, đúng quy ước "chuỗi sạch không có - ." của dataset.
    Vẫn là thuật toán MÙ (không biết chuỗi): biển nghiêng nhiều hoặc rất mờ vẫn có thể sai —
    người gán kiểm tra lại vạch chia như thường lệ."""
    band, W = _text_band(img, band_frac)
    if band is None:
        return [0.0, 1.0]
    bh = band.shape[0]
    cols = band.sum(axis=0)
    isink = cols >= max(min_ink, int(round(col_frac * bh)))
    runs: List[Tuple[int, int]] = []
    x = 0
    while x < W:
        if isink[x]:
            j = x
            while j < W and isink[j]:
                j += 1
            if j - x >= min_run:
                runs.append((x, j))
            x = j
        else:
            x += 1
    if not runs:
        return [0.0, 1.0]
    kinds = []
    for a, b in runs:
        ys = np.nonzero(band[:, a:b].any(axis=1))[0]
        ext = (ys.max() - ys.min() + 1) if len(ys) else 0
        kinds.append("sep" if ext < sep_h * bh else "chr")
    chars = [i for i, k in enumerate(kinds) if k == "chr"]
    if not chars:
        return [0.0, 1.0]
    bounds = [0.0]
    for c0, c1 in zip(chars, chars[1:]):
        seps = [i for i in range(c0 + 1, c1) if kinds[i] == "sep"]
        pos = (sum(runs[seps[0]]) / 2) if seps else (runs[c0][1] + runs[c1][0]) / 2
        bounds.append(round(pos / W, 4))
    bounds.append(1.0)
    return bounds


def fit_splits(img: Image.Image, n: int, valley_w: float = 3.0, width_w: float = 1.0,
               col_frac: float = 0.12, min_ink: int = MIN_INK) -> List[float]:
    """Đặt n-1 vạch chia vào các KHE tốt nhất khi ĐÃ BIẾT số ký tự n (người gán vừa gõ chuỗi).
    Trả n+1 mốc 0..1 -> số ô == n THEO CẤU TẠO (không còn "lệch vạch").

    Quy hoạch động trên profile cột của dải chữ: thưởng vạch nằm giữa khe trống (xa mực cả hai
    phía), phạt ô có bề rộng lệch xa bề rộng trung bình (span mực / n). Đo trên 23 crop thật:
    mực bị vạch cắt ngang ≈ 0.11 (chia đều: 0.74). Biển NGHIÊNG mạnh vẫn có thể cắt vào nét
    (vạch luôn thẳng đứng) — người gán nhích vạch như thường lệ."""
    even = [round(i / n, 4) for i in range(n + 1)]
    if n <= 1:
        return [0.0, 1.0]
    band, W = _text_band(img)
    if band is None:
        return even
    bh = band.shape[0]
    cols = band.sum(axis=0).astype(np.float64)
    isink = cols >= max(float(min_ink), col_frac * bh)
    xs = np.nonzero(isink)[0]
    if len(xs) < n:
        return even
    xl, xr = int(xs[0]), int(xs[-1]) + 1
    span = xr - xl
    if span < 2 * n:
        return even
    wbar = span / n
    left, right = np.full(W, 1e9), np.full(W, 1e9)    # khoảng cách tới cột có mực gần nhất
    last = -1e9
    for x in range(W):
        if isink[x]:
            last = x
        left[x] = x - last
    last = 1e9
    for x in range(W - 1, -1, -1):
        if isink[x]:
            last = x
        right[x] = last - x
    valley = np.clip(np.minimum(left, right) / max(1.0, 0.25 * wbar), 0.0, 1.0)
    step = max(1, int(round(span / 250)))
    cand = np.arange(xl + 1, xr - 1, step)
    if len(cand) < n - 1:
        return even
    C, NEG = len(cand), -1e18
    v = valley[cand]
    best = np.full((n, C), NEG)
    arg = np.zeros((n, C), dtype=int)
    w0 = cand - xl
    best[1] = valley_w * v - width_w * ((w0 - wbar) / wbar) ** 2
    best[1][w0 < 0.35 * wbar] = NEG
    for k in range(2, n):
        dw = cand[None, :] - cand[:, None]            # [trước, sau]
        tot = best[k - 1][:, None] - width_w * ((dw - wbar) / wbar) ** 2
        tot[dw < 0.35 * wbar] = NEG
        arg[k] = np.argmax(tot, axis=0)
        best[k] = valley_w * v + tot[arg[k], np.arange(C)]
    wl = xr - cand
    final = best[n - 1] - width_w * ((wl - wbar) / wbar) ** 2
    final[wl < 0.35 * wbar] = NEG
    i = int(np.argmax(final))
    if final[i] <= NEG / 2:
        return even
    pos = [i]
    for k in range(n - 1, 1, -1):
        i = int(arg[k][i])
        pos.append(i)
    pos = [int(cand[q]) for q in reversed(pos)]
    out = []
    for q in pos:                                     # dời vạch vào tâm khe gần nhất
        lo, hi = max(0, q - 2 * step), min(W, q + 2 * step + 1)
        seg = valley[lo:hi]
        out.append(int(lo + np.argmax(seg)) if seg.max() > 0 else q)
    pts = [0.0] + [round(x / W, 4) for x in out] + [1.0]
    if any(b <= a for a, b in zip(pts, pts[1:])):     # an toàn: luôn tăng dần chặt
        return even
    return pts


SPLITTERS = {"v1": projection_splits, "v2": projection_splits_v2}


def split_cells(img: Image.Image, splits: List[float]) -> List[Image.Image]:
    """Cắt ảnh crop thành từng ô ký tự theo vạch (tỉ lệ 0..1)."""
    W = img.width
    xs = sorted(set([0.0, 1.0] + [max(0.0, min(1.0, s)) for s in splits]))
    cells = []
    for a, b in zip(xs, xs[1:]):
        x0 = int(a * W); x1 = max(x0 + 1, int(np.ceil(b * W)))
        cells.append(img.crop((x0, 0, x1, img.height)))
    return cells
