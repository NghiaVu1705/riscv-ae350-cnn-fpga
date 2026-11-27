"""Máy ảnh ảo + chuỗi suy giảm ảnh (camera simulation) cho tăng cường dữ liệu LPR.

Dữ liệu thật là ảnh điện thoại 12MP sắc nét, nhưng board sẽ nhìn bằng camera PMOD DVP:
khung 4:3 nhỏ (mặc định 320×240), biển chỉ rộng vài chục điểm ảnh, hơi mờ, có nhiễu và
lượng tử RGB565. Mỗi mẫu tăng cường là một "lần chụp ảo": cắt cửa sổ 4:3 quanh biển (xoay
và phối cảnh nhẹ), thu nhỏ bằng kim tự tháp area (chống răng cưa), rồi cho đi qua chuỗi
suy giảm theo thứ tự vật lý: down-up → mờ quang học/chuyển động → phơi sáng/cân bằng trắng
→ bóng đổ/chói → nhiễu cảm biến → RGB565 → (JPEG).

Nhãn (box) biến đổi CHÍNH XÁC theo ma trận homography của cửa sổ. Quy tắc an toàn nhãn:
  * một biển (nhóm box: biển 2 dòng = 2 box) hoặc nằm trọn trong khung, hoặc nằm hẳn
    ngoài — không bao giờ để biển bị cắt dở (sẽ thành nhãn sai);
  * không lật ngang (chữ phản gương), không xoay lớn, cửa sổ luôn nằm trong ảnh gốc
    (không phải điền viền → không sinh chữ phản chiếu giả).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

FRAME_W, FRAME_H = 320, 240
FRAME_CORNERS = np.float32([[0, 0], [FRAME_W, 0], [FRAME_W, FRAME_H], [0, FRAME_H]])
Rect = Tuple[float, float, float, float]            # x0, y0, x1, y1 (điểm ảnh, toạ độ cạnh)


# ----------------------------------------------------------------- ngẫu nhiên ----
def make_rng(*parts) -> np.random.Generator:
    """RNG tất định theo khoá: cùng khoá -> cùng mẫu, bất kể thứ tự/số tiến trình."""
    h = hashlib.md5("|".join(str(p) for p in parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


# ------------------------------------------------------------------ hình học ----
def rect_from_norm(b: Sequence[float], W: float, H: float) -> Rect:
    cx, cy, w, h = b
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def rect_w(r: Rect) -> float:
    return r[2] - r[0]


def rect_h(r: Rect) -> float:
    return r[3] - r[1]


def rect_area(r: Rect) -> float:
    return max(0.0, rect_w(r)) * max(0.0, rect_h(r))


def rect_inter(a: Rect, b: Rect) -> float:
    return rect_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def rect_iou(a: Rect, b: Rect) -> float:
    i = rect_inter(a, b)
    u = rect_area(a) + rect_area(b) - i
    return i / u if u > 0 else 0.0


def rect_union(rs: Sequence[Rect]) -> Rect:
    return (min(r[0] for r in rs), min(r[1] for r in rs),
            max(r[2] for r in rs), max(r[3] for r in rs))


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def transform_rect(H: np.ndarray, r: Rect) -> Rect:
    """Hộp bao trục-thẳng của hình chữ nhật sau phép homography."""
    pts = apply_h(H, np.float64([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]))
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def group_rects(rects: List[Rect]) -> List[List[int]]:
    """Gom các box thuộc cùng 1 biển (biển 2 dòng = 2 box xếp chồng, chồng nhau theo
    chiều ngang) để không bao giờ cắt đôi một biển."""
    n = len(rects)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rects[i], rects[j]
            ow = min(a[2], b[2]) - max(a[0], b[0])
            gap = max(a[1], b[1]) - min(a[3], b[3])
            if ow >= 0.35 * min(rect_w(a), rect_w(b)) and gap <= 0.8 * min(rect_h(a), rect_h(b)):
                parent[find(i)] = find(j)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# ---------------------------------------------------------------- ảnh nguồn ----
class Source:
    """Ảnh gốc (đã xoay đứng) + kim tự tháp area-halving để warp không răng cưa."""

    def __init__(self, path: Path):
        buf = np.fromfile(str(path), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise ValueError(f"không đọc được ảnh {path}")
        self.levels = [img]
        self.H, self.W = img.shape[:2]

    def level(self, k: int) -> np.ndarray:
        while len(self.levels) <= k:
            self.levels.append(cv2.resize(self.levels[-1], None, fx=0.5, fy=0.5,
                                          interpolation=cv2.INTER_AREA))
        return self.levels[k]


def _T(a: float) -> np.ndarray:
    return np.array([[1, 0, a], [0, 1, a], [0, 0, 1.0]])


def warp_quad(src: Source, quad: np.ndarray, out_w: int, out_h: int,
              interp: int = cv2.INTER_LINEAR) -> Tuple[np.ndarray, np.ndarray]:
    """Cắt tứ giác `quad` (TL,TR,BR,BL, toạ độ nguồn) về ảnh out_w×out_h.

    Trả về (ảnh, H) với H = homography nguồn→ảnh ra (toạ độ cạnh điểm ảnh)."""
    quad = np.asarray(quad, np.float64)
    s = 0.5 * (np.linalg.norm(quad[1] - quad[0]) / out_w +
               np.linalg.norm(quad[3] - quad[0]) / out_h)   # điểm ảnh nguồn / điểm ảnh ra
    k = int(min(6, max(0, math.floor(math.log2(s))))) if s > 1.0 else 0
    f = 1.0 / (2 ** k)
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    M_edge = cv2.getPerspectiveTransform((quad * f).astype(np.float32), dst)
    M_cv = _T(-0.5) @ M_edge @ _T(0.5)               # OpenCV dùng toạ độ TÂM điểm ảnh
    out = cv2.warpPerspective(src.level(k), M_cv, (out_w, out_h), flags=interp,
                              borderMode=cv2.BORDER_REPLICATE)
    return out, M_edge @ np.diag([f, f, 1.0])


@dataclass
class ViewCfg:
    f_min: float = 0.07          # chiều rộng biển / chiều rộng khung (nhỏ nhất)
    f_max: float = 0.42          # ... (lớn nhất)
    rot_sigma: float = 2.0       # độ — nghiêng camera (roll)
    rot_max: float = 6.0
    persp_sigma: float = 0.02    # phối cảnh: lệch 4 góc, theo phần của kích thước cửa sổ
    persp_max: float = 0.05
    aspect_jit: float = 0.05     # co dãn tỉ lệ khung ±5%
    margin: float = 0.03         # chừa biên giữa biển và mép cửa sổ (phần của chiều rộng)
    max_tries: int = 80
    min_box_w: float = 8.0       # điểm ảnh trong khung — nhỏ hơn thì mạng không thể thấy
    min_box_h: float = 4.0


@dataclass
class View:
    quad: np.ndarray                         # 4×2 toạ độ nguồn của cửa sổ
    H: np.ndarray                            # nguồn → khung (cạnh điểm ảnh)
    kept: List[int]                          # chỉ số rect nằm trong khung
    rects_frame: List[Rect]                  # rect (mọi chỉ số) sau biến đổi
    f: float = 0.0
    theta: float = 0.0
    negative: bool = False
    info: dict = field(default_factory=dict)

    def boxes_norm(self) -> List[Tuple[float, float, float, float]]:
        out = []
        for i in self.kept:
            x0, y0, x1, y1 = self.rects_frame[i]
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(FRAME_W), x1), min(float(FRAME_H), y1)
            out.append(((x0 + x1) / 2 / FRAME_W, (y0 + y1) / 2 / FRAME_H,
                        (x1 - x0) / FRAME_W, (y1 - y0) / FRAME_H))
        return out


def window_quad(cx, cy, ww, wh, theta_deg, persp) -> np.ndarray:
    hw, hh = ww / 2, wh / 2
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], np.float64)
    base = base + np.asarray(persp, np.float64) * np.array([ww, wh])
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return base @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])


def quad_inside(quad: np.ndarray, W: float, H: float) -> bool:
    return bool(quad[:, 0].min() >= 0 and quad[:, 1].min() >= 0 and
                quad[:, 0].max() <= W and quad[:, 1].max() <= H)


def _classify(Hm: np.ndarray, rects: List[Rect], groups: List[List[int]],
              cfg: ViewCfg) -> Optional[Tuple[List[int], List[Rect]]]:
    """Biển nằm trọn / nằm hẳn ngoài → ok; bị cắt dở hoặc quá nhỏ → None (loại mẫu)."""
    fr = [transform_rect(Hm, r) for r in rects]
    frame = (0.0, 0.0, float(FRAME_W), float(FRAME_H))
    vis = []
    for r in fr:
        a = rect_area(r)
        vis.append(rect_inter(r, frame) / a if a > 1e-9 else 0.0)
    kept: List[int] = []
    for g in groups:
        vs = [vis[i] for i in g]
        if all(v >= 0.97 for v in vs):
            kept += g
        elif all(v <= 0.02 for v in vs):
            # biển bị loại: nới box 12% mỗi phía mà vẫn lọt vào khung nghĩa là còn mảnh viền
            # biển (không nhãn) trong ảnh -> loại luôn mẫu này
            for i in g:
                r = fr[i]
                mx, my = 0.12 * rect_w(r), 0.12 * rect_h(r)
                if rect_inter((r[0] - mx, r[1] - my, r[2] + mx, r[3] + my), frame) > 0:
                    return None
        else:
            return None
    for i in kept:
        if rect_w(fr[i]) < cfg.min_box_w or rect_h(fr[i]) < cfg.min_box_h:
            return None
    return kept, fr


def _make_view(quad, rects, groups, cfg, f, theta, negative=False) -> Optional[View]:
    Hm = cv2.getPerspectiveTransform(quad.astype(np.float32), FRAME_CORNERS).astype(np.float64)
    res = _classify(Hm, rects, groups, cfg)
    if res is None:
        return None
    kept, fr = res
    if negative != (not kept):
        return None
    return View(quad=quad, H=Hm, kept=kept, rects_frame=fr, f=f, theta=theta,
                negative=negative)


def sample_view(rng, W: int, H: int, rects: List[Rect], groups: List[List[int]],
                cfg: ViewCfg = ViewCfg()) -> Optional[View]:
    """Lần chụp ảo ngẫu nhiên quanh một biển (kèm các biển khác nếu lọt trọn khung)."""
    max_w = min(W, H * FRAME_W / FRAME_H) * 0.97
    for _ in range(cfg.max_tries):
        g = groups[int(rng.integers(len(groups)))]
        ur = rect_union([rects[i] for i in g])
        uw, uh = rect_w(ur), rect_h(ur)
        # cửa sổ không thể lớn hơn ảnh gốc => biển luôn chiếm >= f_nat khung; chỉ lấy mẫu
        # trong khoảng khả thi [f_nat, f_max] (tránh dồn cục tại giới hạn)
        f_nat = uw / (max_w * 0.97)
        lo = max(cfg.f_min, f_nat)
        f = logu(rng, lo, max(cfg.f_max, lo * 1.15))
        ww = min(uw / f, max_w * rng.uniform(0.9, 1.0))
        wh = ww * FRAME_H / FRAME_W * (1 + rng.uniform(-cfg.aspect_jit, cfg.aspect_jit))
        mx = (ww - uw) / 2 - cfg.margin * ww
        my = (wh - uh) / 2 - cfg.margin * wh
        if mx <= 0 or my <= 0:
            continue
        cx = (ur[0] + ur[2]) / 2 + rng.uniform(-mx, mx)
        cy = (ur[1] + ur[3]) / 2 + rng.uniform(-my, my)
        theta = float(np.clip(rng.normal(0, cfg.rot_sigma), -cfg.rot_max, cfg.rot_max))
        persp = np.clip(rng.normal(0, cfg.persp_sigma, (4, 2)), -cfg.persp_max, cfg.persp_max)
        quad = window_quad(cx, cy, ww, wh, theta, persp)
        if not quad_inside(quad, W, H):
            continue
        v = _make_view(quad, rects, groups, cfg, f=uw / ww, theta=theta)
        if v is not None:
            return v
    return None


def sample_negative(rng, W: int, H: int, rects: List[Rect], groups: List[List[int]],
                    cfg: ViewCfg = ViewCfg()) -> Optional[View]:
    """Khung KHÔNG có biển (hard negative: vạch kẻ đường, mũi tên trắng, decal trên xe...).
    Cửa sổ cách mọi box ≥ 25% kích thước box để tránh dính biển bị cắt dở."""
    max_w = min(W, H * FRAME_W / FRAME_H) * 0.97
    infl = []
    for r in rects:
        mx, my = 0.25 * rect_w(r), 0.25 * rect_h(r)
        infl.append((r[0] - mx, r[1] - my, r[2] + mx, r[3] + my))
    for _ in range(cfg.max_tries):
        ww = max_w * rng.uniform(0.2, 1.0)
        wh = ww * FRAME_H / FRAME_W
        if ww > W or wh > H:
            continue
        cx, cy = rng.uniform(ww / 2, W - ww / 2), rng.uniform(wh / 2, H - wh / 2)
        theta = float(np.clip(rng.normal(0, cfg.rot_sigma), -cfg.rot_max, cfg.rot_max))
        quad = window_quad(cx, cy, ww, wh, theta, np.zeros((4, 2)))
        if not quad_inside(quad, W, H):
            continue
        bb = (quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max())
        if any(rect_inter(bb, r) > 0 for r in infl):
            continue
        v = _make_view(quad, rects, groups, cfg, f=0.0, theta=theta, negative=True)
        if v is not None:
            return v
    return None


def fixed_view(W: int, H: int, rects: List[Rect], groups: List[List[int]], gi: int,
               f: float, cfg: ViewCfg = ViewCfg()) -> Optional[View]:
    """Khung ĐÁNH GIÁ tất định: tâm trên biển gi, không xoay/phối cảnh."""
    g = groups[gi]
    ur = rect_union([rects[i] for i in g])
    uw = rect_w(ur)
    max_w = min(W, H * FRAME_W / FRAME_H) * 0.97
    ww = min(uw / f, max_w)
    wh = ww * FRAME_H / FRAME_W
    if (ww - uw) / 2 - cfg.margin * ww <= 0 or (wh - rect_h(ur)) / 2 - cfg.margin * wh <= 0:
        return None
    cx = min(max((ur[0] + ur[2]) / 2, ww / 2), W - ww / 2)
    cy = min(max((ur[1] + ur[3]) / 2, wh / 2), H - wh / 2)
    return _make_view(window_quad(cx, cy, ww, wh, 0.0, np.zeros((4, 2))), rects, groups, cfg,
                      f=uw / ww, theta=0.0)


# ------------------------------------------------------------ suy giảm ảnh ----
def _motion_kernel(length: int, angle: float) -> np.ndarray:
    length = max(3, length | 1)
    k = np.zeros((length, length), np.float32)
    c = length // 2
    dx, dy = math.cos(math.radians(angle)) * c, math.sin(math.radians(angle)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k / max(float(k.sum()), 1e-6)


def _disk_kernel(radius: float) -> np.ndarray:
    r = int(math.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= radius ** 2 + 0.25).astype(np.float32)
    return k / k.sum()


def degrade(img: np.ndarray, rng: np.random.Generator, sev: float = 1.0) -> np.ndarray:
    """Chuỗi suy giảm kiểu camera nhúng. `sev`: 0 = giữ nguyên, 1 = điển hình, >1 = tệ hơn.
    Ảnh vào/ra: BGR uint8."""
    if sev <= 0:
        return img
    h, w = img.shape[:2]
    x = img
    # 1) độ phân giải cảm biến thấp hơn (down-up)
    if rng.random() < 0.18:
        s = rng.uniform(0.5, 0.85)
        x = cv2.resize(x, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    # 2) mờ: quang học (Gauss), chuyển động (xe chạy), lệch nét (đĩa)
    if rng.random() < 0.70:
        sig = rng.uniform(0.25, 1.3) * sev
        if sig > 0.15:
            x = cv2.GaussianBlur(x, (0, 0), sig)
    if rng.random() < 0.22:
        x = cv2.filter2D(x, -1, _motion_kernel(int(round(rng.uniform(3, 3 + 9 * sev))),
                                               rng.uniform(0, 180)))
    if rng.random() < 0.07:
        x = cv2.filter2D(x, -1, _disk_kernel(rng.uniform(1.0, 1.0 + 1.6 * sev)))
    x = x.astype(np.float32) / 255.0
    # 3) phơi sáng, tương phản, cân bằng trắng, bão hoà
    x = np.power(np.clip(x, 1e-4, 1.0), math.exp(rng.normal(0, 0.22 * sev)))
    a = float(np.clip(1 + rng.normal(0, 0.16 * sev), 0.55, 1.5))
    x = (x - 0.5) * a + 0.5 + rng.normal(0, 0.06 * sev)
    x = x * (1 + rng.normal(0, 0.045 * sev, 3)).astype(np.float32)
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * math.exp(rng.normal(0, 0.15 * sev))
    # 4) bóng đổ (dốc sáng-tối) và chói (sàn bóng phản chiếu)
    if rng.random() < 0.30:
        ang = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = (xx * math.cos(ang) + yy * math.sin(ang))
        ramp = (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-6)
        x = x * (1 - rng.uniform(0.1, 0.45) * sev * (ramp * ramp * (3 - 2 * ramp)))[..., None]
    if rng.random() < 0.12:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, sg = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.08, 0.3) * w
        x = x + (rng.uniform(0.15, 0.55) * sev *
                 np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg * sg)))[..., None]
    # 5) nhiễu cảm biến: đọc (Gauss) + nhiễu hạt theo tín hiệu
    sg = rng.uniform(0.004, 0.028) * sev
    k = rng.uniform(0.0, 0.03) * sev
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * (sg + k * np.sqrt(np.clip(x, 0, 1)))
    x = np.clip(x, 0, 1)
    # 6) RGB565 (DVP): B,R 5 bit; G 6 bit
    if rng.random() < 0.60:
        x[..., 0] = np.round(x[..., 0] * 31) / 31
        x[..., 1] = np.round(x[..., 1] * 63) / 63
        x[..., 2] = np.round(x[..., 2] * 31) / 31
    out = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    # 7) nén JPEG nhẹ — hiếm: camera DVP không có JPEG; chỉ để mạng chịu được vết nén của ảnh gốc
    if rng.random() < 0.05:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(55, 92))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def render_view(src: Source, view: View, rng: Optional[np.random.Generator],
                sev: float) -> np.ndarray:
    frame, _ = warp_quad(src, view.quad, FRAME_W, FRAME_H)
    return degrade(frame, rng, sev) if (rng is not None and sev > 0) else frame


# ------------------------------------------------- cổng "còn đọc được" ----
def _bandpass(x: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), 0.7) - cv2.GaussianBlur(x, (0, 0), 2.0)


def retain_score(deg: np.ndarray, clean: np.ndarray, rect: Rect,
                 pad: int = 2) -> Tuple[float, float]:
    """Độ giữ lại NÉT CHỮ của mẫu đã suy giảm so với bản sạch cùng hình học.

    Trả về (tương quan dải-thông, tỉ lệ năng lượng nét). Mẫu mờ/nhiễu đến mức mất hết nét
    chữ mà vẫn mang nhãn chuỗi là nhãn nhiễu -> bị loại. Chỉ đo mức hao hụt do suy giảm;
    độ khó nội tại của chữ quá nhỏ do thang đo (cỡ chữ trong khung) quyết định, không phải đây.
    """
    h, w = deg.shape[:2]
    x0, y0 = max(0, int(math.floor(rect[0])) - pad), max(0, int(math.floor(rect[1])) - pad)
    x1, y1 = min(w, int(math.ceil(rect[2])) + pad), min(h, int(math.ceil(rect[3])) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0, 0.0
    a = cv2.cvtColor(deg[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) \
        if deg.ndim == 3 else deg[y0:y1, x0:x1].astype(np.float32)
    b = cv2.cvtColor(clean[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) \
        if clean.ndim == 3 else clean[y0:y1, x0:x1].astype(np.float32)
    A, B = _bandpass(a).ravel(), _bandpass(b).ravel()
    A, B = A - A.mean(), B - B.mean()
    nb, na = float(np.linalg.norm(B)), float(np.linalg.norm(A))
    if nb < 1e-3 or na < 1e-3:
        return 0.0, 0.0
    return float(A @ B / (na * nb)), na / nb
