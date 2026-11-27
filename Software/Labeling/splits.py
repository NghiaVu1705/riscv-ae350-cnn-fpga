"""Chia dữ liệu THEO PHIÊN CHỤP (không chia từng ảnh) để không rò rỉ train ↔ test.

Ảnh chụp liên tiếp (burst, nhiều điện thoại cùng chụp một cảnh) gần như trùng nhau.
Nếu chia ngẫu nhiên từng ảnh thì ảnh "gần giống" rơi vào cả train lẫn test và độ chính
xác đo được bị thổi phồng. Ở đây ảnh được gom theo khoảng cách thời gian chụp
(EXIF DateTimeOriginal; dự phòng: IMG_YYYYMMDD_HHMMSS trong tên file); mỗi phiên nằm
trọn trong MỘT fold. 5 fold: fold 0 = test, fold 1 = val, fold 2-4 = train; ngoài ra
chạy được cross-validation theo fold để có ước lượng chắc hơn khi tập test nhỏ.

Gán fold là CỐ ĐỊNH (lưu trong Data/_sync_state.json): ảnh đã có fold thì không bao giờ
đổi; ảnh mới thừa hưởng fold của phiên chứa nó, phiên hoàn toàn mới được xếp vào fold
đang nhỏ nhất.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

from PIL import Image

GAP_S = 20.0            # hai ảnh cách nhau > 20 s => sang phiên (cảnh) mới
N_FOLDS = 5
SALT = "lpr-capstone-2026"
ROLE = {0: "test", 1: "val"}          # fold còn lại => train

_FN_TIME = re.compile(r"(\d{8})[_-](\d{6})")


def role_of(fold: int) -> str:
    return ROLE.get(fold, "train")


def capture_time(path: Path, orig_name: str = "") -> Optional[dt.datetime]:
    """Giờ chụp: EXIF DateTimeOriginal (+SubSec) -> tên file IMG_YYYYMMDD_HHMMSS."""
    s = ss = None
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
            s = sub.get(36867) or sub.get(36868) or ex.get(306)
            ss = sub.get(37521)
    except Exception:
        pass
    t = None
    if s:
        try:
            t = dt.datetime.strptime(str(s).strip(), "%Y:%m:%d %H:%M:%S")
            if ss and str(ss).strip().isdigit():
                t += dt.timedelta(microseconds=int(str(ss).strip().ljust(6, "0")[:6]))
        except ValueError:
            t = None
    if t is None:
        m = _FN_TIME.search(orig_name or Path(path).name)
        if m:
            try:
                t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            except ValueError:
                t = None
    return t


def cluster_sessions(times: Dict[str, Optional[dt.datetime]],
                     gap_s: float = GAP_S) -> Dict[str, str]:
    """stem -> khoá phiên. Ảnh không có giờ chụp tự thành phiên riêng."""
    known = sorted((t, k) for k, t in times.items() if t is not None)
    out: Dict[str, str] = {}
    start = prev = None
    for t, k in known:
        if prev is None or (t - prev).total_seconds() > gap_s:
            start = t
        out[k] = "s" + start.strftime("%m%d_%H%M%S")
        prev = t
    for k, t in times.items():
        if t is None:
            out[k] = "n_" + k
    return out


def assign_folds(sessions: Dict[str, str], frozen: Dict[str, int],
                 n_folds: int = N_FOLDS) -> Dict[str, int]:
    """stem -> fold (0..n_folds-1). Giữ nguyên mọi gán cũ trong `frozen`."""
    by_sess: Dict[str, list] = defaultdict(list)
    for stem, s in sessions.items():
        by_sess[s].append(stem)
    fold_of = {s: f for s, f in frozen.items() if s in sessions}
    counts = [0] * n_folds
    for f in fold_of.values():
        counts[f] += 1
    fresh = []
    for s, stems in by_sess.items():
        known = [fold_of[x] for x in stems if x in fold_of]
        if known:                                   # phiên đã có ảnh -> ảnh mới theo phiên
            f = Counter(known).most_common(1)[0][0]
            for x in stems:
                if x not in fold_of:
                    fold_of[x] = f
                    counts[f] += 1
        else:
            fresh.append((s, stems))
    # phiên hoàn toàn mới: to trước (LPT), hoà thì theo hash để không lệ thuộc thứ tự
    fresh.sort(key=lambda p: (-len(p[1]),
                              hashlib.md5((SALT + p[0]).encode()).hexdigest()))
    for s, stems in fresh:
        f = min(range(n_folds), key=lambda i: (counts[i], i))
        for x in stems:
            fold_of[x] = f
        counts[f] += len(stems)
    return fold_of
