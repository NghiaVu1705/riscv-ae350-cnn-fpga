"""Thống kê cho kiểm chứng: tỉ lệ + bootstrap THEO PHIÊN CHỤP (ảnh cùng phiên không độc lập)."""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import numpy as np


def ratio(items: List[dict], num: str, den: str) -> float:
    d = sum(i[den] for i in items)
    return sum(i[num] for i in items) / d if d else float("nan")


def boot_ci(items: List[dict], stat: Callable[[List[dict]], float], B: int = 1000,
            seed: int = 0) -> Tuple[float, float, float]:
    """Bootstrap THEO PHIÊN CHỤP: ảnh cùng phiên gần như trùng nhau nên không độc lập."""
    if not items:
        return float("nan"), float("nan"), float("nan")
    by: Dict[str, List[dict]] = {}
    for it in items:
        by.setdefault(it["session"], []).append(it)
    keys = list(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        v = stat([x for k in pick for x in by[keys[k]]])
        if not math.isnan(v):
            vals.append(v)
    pt = stat(items)
    if not vals:
        return pt, float("nan"), float("nan")
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def plate_stats(rows: List[dict]) -> Dict[str, Tuple[float, float, float]]:
    def rec(r): return sum(i["tp"] for i in r) / max(1, sum(i["tp"] + i["fn"] for i in r))
    def prec(r): return sum(i["tp"] for i in r) / max(1, sum(i["tp"] + i["fp"] for i in r))
    def miou(r): return sum(i["iou_sum"] for i in r) / max(1, sum(i["tp"] for i in r))
    def top1(r): return sum(i["top1"] for i in r) / max(1, sum(1 for i in r if i["n_gt"]))
    return {"recall": boot_ci(rows, rec), "precision": boot_ci(rows, prec),
            "mean_iou": boot_ci(rows, miou), "top1": boot_ci(rows, top1)}


def ctc_stats(rows: List[dict]) -> Dict[str, Tuple[float, float, float]]:
    """Thống kê PlateOCR_CTC: đọc đúng nguyên biển (exact) và độ chính xác ký tự (1 - ED/len)."""
    def exact_fn(r):
        return sum(i["exact"] for i in r) / max(1, len(r))

    def cacc_fn(r):
        n = sum(i["n_chars"] for i in r)
        ed = sum(i["edit_dist"] for i in r)
        return max(0.0, 1.0 - ed / n) if n else float("nan")

    return {"exact": boot_ci(rows, exact_fn), "char_acc": boot_ci(rows, cacc_fn)}


def char_stats(rows: List[dict]) -> Dict[str, Tuple[float, float, float]]:
    def n_gt(r): return [i for i in r if i["gt_tiles"]]
    return {
        "tile_gt": boot_ci(rows, lambda r: ratio(r, "gt_correct", "gt_tiles")),
        "exact_gt": boot_ci(rows, lambda r: (sum(i["gt_exact"] for i in r) /
                                              max(1, len(n_gt(r))))),
        "auto_split_ok": boot_ci(rows, lambda r: sum(i["auto_ok"] for i in r) / max(1, len(r))),
        "tile_auto": boot_ci(rows, lambda r: (sum(i["auto_correct"] for i in r) /
                                               max(1, sum(i["n_chars"] for i in r if i["auto_ok"])))),
        "e2e": boot_ci(rows, lambda r: sum(i["e2e"] for i in r) / max(1, len(r))),
    }


def fmt(t: Tuple[float, float, float], pct: bool = True) -> str:
    if t is None or math.isnan(t[0]):
        return "n/a"
    k = 100.0 if pct else 1.0
    d = 1 if pct else 3
    lo = "?" if math.isnan(t[1]) else f"{t[1] * k:.{d}f}"
    hi = "?" if math.isnan(t[2]) else f"{t[2] * k:.{d}f}"
    return f"{t[0] * k:.1f}% [{lo}–{hi}]" if pct else f"{t[0]:.3f} [{lo}–{hi}]"
