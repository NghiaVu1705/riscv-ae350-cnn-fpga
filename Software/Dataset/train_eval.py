#!/usr/bin/env python3
"""Kiểm chứng "dữ liệu này đủ tốt chưa?" — huấn luyện PlateNet-T & PlateOCR_CTC (160×48)
rồi ĐO TRÊN ẢNH THẬT CHƯA TỪNG THẤY (CV 5 fold theo phiên chụp).

Dùng:
    .venv/bin/python train_eval.py                  # CV 5 fold, 10.000 mẫu, có baseline
    .venv/bin/python train_eval.py --quick --folds 0 --no-baseline
    .venv/bin/python train_eval.py --curve
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

import augment as A
import camera as C
import models as M
from common import DATA, OCR_H, OCR_W, OcrRec, PlateRec, load_ocr, load_plate, read_tsv

N_FOLDS = 5


@dataclass
class ProofCfg:
    target: int = 10000
    ocr_target: int = 10000
    plate_steps: int = 4000
    ocr_steps: int = 4000
    plate_bs: int = 64
    ocr_bs: int = 128
    seed: int = 7
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    device: str = "auto"
    scales: Tuple[float, ...] = (0.12, 0.20, 0.32)
    hpxs: Tuple[float, ...] = (20.0, 28.0, 40.0)
    sev_eval: Tuple[float, ...] = (0.0, 0.8)
    fractions: Tuple[float, ...] = (0.25, 0.5, 0.75)
    folds: Tuple[int, ...] = tuple(range(N_FOLDS))
    sev_lo: float = 0.0
    sev_hi: float = 1.0
    synth_frac: float = 0.50
    thr_plate_recall: float = 0.95
    thr_plate_precision: float = 0.90
    thr_char_acc: float = 0.95
    thr_e2e: float = 0.80


RESIZE = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}
RESIZE_P = (("area", 0.5), ("linear", 0.3), ("nearest", 0.2))
EVAL_STATS = {"roi_attempted": 0, "roi_dropped": 0, "frame_attempted": 0, "frame_dropped": 0}


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def net_input(gray_full: np.ndarray, method: str = "area") -> np.ndarray:
    return cv2.resize(gray_full, (M.IN_W, M.IN_H), interpolation=RESIZE[method])


def pick_method(key: int) -> str:
    r = np.random.default_rng(1234 + key).random()
    acc = 0.0
    for m, p in RESIZE_P:
        acc += p
        if r < acc:
            return m
    return "area"


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------- nạp dữ liệu ----
def load_aug_frames(aug_dir: Path) -> Tuple[np.ndarray, List[List[tuple]]]:
    rows = read_tsv(aug_dir / "plate" / "manifest.tsv")
    X = np.zeros((len(rows), M.IN_H, M.IN_W), np.uint8)
    boxes: List[List[tuple]] = []
    for i, r in enumerate(rows):
        name = f"aug_{int(r['id']):06d}"
        im = cv2.imread(str(aug_dir / "plate" / "images" / f"{name}.jpg"))
        X[i] = net_input(to_gray(im), pick_method(int(r["id"])))
        boxes.append([tuple(float(v) for v in ln.split()[1:5]) for ln in
                      (aug_dir / "plate" / "labels" / f"{name}.txt").read_text().splitlines()
                      if ln.strip()])
    return X, boxes


def load_aug_ctc(aug_dir: Path) -> Tuple[np.ndarray, List[str]]:
    z = np.load(aug_dir / "ocr" / "plates_ctc.npz")
    return z["x"], [str(t) for t in z["text"]]


def load_real_ctc(data_root: Path, ocr: Sequence[OcrRec], stems: set,
                  plates_by_stem: Dict[str, PlateRec]) -> Tuple[np.ndarray, List[str], List[str], List[int]]:
    xs, texts, out_stems, is2s = [], [], [], []
    for o in ocr:
        if o.stem not in stems:
            continue
        p = plates_by_stem.get(o.stem)
        crop_p = data_root / "OCR" / "plates" / o.plate_file
        im = cv2.imread(str(crop_p), cv2.IMREAD_GRAYSCALE) if crop_p.exists() else None
        if im is None or im.size == 0:
            continue
        interp = cv2.INTER_AREA if im.shape[1] > OCR_W else cv2.INTER_LINEAR
        xs.append(cv2.resize(im, (OCR_W, OCR_H), interpolation=interp))
        texts.append(o.text)
        out_stems.append(o.stem)
        ar = (o.box[2] * p.width) / max(1.0, o.box[3] * p.height) if (p and p.width and p.height) else (im.shape[1] / max(1, im.shape[0]))
        is2s.append(int(ar < 1.65))
    if not xs:
        return np.zeros((0, OCR_H, OCR_W), np.uint8), [], [], []
    return np.stack(xs), texts, out_stems, is2s


def load_synth_pool(data_root: Path, synth_path: Optional[Path], use_synth: bool) -> Tuple[np.ndarray, List[str]]:
    if not use_synth:
        return np.zeros((0, OCR_H, OCR_W), np.uint8), []
    xs, texts = [], []
    sp = synth_path or (data_root / "Aug" / "ocr_synth" / "train_synth_160x48.npz")
    for p in (sp, data_root / "External" / "vn_lp_plates_160x48.npz"):
        if p is not None and p.exists():
            z = np.load(p)
            xs.append(z["x"])
            texts += [str(t) for t in z["text"]]
    if not xs:
        return np.zeros((0, OCR_H, OCR_W), np.uint8), []
    return np.concatenate(xs, axis=0), texts


# --------------------------------------------------------------- tập đánh giá ----
def build_plate_eval(plates: Sequence[PlateRec], cfg: ProofCfg) -> dict:
    acfg = A.AugCfg(seed=cfg.seed)
    X, boxes, meta = [], [], []
    for p in plates:
        src = C.Source(p.path)
        rects = [C.rect_from_norm(b, src.W, src.H) for b in p.boxes]
        groups = C.group_rects(rects)
        for gi in range(len(groups)):
            for f in cfg.scales:
                v = C.fixed_view(src.W, src.H, rects, groups, gi, f)
                if v is None or not v.kept:
                    continue
                clean = C.render_view(src, v, None, 0.0)
                for sev in cfg.sev_eval:
                    if sev <= 0:
                        frame = clean
                    else:
                        g = A.degrade_gated(clean, [v.rects_frame[i] for i in v.kept], sev,
                                            cfg.seed, ("eval", p.stem, gi, f), acfg)
                        EVAL_STATS["frame_attempted"] += 1
                        if g is None:
                            EVAL_STATS["frame_dropped"] += 1
                            continue
                        frame = g[0]
                    X.append(to_gray(frame))
                    boxes.append(v.boxes_norm())
                    meta.append({"session": p.session or p.stem, "stem": p.stem,
                                 "scale": f, "sev": sev})
    return {"G": np.stack(X) if X else np.zeros((0, C.FRAME_H, C.FRAME_W), np.uint8),
            "boxes": boxes, "meta": meta}


def build_ocr_eval(ocr: Sequence[OcrRec], plates: Sequence[PlateRec], cfg: ProofCfg) -> List[dict]:
    by_stem = {p.stem: p for p in plates}
    srcs: Dict[str, C.Source] = {}
    out = []
    for o in ocr:
        p = by_stem[o.stem]
        if o.stem not in srcs:
            srcs[o.stem] = C.Source(p.path)
        ar = (o.box[2] * p.width) / max(1.0, o.box[3] * p.height) if (p.width and p.height) else 2.5
        is2 = int(ar < 1.65)
        for hpx in cfg.hpxs:
            for sev in cfg.sev_eval:
                acfg = A.AugCfg(seed=cfg.seed, sev_lo=sev, sev_hi=sev, h_min=hpx, h_max=hpx)
                r = None
                for attempt in range(4):
                    r = A.make_roi(srcs[o.stem], {"box": o.box, "text": o.text, "splits": o.splits},
                                   C.make_rng(cfg.seed, "evroi", o.plate_file, hpx, sev, attempt), acfg)
                    if r is not None:
                        break
                EVAL_STATS["roi_attempted"] += 1
                if r is None:
                    EVAL_STATS["roi_dropped"] += 1
                    continue
                out.append({"session": p.session or p.stem, "text": o.text, "hpx": hpx,
                            "sev": sev, "roi": r["roi"], "is2": is2})
    return out


# --------------------------------------------------------------- huấn luyện ----
def train_plate(X: np.ndarray, boxes, steps: int, bs: int, dev: torch.device, seed: int,
                tag: str = "") -> M.PlateNetT:
    seed_all(seed)
    net = M.PlateNetT().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    obj_t, box_t = M.plate_targets(boxes)
    Xt, obj_t, box_t = torch.from_numpy(X).to(dev), obj_t.to(dev), box_t.to(dev)
    rng = np.random.default_rng(seed)
    N, order, pos, t0, run = len(X), None, 0, time.time(), 0.0
    for step in range(steps):
        if order is None or pos + bs > N:
            order, pos = rng.permutation(N), 0
        idx = torch.from_numpy(order[pos:pos + bs]).to(dev)
        pos += bs
        x = Xt[idx].float().div_(255.0).unsqueeze(1)
        loss = M.plate_loss(net(x), obj_t[idx], box_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % max(1, steps // 4) == 0:
            log(f"      plate{tag} step {step + 1}/{steps} loss {run:.3f} ({time.time() - t0:.0f}s)")
    return net.eval()


def train_ocr_ctc(X_real: np.ndarray, T_real: Sequence[str],
                  X_ext: np.ndarray, T_ext: Sequence[str],
                  steps: int, bs: int, dev: torch.device, seed: int,
                  synth_frac: float = 0.50, tag: str = "") -> M.PlateOCR_CTC:
    seed_all(seed)
    net = M.PlateOCR_CTC().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    Xt_r = torch.from_numpy(X_real).to(dev) if len(X_real) else None
    has_ext = len(X_ext) > 0 and synth_frac > 0
    Xt_e = torch.from_numpy(X_ext).to(dev) if has_ext else None
    rng = np.random.default_rng(seed)

    nr, ne = len(X_real), len(X_ext)
    ord_r = ord_e = None
    pos_r = pos_e = 0
    t0, run = time.time(), 0.0

    n_ext_b = int(round(bs * synth_frac)) if (has_ext and nr > 0) else (bs if has_ext else 0)
    n_real_b = bs - n_ext_b

    for step in range(steps):
        xs_parts: List[torch.Tensor] = []
        txt_parts: List[str] = []
        if n_real_b > 0 and Xt_r is not None:
            if ord_r is None or pos_r + n_real_b > nr:
                ord_r, pos_r = rng.permutation(nr), 0
            ir = ord_r[pos_r:pos_r + n_real_b]
            pos_r += n_real_b
            xs_parts.append(Xt_r[torch.from_numpy(ir).to(dev)])
            txt_parts += [T_real[int(i)] for i in ir]
        if n_ext_b > 0 and Xt_e is not None:
            if ord_e is None or pos_e + n_ext_b > ne:
                ord_e, pos_e = rng.permutation(ne), 0
            ie = ord_e[pos_e:pos_e + n_ext_b]
            pos_e += n_ext_b
            xs_parts.append(Xt_e[torch.from_numpy(ie).to(dev)])
            txt_parts += [T_ext[int(i)] for i in ie]

        xb = M.ocr_preprocess(torch.cat(xs_parts, dim=0) if len(xs_parts) > 1 else xs_parts[0], aug=True)
        tgt, tgt_len = M.ctc_targets(txt_parts)
        tgt, tgt_len = tgt.to(dev), tgt_len.to(dev)

        loss = M.ctc_loss(net(xb), tgt, tgt_len)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % max(1, steps // 4) == 0:
            log(f"      ocr_ctc{tag} step {step + 1}/{steps} loss {run:.3f} ({time.time() - t0:.0f}s)")
    return net.eval()


# ------------------------------------------------------------------ đánh giá ----
@torch.no_grad()
def eval_plate(net: M.PlateNetT, ev: dict, dev: torch.device) -> List[dict]:
    rows = []
    for method in RESIZE:
        X = torch.from_numpy(np.stack([net_input(g, method) for g in ev["G"]])) if len(ev["G"]) else None
        if X is None:
            continue
        for i in range(0, len(X), 256):
            x = X[i:i + 256].to(dev).float().div_(255.0).unsqueeze(1)
            dets = M.decode_plate(net(x))
            for j, d in enumerate(dets):
                k = i + j
                gts = [(cx * M.IN_W, cy * M.IN_H, w * M.IN_W, h * M.IN_H) for cx, cy, w, h in ev["boxes"][k]]
                tp, fp, fn, ious, top1 = M.match_dets(d, gts)
                m = ev["meta"][k]
                rows.append({"session": m["session"], "scale": m["scale"], "sev": m["sev"],
                             "method": method, "tp": tp, "fp": fp, "fn": fn,
                             "iou_sum": float(sum(ious)), "top1": int(top1), "n_gt": len(gts)})
    return rows


@torch.no_grad()
def eval_ocr_ctc(net: M.PlateOCR_CTC, items: List[dict], dev: torch.device) -> List[dict]:
    if not items:
        return []
    X = np.stack([it["roi"] for it in items])
    preds: List[str] = []
    for i in range(0, len(X), 256):
        xb = M.ocr_preprocess(torch.from_numpy(X[i:i + 256]).to(dev), aug=False)
        preds += M.ctc_decode(net(xb))
    rows = []
    for it, p in zip(items, preds):
        gt = it["text"]
        rows.append({
            "session": it["session"], "hpx": it["hpx"], "sev": it["sev"], "is2": it["is2"],
            "n_chars": len(gt), "exact": int(p == gt),
            "edit_dist": M.char_edit_distance(p, gt),
        })
    return rows


@torch.no_grad()
def eval_real_ctc(net: M.PlateOCR_CTC, X: np.ndarray, texts: Sequence[str], stems: Sequence[str],
                  is2s: Sequence[int], sess: Dict[str, str], dev: torch.device) -> List[dict]:
    if not len(X):
        return []
    preds: List[str] = []
    for i in range(0, len(X), 256):
        xb = M.ocr_preprocess(torch.from_numpy(X[i:i + 256]).to(dev), aug=False)
        preds += M.ctc_decode(net(xb))
    return [{
        "session": sess.get(st, st), "is2": int(is2), "n_chars": len(gt),
        "exact": int(p == gt), "edit_dist": M.char_edit_distance(p, gt),
    } for st, is2, p, gt in zip(stems, is2s, preds, texts)]


@torch.no_grad()
def eval_npz_ctc(net: M.PlateOCR_CTC, path: Path, dev: torch.device) -> Optional[dict]:
    if not path.exists():
        return None
    z = np.load(path)
    X, texts = z["x"], [str(t) for t in z["text"]]
    preds: List[str] = []
    for i in range(0, len(X), 256):
        xb = M.ocr_preprocess(torch.from_numpy(X[i:i + 256]).to(dev), aug=False)
        preds += M.ctc_decode(net(xb))
    ex = sum(int(p == g) for p, g in zip(preds, texts)) / max(1, len(texts))
    ed = sum(M.char_edit_distance(p, g) for p, g in zip(preds, texts))
    nc = sum(len(g) for g in texts)
    return {"n": len(texts), "exact": ex, "char_acc": max(0.0, 1.0 - ed / max(1, nc))}


# ------------------------------------------------------------------- giao thức ----
def run_condition(name: str, data_root: Path, work: Path, train_folds: List[int],
                  plates: List[PlateRec], ocr: List[OcrRec], test_ev: dict, test_ocr: List[dict],
                  real_test: tuple, X_ext: np.ndarray, T_ext: Sequence[str], val_s31_path: Optional[Path],
                  cfg: ProofCfg, dev: torch.device, seed: int, mode: str,
                  only_stems: Optional[set] = None) -> dict:
    t0 = time.time()
    by_stem = {p.stem: p for p in plates}
    stems_tr = {p.stem for p in plates if p.fold in train_folds and
                (only_stems is None or p.stem in only_stems)}
    if mode == "aug":
        aug_dir = work / f"aug_{name}"
        acfg = A.AugCfg(seed=cfg.seed, target=cfg.target, ocr_target=cfg.ocr_target,
                        sev_lo=cfg.sev_lo, sev_hi=cfg.sev_hi)
        A.run(data_root, aug_dir, train_folds, acfg, cfg.workers, 0, True, only_stems=only_stems, quiet=True)
        Xp, bp = load_aug_frames(aug_dir)
        Xo, To = load_aug_ctc(aug_dir)
        Xr, Tr, _, _ = load_real_ctc(data_root, ocr, stems_tr, by_stem)
        if len(Xr):
            Xo = np.concatenate([Xo, Xr, Xr, Xr], axis=0)
            To = To + Tr * 3
        shutil.rmtree(aug_dir, ignore_errors=True)
        ext_x, ext_t, sf = X_ext, T_ext, cfg.synth_frac
    else:
        sub = [p for p in plates if p.stem in stems_tr]
        ev = build_plate_eval(sub, ProofCfg(seed=cfg.seed, sev_eval=(0.0,), scales=cfg.scales))
        Xp = np.stack([net_input(g, pick_method(i)) for i, g in enumerate(ev["G"])]) \
            if len(ev["G"]) else np.zeros((0, M.IN_H, M.IN_W), np.uint8)
        bp = ev["boxes"]
        Xo, To, _, _ = load_real_ctc(data_root, ocr, stems_tr, by_stem)
        ext_x, ext_t, sf = np.zeros((0, OCR_H, OCR_W), np.uint8), [], 0.0

    log(f"    [{name}/{mode}] train: {len(Xp)} khung, {len(Xo)} crop thật + {len(ext_x)} tổng hợp ({time.time() - t0:.0f}s)")
    res: dict = {"n_frames": int(len(Xp)), "n_ocr": int(len(Xo))}
    if len(Xp):
        net_p = train_plate(Xp, bp, cfg.plate_steps, cfg.plate_bs, dev, seed, f"[{name}/{mode}]")
        res["plate"] = eval_plate(net_p, test_ev, dev)
    if len(Xo) or len(ext_x):
        net_o = train_ocr_ctc(Xo, To, ext_x, ext_t, cfg.ocr_steps, cfg.ocr_bs, dev, seed, sf, f"[{name}/{mode}]")
        res["ocr"] = eval_ocr_ctc(net_o, test_ocr, dev)
        res["real_ocr"] = eval_real_ctc(net_o, *real_test, dev)
        if mode == "aug" and val_s31_path is not None:
            s31 = eval_npz_ctc(net_o, val_s31_path, dev)
            if s31 is not None:
                res["synth31"] = s31
    res["seconds"] = round(time.time() - t0, 1)
    return res


def audit(plates: List[PlateRec], ocr: List[OcrRec], synth_n: int) -> dict:
    n_by_fold = {f: sum(1 for p in plates if p.fold == f) for f in range(N_FOLDS)}
    sessions = {p.session for p in plates}
    cls: Dict[str, int] = {}
    for o in ocr:
        for ch in o.text:
            cls[ch] = cls.get(ch, 0) + 1
    wfrac = [b[2] for p in plates for b in p.boxes]
    texts = {o.text for o in ocr}
    out = {"images": len(plates), "images_by_fold": n_by_fold, "sessions": len(sessions),
           "boxes": sum(len(p.boxes) for p in plates), "ocr_lines": len(ocr),
           "distinct_plate_strings": len(texts), "chars_total": sum(cls.values()),
           "classes_seen": len(cls), "class_counts": dict(sorted(cls.items())),
           "box_width_frac_median": float(np.median(wfrac)) if wfrac else None,
           "box_width_frac_p10_p90": [float(np.percentile(wfrac, 10)), float(np.percentile(wfrac, 90))]
           if wfrac else None}
    if synth_n:
        out["synth_ocr"] = {"n": synth_n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=None, help="mặc định <data>/Proof")
    ap.add_argument("--target", type=int, default=10000)
    ap.add_argument("--ocr-target", type=int, default=10000)
    ap.add_argument("--plate-steps", type=int, default=4000)
    ap.add_argument("--ocr-steps", type=int, default=4000)
    ap.add_argument("--folds", default="0,1,2,3,4", help="các fold dùng làm test")
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--synth-ocr", type=Path, default=None)
    ap.add_argument("--synth-frac", type=float, default=0.50)
    ap.add_argument("--sev-lo", type=float, default=0.0)
    ap.add_argument("--sev-hi", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    cfg = ProofCfg(target=a.target, ocr_target=a.ocr_target, plate_steps=a.plate_steps,
                   ocr_steps=a.ocr_steps, seed=a.seed, workers=a.workers, device=a.device,
                   folds=tuple(int(x) for x in a.folds.split(",")),
                   sev_lo=a.sev_lo, sev_hi=a.sev_hi, synth_frac=a.synth_frac)
    if a.quick:
        cfg.target, cfg.ocr_target, cfg.plate_steps, cfg.ocr_steps = 800, 1500, 400, 2000
    out = a.out or (a.data / "Proof")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)
    dev = M.pick_device(cfg.device)

    plates = load_plate(a.data)
    ocr = load_ocr(a.data, plates)
    if len(plates) < N_FOLDS or not ocr:
        raise SystemExit(f"Chưa đủ dữ liệu đã gán ({len(plates)} ảnh, {len(ocr)} dòng biển).")
    by_stem = {p.stem: p for p in plates}
    sess = {p.stem: (p.session or p.stem) for p in plates}
    X_ext, T_ext = load_synth_pool(a.data, a.synth_ocr, not a.no_synth)
    val_s31 = a.data / "Aug" / "ocr_synth" / "val_synth31_160x48.npz"
    if a.no_synth or not val_s31.exists():
        val_s31 = None
    info = audit(plates, ocr, len(X_ext))
    log(f"[dữ liệu] {info['images']} ảnh · {info['boxes']} box · {info['sessions']} phiên · "
        f"{info['distinct_plate_strings']} chuỗi · {info['classes_seen']}/31 lớp thật · "
        f"synth={len(X_ext)} · thiết bị {dev}")

    results: dict = {"cfg": asdict(cfg), "audit": info, "folds": {}, "curve": {}}
    t_all = time.time()
    for k in cfg.folds:
        test_plates = [p for p in plates if p.fold == k]
        test_ocr_recs = [o for o in ocr if o.fold == k]
        train_folds = [f for f in range(N_FOLDS) if f != k]
        if not test_plates or not test_ocr_recs:
            log(f"[fold {k}] không có ảnh/biển test — bỏ qua")
            continue
        log(f"\n=== FOLD {k}: test {len(test_plates)} ảnh / {len(test_ocr_recs)} biển, train fold {train_folds} ===")
        test_ev = build_plate_eval(test_plates, cfg)
        test_ocr = build_ocr_eval(test_ocr_recs, plates, cfg)
        Xr, Tr, St_r, Is2_r = load_real_ctc(a.data, ocr, {p.stem for p in test_plates}, by_stem)
        log(f"    tập test: {len(test_ev['G'])} khung · {len(test_ocr)} crop suy giảm · {len(Xr)} crop thật sạch")
        fr: dict = {}
        fr["aug"] = run_condition(f"f{k}", a.data, work, train_folds, plates, ocr, test_ev,
                                  test_ocr, (Xr, Tr, St_r, Is2_r, sess), X_ext, T_ext, val_s31,
                                  cfg, dev, cfg.seed + k, "aug")
        if not a.no_baseline:
            fr["real"] = run_condition(f"f{k}", a.data, work, train_folds, plates, ocr, test_ev,
                                       test_ocr, (Xr, Tr, St_r, Is2_r, sess), X_ext, T_ext, None,
                                       cfg, dev, cfg.seed + k, "real")
        if a.curve:
            sessions = sorted({sess[p.stem] for p in plates if p.fold in train_folds},
                              key=lambda s: hashlib.md5(f"{cfg.seed}|{s}".encode()).hexdigest())
            for frac in cfg.fractions:
                keep = set(sessions[:max(1, int(round(frac * len(sessions))))])
                only = {p.stem for p in plates if p.fold in train_folds and sess[p.stem] in keep}
                fr[f"aug@{frac}"] = run_condition(f"f{k}-{frac}", a.data, work, train_folds, plates,
                                                  ocr, test_ev, test_ocr, (Xr, Tr, St_r, Is2_r, sess),
                                                  X_ext, T_ext, val_s31, cfg, dev, cfg.seed + k, "aug", only_stems=only)
                fr[f"aug@{frac}"]["n_images"] = len(only)
        results["folds"][str(k)] = fr
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False))
    shutil.rmtree(work, ignore_errors=True)
    results["eval_stats"] = dict(EVAL_STATS)
    results["seconds"] = round(time.time() - t_all, 1)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False))
    from report import write_report
    write_report(results, out)
    log(f"\nXONG ({results['seconds']}s). Báo cáo: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
