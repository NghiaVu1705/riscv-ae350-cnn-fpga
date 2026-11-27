#!/usr/bin/env python3
"""Huấn luyện PlateNet-T (160×128) và PlateOCR_CTC (160×48) trực tiếp trên dữ liệu đã chuẩn bị.

Đầu vào mặc định (đã chống rò rỉ theo phiên chụp):
  PlateNet-T   : Data/Aug/plate/ (train fold 2-4) · val Data/Plate/val.txt · test Data/Plate/test.txt
  PlateOCR_CTC : trộn 50/50 Data/Aug/ocr/plates_ctc.npz (+ 3x train_real_160x48.npz, fold 2-4)
                 và Data/Aug/ocr_synth/train_synth_160x48.npz (+ Data/External/vn_lp_plates_160x48.npz
                 nếu có); val Data/Aug/ocr/val_real_160x48.npz + val_synth31_160x48.npz;
                 test cuối cùng 1 lần trên Data/Aug/ocr/test_real_160x48.npz.

Dùng:
    .venv/bin/python train.py                       # huấn luyện cả 2 mạng -> Data/Models/
    .venv/bin/python train.py --model ocr           # chỉ huấn luyện PlateOCR_CTC
    .venv/bin/python train.py --model plate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

import models as M
from common import ALPHABET, CTC_BLANK, DATA, OCR_H, OCR_T, OCR_W, read_tsv


def _load_plate_split(plate_dir: Path, txt_name: str) -> Tuple[np.ndarray, List[List[tuple]]]:
    txt = plate_dir / txt_name
    if not txt.exists():
        return np.zeros((0, M.IN_H, M.IN_W), np.uint8), []
    rels = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
    xs, boxes = [], []
    for rel in rels:
        im_p = plate_dir / rel
        lb_p = plate_dir / "labels" / f"{Path(rel).stem}.txt"
        if not im_p.exists() or not lb_p.exists():
            continue
        g = cv2.imread(str(im_p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        xs.append(cv2.resize(g, (M.IN_W, M.IN_H), interpolation=cv2.INTER_AREA))
        b = []
        for ln in lb_p.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                b.append(tuple(float(v) for v in p[1:5]))
        boxes.append(b)
    if not xs:
        return np.zeros((0, M.IN_H, M.IN_W), np.uint8), []
    return np.stack(xs), boxes


@torch.no_grad()
def eval_plate_split(net: M.PlateNetT, X: np.ndarray, boxes: List[List[tuple]], dev: torch.device) -> dict:
    if not len(X):
        return {"n": 0, "recall": 0.0, "precision": 0.0, "f1": 0.0, "mean_iou": 0.0}
    net.eval()
    tp = fp = fn = 0
    ious: List[float] = []
    for i in range(0, len(X), 256):
        xb = torch.from_numpy(X[i:i + 256]).to(dev).float().div_(255.0).unsqueeze(1)
        dets = M.decode_plate(net(xb))
        for j, d in enumerate(dets):
            gts = [(cx * M.IN_W, cy * M.IN_H, w * M.IN_W, h * M.IN_H) for cx, cy, w, h in boxes[i + j]]
            tpi, fpi, fni, ioui, _ = M.match_dets(d, gts)
            tp += tpi; fp += fpi; fn += fni; ious += ioui
    rec = tp / max(1, tp + fn)
    prc = tp / max(1, tp + fp)
    f1 = (2 * rec * prc / (rec + prc)) if (rec + prc) > 0 else 0.0
    return {"n": len(X), "recall": round(rec, 4), "precision": round(prc, 4),
            "f1": round(f1, 4), "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4)}


def train_plate_model(data_root: Path, out_dir: Path, steps: int, bs: int, lr: float,
                      dev: torch.device, seed: int) -> dict:
    aug_plate = data_root / "Aug" / "plate"
    if not (aug_plate / "train.txt").exists():
        raise SystemExit(f"Chưa có {aug_plate / 'train.txt'} — chạy augment.py trước.")
    X_tr, B_tr = _load_plate_split(aug_plate, "train.txt")
    X_va, B_va = _load_plate_split(data_root / "Plate", "val.txt")
    X_te, B_te = _load_plate_split(data_root / "Plate", "test.txt")
    print(f"[PlateNet-T] train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}, dev={dev}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.PlateNetT().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    obj_t, box_t = M.plate_targets(B_tr)
    Xt, obj_t, box_t = torch.from_numpy(X_tr).to(dev), obj_t.to(dev), box_t.to(dev)

    best_score = -1.0
    best_state = None
    N, order, pos = len(X_tr), None, 0
    t0, run = time.time(), 0.0
    eval_every = max(10, steps // 5)

    for step in range(steps):
        net.train()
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
        if (step + 1) % eval_every == 0 or step == steps - 1:
            vm = eval_plate_split(net, X_va, B_va, dev)
            score = vm["f1"] if vm["n"] else -run
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"  plate step {step + 1}/{steps} loss={run:.3f} val_F1={vm['f1']:.3f} "
                  f"(R={vm['recall']:.3f} P={vm['precision']:.3f}) [{time.time() - t0:.0f}s]", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
    val_m = eval_plate_split(net, X_va, B_va, dev)
    test_m = eval_plate_split(net, X_te, B_te, dev)
    ckpt = out_dir / "platenet_t.pt"
    torch.save({
        "model": "PlateNetT", "params": M.n_params(net),
        "input_size": [M.IN_W, M.IN_H], "state_dict": net.cpu().state_dict(),
        "val": val_m, "test": test_m,
    }, ckpt)
    print(f"[PlateNet-T] Đã lưu {ckpt} · TEST recall={test_m['recall']:.3f}, prec={test_m['precision']:.3f}, IoU={test_m['mean_iou']:.3f}")
    return {"val": val_m, "test": test_m, "checkpoint": str(ckpt)}


@torch.no_grad()
def eval_ctc_arrays(net: M.PlateOCR_CTC, X: np.ndarray, texts: Sequence[str], dev: torch.device,
                    is2: Optional[np.ndarray] = None) -> dict:
    if not len(X):
        return {"n": 0, "exact": 0.0, "char_acc": 0.0}
    net.eval()
    preds: List[str] = []
    for i in range(0, len(X), 256):
        xb = M.ocr_preprocess(torch.from_numpy(X[i:i + 256]).to(dev), aug=False)
        preds += M.ctc_decode(net(xb))
    exact = sum(int(p == g) for p, g in zip(preds, texts)) / len(texts)
    ed = sum(M.char_edit_distance(p, g) for p, g in zip(preds, texts))
    nc = sum(len(g) for g in texts)
    res: Dict = {"n": len(texts), "exact": round(exact, 4), "char_acc": round(max(0.0, 1.0 - ed / max(1, nc)), 4)}
    if is2 is not None and len(is2) == len(texts):
        for flag, key in ((0, "1line"), (1, "2line")):
            sub = [(p, g) for p, g, f in zip(preds, texts, is2) if int(f) == flag]
            if sub:
                ex_s = sum(int(p == g) for p, g in sub) / len(sub)
                ed_s = sum(M.char_edit_distance(p, g) for p, g in sub)
                nc_s = sum(len(g) for _, g in sub)
                res[key] = {"n": len(sub), "exact": round(ex_s, 4),
                            "char_acc": round(max(0.0, 1.0 - ed_s / max(1, nc_s)), 4)}
    return res


def train_ocr_model(data_root: Path, out_dir: Path, steps: int, bs: int, lr: float,
                    synth_frac: float, use_synth: bool, dev: torch.device, seed: int) -> dict:
    ctc_npz = data_root / "Aug" / "ocr" / "plates_ctc.npz"
    if not ctc_npz.exists():
        raise SystemExit(f"Chưa có {ctc_npz} — chạy augment.py trước.")
    zr = np.load(ctc_npz)
    X_r, T_r = [zr["x"]], [str(t) for t in zr["text"]]

    tr_real = data_root / "Aug" / "ocr" / "train_real_160x48.npz"
    if tr_real.exists():
        zrr = np.load(tr_real)
        if len(zrr["x"]):
            for _ in range(3):
                X_r.append(zrr["x"])
                T_r += [str(t) for t in zrr["text"]]
    X_real = np.concatenate(X_r, axis=0)

    X_ext_l, T_ext = [], []
    if use_synth and synth_frac > 0:
        for p in (data_root / "Aug" / "ocr_synth" / "train_synth_160x48.npz",
                  data_root / "External" / "vn_lp_plates_160x48.npz"):
            if p.exists():
                ze = np.load(p)
                X_ext_l.append(ze["x"])
                T_ext += [str(t) for t in ze["text"]]
    X_ext = np.concatenate(X_ext_l, axis=0) if X_ext_l else np.zeros((0, OCR_H, OCR_W), np.uint8)

    def _load_eval(p: Path):
        if not p.exists():
            return np.zeros((0, OCR_H, OCR_W), np.uint8), [], None
        z = np.load(p)
        is2 = z["is_2line_est"] if "is_2line_est" in z else (z["is_2line"] if "is_2line" in z else None)
        return z["x"], [str(t) for t in z["text"]], is2

    X_vr, T_vr, I_vr = _load_eval(data_root / "Aug" / "ocr" / "val_real_160x48.npz")
    X_vs, T_vs, I_vs = _load_eval(data_root / "Aug" / "ocr_synth" / "val_synth31_160x48.npz")
    X_te, T_te, I_te = _load_eval(data_root / "Aug" / "ocr" / "test_real_160x48.npz")

    print(f"[PlateOCR_CTC] train_real={len(X_real)}, train_synth={len(X_ext)}, "
          f"val_real={len(X_vr)}, val_synth31={len(X_vs)}, test_real={len(X_te)}, dev={dev}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.PlateOCR_CTC().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    Xt_r = torch.from_numpy(X_real).to(dev)
    has_ext = len(X_ext) > 0 and synth_frac > 0
    Xt_e = torch.from_numpy(X_ext).to(dev) if has_ext else None
    n_ext_b = int(round(bs * synth_frac)) if has_ext else 0
    n_real_b = bs - n_ext_b

    nr, ne = len(X_real), len(X_ext)
    ord_r = ord_e = None
    pos_r = pos_e = 0
    best_score = -1.0
    best_state = None
    t0, run = time.time(), 0.0
    eval_every = max(10, steps // 6)

    for step in range(steps):
        net.train()
        xs_parts: List[torch.Tensor] = []
        txt_parts: List[str] = []
        if n_real_b > 0:
            if ord_r is None or pos_r + n_real_b > nr:
                ord_r, pos_r = rng.permutation(nr), 0
            ir = ord_r[pos_r:pos_r + n_real_b]
            pos_r += n_real_b
            xs_parts.append(Xt_r[torch.from_numpy(ir).to(dev)])
            txt_parts += [T_r[int(i)] for i in ir]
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

        if (step + 1) % eval_every == 0 or step == steps - 1:
            mr = eval_ctc_arrays(net, X_vr, T_vr, dev, I_vr)
            ms = eval_ctc_arrays(net, X_vs, T_vs, dev, I_vs)
            score = (0.5 * mr["exact"] + 0.5 * ms["exact"]) if (mr["n"] and ms["n"]) else (mr["exact"] or ms["exact"] or -run)
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"  ocr step {step + 1}/{steps} loss={run:.3f} "
                  f"val_real(ex={mr['exact']:.3f},ch={mr['char_acc']:.3f}) "
                  f"val_31(ex={ms['exact']:.3f},ch={ms['char_acc']:.3f}) [{time.time() - t0:.0f}s]", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
    val_r = eval_ctc_arrays(net, X_vr, T_vr, dev, I_vr)
    val_s = eval_ctc_arrays(net, X_vs, T_vs, dev, I_vs)
    test_r = eval_ctc_arrays(net, X_te, T_te, dev, I_te)
    ckpt = out_dir / "plateocr_ctc.pt"
    torch.save({
        "model": "PlateOCR_CTC", "params": M.n_params(net),
        "input_size": [OCR_W, OCR_H], "output_steps": OCR_T,
        "norm": "[-1,1] (x/127.5 - 1.0)",
        "alphabet": ALPHABET, "ctc_blank": CTC_BLANK,
        "state_dict": net.cpu().state_dict(),
        "val_real": val_r, "val_synth31": val_s, "test_real": test_r,
    }, ckpt)
    l1_str = (f"1L(ex={test_r['1line']['exact']:.3f},ch={test_r['1line']['char_acc']:.3f})"
              if "1line" in test_r else "")
    l2_str = (f"2L(ex={test_r['2line']['exact']:.3f},ch={test_r['2line']['char_acc']:.3f})"
              if "2line" in test_r else "")
    print(f"[PlateOCR_CTC] Đã lưu {ckpt} · TEST exact={test_r['exact']:.3f}, char_acc={test_r['char_acc']:.3f} "
          f"[{l1_str} {l2_str}], val31 exact={val_s['exact']:.3f} (ch={val_s['char_acc']:.3f})")
    return {"val_real": val_r, "val_synth31": val_s, "test_real": test_r, "checkpoint": str(ckpt)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=DATA / "Models")
    ap.add_argument("--model", choices=["plate", "ocr", "both"], default="both")
    ap.add_argument("--plate-steps", type=int, default=4000)
    ap.add_argument("--ocr-steps", type=int, default=6000)
    ap.add_argument("--plate-bs", type=int, default=64)
    ap.add_argument("--ocr-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--synth-frac", type=float, default=0.50)
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = M.pick_device(args.device)
    summary: dict = {"device": str(dev), "seed": args.seed}
    if args.model in ("plate", "both"):
        summary["plate"] = train_plate_model(args.data, args.out, args.plate_steps, args.plate_bs, args.lr, dev, args.seed)
    if args.model in ("ocr", "both"):
        summary["ocr"] = train_ocr_model(args.data, args.out, args.ocr_steps, args.ocr_bs, args.lr,
                                         args.synth_frac, not args.no_synth, dev, args.seed)
    (args.out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
