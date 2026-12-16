#!/usr/bin/env python3
"""Huấn luyện PlateNet-T+ (160×128) và PlateOCR_CTC (160×48) tối ưu cho FPGA GW5AST-138B.

Đặc điểm huấn luyện:
  - Chống rò rỉ theo phiên chụp (train: fold 2-4, val: fold 1, test: fold 0).
  - PlateNet-T+: online zoom-out đa tỷ lệ (đẩy mạnh mẫu biển nhỏ 10%-18% khung),
    dịch khung, nhiễu quang học/cảm biến, trộn nội suy resize, Focal BCE + GIoU + SmoothL1,
    tự chọn ngưỡng conf tốt nhất trên val_cam (4:3 clean + cam sev=0.8).
  - PlateOCR_CTC: trộn 50/50 ảnh thật tăng cường + ảnh thật gốc (fold 2-4) với biển tổng hợp
    31 lớp (20.000 mẫu), tăng cường hình học + mờ + quang học trên GPU, OneCycleLR + EMA.
  - Chuẩn hoá chung int8 không mất mát: (u8 - 128) / 128.0 == int8(u8 ^ 0x80) * 2^-7.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

import augment as A
import models as M
from common import ALPHABET, CTC_BLANK, DATA, OCR_H, OCR_T, OCR_W


def _load_plate_split(plate_dir: Path, txt_name: str,
                      interp: int = cv2.INTER_AREA) -> Tuple[np.ndarray, List[List[tuple]]]:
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
        xs.append(cv2.resize(g, (M.IN_W, M.IN_H), interpolation=interp))
        b = []
        for ln in lb_p.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                b.append(tuple(float(v) for v in p[1:5]))
        boxes.append(b)
    if not xs:
        return np.zeros((0, M.IN_H, M.IN_W), np.uint8), []
    return np.stack(xs), boxes


def _sample_plate_batch(
    rng: np.random.Generator,
    X_tr: np.ndarray,
    B_tr: List[List[tuple]],
    idxs: np.ndarray,
) -> Tuple[np.ndarray, List[List[tuple]]]:
    """Tăng cường online cho PlateNet-T+: zoom-out biển nhỏ, dịch khung, nhiễu & trộn nội suy."""
    B = len(idxs)
    out_x = np.empty((B, M.IN_H, M.IN_W), dtype=np.uint8)
    out_b: List[List[tuple]] = []
    interps = (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST)

    for k, i in enumerate(idxs):
        img = X_tr[int(i)]
        boxes = B_tr[int(i)]
        r = rng.random()

        if r < 0.55:
            # Zoom-out (tạo thêm biển nhỏ 10%-20% chiều rộng khung trên nền bối cảnh nhiễu mượt)
            scale = float(rng.uniform(0.38, 0.92))
            nw = max(32, int(round(M.IN_W * scale)))
            nh = max(24, int(round(M.IN_H * scale)))
            ox = int(rng.integers(0, M.IN_W - nw + 1))
            oy = int(rng.integers(0, M.IN_H - nh + 1))

            # Nền giả lập từ ảnh ngẫu nhiên khác làm mờ mạnh hoặc màu trung bình
            bg_i = int(rng.integers(0, len(X_tr)))
            bg_mean = int(np.mean(X_tr[bg_i]))
            canvas = np.full((M.IN_H, M.IN_W), bg_mean, dtype=np.uint8)
            if rng.random() < 0.5:
                # Chèn texture nền từ cạnh ảnh không có biển hoặc gradient
                grad = np.linspace(
                    max(0, bg_mean - 30), min(255, bg_mean + 30), M.IN_H, dtype=np.float32
                )[:, None]
                noise = rng.normal(0, 6.0, (M.IN_H, M.IN_W)).astype(np.float32)
                canvas = np.clip(grad + noise, 0, 255).astype(np.uint8)

            interp = interps[int(rng.integers(0, len(interps)))]
            small = cv2.resize(img, (nw, nh), interpolation=interp)
            canvas[oy:oy + nh, ox:ox + nw] = small

            new_boxes = []
            for cx, cy, w, h in boxes:
                ncx = (ox + cx * nw) / M.IN_W
                ncy = (oy + cy * nh) / M.IN_H
                nw_b = (w * nw) / M.IN_W
                nh_b = (h * nh) / M.IN_H
                if nw_b * M.IN_W >= 6.0 and nh_b * M.IN_H >= 3.5:
                    new_boxes.append((ncx, ncy, nw_b, nh_b))
            img = canvas
            boxes = new_boxes
        elif r < 0.80:
            # Dịch nhẹ ±10%
            dx = int(rng.integers(-14, 15))
            dy = int(rng.integers(-10, 11))
            bg_val = int(np.mean(img))
            canvas = np.full((M.IN_H, M.IN_W), bg_val, dtype=np.uint8)
            sx0, sy0 = max(0, -dx), max(0, -dy)
            dx0, dy0 = max(0, dx), max(0, dy)
            cw = M.IN_W - abs(dx)
            ch = M.IN_H - abs(dy)
            canvas[dy0:dy0 + ch, dx0:dx0 + cw] = img[sy0:sy0 + ch, sx0:sx0 + cw]
            new_boxes = []
            for cx, cy, w, h in boxes:
                ncx = cx + dx / M.IN_W
                ncy = cy + dy / M.IN_H
                x0 = max(0.0, ncx - w / 2)
                y0 = max(0.0, ncy - h / 2)
                x1 = min(1.0, ncx + w / 2)
                y1 = min(1.0, ncy + h / 2)
                if (x1 - x0) >= 0.65 * w and (y1 - y0) >= 0.65 * h:
                    new_boxes.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0))
            img = canvas
            boxes = new_boxes

        # Lật ngang 50% (phát hiện vùng biển đối xứng, nhân đôi đa dạng vị trí)
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
            boxes = [(1.0 - cx, cy, w, h) for cx, cy, w, h in boxes]

        # Quang học nhẹ + mờ nhẹ
        if rng.random() < 0.7:
            gain = float(rng.uniform(0.75, 1.25))
            bias = float(rng.uniform(-22.0, 22.0))
            img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        if rng.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0.7)

        out_x[k] = img
        out_b.append(boxes)

    return out_x, out_b


@torch.no_grad()
def eval_plate_split(net: M.PlateNetT, X: np.ndarray, boxes: List[List[tuple]],
                     dev: torch.device, thr: float = 0.5) -> dict:
    if not len(X):
        return {"n": 0, "recall": 0.0, "precision": 0.0, "f1": 0.0, "mean_iou": 0.0}
    net.eval()
    tp = fp = fn = 0
    ious: List[float] = []
    for i in range(0, len(X), 256):
        xb = M.plate_preprocess(torch.from_numpy(X[i:i + 256]).to(dev))
        dets = M.decode_plate(net(xb), thr=thr)
        for j, d in enumerate(dets):
            gts = [(cx * M.IN_W, cy * M.IN_H, w * M.IN_W, h * M.IN_H) for cx, cy, w, h in boxes[i + j]]
            tpi, fpi, fni, ioui, _ = M.match_dets(d, gts)
            tp += tpi
            fp += fpi
            fn += fni
            ious += ioui
    rec = tp / max(1, tp + fn)
    prc = tp / max(1, tp + fp)
    f1 = (2 * rec * prc / (rec + prc)) if (rec + prc) > 0 else 0.0
    return {
        "n": len(X),
        "recall": round(rec, 4),
        "precision": round(prc, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def _update_ema(ema: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k], alpha=1.0 - decay)
            else:
                v.copy_(msd[k])


def train_plate_model(data_root: Path, out_dir: Path, steps: int, bs: int, lr: float,
                      dev: torch.device, seed: int, init: Optional[Path] = None,
                      cards: Optional[Path] = None) -> dict:
    aug_plate = data_root / "Aug" / "plate"
    if not (aug_plate / "train.txt").exists():
        raise SystemExit(f"Chưa có {aug_plate / 'train.txt'} — chạy augment.py trước.")
    val_cam_d, test_cam_d = aug_plate / "val_cam", aug_plate / "test_cam"
    if not ((val_cam_d / "clean.txt").exists() and (val_cam_d / "cam.txt").exists()
            and (test_cam_d / "clean.txt").exists() and (test_cam_d / "cam.txt").exists()):
        print("[PlateNet-T+] Đang tạo val_cam/ & test_cam/ 4:3 (320×240) từ fold 1 & 0...")
        A.export_plate_cam_eval(data_root, data_root / "Aug")

    X_tr, B_tr = _load_plate_split(aug_plate, "train.txt")
    if cards:
        extra = np.load(cards)
        X_tr = np.concatenate((X_tr, extra["x"]))
        B_tr.extend([[tuple(box)] for box in extra["boxes"]])
    X_va_c, B_va_c = _load_plate_split(val_cam_d, "clean.txt")
    X_va_d, B_va_d = _load_plate_split(val_cam_d, "cam.txt")
    X_te_c, B_te_c = _load_plate_split(test_cam_d, "clean.txt")
    X_te_d, B_te_d = _load_plate_split(test_cam_d, "cam.txt")
    X_te_nn, B_te_nn = _load_plate_split(test_cam_d, "cam.txt", interp=cv2.INTER_NEAREST)
    print(f"[PlateNet-T+] train={len(X_tr)}, val_cam(clean/cam)={len(X_va_c)}/{len(X_va_d)}, "
          f"test_cam(clean/cam)={len(X_te_c)}/{len(X_te_d)}, dev={dev}", flush=True)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.PlateNetT(drop=0.05).to(dev)
    if init:
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["state_dict"])
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.12)

    best_score = -1.0
    best_state = None
    N, order, pos = len(X_tr), None, 0
    t0, run = time.time(), 0.0
    eval_every = max(50, steps // 10)

    for step in range(steps):
        net.train()
        if order is None or pos + bs > N:
            order, pos = rng.permutation(N), 0
        idxs = order[pos:pos + bs]
        pos += bs

        xb_u8, bb = _sample_plate_batch(rng, X_tr, B_tr, idxs)
        obj_t, box_t = M.plate_targets(bb)
        x = M.plate_preprocess(torch.from_numpy(xb_u8).to(dev))
        loss = M.plate_loss(net(x), obj_t.to(dev), box_t.to(dev))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        _update_ema(ema, net, decay=0.992 if step > 200 else 0.95)

        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % eval_every == 0 or step == steps - 1:
            for cand_name, cand in (("raw", net), ("ema", ema)):
                vm_c = eval_plate_split(cand, X_va_c, B_va_c, dev, thr=0.5)
                vm_d = eval_plate_split(cand, X_va_d, B_va_d, dev, thr=0.5)
                score = 0.5 * (vm_c["f1"] + vm_d["f1"]) if (vm_c["n"] and vm_d["n"]) else -run
                if score >= best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                if cand_name == "ema":
                    print(
                        f"  plate step {step + 1}/{steps} loss={run:.3f} "
                        f"val_clean_F1={vm_c['f1']:.3f} (R={vm_c['recall']:.3f} P={vm_c['precision']:.3f} IoU={vm_c['mean_iou']:.3f}) "
                        f"val_cam_F1={vm_d['f1']:.3f} (R={vm_d['recall']:.3f} P={vm_d['precision']:.3f}) [{time.time() - t0:.0f}s]",
                        flush=True,
                    )

    if best_state is not None:
        net.load_state_dict(best_state)

    # Tinh chỉnh ngưỡng conf trên val_cam (chỉ dùng fold 1, tuyệt đối không dùng test_cam)
    best_thr, best_vf1 = 0.5, -1.0
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        vc = eval_plate_split(net, X_va_c, B_va_c, dev, thr=thr)
        vd = eval_plate_split(net, X_va_d, B_va_d, dev, thr=thr)
        f1_avg = 0.5 * (vc["f1"] + vd["f1"])
        if f1_avg > best_vf1:
            best_vf1, best_thr = f1_avg, thr

    val_c = eval_plate_split(net, X_va_c, B_va_c, dev, thr=best_thr)
    val_d = eval_plate_split(net, X_va_d, B_va_d, dev, thr=best_thr)
    test_c = eval_plate_split(net, X_te_c, B_te_c, dev, thr=best_thr)
    test_d = eval_plate_split(net, X_te_d, B_te_d, dev, thr=best_thr)
    test_nn = eval_plate_split(net, X_te_nn, B_te_nn, dev, thr=best_thr)

    ckpt = out_dir / "platenet_t.pt"
    torch.save({
        "model": "PlateNetT",
        "arch": "PlateNetT-BN-6L",
        "params": M.n_params(net),
        "input_size": [M.IN_W, M.IN_H],
        "norm": "(u8 - 128) / 128.0",
        "conf_thr": best_thr,
        "state_dict": net.cpu().state_dict(),
        "val_clean": val_c,
        "val_cam": val_d,
        "test_clean": test_c,
        "test_cam": test_d,
        "test_cam_nearest": test_nn,
    }, ckpt)
    print(
        f"[PlateNet-T+] Đã lưu {ckpt} (thr={best_thr:.2f}, params={M.n_params(net)})\n"
        f"  TEST 4:3 clean (sev=0.0): R={test_c['recall']:.4f}, P={test_c['precision']:.4f}, F1={test_c['f1']:.4f}, IoU={test_c['mean_iou']:.4f}\n"
        f"  TEST 4:3 cam   (sev=0.8): R={test_d['recall']:.4f}, P={test_d['precision']:.4f}, F1={test_d['f1']:.4f}, IoU={test_d['mean_iou']:.4f}\n"
        f"  TEST 4:3 cam INTER_NEAREST: R={test_nn['recall']:.4f}, P={test_nn['precision']:.4f}, F1={test_nn['f1']:.4f}",
        flush=True,
    )
    return {
        "conf_thr": best_thr,
        "params": M.n_params(net),
        "val_clean": val_c,
        "val_cam": val_d,
        "test_clean": test_c,
        "test_cam": test_d,
        "test_cam_nearest": test_nn,
        "checkpoint": str(ckpt),
    }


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
                res[key] = {
                    "n": len(sub),
                    "exact": round(ex_s, 4),
                    "char_acc": round(max(0.0, 1.0 - ed_s / max(1, nc_s)), 4),
                }
    return res


def train_ocr_model(data_root: Path, out_dir: Path, steps: int, bs: int, lr: float,
                    synth_frac: float, use_synth: bool, dev: torch.device, seed: int,
                    init: Optional[Path] = None, synth_dir: Optional[Path] = None) -> dict:
    synth_dir = synth_dir or data_root / "Aug" / "ocr_synth"
    ctc_npz = data_root / "Aug" / "ocr" / "plates_ctc.npz"
    if not ctc_npz.exists():
        raise SystemExit(f"Chưa có {ctc_npz} — chạy augment.py trước.")
    zr = np.load(ctc_npz)
    X_r, T_r = [zr["x"]], [str(t) for t in zr["text"]]

    tr_real = data_root / "Aug" / "ocr" / "train_real_160x48.npz"
    if tr_real.exists():
        zrr = np.load(tr_real)
        if len(zrr["x"]):
            for _ in range(4):
                X_r.append(zrr["x"])
                T_r += [str(t) for t in zrr["text"]]
    X_real = np.concatenate(X_r, axis=0)

    X_ext_l, T_ext = [], []
    if use_synth and synth_frac > 0:
        for p in (synth_dir / "train_synth_160x48.npz",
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
    X_vs, T_vs, I_vs = _load_eval(synth_dir / "val_synth31_160x48.npz")
    X_te, T_te, I_te = _load_eval(data_root / "Aug" / "ocr" / "test_real_160x48.npz")

    print(f"[PlateOCR_CTC] train_real={len(X_real)}, train_synth={len(X_ext)}, "
          f"val_real={len(X_vr)}, val_synth31={len(X_vs)}, test_real={len(X_te)}, dev={dev}", flush=True)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.PlateOCR_CTC(drop=0.06).to(dev)
    if init:
        checkpoint = torch.load(init, map_location="cpu", weights_only=True)
        if checkpoint["alphabet"] != ALPHABET or checkpoint["ctc_blank"] != CTC_BLANK:
            raise ValueError("Bảng ký tự checkpoint không khớp")
        net.load_state_dict(checkpoint["state_dict"])
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.12)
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
    eval_every = max(50, steps // 10)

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
        _update_ema(ema, net, decay=0.995 if step > 500 else 0.96)
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()

        if (step + 1) % eval_every == 0 or step == steps - 1:
            for cand_name, cand in (("raw", net), ("ema", ema)):
                mr = eval_ctc_arrays(cand, X_vr, T_vr, dev, I_vr)
                ms = eval_ctc_arrays(cand, X_vs, T_vs, dev, I_vs)
                score = (0.55 * mr["exact"] + 0.45 * ms["exact"]) if (mr["n"] and ms["n"]) else (mr["exact"] or ms["exact"] or -run)
                if score >= best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                if cand_name == "ema":
                    print(
                        f"  ocr step {step + 1}/{steps} loss={run:.3f} "
                        f"val_real(ex={mr['exact']:.3f},ch={mr['char_acc']:.3f}) "
                        f"val_31(ex={ms['exact']:.3f},ch={ms['char_acc']:.3f}) [{time.time() - t0:.0f}s]",
                        flush=True,
                    )

    if best_state is not None:
        net.load_state_dict(best_state)
    val_r = eval_ctc_arrays(net, X_vr, T_vr, dev, I_vr)
    val_s = eval_ctc_arrays(net, X_vs, T_vs, dev, I_vs)
    test_r = eval_ctc_arrays(net, X_te, T_te, dev, I_te)
    ckpt = out_dir / "plateocr_ctc.pt"
    torch.save({
        "model": "PlateOCR_CTC",
        "params": M.n_params(net),
        "input_size": [OCR_W, OCR_H],
        "output_steps": OCR_T,
        "norm": "(u8 - 128) / 128.0",
        "alphabet": ALPHABET,
        "ctc_blank": CTC_BLANK,
        "state_dict": net.cpu().state_dict(),
        "val_real": val_r,
        "val_synth31": val_s,
        "test_real": test_r,
    }, ckpt)
    l1_str = (f"1L(ex={test_r['1line']['exact']:.3f},ch={test_r['1line']['char_acc']:.3f})"
              if "1line" in test_r else "")
    l2_str = (f"2L(ex={test_r['2line']['exact']:.3f},ch={test_r['2line']['char_acc']:.3f})"
              if "2line" in test_r else "")
    print(
        f"[PlateOCR_CTC] Đã lưu {ckpt} · TEST exact={test_r['exact']:.4f}, char_acc={test_r['char_acc']:.4f} "
        f"[{l1_str} {l2_str}], val31 exact={val_s['exact']:.4f} (ch={val_s['char_acc']:.4f})",
        flush=True,
    )
    return {"params": M.n_params(net), "val_real": val_r, "val_synth31": val_s, "test_real": test_r, "checkpoint": str(ckpt)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=DATA / "Models")
    ap.add_argument("--model", choices=["plate", "ocr", "both"], default="both")
    ap.add_argument("--plate-init", type=Path)
    ap.add_argument("--plate-cards", type=Path)
    ap.add_argument("--plate-steps", type=int, default=6000)
    ap.add_argument("--ocr-steps", type=int, default=10000)
    ap.add_argument("--ocr-init", type=Path, help="Tiếp tục từ checkpoint PlateOCR_CTC")
    ap.add_argument("--synth-dir", type=Path, help="Thư mục train/val của synth_plates.py")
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
        summary["plate"] = train_plate_model(args.data, args.out, args.plate_steps, args.plate_bs, args.lr, dev, args.seed,
                                             args.plate_init, args.plate_cards)
    if args.model in ("ocr", "both"):
        summary["ocr"] = train_ocr_model(args.data, args.out, args.ocr_steps, args.ocr_bs, args.lr,
                                         args.synth_frac, not args.no_synth, dev, args.seed,
                                         args.ocr_init, args.synth_dir)
    (args.out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
