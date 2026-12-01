#!/usr/bin/env python3
"""Ensemble-to-Single Knowledge Distillation: (V2 + V3 + V4) -> Folded Single V4 (236.0 KB FPGA CNN).

1. Precomputes exact (V2 + V3 + V4) ensemble top-6 soft probability targets (T=1.5) strictly on
   TRAINING data (train_synth + train_real folds 2-4) — zero val/test leakage, zero teacher overhead
   during student updates.
2. Fine-tunes folded PlateOCRFPGANetV4 (9 plain Conv3x3 SAME layers, 236.0 KB <= 250 KB,
   37.5 KB peak fmap <= 41 KB) with combined CTC + frame-level soft-target KL loss plus
   fresh steep-keystone & heavy-motion-blur chars74k plates (font_id % 5 != 0).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    ALPHABET,
    CTC_BLANK,
    N_CTC_CLASS,
    PlateOCRFPGANetV2,
    PlateOCRFPGANetV3,
    PlateOCRFPGANetV4,
    count_parameters,
    ctc_greedy_decode,
    fuse_model_bn,
)
from postprocess import ctc_prefix_beam_search
from preprocess import normalize_plate_batch_uint8
from quickstart_dataloader import CLASS_OF, eval_predictions
from train import encode_targets, evaluate_dataset, per_class_accuracy, update_ema

ROOT = Path(__file__).resolve().parent


def load_fused_model(cls, ckpt_path: Path) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    is_fused = bool(ckpt.get("is_fused", False))
    m = cls(n_classes=N_CTC_CLASS, use_aux=(not is_fused) and ("aux_2line.weight" in ckpt["model_state"]))
    if is_fused:
        fused = fuse_model_bn(m)
        fused.load_state_dict(ckpt["model_state"], strict=True)
    else:
        m.load_state_dict(ckpt["model_state"], strict=False)
        fused = fuse_model_bn(m)
    return fused.eval()


@torch.no_grad()
def precompute_teacher_topk(
    teachers: List[Tuple[nn.Module, float, float]],
    x_u8: np.ndarray,
    temp: float = 1.5,
    top_k: int = 6,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ensemble averaged soft probs at temperature T and compress to top-K (idx_u8, prob_f16)."""
    n = len(x_u8)
    idx_out = np.empty((n, 80, top_k), dtype=np.uint8)
    prob_out = np.empty((n, 80, top_k), dtype=np.float16)
    t0 = time.perf_counter()

    # Put teachers in channels_last for fast CPU inference
    cl_teachers = [(m.to(memory_format=torch.channels_last), lo, hi) for m, lo, hi in teachers]

    for start in range(0, n, batch_size):
        chunk = x_u8[start : start + batch_size]
        prob_sum = None
        for m, lo, hi in cl_teachers:
            xn = normalize_plate_batch_uint8(chunk, lo_pct=lo, hi_pct=hi)
            xb = torch.from_numpy(xn).unsqueeze(1).contiguous(memory_format=torch.channels_last)
            logits = m(xb)  # [B, 80, 32]
            p = F.softmax(logits / temp, dim=-1)
            prob_sum = p if prob_sum is None else (prob_sum + p)
        p_avg = prob_sum / float(len(cl_teachers))
        vals, idxs = torch.topk(p_avg, k=top_k, dim=-1)
        # Renormalize top-K to sum to 1 (captures >99.9% mass)
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        end = start + len(chunk)
        idx_out[start:end] = idxs.numpy().astype(np.uint8)
        prob_out[start:end] = vals.numpy().astype(np.float16)

    print(f"  Precomputed ensemble top-{top_k} targets for {n:,} train samples in {time.perf_counter()-t0:.1f}s")
    return idx_out, prob_out


def sparse_kd_loss(student_logits: torch.Tensor, tea_idx: torch.Tensor, tea_prob: torch.Tensor, temp: float) -> torch.Tensor:
    """Cross-entropy KD loss -sum_k p_tea * log_softmax(stu / T) * T^2."""
    log_p_stu = F.log_softmax(student_logits / temp, dim=-1)  # [B, 80, 32]
    gathered = log_p_stu.gather(dim=-1, index=tea_idx.long())  # [B, 80, K]
    ce = -(tea_prob.float() * gathered).sum(dim=-1).mean()
    # Subtract teacher entropy so loss >= 0 and matches exact KL(p_tea || p_stu)
    ent = -(tea_prob.float() * tea_prob.float().clamp(min=1e-7).log()).sum(dim=-1).mean()
    return (ce - ent) * (temp * temp)


def mild_aligned_aug(x: torch.Tensor, p_noise: float = 0.25) -> torch.Tensor:
    """Alignment-preserving contrast/brightness/noise/stroke aug (zero pixel shift for exact frame KD)."""
    b = x.size(0)
    alpha = torch.empty((b, 1, 1, 1)).uniform_(0.88, 1.12)
    beta = torch.empty((b, 1, 1, 1)).uniform_(-0.12, 0.12)
    x = x * alpha + beta
    if p_noise > 0:
        mask = (torch.rand((b, 1, 1, 1)) < p_noise).float()
        sigma = torch.empty((b, 1, 1, 1)).uniform_(0.01, 0.035)
        x = x + mask * sigma * torch.randn_like(x)
    return x.clamp_(-1.0, 1.0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--kd-weight", type=float, default=0.45)
    parser.add_argument("--temp", type=float, default=1.5)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "v4_kd"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d_rdy = ROOT / "ready_160x48"
    gen_dir = d_rdy / "generated_train"

    # Load training pools (strictly folds 2-4 & train_synth & font_id % 5 != 0)
    z_aug = np.load(d_rdy / "plates_ctc.npz")
    z_tr = np.load(d_rdy / "train_real_160x48.npz")
    z_st = np.load(d_rdy / "train_synth_160x48.npz")
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")

    assert all(f in {2, 3, 4} for f in set(z_aug["fold"].tolist()))
    assert set(z_va["fold"].tolist()) == {1}

    with open(d_rdy / "manifest_aug_real.tsv", encoding="utf8", newline="") as f:
        aug_rows = list(csv.DictReader(f, delimiter="\t"))
    keep_idx = np.array(
        [i for i, r in enumerate(aug_rows) if float(r["retain"]) >= 0.82 and float(r["sev"]) <= 0.85],
        dtype=np.int64,
    )
    real_x_parts = [z_aug["x"][keep_idx], z_tr["x"], z_tr["x"]]
    real_t_parts = [str(z_aug["text"][i]) for i in keep_idx] + [str(t) for t in z_tr["text"]] * 2
    z_rr = np.load(gen_dir / "train_real_raw_aug.npz")
    assert all(f in {2, 3, 4} for f in set(z_rr["fold"].tolist()))
    real_x_parts.append(z_rr["x"])
    real_t_parts.extend(str(t) for t in z_rr["text"])
    X_real = np.concatenate(real_x_parts, axis=0)
    T_real = real_t_parts

    X_synth = z_st["x"]
    T_synth = [str(t) for t in z_st["text"]]

    # Load extra/hard/blur_keystone chars74k packs (strictly font_id % 5 != 0)
    ex_x_parts, ex_t_parts = [], []
    for fn in ("train_chars74k_extra.npz", "train_chars74k_hard.npz", "train_chars74k_blur_keystone.npz"):
        p = gen_dir / fn
        if p.exists():
            z = np.load(p)
            ex_x_parts.append(z["x"])
            ex_t_parts.extend(str(t) for t in z["text"])
    X_extra = np.concatenate(ex_x_parts, axis=0)
    T_extra = ex_t_parts

    print(f"KD Pools: real={len(X_real):,}, train_synth={len(X_synth):,}, extra_chars74k={len(X_extra):,}")

    # Load 3-model teacher ensemble (V2 + V3 + V4)
    print("Loading 3-model teacher ensemble (V2 + V3 + V4)...")
    m2 = load_fused_model(PlateOCRFPGANetV2, ROOT / "checkpoints" / "v2" / "best_plate_ocr.pt")
    m3 = load_fused_model(PlateOCRFPGANetV3, ROOT / "checkpoints" / "v3" / "best_plate_ocr.pt")
    m4 = load_fused_model(PlateOCRFPGANetV4, ROOT / "checkpoints" / "v4" / "best_plate_ocr.pt")
    teachers = [(m2, 0.02, 0.98), (m3, 0.005, 0.995), (m4, 0.02, 0.98)]

    idx_st, prob_st = precompute_teacher_topk(teachers, X_synth, temp=args.temp, top_k=6)
    idx_re, prob_re = precompute_teacher_topk(teachers, X_real, temp=args.temp, top_k=6)
    del m2, m3, teachers

    # Initialize folded V4 student (9 plain Conv3x3 SAME layers -> 2.3x faster training & exact deployment graph!)
    student = copy.deepcopy(m4).to(memory_format=torch.channels_last)
    del m4
    for p in student.parameters():
        p.requires_grad_(True)
    ema_model = copy.deepcopy(student)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    x_va_norm = normalize_plate_batch_uint8(z_va["x"], lo_pct=0.02, hi_pct=0.98)
    x_sv_norm = normalize_plate_batch_uint8(z_sv["x"], lo_pct=0.02, hi_pct=0.98)

    va_r0, _ = evaluate_dataset(student, x_va_norm, z_va["text"], z_va["is_2line_est"], use_channels_last=True, decode_mode="beam_vn")
    va_s0, _ = evaluate_dataset(student, x_sv_norm, z_sv["text"], use_channels_last=True, decode_mode="beam")
    best_score = 0.5 * (va_r0["char_acc"] + va_s0["char_acc"]) + 0.3 * (va_r0["exact"] + va_s0["exact"])
    best_step = 0
    best_tag = "init"
    torch.save(
        {
            "arch": "v4_repvgg_9l",
            "use_p2_p98": True,
            "norm_pct": 0.02,
            "is_fused": True,
            "step": 0,
            "tag": "init",
            "model_state": {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()},
            "val_real": va_r0,
            "val_synth31": va_s0,
        },
        out_dir / "best_plate_ocr.pt",
    )
    print(
        f"[Step 0 V4 init] BEAM val_real={va_r0['char_acc']*100:.2f}%/{va_r0['exact']*100:.2f}% | "
        f"val_synth31={va_s0['char_acc']*100:.2f}%/{va_s0['exact']*100:.2f}%"
    )

    criterion_ctc = nn.CTCLoss(blank=CTC_BLANK, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.02)

    n_r = int(round(args.batch_size * 0.22))
    n_e = int(round(args.batch_size * 0.23))
    n_s = args.batch_size - n_r - n_e  # 55% official train_synth (with ensemble KD!)

    t0 = time.perf_counter()
    run_ctc = 0.0
    run_kd = 0.0
    steps_in = 0

    for step in range(1, args.steps + 1):
        student.train()
        ir = rng.integers(0, len(X_real), size=n_r)
        is_ = rng.integers(0, len(X_synth), size=n_s)
        ie = rng.integers(0, len(X_extra), size=n_e)

        xb_u8 = np.concatenate([X_real[ir], X_synth[is_], X_extra[ie]], axis=0)
        tb = [T_real[i] for i in ir] + [T_synth[i] for i in is_] + [T_extra[i] for i in ie]

        xb_norm = normalize_plate_batch_uint8(xb_u8, lo_pct=0.02, hi_pct=0.98)
        xb = torch.from_numpy(xb_norm).unsqueeze(1)
        if step <= int(0.90 * args.steps):
            xb = mild_aligned_aug(xb, p_noise=0.25)
        xb = xb.contiguous(memory_format=torch.channels_last)

        targets, target_lengths = encode_targets(tb)
        logits = student(xb)  # [B, 80, 32]
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long)

        loss_ctc = criterion_ctc(log_probs, targets, input_lengths, target_lengths)

        # Frame-level Ensemble KD on real + train_synth slice [0 : n_r + n_s]
        n_kd = n_r + n_s
        t_idx = torch.from_numpy(np.concatenate([idx_re[ir], idx_st[is_]], axis=0))
        t_prob = torch.from_numpy(np.concatenate([prob_re[ir], prob_st[is_]], axis=0))
        loss_kd = sparse_kd_loss(logits[:n_kd], t_idx, t_prob, temp=args.temp)

        loss = (1.0 - args.kd_weight) * loss_ctc + args.kd_weight * loss_kd
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 4.0)
        optimizer.step()
        scheduler.step()

        update_ema(ema_model, student, decay=0.996)
        run_ctc += float(loss_ctc.item())
        run_kd += float(loss_kd.item())
        steps_in += 1

        if step % args.eval_every == 0 or step == args.steps:
            avg_c = run_ctc / max(1, steps_in)
            avg_k = run_kd / max(1, steps_in)
            run_ctc = 0.0
            run_kd = 0.0
            steps_in = 0
            elapsed = time.perf_counter() - t0

            best_cur_score = -1.0
            best_cur = None
            for tag, mdl in (("live", student), ("ema", ema_model)):
                vr, _ = evaluate_dataset(mdl, x_va_norm, z_va["text"], z_va["is_2line_est"], use_channels_last=True, decode_mode="beam_vn")
                vs, _ = evaluate_dataset(mdl, x_sv_norm, z_sv["text"], use_channels_last=True, decode_mode="beam")
                sc = 0.5 * (vr["char_acc"] + vs["char_acc"]) + 0.3 * (vr["exact"] + vs["exact"])
                if sc > best_cur_score:
                    best_cur_score = sc
                    best_cur = (tag, mdl, vr, vs)

            tag, mdl, vr, vs = best_cur
            if best_cur_score > best_score:
                best_score = best_cur_score
                best_step = step
                best_tag = tag
                torch.save(
                    {
                        "arch": "v4_repvgg_9l",
                        "use_p2_p98": True,
                        "norm_pct": 0.02,
                        "is_fused": True,
                        "step": step,
                        "tag": tag,
                        "model_state": {k: v.detach().cpu().contiguous() for k, v in mdl.state_dict().items()},
                        "val_real": vr,
                        "val_synth31": vs,
                    },
                    out_dir / "best_plate_ocr.pt",
                )

            print(
                f"[KD {step:4d}/{args.steps}] {elapsed:6.1f}s | ctc={avg_c:.4f} kd={avg_k:.4f} | best={tag} | "
                f"BEAM val_real={vr['char_acc']*100:5.2f}%/{vr['exact']*100:5.2f}% "
                f"(1L:{vr['1line']['exact']*100:4.1f}% 2L:{vr['2line']['exact']*100:4.1f}%) | "
                f"val_synth31={vs['char_acc']*100:5.2f}%/{vs['exact']*100:5.2f}%"
            )

    print(f"\nFinished Ensemble KD! Best checkpoint @ step {best_step} ({best_tag}) saved to {out_dir / 'best_plate_ocr.pt'}")


if __name__ == "__main__":
    main()
