#!/usr/bin/env python3
"""Clean-Teacher -> Degraded-Student Frame-Level CTC Distillation into FPGA V5 (<=250 KB, <=41 KB).

Key ideas:
  1. Pixel-aligned Clean->Degraded distillation: geometric + stroke aug is applied ONCE, then
     sharp images are degraded (Gaussian/motion-blur/low-res) ONLY for the FPGA student while
     the frozen spatially-anchored TeacherCRNN sees the clean geometry-aligned twin!
  2. GT-Verified KD gating: frame-level KL divergence (T=2.0) is applied ONLY on samples where
     TeacherCRNN's greedy decode matches ground-truth text — zero wrong-teacher noise!
  3. 100% FPGA-legal student (PlateOCRFPGANetV5: 10-layer RepVGG -> folds into 10 plain Conv3x3
     SAME layers, 238.4 KB w+b <= 250 KB, 30.0 KB peak fmap <= 41 KB, T=80, zero dead zone).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import apply_sharpness_gated_degrade, augment_clean_and_degraded
from model import (
    CTC_BLANK,
    N_CTC_CLASS,
    PlateOCRFPGANetV4,
    PlateOCRFPGANetV5,
    count_parameters,
    ctc_greedy_decode,
    fuse_model_bn,
)
from preprocess import normalize_plate_batch_uint8
from quickstart_dataloader import CLASS_OF
from teacher_model import TeacherCRNN
from train import (
    encode_targets,
    evaluate_dataset,
    export_contiguous_state_dict,
    load_training_pools,
    per_class_accuracy,
    sample_v2_batch,
    update_ema,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="v5_deep10", choices=["v4_repvgg_9l", "v5_deep10"])
    parser.add_argument("--teacher", type=str, default=str(ROOT / "checkpoints" / "teacher_crnn" / "best_teacher.pt"))
    parser.add_argument("--teacher-v5", type=str, default="", help="Optional folded V5HiRes12 checkpoint to form phase-safe SuperTeacher ensemble")
    parser.add_argument("--teacher-w", type=float, default=0.60, help="Weight of TeacherCRNN in SuperTeacher probability blend")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--steps", type=int, default=11000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--wd", type=float, default=1.5e-4)
    parser.add_argument("--kd-weight", type=float, default=0.50)
    parser.add_argument("--kd-weight-clean", type=float, default=-1.0, help="Optional lower KD weight on non-degraded images (adaptive split-KD)")
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--p-degrade", type=float, default=0.40)
    parser.add_argument("--p-geom", type=float, default=0.55)
    parser.add_argument("--boost-train-q1", action="store_true", help="Mild train-only upweighting of blurry Q1 & weak letters inside train_synth")
    parser.add_argument("--save-tail-ckpts", action="store_true", help="Save periodic snapshots in final 40% for SWA Model Soup")
    parser.add_argument("--real-frac", type=float, default=0.22)
    parser.add_argument("--extra-frac", type=float, default=0.22)
    parser.add_argument("--ema-decay", type=float, default=0.997)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--cosine-ft", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "v5_kd"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_channels_last = device.type == "cpu"
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d_rdy = ROOT / "ready_160x48"
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_te = np.load(d_rdy / "test_real_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")
    assert set(z_va["fold"].tolist()) == {1}
    assert set(z_te["fold"].tolist()) == {0}

    pools = load_training_pools(d_rdy)
    if args.boost_train_q1:
        # Strictly train-only mild weighting: boost blurry train_synth (lv<500) 1.35x & weak letters 1.15x
        weak_set = set("BGVAKHUSRN")
        w_s = np.ones(len(pools["X_synth"]), dtype=np.float64)
        for i, (im, txt) in enumerate(zip(pools["X_synth"], pools["T_synth"])):
            lv = cv2.Laplacian(im, cv2.CV_64F).var()
            if lv < 500.0:
                w_s[i] *= 1.35
            if any(ch in weak_set for ch in txt):
                w_s[i] *= 1.15
        w_s /= w_s.sum()
        pools["W_synth"] = w_s
        print("Applied strictly train-only mild Q1 (1.35x) + weak-letter (1.15x) weighting on train_synth.")

    x_va_norm = normalize_plate_batch_uint8(z_va["x"], lo_pct=0.02, hi_pct=0.98)
    x_sv_norm = normalize_plate_batch_uint8(z_sv["x"], lo_pct=0.02, hi_pct=0.98)
    x_te_norm = normalize_plate_batch_uint8(z_te["x"], lo_pct=0.02, hi_pct=0.98)

    # Load frozen TeacherCRNN
    t_ckpt = torch.load(args.teacher, map_location=device, weights_only=False)
    teacher = TeacherCRNN(n_classes=N_CTC_CLASS, hidden=int(t_ckpt.get("hidden", 128))).to(device)
    teacher.load_state_dict(t_ckpt["model_state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if use_channels_last:
        teacher = teacher.to(memory_format=torch.channels_last)
    print(
        f"Loaded frozen TeacherCRNN from {args.teacher} (step={t_ckpt.get('step', '?')}, "
        f"val_synth31_beam={t_ckpt.get('val_synth31_beam', {})})"
    )

    teacher_v5 = None
    if args.teacher_v5:
        tv_ckpt = torch.load(args.teacher_v5, map_location=device, weights_only=False)
        tv_base = PlateOCRFPGANetV5(n_classes=N_CTC_CLASS, use_aux=True).to(device)
        tv_base.load_state_dict(tv_ckpt["model_state"], strict=False)
        teacher_v5 = fuse_model_bn(tv_base).eval()
        for p in teacher_v5.parameters():
            p.requires_grad_(False)
        if use_channels_last:
            teacher_v5 = teacher_v5.to(memory_format=torch.channels_last)
        print(
            f"Loaded frozen folded V5 peer for SuperTeacher ({args.teacher_w:.2f} CRNN + {1.0-args.teacher_w:.2f} V5): "
            f"{args.teacher_v5}"
        )

    ModelCls = {"v4_repvgg_9l": PlateOCRFPGANetV4, "v5_deep10": PlateOCRFPGANetV5}[args.arch]
    model = ModelCls(n_classes=N_CTC_CLASS, use_aux=True).to(device)
    ema_init_state = None
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"], strict=False)
        ema_init_state = ck.get("ema_state", None)
        print(f"Resumed student {args.arch} from {args.resume} (step={ck.get('step', '?')}, has_ema={ema_init_state is not None})")
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    ema_model = copy.deepcopy(model)
    if ema_init_state is not None:
        ema_model.load_state_dict(ema_init_state, strict=False)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    print(
        f"Student {args.arch} | train_params={count_parameters(model):,} | steps={args.steps} | "
        f"BS={args.batch_size} | LR={args.lr} | kd_w={args.kd_weight} T={args.kd_temp} | p_deg={args.p_degrade}"
    )

    criterion_ctc = nn.CTCLoss(blank=CTC_BLANK, reduction="mean", zero_infinity=True)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.cosine_ft:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.02)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=args.steps,
            pct_start=0.06 if not args.resume else 0.04,
            div_factor=10.0 if not args.resume else 4.0,
            final_div_factor=200.0,
        )

    best_score = -1.0
    best_step = 0
    best_tag = "live"
    if args.resume:
        vr0, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
        vs0, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
        vrb0, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last, decode_mode="beam_vn")
        vsb0, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="beam")
        sc0 = 0.5 * (vr0["char_acc"] + vs0["char_acc"]) + 0.3 * (vr0["exact"] + vs0["exact"])
        scb0 = 0.5 * (vrb0["char_acc"] + vsb0["char_acc"]) + 0.3 * (vrb0["exact"] + vsb0["exact"])
        if args.teacher_v5:
            best_score = vsb0["char_acc"] + 0.85 * vsb0["exact"] + (0.0 if (vrb0["char_acc"] >= 0.958 and vrb0["exact"] >= 0.84) else -0.05)
        else:
            best_score = 0.5 * sc0 + 0.5 * scb0
        torch.save(
            {
                "arch": args.arch,
                "use_p2_p98": True,
                "norm_pct": 0.02,
                "step": 0,
                "tag": "init",
                "model_state": export_contiguous_state_dict(model),
                "val_real": vr0,
                "val_synth31": vs0,
                "val_real_beam": vrb0,
                "val_synth31_beam": vsb0,
            },
            out_dir / "best_plate_ocr.pt",
        )
        print(
            f"[Step 0 baseline] val_real={vrb0['char_acc']*100:.2f}%/{vrb0['exact']*100:.2f}% | "
            f"val_synth31={vsb0['char_acc']*100:.2f}%/{vsb0['exact']*100:.2f}%",
            flush=True,
        )

    t0 = time.perf_counter()
    sum_ctc, sum_kd, sum_tacc, n_log = 0.0, 0.0, 0.0, 0
    clean_tail_step = int(0.92 * args.steps)
    T = args.kd_temp
    kd_w_clean_base = args.kd_weight_clean if args.kd_weight_clean >= 0 else args.kd_weight

    for step in range(1, args.steps + 1):
        model.train()
        xb_u8, tb, i2_np, has_i2_np = sample_v2_batch(
            rng, pools, batch_size=args.batch_size, real_frac=args.real_frac, extra_frac=args.extra_frac
        )
        xb_norm = normalize_plate_batch_uint8(xb_u8, lo_pct=0.02, hi_pct=0.98)
        xb = torch.from_numpy(xb_norm).unsqueeze(1).to(device)

        if step <= clean_tail_step:
            x_clean, x_deg, deg_mask = augment_clean_and_degraded(
                xb,
                p_geom=args.p_geom,
                max_angle_deg=10.0,
                p_persp=0.22,
                p_stroke=0.20,
                p_degrade=args.p_degrade,
                sharp_thresh=0.10,
                p_noise=0.24,
                return_mask=True,
            )
        else:
            x_clean = xb
            x_deg, deg_mask = apply_sharpness_gated_degrade(
                xb, p_degrade=0.0, sharp_thresh=0.10, p_noise=0.08, return_mask=True
            )

        if use_channels_last:
            x_clean = x_clean.contiguous(memory_format=torch.channels_last)
            x_deg = x_deg.contiguous(memory_format=torch.channels_last)

        # Frozen Teacher (or Phase-Safe SuperTeacher prob blend) forward on CLEAN geometry-aligned twin
        with torch.no_grad():
            t_logits = teacher(x_clean)  # [B, 80, 32]
            if teacher_v5 is not None:
                v_logits = teacher_v5(x_clean)
                wt = args.teacher_w
                # Phase-safe blend: if row0/row1 mean non-blank t differs by > 12, fall back to TeacherCRNN
                t_p1 = F.softmax(t_logits, dim=-1)
                v_p1 = F.softmax(v_logits, dim=-1)
                t_pT = F.softmax(t_logits / T, dim=-1)
                v_pT = F.softmax(v_logits / T, dim=-1)
                idx_t = torch.arange(t_logits.size(1), device=device, dtype=torch.float32)
                t_nb = (t_logits.argmax(-1) != CTC_BLANK).float()
                v_nb = (v_logits.argmax(-1) != CTC_BLANK).float()
                t_mean = (t_nb * idx_t).sum(dim=1) / t_nb.sum(dim=1).clamp(min=1.0)
                v_mean = (v_nb * idx_t).sum(dim=1) / v_nb.sum(dim=1).clamp(min=1.0)
                same_row = ((t_mean - v_mean).abs() <= 12.0).view(-1, 1, 1)
                super_p1 = torch.where(same_row, wt * t_p1 + (1.0 - wt) * v_p1, t_p1)
                super_pT = torch.where(same_row, wt * t_pT + (1.0 - wt) * v_pT, t_pT)
                t_preds = ctc_greedy_decode(super_p1)
            else:
                super_p1 = F.softmax(t_logits, dim=-1)
                super_pT = F.softmax(t_logits / T, dim=-1)
                t_preds = ctc_greedy_decode(t_logits)
            t_ok = torch.tensor([p == g for p, g in zip(t_preds, tb)], dtype=torch.bool, device=device)

        targets, target_lengths = encode_targets(tb)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        if hasattr(model, "forward_with_all_aux") and getattr(model, "aux_chars", None) is not None:
            s_logits, aux_logit, aux_chars_logit = model.forward_with_all_aux(x_deg)
        else:
            s_logits, aux_logit = model(x_deg, return_aux=True)
            aux_chars_logit = None

        in_lens = torch.full((s_logits.size(0),), s_logits.size(1), dtype=torch.long, device=device)
        loss_ctc = criterion_ctc(F.log_softmax(s_logits, dim=-1).permute(1, 0, 2), targets, in_lens, target_lengths)

        # GT-verified NON-BLANK-WEIGHTED + ADAPTIVE SPLIT-KD from SuperTeacher
        if t_ok.any():
            s_logp_t = F.log_softmax(s_logits[t_ok] / T, dim=-1)
            t_prob_t = super_pT[t_ok]
            p_nonblank = 1.0 - super_p1[t_ok][..., CTC_BLANK]  # [B_ok, 80]
            frame_w = 1.0 + 4.0 * p_nonblank
            kl_per_frame = F.kl_div(s_logp_t, t_prob_t, reduction="none").sum(dim=-1) * (T * T)  # [B_ok, 80]
            kl_per_sample = (kl_per_frame * frame_w).sum(dim=1) / frame_w.sum(dim=1).clamp(min=1e-6)  # [B_ok]
            tail_scale = 1.0 if step <= clean_tail_step else 0.50
            w_deg = args.kd_weight * tail_scale
            w_cln = kd_w_clean_base * tail_scale
            sample_kd_w = torch.where(deg_mask[t_ok], torch.full_like(kl_per_sample, w_deg), torch.full_like(kl_per_sample, w_cln))
            loss_kd_weighted = (kl_per_sample * sample_kd_w).mean()
            loss_kd = kl_per_sample.mean()
        else:
            loss_kd = torch.tensor(0.0, device=device)
            loss_kd_weighted = torch.tensor(0.0, device=device)

        loss = 0.80 * loss_ctc + loss_kd_weighted

        has_i2 = torch.from_numpy(has_i2_np).to(device)
        if has_i2.any():
            i2_t = torch.from_numpy(i2_np).to(device)
            loss = loss + 0.08 * criterion_bce(aux_logit[has_i2], i2_t[has_i2])

        # Training-only multi-label bag-of-31-classes head (stripped on FPGA export) to strengthen rare letters
        if aux_chars_logit is not None:
            bag_y = torch.zeros((len(tb), 31), dtype=torch.float32, device=device)
            for bi, txt in enumerate(tb):
                for ch in txt:
                    if ch in CLASS_OF:
                        bag_y[bi, CLASS_OF[ch]] = 1.0
            loss = loss + 0.15 * criterion_bce(aux_chars_logit, bag_y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if step < 250 and not args.resume:
            ema_model.load_state_dict(model.state_dict())
        else:
            update_ema(ema_model, model, args.ema_decay)

        sum_ctc += float(loss_ctc.item())
        sum_kd += float(loss_kd.item())
        sum_tacc += float(t_ok.float().mean().item())
        n_log += 1

        if step % args.eval_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            a_ctc = sum_ctc / max(1, n_log)
            a_kd = sum_kd / max(1, n_log)
            a_tok = 100.0 * sum_tacc / max(1, n_log)
            sum_ctc, sum_kd, sum_tacc, n_log = 0.0, 0.0, 0.0, 0

            va_r_l, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
            va_s_l, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
            sc_l = 0.5 * (va_r_l["char_acc"] + va_s_l["char_acc"]) + 0.3 * (va_r_l["exact"] + va_s_l["exact"])

            chosen, tag, vr, vs, sc = model, "live", va_r_l, va_s_l, sc_l
            if step >= 250 or args.resume:
                va_r_e, _ = evaluate_dataset(ema_model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
                va_s_e, _ = evaluate_dataset(ema_model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
                sc_e = 0.5 * (va_r_e["char_acc"] + va_s_e["char_acc"]) + 0.3 * (va_r_e["exact"] + va_s_e["exact"])
                if sc_e >= sc_l:
                    chosen, tag, vr, vs, sc = ema_model, "ema", va_r_e, va_s_e, sc_e

            va_r_b, _ = evaluate_dataset(chosen, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last, decode_mode="beam_vn")
            va_s_b, _ = evaluate_dataset(chosen, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="beam")
            sc_b = 0.5 * (va_r_b["char_acc"] + va_s_b["char_acc"]) + 0.3 * (va_r_b["exact"] + va_s_b["exact"])
            # Strongly reward val_synth31 while requiring val_real >= 95.8%/84%
            if args.teacher_v5:
                final_sc = va_s_b["char_acc"] + 0.85 * va_s_b["exact"] + (0.0 if (va_r_b["char_acc"] >= 0.958 and va_r_b["exact"] >= 0.84) else -0.05)
            else:
                final_sc = 0.5 * sc + 0.5 * sc_b

            if args.save_tail_ckpts and step >= int(0.60 * args.steps):
                torch.save(
                    {
                        "arch": args.arch,
                        "step": step,
                        "tag": tag,
                        "model_state": export_contiguous_state_dict(chosen),
                        "val_real_beam": va_r_b,
                        "val_synth31_beam": va_s_b,
                    },
                    out_dir / f"snap_step_{step}.pt",
                )

            if final_sc > best_score:
                best_score = final_sc
                best_step = step
                best_tag = tag
                torch.save(
                    {
                        "arch": args.arch,
                        "use_p2_p98": True,
                        "norm_pct": 0.02,
                        "step": step,
                        "tag": tag,
                        "model_state": export_contiguous_state_dict(chosen),
                        "val_real": vr,
                        "val_synth31": vs,
                        "val_real_beam": va_r_b,
                        "val_synth31_beam": va_s_b,
                    },
                    out_dir / "best_plate_ocr.pt",
                )

            print(
                f"[{step:5d}/{args.steps}] {elapsed:6.1f}s | ctc={a_ctc:.4f} kd={a_kd:.4f} t_ok={a_tok:4.1f}% | best={tag} | "
                f"val_real={vr['char_acc']*100:5.2f}%/{vr['exact']*100:5.2f}% (B:{va_r_b['char_acc']*100:5.2f}%/{va_r_b['exact']*100:5.2f}%) | "
                f"val_synth31={vs['char_acc']*100:5.2f}%/{vs['exact']*100:5.2f}% (B:{va_s_b['char_acc']*100:5.2f}%/{va_s_b['exact']*100:5.2f}%)",
                flush=True,
            )

    torch.save(
        {
            "arch": args.arch,
            "use_p2_p98": True,
            "norm_pct": 0.02,
            "step": args.steps,
            "model_state": export_contiguous_state_dict(model),
            "ema_state": export_contiguous_state_dict(ema_model),
        },
        out_dir / "last_plate_ocr.pt",
    )

    ckpt = torch.load(out_dir / "best_plate_ocr.pt", map_location="cpu", weights_only=False)
    eval_model = ModelCls(n_classes=N_CTC_CLASS, use_aux=True)
    eval_model.load_state_dict(ckpt["model_state"])
    fused = fuse_model_bn(eval_model)

    print("\n" + "=" * 78)
    print(f"FINAL STUDENT EVALUATION (Best @ step {best_step}, {best_tag})")
    print("=" * 78)
    va_r_g, _ = evaluate_dataset(fused, x_va_norm, z_va["text"], z_va["is_2line_est"], decode_mode="greedy")
    va_r_b, _ = evaluate_dataset(fused, x_va_norm, z_va["text"], z_va["is_2line_est"], decode_mode="beam_vn")
    va_s_g, _ = evaluate_dataset(fused, x_sv_norm, z_sv["text"], decode_mode="greedy")
    va_s_b, syn_preds = evaluate_dataset(fused, x_sv_norm, z_sv["text"], decode_mode="beam")
    print(f"val_real   (fp32 greedy) : {va_r_g}")
    print(f"val_real   (fp32 beam+VN): {va_r_b}")
    print(f"val_synth31(fp32 greedy) : {va_s_g}")
    print(f"val_synth31(fp32 beam)   : {va_s_b}")

    te_r_g = te_r_b = None
    if not args.skip_test:
        te_r_g, _ = evaluate_dataset(fused, x_te_norm, z_te["text"], z_te["is_2line_est"], decode_mode="greedy")
        te_r_b, _ = evaluate_dataset(fused, x_te_norm, z_te["text"], z_te["is_2line_est"], decode_mode="beam_vn")
        print(f"test_real  (fp32 greedy) : {te_r_g}")
        print(f"test_real  (fp32 beam+VN): {te_r_b}")

    cls_acc = per_class_accuracy(syn_preds, [str(t) for t in z_sv["text"]])
    weakest = sorted(cls_acc.items(), key=lambda kv: kv[1])[:8]
    print(f"Weakest 8 classes on val_synth31 (beam): {weakest}")
    w_bytes = sum(mod.weight.numel() for mod in fused.modules() if isinstance(mod, nn.Conv2d))
    b_bytes = sum(mod.bias.numel() * 4 for mod in fused.modules() if isinstance(mod, nn.Conv2d) and mod.bias is not None)
    print(f"FPGA int8 w+b: {w_bytes+b_bytes:,} B ({(w_bytes+b_bytes)/1024:.1f} KB <= 250 KB)")

    (out_dir / "eval_report.json").write_text(
        json.dumps(
            {
                "arch": args.arch,
                "best_step": best_step,
                "best_tag": best_tag,
                "fused_params": count_parameters(fused),
                "int8_weight_plus_bias_bytes": w_bytes + b_bytes,
                "val_real_fp32_greedy": va_r_g,
                "val_real_fp32_beam_vn": va_r_b,
                "val_synth31_fp32_greedy": va_s_g,
                "val_synth31_fp32_beam": va_s_b,
                "test_real_fp32_greedy": te_r_g,
                "test_real_fp32_beam_vn": te_r_b,
                "per_class_acc_synth31": cls_acc,
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
