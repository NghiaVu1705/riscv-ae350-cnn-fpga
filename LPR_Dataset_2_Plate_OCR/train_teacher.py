#!/usr/bin/env python3
"""Train unconstrained spatially-anchored TeacherCRNN on strictly leak-free train pools.

Anti-leakage guarantees:
  - NEVER touches test_real (fold 0) during training or model selection (--skip-test default).
  - NEVER trains on val_real (fold 1) or val_synth31 (font_id % 5 == 0).
  - Uses sharpness-gated blur/motion-blur/low-res + 3D keystone + stroke aug (no cutout).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import apply_geom_and_stroke_aug, apply_sharpness_gated_degrade
from model import CTC_BLANK, N_CTC_CLASS, count_parameters
from preprocess import normalize_plate_batch_uint8
from teacher_model import TeacherCRNN
from train import (
    encode_targets,
    evaluate_dataset,
    export_contiguous_state_dict,
    load_training_pools,
    sample_v2_batch,
    update_ema,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--wd", type=float, default=2e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--p-degrade", type=float, default=0.38)
    parser.add_argument("--real-frac", type=float, default=0.22)
    parser.add_argument("--extra-frac", type=float, default=0.22)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--cosine-ft", action="store_true", help="Smooth CosineAnnealingLR without high LR spike")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "teacher_crnn"))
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
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")
    assert set(z_va["fold"].tolist()) == {1}

    pools = load_training_pools(d_rdy)
    x_va_norm = normalize_plate_batch_uint8(z_va["x"], lo_pct=0.02, hi_pct=0.98)
    x_sv_norm = normalize_plate_batch_uint8(z_sv["x"], lo_pct=0.02, hi_pct=0.98)

    model = TeacherCRNN(n_classes=N_CTC_CLASS, hidden=args.hidden).to(device)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"Resumed TeacherCRNN from {args.resume} (step={ck.get('step', '?')})")
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    print(
        f"TeacherCRNN (hidden={args.hidden}, T=80) | params={count_parameters(model):,} | "
        f"steps={args.steps} | BS={args.batch_size} | LR={args.lr} | p_degrade={args.p_degrade}"
    )

    criterion_ctc = nn.CTCLoss(blank=CTC_BLANK, reduction="mean", zero_infinity=True)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.cosine_ft:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.steps, eta_min=args.lr * 0.02
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=args.steps,
            pct_start=0.06,
            div_factor=10.0,
            final_div_factor=150.0,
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
        best_score = 0.5 * sc0 + 0.5 * scb0
        torch.save(
            {
                "arch": "teacher_crnn",
                "hidden": args.hidden,
                "step": 0,
                "tag": "init",
                "model_state": export_contiguous_state_dict(model),
                "val_real": vr0,
                "val_synth31": vs0,
                "val_real_beam": vrb0,
                "val_synth31_beam": vsb0,
            },
            out_dir / "best_teacher.pt",
        )
        print(
            f"[Step 0 baseline] val_real={vrb0['char_acc']*100:.2f}%/{vrb0['exact']*100:.2f}% | "
            f"val_synth31={vsb0['char_acc']*100:.2f}%/{vsb0['exact']*100:.2f}%",
            flush=True,
        )
    t0 = time.perf_counter()
    running_loss = 0.0
    steps_since_eval = 0
    clean_tail_step = int(0.90 * args.steps)

    for step in range(1, args.steps + 1):
        model.train()
        xb_u8, tb, i2_np, has_i2_np = sample_v2_batch(
            rng, pools, batch_size=args.batch_size, real_frac=args.real_frac, extra_frac=args.extra_frac
        )
        xb_norm = normalize_plate_batch_uint8(xb_u8, lo_pct=0.02, hi_pct=0.98)
        xb = torch.from_numpy(xb_norm).unsqueeze(1).to(device)
        if step <= clean_tail_step:
            xb = apply_geom_and_stroke_aug(xb, p_geom=0.55, max_angle_deg=11.0, p_persp=0.30, p_stroke=0.26)
            xb = apply_sharpness_gated_degrade(xb, p_degrade=args.p_degrade, sharp_thresh=0.10, p_noise=0.30)
        else:
            xb = apply_sharpness_gated_degrade(xb, p_degrade=0.0, sharp_thresh=0.10, p_noise=0.10)

        if use_channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)

        targets, target_lengths = encode_targets(tb)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        logits, local_logits, aux_logit = model(xb, return_aux=True)
        in_lens = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=device)

        loss_main = criterion_ctc(F.log_softmax(logits, dim=-1).permute(1, 0, 2), targets, in_lens, target_lengths)
        loss_local = criterion_ctc(F.log_softmax(local_logits, dim=-1).permute(1, 0, 2), targets, in_lens, target_lengths)
        loss = loss_main + 0.25 * loss_local

        has_i2 = torch.from_numpy(has_i2_np).to(device)
        if has_i2.any():
            i2_t = torch.from_numpy(i2_np).to(device)
            loss = loss + 0.10 * criterion_bce(aux_logit[has_i2], i2_t[has_i2])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if step < 200 and not args.resume:
            ema_model.load_state_dict(model.state_dict())
        else:
            update_ema(ema_model, model, args.ema_decay)

        running_loss += float(loss_main.item())
        steps_since_eval += 1

        if step % args.eval_every == 0 or step == args.steps:
            avg_loss = running_loss / max(1, steps_since_eval)
            running_loss = 0.0
            steps_since_eval = 0
            elapsed = time.perf_counter() - t0

            va_r_l, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
            va_s_l, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
            sc_l = 0.5 * (va_r_l["char_acc"] + va_s_l["char_acc"]) + 0.3 * (va_r_l["exact"] + va_s_l["exact"])

            chosen, tag, vr, vs, sc = model, "live", va_r_l, va_s_l, sc_l
            if step >= 200 or args.resume:
                va_r_e, _ = evaluate_dataset(ema_model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
                va_s_e, _ = evaluate_dataset(ema_model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
                sc_e = 0.5 * (va_r_e["char_acc"] + va_s_e["char_acc"]) + 0.3 * (va_r_e["exact"] + va_s_e["exact"])
                if sc_e >= sc_l:
                    chosen, tag, vr, vs, sc = ema_model, "ema", va_r_e, va_s_e, sc_e

            va_r_b, _ = evaluate_dataset(chosen, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last, decode_mode="beam_vn")
            va_s_b, _ = evaluate_dataset(chosen, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="beam")
            sc_b = 0.5 * (va_r_b["char_acc"] + va_s_b["char_acc"]) + 0.3 * (va_r_b["exact"] + va_s_b["exact"])
            final_sc = 0.5 * sc + 0.5 * sc_b

            if final_sc > best_score:
                best_score = final_sc
                best_step = step
                best_tag = tag
                torch.save(
                    {
                        "arch": "teacher_crnn",
                        "hidden": args.hidden,
                        "step": step,
                        "tag": tag,
                        "model_state": export_contiguous_state_dict(chosen),
                        "val_real": vr,
                        "val_synth31": vs,
                        "val_real_beam": va_r_b,
                        "val_synth31_beam": va_s_b,
                    },
                    out_dir / "best_teacher.pt",
                )

            print(
                f"[{step:5d}/{args.steps}] {elapsed:6.1f}s | ctc={avg_loss:.4f} | best={tag} | "
                f"val_real={vr['char_acc']*100:5.2f}%/{vr['exact']*100:5.2f}% (B:{va_r_b['char_acc']*100:5.2f}%/{va_r_b['exact']*100:5.2f}%) | "
                f"val_synth31={vs['char_acc']*100:5.2f}%/{vs['exact']*100:5.2f}% (B:{va_s_b['char_acc']*100:5.2f}%/{va_s_b['exact']*100:5.2f}%)",
                flush=True,
            )

    (out_dir / "teacher_summary.json").write_text(
        json.dumps({"best_step": best_step, "best_tag": best_tag, "best_score": best_score}, indent=2),
        encoding="utf8",
    )
    print(f"Done! Best TeacherCRNN @ step {best_step} ({best_tag}) saved to {out_dir / 'best_teacher.pt'}")


if __name__ == "__main__":
    main()
