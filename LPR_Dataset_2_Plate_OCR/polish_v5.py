#!/usr/bin/env python3
"""Phase 3 Clean-Unconstrained Polish for V5HiRes12 FPGA CNN (zero Teacher ceiling, natural Q2/Q34 balance).

Removes the 79.7% TeacherCRNN ceiling and Q1 over-skew while preserving blur resilience via gentle
sharpness-gated degradation (p_degrade=0.12 -> 0.0 in final 25%), smooth low-LR Cosine annealing,
multi-label 31-class aux head, and SWA tail snapshots.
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
from model import CTC_BLANK, N_CTC_CLASS, PlateOCRFPGANetV5, count_parameters, fuse_model_bn
from preprocess import normalize_plate_batch_uint8
from quickstart_dataloader import CLASS_OF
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
    parser.add_argument("--resume", type=str, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--wd", type=float, default=8e-5)
    parser.add_argument("--p-degrade", type=float, default=0.14)
    parser.add_argument("--p-geom", type=float, default=0.28)
    parser.add_argument("--real-frac", type=float, default=0.18)
    parser.add_argument("--extra-frac", type=float, default=0.18)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "v5_hires12_p3"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_channels_last = device.type == "cpu"
    if device.type == "cpu":
        torch.set_num_threads(4)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d_rdy = ROOT / "ready_160x48"
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")
    assert set(z_va["fold"].tolist()) == {1}

    pools = load_training_pools(d_rdy)
    x_va_norm = normalize_plate_batch_uint8(z_va["x"], lo_pct=0.02, hi_pct=0.98)
    x_sv_norm = normalize_plate_batch_uint8(z_sv["x"], lo_pct=0.02, hi_pct=0.98)

    model = PlateOCRFPGANetV5(n_classes=N_CTC_CLASS, use_aux=True).to(device)
    ck = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"], strict=False)
    print(f"Resumed V5HiRes12 from {args.resume} (step={ck.get('step', '?')})")
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion_ctc = nn.CTCLoss(blank=CTC_BLANK, reduction="mean", zero_infinity=True)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.03)

    # Step 0 baseline
    vr0, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last, decode_mode="beam_vn")
    vs0, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="beam")
    best_syn_score = vs0["char_acc"] + 0.8 * vs0["exact"]
    best_step = 0
    best_tag = "init"
    torch.save(
        {
            "arch": "v5_deep10",
            "use_p2_p98": True,
            "norm_pct": 0.02,
            "step": 0,
            "tag": "init",
            "model_state": export_contiguous_state_dict(model),
            "val_real_beam": vr0,
            "val_synth31_beam": vs0,
        },
        out_dir / "best_plate_ocr.pt",
    )
    print(
        f"[Step 0] val_real(B)={vr0['char_acc']*100:.2f}%/{vr0['exact']*100:.2f}% | "
        f"val_synth31(B)={vs0['char_acc']*100:.2f}%/{vs0['exact']*100:.2f}%",
        flush=True,
    )

    t0 = time.perf_counter()
    sum_ctc, n_log = 0.0, 0
    clean_tail_step = int(0.75 * args.steps)

    for step in range(1, args.steps + 1):
        model.train()
        xb_u8, tb, i2_np, has_i2_np = sample_v2_batch(
            rng, pools, batch_size=args.batch_size, real_frac=args.real_frac, extra_frac=args.extra_frac
        )
        xb_norm = normalize_plate_batch_uint8(xb_u8, lo_pct=0.02, hi_pct=0.98)
        xb = torch.from_numpy(xb_norm).unsqueeze(1).to(device)

        if step <= clean_tail_step:
            xb = apply_geom_and_stroke_aug(xb, p_geom=args.p_geom, max_angle_deg=9.0, p_persp=0.18, p_stroke=0.18)
            xb = apply_sharpness_gated_degrade(xb, p_degrade=args.p_degrade, sharp_thresh=0.10, p_noise=0.20)
        else:
            # Pure clean calibration tail (tiny noise only)
            xb = apply_sharpness_gated_degrade(xb, p_degrade=0.0, sharp_thresh=0.10, p_noise=0.08)

        if use_channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)

        targets, target_lengths = encode_targets(tb)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        s_logits, aux_logit, aux_chars_logit = model.forward_with_all_aux(xb)
        in_lens = torch.full((s_logits.size(0),), s_logits.size(1), dtype=torch.long, device=device)
        loss_ctc = criterion_ctc(F.log_softmax(s_logits, dim=-1).permute(1, 0, 2), targets, in_lens, target_lengths)
        loss = loss_ctc

        has_i2 = torch.from_numpy(has_i2_np).to(device)
        if has_i2.any():
            loss = loss + 0.08 * criterion_bce(aux_logit[has_i2], torch.from_numpy(i2_np).to(device)[has_i2])

        bag_y = torch.zeros((len(tb), 31), dtype=torch.float32, device=device)
        for bi, txt in enumerate(tb):
            for ch in txt:
                if ch in CLASS_OF:
                    bag_y[bi, CLASS_OF[ch]] = 1.0
        loss = loss + 0.12 * criterion_bce(aux_chars_logit, bag_y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_model, model, args.ema_decay)

        sum_ctc += float(loss_ctc.item())
        n_log += 1

        if step % args.eval_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            a_ctc = sum_ctc / max(1, n_log)
            sum_ctc, n_log = 0.0, 0

            # Evaluate BOTH live and ema with beam!
            results = []
            for tag, m_eval in (("live", model), ("ema", ema_model)):
                vr_b, _ = evaluate_dataset(m_eval, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last, decode_mode="beam_vn")
                vs_b, _ = evaluate_dataset(m_eval, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="beam")
                vs_g, _ = evaluate_dataset(m_eval, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last, decode_mode="greedy")
                # Prioritize val_synth31 while requiring val_real >= 95.8% / 84%
                sc = vs_b["char_acc"] + 0.8 * vs_b["exact"] + (0.0 if (vr_b["char_acc"] >= 0.958 and vr_b["exact"] >= 0.84) else -0.05)
                results.append((sc, tag, m_eval, vr_b, vs_b, vs_g))

            results.sort(key=lambda r: r[0], reverse=True)
            sc, tag, chosen, vr_b, vs_b, vs_g = results[0]

            if step >= int(0.50 * args.steps):
                torch.save(
                    {
                        "arch": "v5_deep10",
                        "step": step,
                        "tag": tag,
                        "model_state": export_contiguous_state_dict(chosen),
                        "val_real_beam": vr_b,
                        "val_synth31_beam": vs_b,
                    },
                    out_dir / f"snap_step_{step}.pt",
                )

            if sc > best_syn_score:
                best_syn_score = sc
                best_step = step
                best_tag = tag
                torch.save(
                    {
                        "arch": "v5_deep10",
                        "use_p2_p98": True,
                        "norm_pct": 0.02,
                        "step": step,
                        "tag": tag,
                        "model_state": export_contiguous_state_dict(chosen),
                        "val_real_beam": vr_b,
                        "val_synth31_beam": vs_b,
                    },
                    out_dir / "best_plate_ocr.pt",
                )

            print(
                f"[{step:4d}/{args.steps}] {elapsed:6.1f}s | ctc={a_ctc:.4f} | best={tag:4s} | "
                f"val_real(B)={vr_b['char_acc']*100:5.2f}%/{vr_b['exact']*100:5.2f}% (1L:{vr_b['1line']['exact']*100:4.1f}% 2L:{vr_b['2line']['exact']*100:4.1f}%) | "
                f"syn31 G={vs_g['char_acc']*100:5.2f}%/{vs_g['exact']*100:5.2f}% B={vs_b['char_acc']*100:5.2f}%/{vs_b['exact']*100:5.2f}%",
                flush=True,
            )

    torch.save(
        {
            "arch": "v5_deep10",
            "use_p2_p98": True,
            "norm_pct": 0.02,
            "step": args.steps,
            "model_state": export_contiguous_state_dict(model),
            "ema_state": export_contiguous_state_dict(ema_model),
        },
        out_dir / "last_plate_ocr.pt",
    )
    print(f"Done! Best @ step {best_step} ({best_tag}) saved to {out_dir / 'best_plate_ocr.pt'}")


if __name__ == "__main__":
    main()
