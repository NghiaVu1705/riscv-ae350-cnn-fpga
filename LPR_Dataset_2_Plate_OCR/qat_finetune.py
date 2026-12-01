#!/usr/bin/env python3
"""Quantization-Aware Training (QAT) fine-tuning on BN/RepVGG-fused FPGA CNN (V2 / V3 / V4 / V5).

Uses Straight-Through Estimator (STE) fake quantization matching FPGA int8 hardware:
  - Per-output-channel symmetric int8 weights [-127, 127]
  - Calibrated per-layer symmetric int8 activations ([0, 127] after ReLU, [-127, 127] on final Conv)
  - Optional lightweight Clean-Teacher -> Degraded-Student KD ONLY on degraded samples in each batch
  - Direct bit-exact integer simulation (export_fpga.run_integer_sim) on val_real & val_synth31
    (NEVER touches test_real!) so checkpoint selection matches deployed FPGA hardware bit-for-bit.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import apply_sharpness_gated_degrade, augment_clean_and_degraded
from export_fpga import calibrate_activation_scales, get_layer_specs, quantize_and_pack_layers, run_integer_sim
from model import (
    CTC_BLANK,
    N_CTC_CLASS,
    PlateOCRFPGANetV2,
    PlateOCRFPGANetV3,
    PlateOCRFPGANetV4,
    PlateOCRFPGANetV5,
    ctc_greedy_decode,
    fuse_model_bn,
)
from postprocess import ctc_prefix_beam_search
from preprocess import normalize_plate_batch_uint8
from quickstart_dataloader import eval_predictions
from teacher_model import TeacherCRNN
from train import encode_targets, load_training_pools, sample_v2_batch, update_ema

ROOT = Path(__file__).resolve().parent


def fake_quant_weight_per_ch(w: torch.Tensor) -> torch.Tensor:
    max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


def fake_quant_act(x: torch.Tensor, scale: float, relu_only: bool) -> torch.Tensor:
    lo = 0.0 if relu_only else -127.0
    x_q = torch.clamp(torch.round(x / scale), lo, 127.0) * scale
    return x + (x_q - x).detach()


def qat_forward(fused: nn.Module, x: torch.Tensor, scales: Dict[str, float], arch: str) -> torch.Tensor:
    x = fake_quant_act(x, scales["input"], relu_only=False)
    for _, conv, _, out_key, pad, has_relu, has_pool in get_layer_specs(fused):
        wq = fake_quant_weight_per_ch(conv.weight)
        x = F.conv2d(x, wq, conv.bias, stride=1, padding=pad)
        if has_relu:
            x = F.relu(x)
        x = fake_quant_act(x, scales[out_key], relu_only=has_relu)
        if has_pool:
            x = F.max_pool2d(x, 2, 2)

    if arch == "v4_repvgg_9l":
        row0 = x[:, :32, 2:5, :].mean(dim=2)
        row1 = x[:, 32:, 7:10, :].mean(dim=2)
    elif arch == "v3_9l_hires":
        row0 = x[:, :32, 3, :]
        row1 = x[:, 32:, 8, :]
    else:
        row0 = x[:, :32, 0:6, :].mean(dim=2)
        row1 = x[:, 32:, 6:12, :].mean(dim=2)
    return torch.cat([row0, row1], dim=2).permute(0, 2, 1)


@torch.no_grad()
def eval_int8_bitexact(
    fused: nn.Module,
    calib_x: np.ndarray,
    z_va: Dict,
    z_sv: Dict,
    arch: str,
    norm_pct: float,
) -> tuple[Dict, Dict, Dict, Dict]:
    fused.eval()
    scales = calibrate_activation_scales(fused, calib_x, use_p2_p98=True, percentile=99.95, norm_pct=norm_pct)
    packed, _ = quantize_and_pack_layers(fused, scales)
    l_va = run_integer_sim(packed, z_va["x"], arch=arch, use_p2_p98=True, norm_pct=norm_pct)
    l_sv = run_integer_sim(packed, z_sv["x"], arch=arch, use_p2_p98=True, norm_pct=norm_pct)
    va_b = eval_predictions(ctc_prefix_beam_search(l_va, 8, vn_syntax=True), z_va["text"], z_va["is_2line_est"])
    sv_g = eval_predictions(ctc_greedy_decode(l_sv), z_sv["text"])
    sv_b = eval_predictions(ctc_prefix_beam_search(l_sv, 8, vn_syntax=False), z_sv["text"])
    return va_b, sv_g, sv_b, scales


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--teacher", type=str, default="", help="Optional TeacherCRNN for degraded-only KD")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--p-degrade", type=float, default=0.20)
    parser.add_argument("--p-geom", type=float, default=0.25)
    parser.add_argument("--kd-weight", type=float, default=0.45)
    parser.add_argument("--real-frac", type=float, default=0.18)
    parser.add_argument("--extra-frac", type=float, default=0.18)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(args.threads)

    d_rdy = ROOT / "ready_160x48"
    z_tr = np.load(d_rdy / "train_real_160x48.npz")
    z_st = np.load(d_rdy / "train_synth_160x48.npz")
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")
    assert set(z_va["fold"].tolist()) == {1}
    pools = load_training_pools(d_rdy)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "v5_deep10")
    norm_pct = float(ckpt.get("norm_pct", 0.02))
    lo_pct, hi_pct = norm_pct, 1.0 - norm_pct

    ModelCls = {
        "v2_8l_same": PlateOCRFPGANetV2,
        "v3_9l_hires": PlateOCRFPGANetV3,
        "v4_repvgg_9l": PlateOCRFPGANetV4,
        "v5_deep10": PlateOCRFPGANetV5,
    }[arch]
    is_fused_in = bool(ckpt.get("is_fused", False) or ckpt.get("folded", False))
    base = ModelCls(n_classes=N_CTC_CLASS, use_aux=(not is_fused_in) and ("aux_2line.weight" in ckpt["model_state"]))
    if is_fused_in:
        fused = fuse_model_bn(base)
        fused.load_state_dict(ckpt["model_state"], strict=True)
    else:
        base.load_state_dict(ckpt["model_state"], strict=False)
        fused = fuse_model_bn(base)

    teacher = None
    if args.teacher:
        t_ck = torch.load(args.teacher, map_location="cpu", weights_only=False)
        teacher = TeacherCRNN(n_classes=N_CTC_CLASS, hidden=int(t_ck.get("hidden", 128)))
        teacher.load_state_dict(t_ck["model_state"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher = teacher.to(memory_format=torch.channels_last)
        print(f"Loaded TeacherCRNN for degraded-subset QAT KD: {args.teacher}")

    calib_x = np.concatenate([z_tr["x"][:300], z_st["x"][:300]], axis=0)
    va0, sv0_g, sv0_b, scales = eval_int8_bitexact(fused, calib_x, z_va, z_sv, arch, norm_pct)
    print(
        f"[QAT Step 0 BIT-EXACT INT8] val_real(B)={va0['char_acc']*100:.2f}%/{va0['exact']*100:.2f}% | "
        f"val_synth31 G={sv0_g['char_acc']*100:.2f}%/{sv0_g['exact']*100:.2f}% "
        f"B={sv0_b['char_acc']*100:.2f}%/{sv0_b['exact']*100:.2f}%",
        flush=True,
    )

    ema_fused = copy.deepcopy(fused)
    for p in ema_fused.parameters():
        p.requires_grad_(False)

    criterion = nn.CTCLoss(blank=CTC_BLANK, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(fused.parameters(), lr=args.lr, weight_decay=2e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.04)

    def _score(va_m: Dict, sv_m: Dict) -> float:
        ok_real = va_m["char_acc"] >= 0.960 and va_m["exact"] >= 0.850
        return sv_m["char_acc"] + 0.85 * sv_m["exact"] + (0.0 if ok_real else -0.05)

    best_score = _score(va0, sv0_b)
    best_state = {k: v.detach().cpu().contiguous() for k, v in fused.state_dict().items()}
    best_step = 0
    best_tag = "init"
    best_metrics = {"val_real": va0, "val_synth31_g": sv0_g, "val_synth31_b": sv0_b}

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "use_p2_p98": True,
            "norm_pct": norm_pct,
            "is_fused": True,
            "step": 0,
            "tag": "init",
            "model_state": best_state,
        },
        out_p,
    )

    t0 = time.perf_counter()
    running_loss = 0.0
    steps_in = 0
    clean_tail_step = int(0.80 * args.steps)
    T = 2.0

    for step in range(1, args.steps + 1):
        fused.train()
        xb_u8, tb, _, _ = sample_v2_batch(
            rng, pools, batch_size=args.batch_size, real_frac=args.real_frac, extra_frac=args.extra_frac
        )
        xb = torch.from_numpy(normalize_plate_batch_uint8(xb_u8, lo_pct=lo_pct, hi_pct=hi_pct)).unsqueeze(1)

        if step <= clean_tail_step:
            x_clean, x_deg, deg_mask = augment_clean_and_degraded(
                xb,
                p_geom=args.p_geom,
                max_angle_deg=9.0,
                p_persp=0.18,
                p_stroke=0.16,
                p_degrade=args.p_degrade,
                sharp_thresh=0.10,
                p_noise=0.18,
                return_mask=True,
            )
        else:
            x_clean = xb
            x_deg, deg_mask = apply_sharpness_gated_degrade(
                xb, p_degrade=0.0, sharp_thresh=0.10, p_noise=0.08, return_mask=True
            )

        targets, target_lengths = encode_targets(tb)
        logits = qat_forward(fused, x_deg, scales, arch)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long)

        loss = criterion(log_probs, targets, input_lengths, target_lengths)

        # Lightweight Clean-Teacher -> Degraded-Student KD ONLY on the degraded subset (~12-16 imgs!)
        if teacher is not None and deg_mask.any():
            deg_idx = torch.where(deg_mask)[0]
            with torch.no_grad():
                xc_sub = x_clean[deg_idx].contiguous(memory_format=torch.channels_last)
                t_lg = teacher(xc_sub)
                t_preds = ctc_greedy_decode(t_lg)
                ok_sub = torch.tensor([p == tb[int(idx)] for p, idx in zip(t_preds, deg_idx)], dtype=torch.bool)
            if ok_sub.any():
                s_sub = logits[deg_idx[ok_sub]]
                t_sub = t_lg[ok_sub]
                p_nb = 1.0 - F.softmax(t_sub, dim=-1)[..., CTC_BLANK]
                fw = 1.0 + 4.0 * p_nb
                kl = F.kl_div(F.log_softmax(s_sub / T, dim=-1), F.softmax(t_sub / T, dim=-1), reduction="none").sum(-1) * (T * T)
                loss_kd = (kl * fw).sum() / fw.sum().clamp(min=1e-6)
                loss = loss + args.kd_weight * loss_kd

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(fused.parameters(), 3.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_fused, fused, args.ema_decay)

        running_loss += float(loss.item())
        steps_in += 1

        if step % args.eval_every == 0 or step == args.steps:
            avg_loss = running_loss / max(1, steps_in)
            running_loss = 0.0
            steps_in = 0

            # Refresh activation scales on live fused model from train-only calib_x & evaluate TRUE bit-exact INT8!
            va_l, sv_gl, sv_bl, scales = eval_int8_bitexact(fused, calib_x, z_va, z_sv, arch, norm_pct)
            va_e, sv_ge, sv_be, _ = eval_int8_bitexact(ema_fused, calib_x, z_va, z_sv, arch, norm_pct)
            sc_l = _score(va_l, sv_bl)
            sc_e = _score(va_e, sv_be)
            if sc_e >= sc_l:
                chosen, tag, sc, va_m, sv_g, sv_b = ema_fused, "ema", sc_e, va_e, sv_ge, sv_be
            else:
                chosen, tag, sc, va_m, sv_g, sv_b = fused, "live", sc_l, va_l, sv_gl, sv_bl

            mark = ""
            if sc > best_score:
                best_score = sc
                best_step = step
                best_tag = tag
                best_metrics = {"val_real": va_m, "val_synth31_g": sv_g, "val_synth31_b": sv_b}
                best_state = {k: v.detach().cpu().contiguous() for k, v in chosen.state_dict().items()}
                torch.save(
                    {
                        "arch": arch,
                        "use_p2_p98": True,
                        "norm_pct": norm_pct,
                        "is_fused": True,
                        "step": step,
                        "tag": tag,
                        "model_state": best_state,
                    },
                    out_p,
                )
                mark = " *BEST*"

            print(
                f"[QAT {step:4d}/{args.steps}] {time.perf_counter()-t0:6.1f}s | loss={avg_loss:.4f} | best={tag:4s} | "
                f"INT8 vr={va_m['char_acc']*100:5.2f}%/{va_m['exact']*100:5.2f}% (1L:{va_m['1line']['exact']*100:4.1f}% 2L:{va_m['2line']['exact']*100:4.1f}%) | "
                f"INT8 syn31 G={sv_g['char_acc']*100:5.2f}%/{sv_g['exact']*100:5.2f}% "
                f"B={sv_b['char_acc']*100:5.2f}%/{sv_b['exact']*100:5.2f}%{mark}",
                flush=True,
            )

    print(
        f"Done! Best BIT-EXACT INT8 @ step {best_step} ({best_tag}) saved to {out_p} | "
        f"val_real={best_metrics['val_real']['char_acc']*100:.2f}%/{best_metrics['val_real']['exact']*100:.2f}% | "
        f"val_synth31={best_metrics['val_synth31_b']['char_acc']*100:.2f}%/{best_metrics['val_synth31_b']['exact']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
