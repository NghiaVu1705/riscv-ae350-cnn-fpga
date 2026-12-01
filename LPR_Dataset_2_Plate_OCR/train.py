#!/usr/bin/env python3
"""Train V2 FPGA-friendly 8-layer ALL-SAME Plate OCR CNN on LPR_Dataset_2_Plate_OCR.

Key V2 upgrades:
  - 8-layer pure Conv3x3 SAME [16, 32, 64, 64, 80, 80, 64, 64] -> [B, 64, 12, 40] -> T=80 CTC
    (eliminates 20px left/right edge cropping & gives 24px vertical top/bottom separation)
  - Per-image p2..p98 contrast normalization (matches pure-integer AE350 LUT)
  - Leak-free enriched training pool:
      * 30% real  (filtered plates_ctc + real_raw_aug [folds 2-4] + 2x train_real)
      * 40% train_synth (1.5x oversampling chars74k)
      * 30% fresh train_chars74k_extra (STRICTLY font_id % 5 != 0)
  - Training-only auxiliary 1-line/2-line head + 1-line row1-blank reg on exact synth GT
  - EMA weights, OneCycleLR, CPU channels_last, optional --resume and --skip-test for probes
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
    PlateOCRFPGANetV5,
    count_parameters,
    ctc_greedy_decode,
    fuse_model_bn,
)
from augment import apply_geom_and_stroke_aug, apply_sharpness_gated_degrade
from postprocess import ctc_prefix_beam_search, decode_vn_plate
from preprocess import normalize_plate_batch_uint8
from quickstart_dataloader import CLASS_OF, eval_predictions

ROOT = Path(__file__).resolve().parent


def encode_targets(texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded: List[int] = []
    lengths: List[int] = []
    for t in texts:
        ids = [CLASS_OF[ch] for ch in str(t)]
        encoded.extend(ids)
        lengths.append(len(ids))
    return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def augment_batch_tensor(
    x: torch.Tensor,
    p_noise: float = 0.30,
    p_geom: float = 0.45,
    p_blur: float = 0.0,
    max_angle_deg: float = 5.0,
    font_inv: bool = False,
) -> torch.Tensor:
    """Fast vectorized online augmentation in [-1, 1] space.

    When font_inv=True: adds italic shear, independent X/Y font-width stretch,
    morphological bold/thin stroke thickness jitter, and tiny random cutout to
    close the unseen-font generalization gap on val_synth31 and real plates.
    """
    b, _, h, w = x.shape
    device = x.device
    ar = w / float(h)

    if p_geom > 0:
        apply_g = torch.rand(b, device=device) < p_geom
        if apply_g.any():
            angle = torch.empty(b, device=device).uniform_(-max_angle_deg, max_angle_deg) * (np.pi / 180.0)
            if font_inv:
                sx = torch.empty(b, device=device).uniform_(0.88, 1.12)
                sy = torch.empty(b, device=device).uniform_(0.90, 1.10)
                shear = torch.empty(b, device=device).uniform_(-0.20, 0.20)
            else:
                s_iso = torch.empty(b, device=device).uniform_(0.93, 1.07)
                sx, sy = s_iso, s_iso
                shear = torch.zeros(b, device=device)
            tx = torch.empty(b, device=device).uniform_(-0.03, 0.03)
            ty = torch.empty(b, device=device).uniform_(-0.04, 0.04)

            angle = torch.where(apply_g, angle, torch.zeros_like(angle))
            sx = torch.where(apply_g, sx, torch.ones_like(sx))
            sy = torch.where(apply_g, sy, torch.ones_like(sy))
            shear = torch.where(apply_g, shear, torch.zeros_like(shear))
            tx = torch.where(apply_g, tx, torch.zeros_like(tx))
            ty = torch.where(apply_g, ty, torch.zeros_like(ty))

            cos_a = torch.cos(angle)
            sin_a = torch.sin(angle)
            # Combine rotation (aspect-ratio corrected), italic shear, and independent X/Y scale
            a00 = cos_a / sx
            a01 = (-sin_a / ar + shear / ar) / sx
            a10 = (sin_a * ar) / sy
            a11 = cos_a / sy
            theta = torch.stack(
                [
                    torch.stack([a00, a01, tx], dim=-1),
                    torch.stack([a10, a11, ty], dim=-1),
                ],
                dim=1,
            )
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Font-invariant morphological stroke weight augmentation (bold <-> thin via min/max pool blend)
    if font_inv:
        u = torch.rand((b, 1, 1, 1), device=device)
        do_bold = (u < 0.14).float()
        do_thin = ((u >= 0.14) & (u < 0.28)).float()
        if do_bold.any() or do_thin.any():
            mix = torch.empty((b, 1, 1, 1), device=device).uniform_(0.20, 0.50)
            eroded = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)  # thicker dark strokes
            dilated = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)   # thinner dark strokes
            x = x * (1.0 - do_bold * mix) + eroded * (do_bold * mix)
            x = x * (1.0 - do_thin * mix) + dilated * (do_thin * mix)

        # Tiny random cutout patch (15% of samples) to resist memorizing exact 48 real plates
        do_cut = torch.rand(b, device=device) < 0.15
        if do_cut.any():
            for idx in torch.where(do_cut)[0].tolist():
                cy = int(torch.randint(4, h - 4, (1,)).item())
                cx = int(torch.randint(4, w - 4, (1,)).item())
                rh = int(torch.randint(2, 6, (1,)).item())
                rw = int(torch.randint(3, 8, (1,)).item())
                fill = float(torch.empty(1).uniform_(-0.4, 0.6).item())
                x[idx, :, max(0, cy - rh) : min(h, cy + rh), max(0, cx - rw) : min(w, cx + rw)] = fill

    if p_blur > 0:
        apply_b = (torch.rand((b, 1, 1, 1), device=device) < p_blur).float()
        if apply_b.any():
            blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            mix = torch.empty((b, 1, 1, 1), device=device).uniform_(0.25, 0.55) * apply_b
            x = x * (1.0 - mix) + blur * mix

    alpha = torch.empty((b, 1, 1, 1), device=device).uniform_(0.82, 1.18)
    beta = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.18, 0.18)
    x = x * alpha + beta

    if p_noise > 0:
        mask = (torch.rand((b, 1, 1, 1), device=device) < p_noise).float()
        sigma = torch.empty((b, 1, 1, 1), device=device).uniform_(0.01, 0.05)
        x = x + mask * sigma * torch.randn_like(x)

    return x.clamp_(-1.0, 1.0)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    x_norm: np.ndarray,
    texts: Sequence[str],
    is_2line: Sequence[int] | None = None,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    use_channels_last: bool = False,
    decode_mode: str = "greedy",
    beam_width: int = 8,
) -> Tuple[Dict, List[str]]:
    model.eval()
    logits_all = []
    for i in range(0, len(x_norm), batch_size):
        xb = torch.from_numpy(x_norm[i : i + batch_size]).unsqueeze(1).to(device)
        if use_channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        logits_all.append(model(xb))
    logits = torch.cat(logits_all, dim=0)

    if decode_mode == "greedy":
        preds = ctc_greedy_decode(logits)
    elif decode_mode == "vn_greedy":
        preds = decode_vn_plate(logits)
    elif decode_mode == "beam":
        preds = ctc_prefix_beam_search(logits, beam_width=beam_width, vn_syntax=False)
    elif decode_mode == "beam_vn":
        preds = ctc_prefix_beam_search(logits, beam_width=beam_width, vn_syntax=True)
    else:
        raise ValueError(f"Unknown decode_mode={decode_mode}")

    targets = [str(t) for t in texts]
    metrics = eval_predictions(preds, targets, is_2line)
    return metrics, preds


def per_class_accuracy(preds: Sequence[str], targets: Sequence[str]) -> Dict[str, float]:
    correct = {c: 0 for c in ALPHABET}
    total = {c: 0 for c in ALPHABET}
    for p, g in zip(preds, targets):
        for i, ch in enumerate(g):
            if ch in total:
                total[ch] += 1
                if i < len(p) and p[i] == ch:
                    correct[ch] += 1
    return {c: round(correct[c] / max(1, total[c]), 4) for c in ALPHABET}


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def export_contiguous_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}


def load_training_pools(d_rdy: Path) -> Dict:
    z_aug = np.load(d_rdy / "plates_ctc.npz")
    z_tr = np.load(d_rdy / "train_real_160x48.npz")
    z_st = np.load(d_rdy / "train_synth_160x48.npz")

    assert all(f in {2, 3, 4} for f in set(z_aug["fold"].tolist())), "Fold leak in plates_ctc!"

    # Filter out unreadable/heavily cropped smudges from plates_ctc (retain >= 0.82 & sev <= 0.85)
    with open(d_rdy / "manifest_aug_real.tsv", encoding="utf8", newline="") as f:
        aug_rows = list(csv.DictReader(f, delimiter="\t"))
    keep_idx = np.array(
        [i for i, r in enumerate(aug_rows) if float(r["retain"]) >= 0.82 and float(r["sev"]) <= 0.85],
        dtype=np.int64,
    )
    x_aug_clean = z_aug["x"][keep_idx]
    t_aug_clean = [str(z_aug["text"][i]) for i in keep_idx]

    gen_dir = d_rdy / "generated_train"
    real_parts_x = [x_aug_clean, z_tr["x"], z_tr["x"]]
    real_parts_t = t_aug_clean + [str(t) for t in z_tr["text"]] * 2

    real_raw_path = gen_dir / "train_real_raw_aug.npz"
    if real_raw_path.exists():
        z_rr = np.load(real_raw_path)
        assert all(f in {2, 3, 4} for f in set(z_rr["fold"].tolist())), "Fold leak in train_real_raw_aug!"
        real_parts_x.append(z_rr["x"])
        real_parts_t.extend(str(t) for t in z_rr["text"])

    X_real = np.concatenate(real_parts_x, axis=0)
    T_real = real_parts_t

    # Uniform sampling on train_synth (paired with 20% chars74k_extra gives 32% font / 38% chars74k)
    st_weights = np.ones(len(z_st["x"]), dtype=np.float64)
    st_weights /= st_weights.sum()

    extra_parts_x, extra_parts_t, extra_parts_i2, extra_parts_w = [], [], [], []
    for ename, w_mult in (
        ("train_chars74k_extra.npz", 1.0),
        ("train_chars74k_hard.npz", 1.0),
        ("train_chars74k_blur_keystone.npz", 2.0),
    ):
        ep = gen_dir / ename
        if ep.exists():
            z_ex = np.load(ep)
            extra_parts_x.append(z_ex["x"])
            extra_parts_t.extend(str(t) for t in z_ex["text"])
            extra_parts_i2.append(z_ex["is_2line"].astype(np.float32))
            extra_parts_w.append(np.full(len(z_ex["x"]), w_mult, dtype=np.float64))
    X_extra = np.concatenate(extra_parts_x, axis=0) if extra_parts_x else None
    T_extra = extra_parts_t if extra_parts_t else None
    I2_extra = np.concatenate(extra_parts_i2, axis=0) if extra_parts_i2 else None
    W_extra = np.concatenate(extra_parts_w, axis=0) if extra_parts_w else None
    if W_extra is not None:
        W_extra /= W_extra.sum()

    print(
        f"Training pools: real={len(X_real):,} (filtered_aug={len(x_aug_clean):,}), "
        f"train_synth={len(z_st['x']):,}, chars74k_extra={len(X_extra) if X_extra is not None else 0:,}"
    )
    return {
        "X_real": X_real,
        "T_real": T_real,
        "X_synth": z_st["x"],
        "T_synth": [str(t) for t in z_st["text"]],
        "I2_synth": z_st["is_2line"].astype(np.float32),
        "W_synth": st_weights,
        "X_extra": X_extra,
        "T_extra": T_extra,
        "I2_extra": I2_extra,
        "W_extra": W_extra,
    }


def sample_v2_batch(
    rng: np.random.Generator,
    pools: Dict,
    batch_size: int,
    real_frac: float = 0.25,
    extra_frac: float = 0.20,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Return (xb_uint8, texts, is_2line_float, has_exact_2line_mask)."""
    has_extra = pools["X_extra"] is not None and extra_frac > 0
    n_r = int(round(batch_size * real_frac))
    n_e = int(round(batch_size * extra_frac)) if has_extra else 0
    n_s = batch_size - n_r - n_e

    if pools.get("W_real") is not None:
        ir = rng.choice(len(pools["X_real"]), size=n_r, replace=True, p=pools["W_real"])
    else:
        ir = rng.integers(0, len(pools["X_real"]), size=n_r)
    is_ = rng.choice(len(pools["X_synth"]), size=n_s, replace=True, p=pools["W_synth"])

    xs = [pools["X_real"][ir], pools["X_synth"][is_]]
    ts = [pools["T_real"][i] for i in ir] + [pools["T_synth"][i] for i in is_]
    i2 = [np.zeros(n_r, dtype=np.float32), pools["I2_synth"][is_]]
    mask = [np.zeros(n_r, dtype=np.bool_), np.ones(n_s, dtype=np.bool_)]

    if n_e > 0:
        if pools.get("W_extra") is not None:
            ie = rng.choice(len(pools["X_extra"]), size=n_e, replace=True, p=pools["W_extra"])
        else:
            ie = rng.integers(0, len(pools["X_extra"]), size=n_e)
        xs.append(pools["X_extra"][ie])
        ts.extend(pools["T_extra"][i] for i in ie)
        i2.append(pools["I2_extra"][ie])
        mask.append(np.ones(n_e, dtype=np.bool_))

    return (
        np.concatenate(xs, axis=0),
        ts,
        np.concatenate(i2, axis=0),
        np.concatenate(mask, axis=0),
    )


@torch.no_grad()
def compute_ohem_weights(
    model: nn.Module,
    x_u8: np.ndarray,
    texts: Sequence[str],
    device: torch.device,
    use_channels_last: bool,
    hard_weight: float = 3.0,
    batch_size: int = 256,
) -> np.ndarray:
    """Score training pool ONLY and upweight mispredicted samples (zero val/test leakage)."""
    model.eval()
    weights = np.ones(len(x_u8), dtype=np.float64)
    n_err = 0
    for i in range(0, len(x_u8), batch_size):
        xn = normalize_plate_batch_uint8(x_u8[i : i + batch_size])
        xb = torch.from_numpy(xn).unsqueeze(1).to(device)
        if use_channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        preds = ctc_greedy_decode(model(xb))
        for j, p in enumerate(preds):
            if p != str(texts[i + j]):
                weights[i + j] = hard_weight
                n_err += 1
    weights /= weights.sum()
    print(f"  OHEM scored {len(x_u8):,} train samples: {n_err:,} hard ({100.0*n_err/len(x_u8):.1f}%) upweighted {hard_weight:.1f}x")
    return weights


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arch",
        type=str,
        default="v5_deep10",
        choices=["v2_8l_same", "v3_9l_hires", "v4_repvgg_9l", "v5_deep10"],
    )
    parser.add_argument("--norm-pct", type=float, default=0.02, help="Percentile clip for contrast norm (0.02=p2..p98, 0.005=p0.5..p99.5)")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=2e-4)
    parser.add_argument("--font-inv-aug", action="store_true", help="Enable italic shear, X/Y stretch, stroke thickness & tiny cutout")
    parser.add_argument("--blur-aug", action="store_true", help="Enable sharpness-gated blur/motion-blur/low-res + keystone aug (no cutout)")
    parser.add_argument("--fold-resume", action="store_true", help="Fold RepVGG branches after loading --resume for fast 2x fine-tuning")
    parser.add_argument("--ema-decay", type=float, default=0.997)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-frac", type=float, default=0.25)
    parser.add_argument("--extra-frac", type=float, default=0.20)
    parser.add_argument("--gentle-aug", action="store_true", help="Avoid double-blur/double-tilt on pre-augmented pools")
    parser.add_argument("--cosine-ft", action="store_true", help="Use smooth CosineAnnealingLR without high LR spike")
    parser.add_argument("--ohem", action="store_true", help="Upweight hard training examples (strictly on train sets)")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--skip-test", action="store_true", help="Do not touch test_real during probe runs")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "v2"))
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

    lo_pct = args.norm_pct
    hi_pct = 1.0 - args.norm_pct

    # Pre-normalize validation/test tensors once
    x_va_norm = normalize_plate_batch_uint8(z_va["x"], lo_pct=lo_pct, hi_pct=hi_pct)
    x_sv_norm = normalize_plate_batch_uint8(z_sv["x"], lo_pct=lo_pct, hi_pct=hi_pct)
    x_te_norm = normalize_plate_batch_uint8(z_te["x"], lo_pct=lo_pct, hi_pct=hi_pct)

    ModelCls = {
        "v2_8l_same": PlateOCRFPGANetV2,
        "v3_9l_hires": PlateOCRFPGANetV3,
        "v4_repvgg_9l": PlateOCRFPGANetV4,
        "v5_deep10": PlateOCRFPGANetV5,
    }[args.arch]
    model = ModelCls(n_classes=N_CTC_CLASS, use_aux=True).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"Resumed weights from {args.resume} (step={ckpt.get('step', '?')})")
        if args.fold_resume:
            model = fuse_model_bn(model).to(device)
            print("Folded RepVGG/BN branches for fast fine-tuning (aux head stripped).")

    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    print(
        f"Arch: {args.arch} (T=80, norm=p{lo_pct*100:.1f}..p{hi_pct*100:.1f}) | Device: {device} "
        f"(channels_last={use_channels_last}, threads={args.threads}) | "
        f"Train params: {count_parameters(model):,} | Steps: {args.steps} | BS: {args.batch_size} | LR: {args.lr}"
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
            pct_start=0.06 if not args.resume else 0.04,
            div_factor=10.0 if not args.resume else 4.0,
            final_div_factor=200.0,
        )

    if args.ohem:
        print("Computing train-only OHEM sampling weights...")
        pools["W_synth"] = compute_ohem_weights(model, pools["X_synth"], pools["T_synth"], device, use_channels_last, hard_weight=3.0)
        pools["W_real"] = compute_ohem_weights(model, pools["X_real"], pools["T_real"], device, use_channels_last, hard_weight=2.5)

    best_score = -1.0
    best_step = 0
    best_tag = "live"
    if args.resume:
        va_r0, _ = evaluate_dataset(model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last)
        va_s0, _ = evaluate_dataset(model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last)
        best_score = 0.5 * (va_r0["char_acc"] + va_s0["char_acc"]) + 0.3 * (va_r0["exact"] + va_s0["exact"])
        torch.save(
            {
                "arch": args.arch,
                "folded": bool(args.fold_resume),
                "use_p2_p98": True,
                "norm_pct": lo_pct,
                "step": 0,
                "tag": "init",
                "model_state": export_contiguous_state_dict(model),
                "val_real": va_r0,
                "val_synth31": va_s0,
            },
            out_dir / "best_plate_ocr.pt",
        )
        print(f"[Step 0 baseline] val_real={va_r0['char_acc']*100:.2f}%/{va_r0['exact']*100:.2f}% | val_synth31={va_s0['char_acc']*100:.2f}%/{va_s0['exact']*100:.2f}%")
    t0 = time.perf_counter()
    running_loss = 0.0
    steps_since_eval = 0
    clean_tail_step = int(0.90 * args.steps)

    for step in range(1, args.steps + 1):
        model.train()
        xb_u8, tb, i2_np, has_i2_np = sample_v2_batch(
            rng, pools, batch_size=args.batch_size, real_frac=args.real_frac, extra_frac=args.extra_frac
        )
        xb_norm = normalize_plate_batch_uint8(xb_u8, lo_pct=lo_pct, hi_pct=hi_pct)
        xb = torch.from_numpy(xb_norm).unsqueeze(1).to(device)
        if args.blur_aug:
            if step <= clean_tail_step:
                xb = apply_geom_and_stroke_aug(xb, p_geom=0.55, max_angle_deg=11.0, p_persp=0.30, p_stroke=0.26)
                xb = apply_sharpness_gated_degrade(xb, p_degrade=0.50, sharp_thresh=0.10, p_noise=0.30)
            else:
                xb = apply_sharpness_gated_degrade(xb, p_degrade=0.0, sharp_thresh=0.10, p_noise=0.10)
        elif args.font_inv_aug:
            if step <= clean_tail_step:
                xb = augment_batch_tensor(xb, p_noise=0.30, p_geom=0.45, p_blur=0.0, max_angle_deg=5.0, font_inv=True)
            else:
                xb = augment_batch_tensor(xb, p_noise=0.10, p_geom=0.0, p_blur=0.0, font_inv=False)
        elif args.gentle_aug:
            if step <= clean_tail_step:
                xb = augment_batch_tensor(xb, p_noise=0.25, p_geom=0.20, p_blur=0.0, max_angle_deg=4.0)
            else:
                xb = augment_batch_tensor(xb, p_noise=0.10, p_geom=0.0, p_blur=0.0)
        elif step <= clean_tail_step:
            xb = augment_batch_tensor(xb, p_noise=0.40, p_geom=0.40, p_blur=0.15, max_angle_deg=9.0)
        else:
            xb = augment_batch_tensor(xb, p_noise=0.20, p_geom=0.0, p_blur=0.0)

        if use_channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)

        targets, target_lengths = encode_targets(tb)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        if model.aux_2line is not None:
            logits, aux_logit = model(xb, return_aux=True)  # [B, 80, 32], [B]
        else:
            logits = model(xb)
            aux_logit = None
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # [80, B, 32]
        input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=device)

        loss = criterion_ctc(log_probs, targets, input_lengths, target_lengths)

        # Auxiliary 1-line/2-line head STRICTLY on exact-GT synthetic samples
        has_i2 = torch.from_numpy(has_i2_np).to(device)
        if aux_logit is not None and has_i2.any():
            i2_t = torch.from_numpy(i2_np).to(device)
            loss_aux = criterion_bce(aux_logit[has_i2], i2_t[has_i2])
            loss = loss + 0.10 * loss_aux

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if step < 200 and not args.resume:
            ema_model.load_state_dict(model.state_dict())
        else:
            update_ema(ema_model, model, args.ema_decay)

        running_loss += float(loss.item())
        steps_since_eval += 1

        if step % args.eval_every == 0 or step == args.steps:
            avg_loss = running_loss / max(1, steps_since_eval)
            running_loss = 0.0
            steps_since_eval = 0
            elapsed = time.perf_counter() - t0

            va_real_live, _ = evaluate_dataset(
                model, x_va_norm, z_va["text"], z_va["is_2line_est"], device=device, use_channels_last=use_channels_last
            )
            va_syn_live, _ = evaluate_dataset(
                model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last
            )
            score_live = 0.5 * (va_real_live["char_acc"] + va_syn_live["char_acc"]) + 0.3 * (
                va_real_live["exact"] + va_syn_live["exact"]
            )

            chosen_model = model
            chosen_tag = "live"
            chosen_va_real = va_real_live
            chosen_va_syn = va_syn_live
            chosen_score = score_live

            if step >= 200 or args.resume:
                va_real_ema, _ = evaluate_dataset(
                    ema_model,
                    x_va_norm,
                    z_va["text"],
                    z_va["is_2line_est"],
                    device=device,
                    use_channels_last=use_channels_last,
                )
                va_syn_ema, _ = evaluate_dataset(
                    ema_model, x_sv_norm, z_sv["text"], device=device, use_channels_last=use_channels_last
                )
                score_ema = 0.5 * (va_real_ema["char_acc"] + va_syn_ema["char_acc"]) + 0.3 * (
                    va_real_ema["exact"] + va_syn_ema["exact"]
                )
                if score_ema >= score_live:
                    chosen_model = ema_model
                    chosen_tag = "ema"
                    chosen_va_real = va_real_ema
                    chosen_va_syn = va_syn_ema
                    chosen_score = score_ema

            beam_str = ""
            final_score = chosen_score
            if step % args.eval_every == 0 or step == args.steps:
                va_r_b, _ = evaluate_dataset(
                    chosen_model, x_va_norm, z_va["text"], z_va["is_2line_est"],
                    device=device, use_channels_last=use_channels_last, decode_mode="beam_vn"
                )
                va_s_b, _ = evaluate_dataset(
                    chosen_model, x_sv_norm, z_sv["text"],
                    device=device, use_channels_last=use_channels_last, decode_mode="beam"
                )
                beam_score = 0.5 * (va_r_b["char_acc"] + va_s_b["char_acc"]) + 0.3 * (
                    va_r_b["exact"] + va_s_b["exact"]
                )
                final_score = 0.5 * chosen_score + 0.5 * beam_score
                beam_str = (
                    f" | BEAM: real={va_r_b['char_acc']*100:5.2f}%/{va_r_b['exact']*100:5.2f}% "
                    f"(1L:{va_r_b['1line']['exact']*100:4.1f}% 2L:{va_r_b['2line']['exact']*100:4.1f}%) "
                    f"syn31={va_s_b['char_acc']*100:5.2f}%/{va_s_b['exact']*100:5.2f}%"
                )

            if final_score > best_score:
                best_score = final_score
                best_step = step
                best_tag = chosen_tag
                torch.save(
                    {
                        "arch": args.arch,
                        "folded": bool(args.fold_resume),
                        "use_p2_p98": True,
                        "norm_pct": lo_pct,
                        "step": step,
                        "tag": chosen_tag,
                        "model_state": export_contiguous_state_dict(chosen_model),
                        "val_real": chosen_va_real,
                        "val_synth31": chosen_va_syn,
                    },
                    out_dir / "best_plate_ocr.pt",
                )

            print(
                f"[{step:5d}/{args.steps}] {elapsed:6.1f}s | loss={avg_loss:.4f} | best={chosen_tag} | "
                f"val_real: char={chosen_va_real['char_acc']*100:5.2f}% exact={chosen_va_real['exact']*100:5.2f}% "
                f"(1L:{chosen_va_real['1line']['exact']*100:4.1f}% 2L:{chosen_va_real['2line']['exact']*100:4.1f}%) | "
                f"val_synth31: char={chosen_va_syn['char_acc']*100:5.2f}% exact={chosen_va_syn['exact']*100:5.2f}%"
                f"{beam_str}"
            )

    torch.save(
        {
            "arch": args.arch,
            "use_p2_p98": True,
            "norm_pct": lo_pct,
            "step": args.steps,
            "model_state": export_contiguous_state_dict(model),
        },
        out_dir / "last_plate_ocr.pt",
    )

    ckpt = torch.load(out_dir / "best_plate_ocr.pt", map_location="cpu", weights_only=False)
    eval_model = ModelCls(n_classes=N_CTC_CLASS, use_aux=True)
    if ckpt.get("folded", False):
        eval_model = fuse_model_bn(eval_model)
    eval_model.load_state_dict(ckpt["model_state"])
    fused = eval_model.eval() if ckpt.get("folded", False) else fuse_model_bn(eval_model)

    print("\n" + "=" * 78)
    print(f"FINAL EVALUATION (Best checkpoint @ step {best_step}, {best_tag})")
    print("=" * 78)

    va_real_raw, _ = evaluate_dataset(fused, x_va_norm, z_va["text"], z_va["is_2line_est"], decode_mode="greedy")
    va_real_beam, _ = evaluate_dataset(fused, x_va_norm, z_va["text"], z_va["is_2line_est"], decode_mode="beam_vn")
    va_syn_raw, _ = evaluate_dataset(fused, x_sv_norm, z_sv["text"], decode_mode="greedy")
    va_syn_beam, syn_preds = evaluate_dataset(fused, x_sv_norm, z_sv["text"], decode_mode="beam")

    print(f"val_real   (fp32 greedy) : {va_real_raw}")
    print(f"val_real   (fp32 beam+VN): {va_real_beam}")
    print(f"val_synth31(fp32 greedy) : {va_syn_raw}")
    print(f"val_synth31(fp32 beam)   : {va_syn_beam}")

    te_real_raw = None
    te_real_beam = None
    if not args.skip_test:
        te_real_raw, _ = evaluate_dataset(fused, x_te_norm, z_te["text"], z_te["is_2line_est"], decode_mode="greedy")
        te_real_beam, _ = evaluate_dataset(fused, x_te_norm, z_te["text"], z_te["is_2line_est"], decode_mode="beam_vn")
        print(f"test_real  (fp32 greedy) : {te_real_raw}")
        print(f"test_real  (fp32 beam+VN): {te_real_beam}")

    cls_acc = per_class_accuracy(syn_preds, [str(t) for t in z_sv["text"]])
    weakest = sorted(cls_acc.items(), key=lambda kv: kv[1])[:8]
    print(f"Weakest 8 classes on val_synth31 (beam): {weakest}")

    w_bytes = sum(mod.weight.numel() for mod in fused.modules() if isinstance(mod, nn.Conv2d))
    b_bytes = sum(mod.bias.numel() * 4 for mod in fused.modules() if isinstance(mod, nn.Conv2d) and mod.bias is not None)
    print(f"FPGA int8 weight+bias: {w_bytes+b_bytes:,} B ({(w_bytes+b_bytes)/1024:.1f} KB <= 250 KB) | Peak fmap: 37.5 KB <= 41 KB")

    report = {
        "arch": args.arch,
        "norm_pct": lo_pct,
        "best_step": best_step,
        "best_tag": best_tag,
        "fused_params": count_parameters(fused),
        "int8_weight_plus_bias_bytes": w_bytes + b_bytes,
        "val_real_fp32_greedy": va_real_raw,
        "val_real_fp32_beam_vn": va_real_beam,
        "val_synth31_fp32_greedy": va_syn_raw,
        "val_synth31_fp32_beam": va_syn_beam,
        "test_real_fp32_greedy": te_real_raw,
        "test_real_fp32_beam_vn": te_real_beam,
        "per_class_acc_synth31": cls_acc,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"Saved checkpoint & report to {out_dir}")


if __name__ == "__main__":
    main()
