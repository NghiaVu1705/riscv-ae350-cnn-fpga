"""Shared fast vectorized augmentation for Plate OCR (V5 + TeacherCRNN + Clean->Degraded KD).

Key principles derived from forensic analysis of val_synth31 Q1-Q4 failures:
  1. Sharpness-gated degradation: only apply Gaussian/motion-blur/low-res downscale to images
     whose Laplacian energy is above threshold, preventing double-blurring of already blurry Q1 plates.
  2. True 3D perspective/keystone tilt + wider rotation (+-12 deg, 15% tail +-18 deg) + italic shear
     + independent X/Y stretch to cover slanted thin 1-line strips and unseen fonts.
  3. Zero random cutout (cutout artificially erased tiny 8px chars and caused 5.3x deletion bias).
  4. Paired output mode `augment_clean_and_degraded` returns spatially pixel-aligned (x_clean, x_deg)
     for Clean-Teacher -> Degraded-Student frame-level CTC Knowledge Distillation!
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

_LAP_KERNEL = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]], dtype=torch.float32)


def batch_sharpness_proxy(x: torch.Tensor) -> torch.Tensor:
    """Fast per-image Laplacian variance on normalized [-1, 1] tensor [B, 1, H, W].

    Note: on p2..p98 normalized images, var ~ 0.025..0.035 corresponds roughly to uint8 Laplacian var ~ 450.
    """
    ker = _LAP_KERNEL.to(device=x.device, dtype=x.dtype)
    lap = F.conv2d(x, ker, padding=1)
    return lap.var(dim=(1, 2, 3))


def apply_geom_and_stroke_aug(
    x: torch.Tensor,
    p_geom: float = 0.60,
    max_angle_deg: float = 11.0,
    p_persp: float = 0.30,
    p_stroke: float = 0.28,
) -> torch.Tensor:
    """Apply aspect-ratio-correct affine (rot/shear/scale/shift) + mild 3D keystone + stroke thickness."""
    b, _, h, w = x.shape
    device = x.device
    ar = w / float(h)

    if p_geom > 0:
        apply_g = torch.rand(b, device=device) < p_geom
        if apply_g.any():
            # 15% heavier tilt tail up to 1.6x max_angle_deg for steep diagonal 1-line plates
            heavy = torch.rand(b, device=device) < 0.15
            ang_lim = torch.where(heavy, torch.full((b,), max_angle_deg * 1.55, device=device), torch.full((b,), max_angle_deg, device=device))
            angle = (torch.rand(b, device=device) * 2.0 - 1.0) * ang_lim * (math.pi / 180.0)
            sx = torch.empty(b, device=device).uniform_(0.86, 1.12)
            sy = torch.empty(b, device=device).uniform_(0.88, 1.12)
            shear = torch.empty(b, device=device).uniform_(-0.20, 0.20)
            tx = torch.empty(b, device=device).uniform_(-0.04, 0.04)
            ty = torch.empty(b, device=device).uniform_(-0.05, 0.05)

            angle = torch.where(apply_g, angle, torch.zeros_like(angle))
            sx = torch.where(apply_g, sx, torch.ones_like(sx))
            sy = torch.where(apply_g, sy, torch.ones_like(sy))
            shear = torch.where(apply_g, shear, torch.zeros_like(shear))
            tx = torch.where(apply_g, tx, torch.zeros_like(tx))
            ty = torch.where(apply_g, ty, torch.zeros_like(ty))

            cos_a = torch.cos(angle)
            sin_a = torch.sin(angle)
            a00 = cos_a / sx
            a01 = (-sin_a / ar + shear / ar) / sx
            a10 = (sin_a * ar) / sy
            a11 = cos_a / sy

            # Base normalized grid [-1, 1]
            ys = torch.linspace(-1.0, 1.0, h, device=device)
            xs = torch.linspace(-1.0, 1.0, w, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]
            gx = gx.unsqueeze(0)  # [1, H, W]
            gy = gy.unsqueeze(0)

            out_x = a00[:, None, None] * gx + a01[:, None, None] * gy + tx[:, None, None]
            out_y = a10[:, None, None] * gx + a11[:, None, None] * gy + ty[:, None, None]

            # Projective keystone denominator (1 + px*x + py*y) on subset for 3D camera perspective
            if p_persp > 0:
                apply_p = apply_g & (torch.rand(b, device=device) < p_persp)
                if apply_p.any():
                    px = torch.where(apply_p, torch.empty(b, device=device).uniform_(-0.14, 0.14), torch.zeros(b, device=device))
                    py = torch.where(apply_p, torch.empty(b, device=device).uniform_(-0.10, 0.10), torch.zeros(b, device=device))
                    denom = (1.0 + px[:, None, None] * gx + py[:, None, None] * gy).clamp(min=0.65)
                    out_x = out_x / denom
                    out_y = out_y / denom

            grid = torch.stack([out_x, out_y], dim=-1)  # [B, H, W, 2]
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Font-invariant morphological stroke weight augmentation (bold <-> thin)
    if p_stroke > 0:
        u = torch.rand((b, 1, 1, 1), device=device)
        half_p = 0.5 * p_stroke
        do_bold = (u < half_p).float()
        do_thin = ((u >= half_p) & (u < p_stroke)).float()
        if do_bold.any() or do_thin.any():
            mix = torch.empty((b, 1, 1, 1), device=device).uniform_(0.18, 0.48)
            eroded = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
            dilated = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
            x = x * (1.0 - do_bold * mix) + eroded * (do_bold * mix)
            x = x * (1.0 - do_thin * mix) + dilated * (do_thin * mix)

    return x.clamp(-1.0, 1.0)


def _gaussian_blur_sample(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 1D Gaussian blur on [1, 1, H, W] tensor."""
    rad = max(1, min(4, int(math.ceil(2.5 * sigma))))
    coords = torch.arange(-rad, rad + 1, device=img.device, dtype=img.dtype)
    k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    k1d = k1d / k1d.sum()
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    out = F.pad(img, (rad, rad, 0, 0), mode="replicate")
    out = F.conv2d(out, kh)
    out = F.pad(out, (0, 0, rad, rad), mode="replicate")
    out = F.conv2d(out, kv)
    return out


def _motion_blur_sample(img: torch.Tensor, klen: int, slight_diag: bool = False) -> torch.Tensor:
    """Horizontal or slight-diagonal motion blur on [1, 1, H, W] tensor."""
    if not slight_diag or klen <= 3:
        pad = klen // 2
        ker = torch.full((1, 1, 1, klen), 1.0 / klen, device=img.device, dtype=img.dtype)
        return F.conv2d(F.pad(img, (pad, pad, 0, 0), mode="replicate"), ker)
    # 3 x klen slightly tilted line kernel
    ker = torch.zeros((1, 1, 3, klen), device=img.device, dtype=img.dtype)
    sign = 1 if float(torch.rand(1).item()) < 0.5 else -1
    for c in range(klen):
        frac = (c - (klen - 1) / 2.0) / max(1.0, (klen - 1) / 2.0)
        y_idx = 1 + int(round(sign * frac * 0.85))
        ker[0, 0, max(0, min(2, y_idx)), c] = 1.0
    ker /= ker.sum()
    pad_x = klen // 2
    return F.conv2d(F.pad(img, (pad_x, pad_x, 1, 1), mode="replicate"), ker)


def apply_sharpness_gated_degrade(
    x: torch.Tensor,
    p_degrade: float = 0.50,
    sharp_thresh: float = 0.10,
    p_noise: float = 0.30,
    return_mask: bool = False,
):
    """Apply realistic blur/motion-blur/low-res ONLY to sharp images (lv_proxy >= sharp_thresh)."""
    b, _, h, w = x.shape
    device = x.device
    out = x.clone()
    deg_mask = torch.zeros(b, dtype=torch.bool, device=device)

    if p_degrade > 0:
        sharp = batch_sharpness_proxy(x)
        eligible = (sharp >= sharp_thresh) & (torch.rand(b, device=device) < p_degrade)
        deg_mask = eligible
        idxs = torch.where(eligible)[0].tolist()
        for i in idxs:
            mode = float(torch.rand(1).item())
            sample = out[i : i + 1]
            if mode < 0.35:
                # Defocus / Gaussian blur
                sigma = float(torch.empty(1).uniform_(0.65, 1.85).item())
                out[i : i + 1] = _gaussian_blur_sample(sample, sigma)
            elif mode < 0.65:
                # Horizontal or slight-diagonal motion blur (matches val_synth31 motion blur!)
                klen = int(np.random.choice([3, 5, 7, 9], p=[0.25, 0.35, 0.25, 0.15]))
                slight_diag = float(torch.rand(1).item()) < 0.30
                out[i : i + 1] = _motion_blur_sample(sample, klen, slight_diag=slight_diag)
            else:
                # Low-res downscale-upscale pixelation
                dh = int(torch.randint(13, 29, (1,)).item())
                dw = max(36, int(round(dh * (w / float(h)))))
                small = F.interpolate(sample, size=(dh, dw), mode="bilinear", align_corners=False)
                out[i : i + 1] = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)

    # Photometric contrast/brightness jitter
    alpha = torch.empty((b, 1, 1, 1), device=device).uniform_(0.80, 1.20)
    beta = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.18, 0.18)
    out = out * alpha + beta

    # Mild sensor noise
    if p_noise > 0:
        mask = (torch.rand((b, 1, 1, 1), device=device) < p_noise).float()
        sigma_n = torch.empty((b, 1, 1, 1), device=device).uniform_(0.01, 0.05)
        out = out + mask * sigma_n * torch.randn_like(out)

    out = out.clamp(-1.0, 1.0)
    if return_mask:
        return out, deg_mask
    return out


def augment_clean_and_degraded(
    x: torch.Tensor,
    p_geom: float = 0.60,
    max_angle_deg: float = 11.0,
    p_persp: float = 0.30,
    p_stroke: float = 0.28,
    p_degrade: float = 0.50,
    sharp_thresh: float = 0.10,
    p_noise: float = 0.30,
    return_mask: bool = False,
):
    """Return spatially aligned (x_clean_geom, x_degraded_geom[, deg_mask]) for Clean->Degraded KD."""
    x_geom = apply_geom_and_stroke_aug(
        x, p_geom=p_geom, max_angle_deg=max_angle_deg, p_persp=p_persp, p_stroke=p_stroke
    )
    if return_mask:
        x_deg, deg_mask = apply_sharpness_gated_degrade(
            x_geom, p_degrade=p_degrade, sharp_thresh=sharp_thresh, p_noise=p_noise, return_mask=True
        )
        return x_geom, x_deg, deg_mask
    x_deg = apply_sharpness_gated_degrade(
        x_geom, p_degrade=p_degrade, sharp_thresh=sharp_thresh, p_noise=p_noise
    )
    return x_geom, x_deg
