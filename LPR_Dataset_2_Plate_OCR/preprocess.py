"""Shared per-image contrast normalization for Plate OCR (PyTorch + bit-exact AE350 LUT).

Per-image p2..p98 linear stretch (with min_span=64) aligns real sa-ban lighting
(mean ~95) and synthetic plates (mean ~121), rescues dark/low-contrast crops,
and runs in < 0.25 ms on AE350 RV32IMC via a 256-bin integer histogram + 256-byte LUT.
"""
from __future__ import annotations

import numpy as np


def normalize_plate_batch_uint8(
    x_uint8: np.ndarray, min_span: float = 64.0, lo_pct: float = 0.02, hi_pct: float = 0.98
) -> np.ndarray:
    """Normalize [N, H, W] uint8 plates to float32 in [-1.0, 1.0] via per-image percentile stretch."""
    x_f = x_uint8.astype(np.float32)
    flat = x_uint8.reshape(x_uint8.shape[0], -1)
    k_lo = max(0, int(flat.shape[1] * lo_pct))
    k_hi = min(flat.shape[1] - 1, int(flat.shape[1] * hi_pct))
    part = np.partition(flat, (k_lo, k_hi), axis=1)
    lo = part[:, k_lo].astype(np.float32)[:, None, None]
    hi = part[:, k_hi].astype(np.float32)[:, None, None]
    span = np.maximum(hi - lo, min_span)
    mid = 0.5 * (lo + hi)
    out = (x_f - mid) / (0.5 * span)
    return np.clip(out, -1.0, 1.0)


def normalize_plate_i8_lut_batch(
    x_uint8: np.ndarray, min_span: int = 64, lo_pct: float = 0.02, hi_pct: float = 0.98
) -> np.ndarray:
    """Bit-exact integer simulation of AE350 256-bin histogram stretch -> int8 [-127, 127]."""
    n, h, w = x_uint8.shape
    total = h * w
    k_lo = int(total * lo_pct)
    k_hi = int(total * hi_pct)
    out = np.empty((n, h, w), dtype=np.int8)
    vals = np.arange(256, dtype=np.int32)

    for i in range(n):
        img = x_uint8[i]
        hist = np.bincount(img.ravel(), minlength=256)
        cdf = np.cumsum(hist)
        lo = int(np.searchsorted(cdf, k_lo + 1))
        hi = int(np.searchsorted(cdf, k_hi + 1))
        span = hi - lo
        if span < min_span:
            span = min_span
        mid2 = lo + hi  # 2 * mid
        # Map v -> round((2*v - mid2) * 127 / span) clamped to [-127, 127]
        num = (2 * vals - mid2) * 127
        # Symmetric integer rounding toward nearest
        lut = np.where(num >= 0, (num + span // 2) // span, -((-num + span // 2) // span))
        lut_i8 = np.clip(lut, -127, 127).astype(np.int8)
        out[i] = lut_i8[img]
    return out
