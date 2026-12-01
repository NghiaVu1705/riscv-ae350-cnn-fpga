#!/usr/bin/env python3
"""Export fused PlateOCRFPGANetV2 (or V1) to int8 weights + int32 bias + (M, shift) for FPGA.

Outputs in checkpoints/fpga_export/:
  - plate_ocr_weights.h   (C header with weights, biases, requant params, and binary offsets)
  - plate_ocr_weights.bin (Raw binary pack: int8 weights, int32 biases, int32 M, uint8 shift)
  - quant_meta.json       (Layer offsets, bit-exact integer simulation accuracy, robustness & budget)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import (
    ALPHABET,
    N_CTC_CLASS,
    PlateOCRFPGANet,
    PlateOCRFPGANetV2,
    PlateOCRFPGANetV3,
    PlateOCRFPGANetV4,
    PlateOCRFPGANetV5,
    ctc_greedy_decode,
    fuse_model_bn,
)
from postprocess import ctc_prefix_beam_search, decode_vn_plate
from preprocess import normalize_plate_batch_uint8, normalize_plate_i8_lut_batch
from quickstart_dataloader import eval_predictions

ROOT = Path(__file__).resolve().parent


def quantize_multiplier_to_int32(real_multiplier: float, shift: int = 24) -> Tuple[int, int]:
    """Convert positive float multiplier into (M_int32, shift) so real_multiplier ~= M / 2^shift."""
    if real_multiplier <= 0:
        return 0, shift
    s = shift
    m = round(real_multiplier * (1 << s))
    while m > 0x7FFFFFFF and s > 0:
        s -= 1
        m = round(real_multiplier * (1 << s))
    while m < (1 << 20) and s < 31:
        s += 1
        m = round(real_multiplier * (1 << s))
    return int(m), int(s)


def get_layer_specs(fused: torch.nn.Module) -> List[Tuple[str, torch.nn.Conv2d, str, str, int, bool, bool]]:
    if isinstance(fused, PlateOCRFPGANetV5):
        return [
            ("conv1",  fused.conv1.fused_conv,  "input",  "conv1",  1, True,  True),
            ("conv2a", fused.conv2a.fused_conv, "conv1",  "conv2a", 1, True,  False),
            ("conv2b", fused.conv2b.fused_conv, "conv2a", "conv2b", 1, True,  False),
            ("conv2c", fused.conv2c.fused_conv, "conv2b", "conv2c", 1, True,  False),
            ("conv2d", fused.conv2d.fused_conv, "conv2c", "conv2d", 1, True,  True),
            ("conv3",  fused.conv3.fused_conv,  "conv2d", "conv3",  1, True,  False),
            ("conv4",  fused.conv4.fused_conv,  "conv3",  "conv4",  1, True,  False),
            ("conv5",  fused.conv5.fused_conv,  "conv4",  "conv5",  1, True,  False),
            ("conv6",  fused.conv6.fused_conv,  "conv5",  "conv6",  1, True,  False),
            ("conv7",  fused.conv7.fused_conv,  "conv6",  "conv7",  1, True,  False),
            ("conv8",  fused.conv8.fused_conv,  "conv7",  "conv8",  1, True,  False),
            ("conv9",  fused.conv9,             "conv8",  "conv9",  1, False, False),
        ]
    if isinstance(fused, PlateOCRFPGANetV4):
        return [
            ("conv1",  fused.conv1.fused_conv,  "input",  "conv1",  1, True,  True),
            ("conv2a", fused.conv2a.fused_conv, "conv1",  "conv2a", 1, True,  False),
            ("conv2b", fused.conv2b.fused_conv, "conv2a", "conv2b", 1, True,  True),
            ("conv3",  fused.conv3.fused_conv,  "conv2b", "conv3",  1, True,  False),
            ("conv4",  fused.conv4.fused_conv,  "conv3",  "conv4",  1, True,  False),
            ("conv5",  fused.conv5.fused_conv,  "conv4",  "conv5",  1, True,  False),
            ("conv6",  fused.conv6.fused_conv,  "conv5",  "conv6",  1, True,  False),
            ("conv7",  fused.conv7.fused_conv,  "conv6",  "conv7",  1, True,  False),
            ("conv8",  fused.conv8,             "conv7",  "conv8",  1, False, False),
        ]
    if isinstance(fused, PlateOCRFPGANetV3):
        return [
            ("conv1",  fused.conv1.conv,  "input",  "conv1",  1, True,  True),
            ("conv2a", fused.conv2a.conv, "conv1",  "conv2a", 1, True,  False),
            ("conv2b", fused.conv2b.conv, "conv2a", "conv2b", 1, True,  True),
            ("conv3",  fused.conv3.conv,  "conv2b", "conv3",  1, True,  False),
            ("conv4",  fused.conv4.conv,  "conv3",  "conv4",  1, True,  False),
            ("conv5",  fused.conv5.conv,  "conv4",  "conv5",  1, True,  False),
            ("conv6",  fused.conv6.conv,  "conv5",  "conv6",  1, True,  False),
            ("conv7",  fused.conv7.conv,  "conv6",  "conv7",  1, True,  False),
            ("conv8",  fused.conv8,       "conv7",  "conv8",  1, False, False),
        ]
    if isinstance(fused, PlateOCRFPGANetV2):
        return [
            ("conv1", fused.conv1.conv, "input", "conv1", 1, True,  True),
            ("conv2", fused.conv2.conv, "conv1", "conv2", 1, True,  True),
            ("conv3", fused.conv3.conv, "conv2", "conv3", 1, True,  False),
            ("conv4", fused.conv4.conv, "conv3", "conv4", 1, True,  False),
            ("conv5", fused.conv5.conv, "conv4", "conv5", 1, True,  False),
            ("conv6", fused.conv6.conv, "conv5", "conv6", 1, True,  False),
            ("conv7", fused.conv7.conv, "conv6", "conv7", 1, True,  False),
            ("conv8", fused.conv8,      "conv7", "conv8", 1, False, False),
        ]
    return [
        ("conv1", fused.conv1.conv, "input", "conv1", 1, True,  True),
        ("conv2", fused.conv2.conv, "conv1", "conv2", 1, True,  True),
        ("conv3", fused.conv3.conv, "conv2", "conv3", 0, True,  False),
        ("conv4", fused.conv4.conv, "conv3", "conv4", 0, True,  False),
        ("conv5", fused.conv5.conv, "conv4", "conv5", 0, True,  False),
        ("conv6", fused.conv6.conv, "conv5", "conv6", 0, True,  False),
        ("conv7", fused.conv7,      "conv6", "conv7", 0, False, False),
    ]


@torch.no_grad()
def calibrate_activation_scales(
    fused: torch.nn.Module,
    calib_x_np: np.ndarray,
    use_p2_p98: bool,
    percentile: float = 99.95,
    norm_pct: float = 0.02,
) -> Dict[str, float]:
    """Calibrate symmetric activation scales using ONLY training data (never val/test)."""
    fused.eval()
    if use_p2_p98:
        xb = torch.from_numpy(normalize_plate_batch_uint8(calib_x_np, lo_pct=norm_pct, hi_pct=1.0 - norm_pct)).unsqueeze(1)
    else:
        xb = torch.from_numpy(calib_x_np).float().div_(127.5).sub_(1.0).unsqueeze(1)

    scales: Dict[str, float] = {"input": 1.0 / 127.0}
    specs = get_layer_specs(fused)

    def _get_scale(t: torch.Tensor) -> float:
        amax = float(np.percentile(np.abs(t.detach().cpu().numpy()), percentile))
        return max(amax / 127.0, 1e-6)

    x = xb
    for name, conv, _, out_key, _, has_relu, has_pool in specs:
        x = conv(x)
        if has_relu:
            x = F.relu(x)
        if has_pool:
            x = F.max_pool2d(x, 2, 2)
        scales[out_key] = _get_scale(x)
    return scales


def quantize_and_pack_layers(
    fused: torch.nn.Module, act_scales: Dict[str, float]
) -> Tuple[List[Dict], int]:
    """Quantize each Conv2d layer to int8 weights, int32 bias, and (M, shift) requantization."""
    specs = get_layer_specs(fused)
    packed = []
    offset = 0
    h, w = 48, 160
    peak_fmap = 0

    for name, conv, in_key, out_key, pad, has_relu, has_pool in specs:
        wt = conv.weight.detach().cpu().contiguous().numpy()  # [O, I, 3, 3]
        b = (
            conv.bias.detach().cpu().contiguous().numpy()
            if conv.bias is not None
            else np.zeros(wt.shape[0], dtype=np.float32)
        )

        in_scale = act_scales[in_key]
        out_scale = act_scales[out_key]

        w_max = np.maximum(np.abs(wt).max(axis=(1, 2, 3)), 1e-8)
        w_scale = w_max / 127.0
        w_int8 = np.ascontiguousarray(
            np.clip(np.round(wt / w_scale[:, None, None, None]), -127, 127).astype(np.int8)
        )

        acc_scale = in_scale * w_scale
        b_int32 = np.ascontiguousarray(np.round(b / acc_scale).astype(np.int32))

        real_m = acc_scale / out_scale
        m_arr = np.zeros(wt.shape[0], dtype=np.int32)
        s_arr = np.zeros(wt.shape[0], dtype=np.uint8)
        for oc in range(wt.shape[0]):
            m_val, s_val = quantize_multiplier_to_int32(float(real_m[oc]), shift=24)
            m_arr[oc] = m_val
            s_arr[oc] = s_val

        if pad == 0:
            h -= 2
            w -= 2
        if has_pool:
            h //= 2
            w //= 2
        fmap_bytes = int(wt.shape[0]) * h * w
        peak_fmap = max(peak_fmap, fmap_bytes)

        w_bytes = w_int8.nbytes
        b_bytes = b_int32.nbytes
        m_bytes = m_arr.nbytes
        s_bytes = s_arr.nbytes

        w_off = offset
        b_off = w_off + w_bytes
        m_off = b_off + b_bytes
        s_off = m_off + m_bytes
        offset = s_off + s_bytes

        packed.append(
            {
                "name": name,
                "in_ch": int(wt.shape[1]),
                "out_ch": int(wt.shape[0]),
                "out_h": h,
                "out_w": w,
                "fmap_bytes": fmap_bytes,
                "padding": pad,
                "has_relu": has_relu,
                "has_pool2": has_pool,
                "in_scale": float(in_scale),
                "out_scale": float(out_scale),
                "w_int8": w_int8,
                "b_int32": b_int32,
                "m_int32": m_arr,
                "shift_u8": s_arr,
                "weight_offset": w_off,
                "weight_bytes": w_bytes,
                "bias_offset": b_off,
                "bias_bytes": b_bytes,
                "mult_offset": m_off,
                "mult_bytes": m_bytes,
                "shift_offset": s_off,
                "shift_bytes": s_bytes,
            }
        )
    return packed, peak_fmap


def run_integer_sim(
    packed_layers: List[Dict],
    x_uint8: np.ndarray,
    arch: str,
    use_p2_p98: bool,
    norm_pct: float = 0.02,
    batch_size: int = 128,
) -> torch.Tensor:
    """Bit-exact FPGA integer simulation: int8 LUT -> int8 MAC -> (acc * M + half) >> shift -> clamp."""
    logits_chunks = []
    for start in range(0, len(x_uint8), batch_size):
        chunk = x_uint8[start : start + batch_size]
        if use_p2_p98:
            x_q = normalize_plate_i8_lut_batch(chunk, lo_pct=norm_pct, hi_pct=1.0 - norm_pct).astype(np.int64)
        else:
            x_float = chunk.astype(np.float64) / 127.5 - 1.0
            x_q = np.clip(np.round(x_float / packed_layers[0]["in_scale"]), -127, 127).astype(np.int64)
        t = torch.from_numpy(x_q).unsqueeze(1)  # [B, 1, 48, 160] int64

        for lyr in packed_layers:
            w_f64 = torch.from_numpy(lyr["w_int8"].astype(np.float64))
            b_f64 = torch.from_numpy(lyr["b_int32"].astype(np.float64))
            acc_i64 = torch.round(
                F.conv2d(t.double(), w_f64, bias=b_f64, stride=1, padding=lyr["padding"])
            ).to(torch.int64)

            m_i64 = torch.from_numpy(lyr["m_int32"].astype(np.int64)).view(1, -1, 1, 1)
            s_i64 = torch.from_numpy(lyr["shift_u8"].astype(np.int64)).view(1, -1, 1, 1)
            half = torch.bitwise_left_shift(torch.ones_like(s_i64), s_i64 - 1)
            req_i64 = torch.bitwise_right_shift(acc_i64 * m_i64 + half, s_i64)

            if lyr["has_relu"]:
                t = torch.clamp(req_i64, 0, 127)
            else:
                t = torch.clamp(req_i64, -127, 127)

            if lyr["has_pool2"]:
                t = F.max_pool2d(t.float(), 2, 2).to(torch.int64)

        out_scale = packed_layers[-1]["out_scale"]
        if arch == "v4_repvgg_9l":
            # 3-row center vertical sum y=2..4 (top) & y=7..9 (bottom) -> matches AE350 int16 sum!
            row0_sum = t[:, :32, 2:5, :].sum(dim=2).float() * (out_scale / 3.0)
            row1_sum = t[:, 32:, 7:10, :].sum(dim=2).float() * (out_scale / 3.0)
            logits_chunks.append(torch.cat([row0_sum, row1_sum], dim=2).permute(0, 2, 1))
        elif arch == "v3_9l_hires":
            # Direct symmetric row read y=3 (top), y=8 (bottom) -> zero additions on AE350!
            y = t.float() * out_scale
            row0 = y[:, :32, 3, :]
            row1 = y[:, 32:, 8, :]
            logits_chunks.append(torch.cat([row0, row1], dim=2).permute(0, 2, 1))
        elif arch in ("v2_8l_same", "v5_deep10"):
            row0_sum = t[:, :32, 0:6, :].sum(dim=2).float() * (out_scale / 6.0)
            row1_sum = t[:, 32:, 6:12, :].sum(dim=2).float() * (out_scale / 6.0)
            logits_chunks.append(torch.cat([row0_sum, row1_sum], dim=2).permute(0, 2, 1))
        else:
            y = t.float() * out_scale
            row0 = y[:, :32, 0, :]
            row1 = y[:, 32:, 1, :]
            logits_chunks.append(torch.cat([row0, row1], dim=2).permute(0, 2, 1))

    return torch.cat(logits_chunks, dim=0)


@torch.no_grad()
def get_fp32_logits(fused: torch.nn.Module, x_uint8: np.ndarray, use_p2_p98: bool, norm_pct: float = 0.02) -> torch.Tensor:
    fused.eval()
    logits_list = []
    for i in range(0, len(x_uint8), 128):
        chunk = x_uint8[i : i + 128]
        if use_p2_p98:
            xb = torch.from_numpy(normalize_plate_batch_uint8(chunk, lo_pct=norm_pct, hi_pct=1.0 - norm_pct)).unsqueeze(1)
        else:
            xb = torch.from_numpy(chunk).float().div_(127.5).sub_(1.0).unsqueeze(1)
        logits_list.append(fused(xb))
    return torch.cat(logits_list, dim=0)


def make_perturbed_plates(x_uint8: np.ndarray) -> np.ndarray:
    """Create deterministic shift (+/-2px) + mild blur perturbation to test box-jitter robustness."""
    xb = torch.from_numpy(x_uint8).float().unsqueeze(1)
    n = xb.size(0)
    rng = np.random.default_rng(2026)
    dx = rng.integers(-2, 3, size=n)
    dy = rng.integers(-2, 3, size=n)
    out = xb.clone()
    for i in range(n):
        sx, sy = int(dx[i]), int(dy[i])
        rolled = torch.roll(xb[i : i + 1], shifts=(sy, sx), dims=(2, 3))
        if sy > 0:
            rolled[:, :, :sy, :] = xb[i : i + 1, :, :1, :]
        elif sy < 0:
            rolled[:, :, sy:, :] = xb[i : i + 1, :, -1:, :]
        if sx > 0:
            rolled[:, :, :, :sx] = xb[i : i + 1, :, :, :1]
        elif sx < 0:
            rolled[:, :, :, sx:] = xb[i : i + 1, :, :, -1:]
        blurred = F.avg_pool2d(rolled, kernel_size=3, stride=1, padding=1)
        out[i : i + 1] = 0.6 * rolled + 0.4 * blurred
    return np.clip(np.round(out.squeeze(1).numpy()), 0, 255).astype(np.uint8)


def per_class_accuracy(preds: List[str], targets: List[str]) -> Dict[str, float]:
    correct = {c: 0 for c in ALPHABET}
    total = {c: 0 for c in ALPHABET}
    for p, g in zip(preds, targets):
        for i, ch in enumerate(g):
            if ch in total:
                total[ch] += 1
                if i < len(p) and p[i] == ch:
                    correct[ch] += 1
    return {c: round(correct[c] / max(1, total[c]), 4) for c in ALPHABET}


def write_c_header(path: Path, packed_layers: List[Dict], total_bin_bytes: int, is_v2: bool, arch: str = "v5_deep10") -> None:
    arch_title = {
        "v5_deep10": "PlateOCRFPGANetV5 (V5HiRes12 RepVGG-12L)",
        "v4_repvgg_9l": "PlateOCRFPGANetV4 (RepVGG-9L)",
        "v3_9l_hires": "PlateOCRFPGANetV3",
        "v2_8l_same": "PlateOCRFPGANetV2",
    }.get(arch, "PlateOCRFPGANet")
    lines = [
        f"/* Auto-generated FPGA int8 weights for {arch_title} (Tang Mega 138K + AE350) */",
        "#ifndef PLATE_OCR_WEIGHTS_H",
        "#define PLATE_OCR_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
        '#define PLATE_OCR_ALPHABET "0123456789ABCDEFGHKLMNPRSTUVXYZ"',
        "#define PLATE_OCR_CTC_BLANK 31",
        "#define PLATE_OCR_N_CLASS   32",
        "#define PLATE_OCR_IN_H      48",
        "#define PLATE_OCR_IN_W      160",
        f"#define PLATE_OCR_T_STEPS   {80 if is_v2 else 60}",
        f"#define PLATE_OCR_NUM_LAYERS {len(packed_layers)}",
        f"#define PLATE_OCR_BIN_BYTES  {total_bin_bytes}",
        "",
        "typedef struct {",
        "    uint16_t in_ch;",
        "    uint16_t out_ch;",
        "    uint8_t  padding;",
        "    uint8_t  has_relu;",
        "    uint8_t  has_pool2;",
        "    uint32_t weight_offset;",
        "    uint32_t weight_bytes;",
        "    uint32_t bias_offset;",
        "    uint32_t bias_bytes;",
        "    uint32_t mult_offset;",
        "    uint32_t mult_bytes;",
        "    uint32_t shift_offset;",
        "    uint32_t shift_bytes;",
        "} PlateOCRLayerDesc;",
        "",
    ]

    for lyr in packed_layers:
        uname = lyr["name"].upper()
        lines.append(
            f"#define {uname}_IN_CH         {lyr['in_ch']}\n"
            f"#define {uname}_OUT_CH        {lyr['out_ch']}\n"
            f"#define {uname}_PAD           {lyr['padding']}\n"
            f"#define {uname}_RELU          {1 if lyr['has_relu'] else 0}\n"
            f"#define {uname}_POOL2         {1 if lyr['has_pool2'] else 0}\n"
            f"#define {uname}_WEIGHT_OFFSET {lyr['weight_offset']}\n"
            f"#define {uname}_BIAS_OFFSET   {lyr['bias_offset']}\n"
            f"#define {uname}_MULT_OFFSET   {lyr['mult_offset']}\n"
            f"#define {uname}_SHIFT_OFFSET  {lyr['shift_offset']}"
        )

        w_flat = lyr["w_int8"].reshape(-1).tolist()
        lines.append(f"static const int8_t {lyr['name']}_weight[{len(w_flat)}] = {{")
        for i in range(0, len(w_flat), 24):
            lines.append("  " + ", ".join(str(v) for v in w_flat[i : i + 24]) + ",")
        lines.append("};")

        b_flat = lyr["b_int32"].reshape(-1).tolist()
        lines.append(f"static const int32_t {lyr['name']}_bias[{len(b_flat)}] = {{")
        lines.append("  " + ", ".join(str(v) for v in b_flat))
        lines.append("};")

        m_flat = lyr["m_int32"].reshape(-1).tolist()
        lines.append(f"static const int32_t {lyr['name']}_mult[{len(m_flat)}] = {{")
        lines.append("  " + ", ".join(str(v) for v in m_flat))
        lines.append("};")

        s_flat = lyr["shift_u8"].reshape(-1).tolist()
        lines.append(f"static const uint8_t {lyr['name']}_shift[{len(s_flat)}] = {{")
        lines.append("  " + ", ".join(str(v) for v in s_flat))
        lines.append("};\n")

    lines.append("static const PlateOCRLayerDesc PLATE_OCR_LAYERS[PLATE_OCR_NUM_LAYERS] = {")
    for lyr in packed_layers:
        lines.append(
            f"  {{ {lyr['in_ch']}, {lyr['out_ch']}, {lyr['padding']}, "
            f"{1 if lyr['has_relu'] else 0}, {1 if lyr['has_pool2'] else 0}, "
            f"{lyr['weight_offset']}, {lyr['weight_bytes']}, "
            f"{lyr['bias_offset']}, {lyr['bias_bytes']}, "
            f"{lyr['mult_offset']}, {lyr['mult_bytes']}, "
            f"{lyr['shift_offset']}, {lyr['shift_bytes']} }},"
        )
    lines.append("};\n")
    lines.append("#endif /* PLATE_OCR_WEIGHTS_H */")
    path.write_text("\n".join(lines), encoding="utf8")


def write_binary_pack(path: Path, packed_layers: List[Dict]) -> int:
    with open(path, "wb") as f:
        for lyr in packed_layers:
            f.write(lyr["w_int8"].tobytes(order="C"))
            f.write(lyr["b_int32"].tobytes(order="C"))
            f.write(lyr["m_int32"].tobytes(order="C"))
            f.write(lyr["shift_u8"].tobytes(order="C"))
    return path.stat().st_size


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints" / "v2" / "best_plate_ocr.pt"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "fpga_export"))
    parser.add_argument("--beam-width", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "v1_7l_valid")
    is_t80 = arch in ("v2_8l_same", "v3_9l_hires", "v4_repvgg_9l", "v5_deep10")
    use_p2_p98 = bool(ckpt.get("use_p2_p98", is_t80))
    norm_pct = float(ckpt.get("norm_pct", 0.02))

    is_fused = bool(ckpt.get("is_fused", False) or ckpt.get("folded", False))
    if arch == "v5_deep10":
        model = PlateOCRFPGANetV5(n_classes=N_CTC_CLASS, use_aux=(not is_fused) and ("aux_2line.weight" in ckpt["model_state"]))
        if is_fused:
            fused = fuse_model_bn(model)
            fused.load_state_dict(ckpt["model_state"], strict=True)
        else:
            model.load_state_dict(ckpt["model_state"], strict=False)
            fused = fuse_model_bn(model)
    elif arch == "v4_repvgg_9l":
        model = PlateOCRFPGANetV4(n_classes=N_CTC_CLASS, use_aux=(not is_fused) and ("aux_2line.weight" in ckpt["model_state"]))
        if is_fused:
            fused = fuse_model_bn(model)
            fused.load_state_dict(ckpt["model_state"], strict=True)
        else:
            model.load_state_dict(ckpt["model_state"], strict=False)
            fused = fuse_model_bn(model)
    elif arch == "v3_9l_hires":
        model = PlateOCRFPGANetV3(n_classes=N_CTC_CLASS, use_aux=(not is_fused) and ("aux_2line.weight" in ckpt["model_state"]))
        if is_fused:
            fused = fuse_model_bn(model)
            fused.load_state_dict(ckpt["model_state"], strict=True)
        else:
            model.load_state_dict(ckpt["model_state"], strict=False)
            fused = fuse_model_bn(model)
    elif arch == "v2_8l_same":
        model = PlateOCRFPGANetV2(n_classes=N_CTC_CLASS, use_aux=(not is_fused) and ("aux_2line.weight" in ckpt["model_state"]))
        if is_fused:
            fused = fuse_model_bn(model)
            fused.load_state_dict(ckpt["model_state"], strict=True)
        else:
            model.load_state_dict(ckpt["model_state"], strict=False)
            fused = fuse_model_bn(model)
    else:
        model = PlateOCRFPGANet(n_classes=N_CTC_CLASS, dropout_p=0.0)
        model.load_state_dict(ckpt["model_state"], strict=False)
        fused = fuse_model_bn(model)

    d_rdy = ROOT / "ready_160x48"
    z_tr = np.load(d_rdy / "train_real_160x48.npz")
    z_st = np.load(d_rdy / "train_synth_160x48.npz")
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_te = np.load(d_rdy / "test_real_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")

    # Calibrate strictly on training data (real + synth)
    calib_x = np.concatenate([z_tr["x"][:300], z_st["x"][:300]], axis=0)
    act_scales = calibrate_activation_scales(fused, calib_x, use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    packed, peak_fmap = quantize_and_pack_layers(fused, act_scales)

    b_path = out_dir / "plate_ocr_weights.bin"
    bin_bytes = write_binary_pack(b_path, packed)
    h_path = out_dir / "plate_ocr_weights.h"
    write_c_header(h_path, packed, bin_bytes, is_v2=is_t80, arch=arch)

    # FP32 fused logits
    l_va_fp = get_fp32_logits(fused, z_va["x"], use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    l_te_fp = get_fp32_logits(fused, z_te["x"], use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    l_sv_fp = get_fp32_logits(fused, z_sv["x"], use_p2_p98=use_p2_p98, norm_pct=norm_pct)

    # Bit-exact FPGA int8 logits
    l_va_i8 = run_integer_sim(packed, z_va["x"], arch=arch, use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    l_te_i8 = run_integer_sim(packed, z_te["x"], arch=arch, use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    l_sv_i8 = run_integer_sim(packed, z_sv["x"], arch=arch, use_p2_p98=use_p2_p98, norm_pct=norm_pct)

    bw = args.beam_width
    va_fp_raw = eval_predictions(ctc_greedy_decode(l_va_fp), z_va["text"], z_va["is_2line_est"])
    va_fp_beam_vn = eval_predictions(ctc_prefix_beam_search(l_va_fp, bw, vn_syntax=True), z_va["text"], z_va["is_2line_est"])
    va_i8_raw = eval_predictions(ctc_greedy_decode(l_va_i8), z_va["text"], z_va["is_2line_est"])
    va_i8_vn = eval_predictions(decode_vn_plate(l_va_i8), z_va["text"], z_va["is_2line_est"])
    va_i8_beam_vn = eval_predictions(ctc_prefix_beam_search(l_va_i8, bw, vn_syntax=True), z_va["text"], z_va["is_2line_est"])

    te_fp_raw = eval_predictions(ctc_greedy_decode(l_te_fp), z_te["text"], z_te["is_2line_est"])
    te_fp_beam_vn = eval_predictions(ctc_prefix_beam_search(l_te_fp, bw, vn_syntax=True), z_te["text"], z_te["is_2line_est"])
    te_i8_raw = eval_predictions(ctc_greedy_decode(l_te_i8), z_te["text"], z_te["is_2line_est"])
    te_i8_vn = eval_predictions(decode_vn_plate(l_te_i8), z_te["text"], z_te["is_2line_est"])
    te_i8_beam_vn = eval_predictions(ctc_prefix_beam_search(l_te_i8, bw, vn_syntax=True), z_te["text"], z_te["is_2line_est"])

    sv_fp_raw_preds = ctc_greedy_decode(l_sv_fp)
    sv_fp_beam_preds = ctc_prefix_beam_search(l_sv_fp, bw, vn_syntax=False)
    sv_i8_raw_preds = ctc_greedy_decode(l_sv_i8)
    sv_i8_beam_preds = ctc_prefix_beam_search(l_sv_i8, bw, vn_syntax=False)

    sv_fp_raw = eval_predictions(sv_fp_raw_preds, z_sv["text"])
    sv_fp_beam = eval_predictions(sv_fp_beam_preds, z_sv["text"])
    sv_i8_raw = eval_predictions(sv_i8_raw_preds, z_sv["text"])
    sv_i8_beam = eval_predictions(sv_i8_beam_preds, z_sv["text"])

    # Robustness on shifted + blurred val_real
    va_pert_x = make_perturbed_plates(z_va["x"])
    l_pert_fp = get_fp32_logits(fused, va_pert_x, use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    l_pert_i8 = run_integer_sim(packed, va_pert_x, arch=arch, use_p2_p98=use_p2_p98, norm_pct=norm_pct)
    va_pert_fp_beam = eval_predictions(ctc_prefix_beam_search(l_pert_fp, bw, vn_syntax=True), z_va["text"], z_va["is_2line_est"])
    va_pert_i8_beam = eval_predictions(ctc_prefix_beam_search(l_pert_i8, bw, vn_syntax=True), z_va["text"], z_va["is_2line_est"])

    cls_acc = per_class_accuracy(sv_i8_beam_preds, [str(t) for t in z_sv["text"]])
    weakest_8 = sorted(cls_acc.items(), key=lambda kv: kv[1])[:8]

    w_only = sum(l["weight_bytes"] for l in packed)
    b_only = sum(l["bias_bytes"] for l in packed)
    layer_offsets = [
        {
            k: l[k]
            for k in (
                "name", "in_ch", "out_ch", "out_h", "out_w", "fmap_bytes",
                "padding", "has_relu", "has_pool2", "in_scale", "out_scale",
                "weight_offset", "weight_bytes", "bias_offset", "bias_bytes",
                "mult_offset", "mult_bytes", "shift_offset", "shift_bytes",
            )
        }
        for l in packed
    ]

    meta = {
        "arch": arch,
        "use_p2_p98": use_p2_p98,
        "checkpoint_step": ckpt.get("step", -1),
        "weight_int8_bytes": w_only,
        "bias_int32_bytes": b_only,
        "weights_plus_bias_bytes": w_only + b_only,
        "total_binary_bytes_with_requant": bin_bytes,
        "peak_fmap_bytes": peak_fmap,
        "layers": layer_offsets,
        "val_real_fp32_raw": va_fp_raw,
        "val_real_fp32_beam_vn": va_fp_beam_vn,
        "val_real_int8_raw": va_i8_raw,
        "val_real_int8_vn_greedy": va_i8_vn,
        "val_real_int8_beam_vn": va_i8_beam_vn,
        "test_real_fp32_raw": te_fp_raw,
        "test_real_fp32_beam_vn": te_fp_beam_vn,
        "test_real_int8_raw": te_i8_raw,
        "test_real_int8_vn_greedy": te_i8_vn,
        "test_real_int8_beam_vn": te_i8_beam_vn,
        "val_synth31_fp32_raw": sv_fp_raw,
        "val_synth31_fp32_beam": sv_fp_beam,
        "val_synth31_int8_raw": sv_i8_raw,
        "val_synth31_int8_beam": sv_i8_beam,
        "val_real_perturbed_fp32_beam_vn": va_pert_fp_beam,
        "val_real_perturbed_int8_beam_vn": va_pert_i8_beam,
        "weakest_8_classes_synth31": weakest_8,
    }
    (out_dir / "quant_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")

    print("=" * 82)
    print(f"FPGA EXPORT SUMMARY (arch={arch}, step={ckpt.get('step', -1)}, p2_p98={use_p2_p98})")
    print("=" * 82)
    print(f"C header : {h_path.name} ({h_path.stat().st_size/1024:.1f} KB text)")
    print(f"Binary   : {b_path.name} ({bin_bytes/1024:.1f} KB total; weights={w_only/1024:.1f} KB, bias={b_only/1024:.1f} KB)")
    print(f"Budget   : Weights+bias={(w_only+b_only)/1024:.1f} KB <= 250 KB | Peak fmap={peak_fmap/1024:.1f} KB <= 41 KB")
    print("-" * 82)
    print(f"val_real   FP32 raw      : {va_fp_raw}")
    print(f"val_real   FP32 beam+VN  : {va_fp_beam_vn}")
    print(f"val_real   int8 raw      : {va_i8_raw}")
    print(f"val_real   int8 VN greedy: {va_i8_vn}")
    print(f"val_real   int8 beam+VN  : {va_i8_beam_vn}")
    print("-" * 82)
    print(f"test_real  FP32 raw      : {te_fp_raw}")
    print(f"test_real  FP32 beam+VN  : {te_fp_beam_vn}")
    print(f"test_real  int8 raw      : {te_i8_raw}")
    print(f"test_real  int8 VN greedy: {te_i8_vn}")
    print(f"test_real  int8 beam+VN  : {te_i8_beam_vn}")
    print("-" * 82)
    print(f"val_synth31 FP32 raw     : {sv_fp_raw}")
    print(f"val_synth31 FP32 beam    : {sv_fp_beam}")
    print(f"val_synth31 int8 raw     : {sv_i8_raw}")
    print(f"val_synth31 int8 beam    : {sv_i8_beam}")
    print(f"Weakest 8 classes (int8) : {weakest_8}")
    print("-" * 82)
    print(f"val_real perturbed FP32  : {va_pert_fp_beam}")
    print(f"val_real perturbed int8  : {va_pert_i8_beam}")


if __name__ == "__main__":
    main()
