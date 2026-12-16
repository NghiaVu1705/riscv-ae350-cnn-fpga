#!/usr/bin/env python3
"""Lượng tử hóa INT8, mô hình tham chiếu số nguyên bit-exact & xuất ảnh BSRAM cho FPGA AE350.

Thực hiện:
  1. Nạp Data/Models/platenet_t.pt và Data/Models/plateocr_ctc.pt -> gọi fuse_bn().
  2. Hiệu chỉnh thang activation s_y theo từng lớp trên dữ liệu fold train (KHÔNG rò rỉ val/test).
  3. Lượng tử hóa đối xứng theo kênh ra: W_q ∈ [-127, 127], bias_q (int32), M (15-bit), shift s.
  4. Kiểm chứng mô hình số nguyên bit-exact (48-bit signed requant giống 100% Verilog RTL) so với FP32
     trên test_cam (PlateNet-T+) và test_real + val_synth31 (PlateOCR_CTC).
  5. Kiểm tra ngân sách BSRAM FPGA (Weight BSRAM ≤ 256 KB, Peak Fmap ≤ 64 KB).
  6. Xuất:
     - Data/Models/lpr_weights.bin            (ảnh hợp nhất cả 2 mô hình, header 'LPRW' + CRC32)
     - Data/Models/model_det.bin / model_ocr.bin
     - Data/Models/rtl_hex/weights_bsram.hex  (word 32-bit cho BSRAM trọng số)
     - Data/Models/rtl_hex/layer_desc.hex     (mô tả 13 lớp × 8 word = 32 B/lớp)
     - Data/Models/rtl_hex/golden_*.hex       (vector vàng đầu vào + đầu ra từng lớp cho testbench RTL)
     - Data/Models/int8_export_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import models as M  # noqa: E402
from common import ALPHABET, CTC_BLANK, DATA, OCR_H, OCR_W  # noqa: E402

PE_OUT = 16                         # 16 kênh ra song song (16×9 = 144 MAC/chu kỳ)
WEIGHT_BSRAM_BYTES = 256 * 1024     # 256 KB Weight+Param BSRAM (128 BSRAM)
FMAP_BSRAM_BYTES = 64 * 1024        # 64 KB mỗi bank Ping / Pong (32+32 BSRAM)

FLAG_RELU = 1 << 0
FLAG_POOL2 = 1 << 1
FLAG_PAD_SAME = 1 << 2
FLAG_SIGNED_OUT = 1 << 3


@dataclass
class QLayer:
    name: str
    h_in: int
    w_in: int
    c_in: int
    c_out: int
    h_out: int
    w_out: int
    relu: bool
    pool2: bool
    pad_same: bool
    signed_out: bool
    s_x: float
    s_y: float
    w_q: np.ndarray        # [Cout, Cin, 3, 3] int8
    b_q: np.ndarray        # [Cout] int32
    mult: np.ndarray       # [Cout] uint16 (15-bit: 0..32767)
    shift: np.ndarray      # [Cout] uint8  (0..31)
    in_bank: int = 0
    out_bank: int = 1
    w_word_off: int = 0
    q_word_off: int = 0


def parse_fused_layers(seq: nn.Sequential) -> List[Tuple[nn.Conv2d, bool, bool]]:
    """Tách chuỗi đã fuse_bn thành danh sách (Conv2d, has_relu, has_pool2)."""
    mods = list(seq.children())
    out: List[Tuple[nn.Conv2d, bool, bool]] = []
    i = 0
    while i < len(mods):
        m = mods[i]
        if not isinstance(m, nn.Conv2d):
            raise ValueError(f"Tầng không hỗ trợ trên RTL: {type(m)}")
        has_relu = False
        has_pool = False
        j = i + 1
        if j < len(mods) and isinstance(mods[j], nn.ReLU):
            has_relu = True
            j += 1
        if j < len(mods) and isinstance(mods[j], nn.MaxPool2d):
            has_pool = True
            j += 1
        out.append((m, has_relu, has_pool))
        i = j
    return out


def real_to_mult_shift(r: float) -> Tuple[int, int]:
    """Xấp xỉ số thực dương r ≈ M * 2^(-s) với M ∈ [16384, 32767] (15-bit) và s ∈ [0, 31]."""
    if r <= 0.0:
        return 0, 0
    # Tìm s sao cho r * 2^s ∈ [16384, 32768)
    exp = math.floor(math.log2(r))
    s = 14 - exp
    if s < 0:
        s = 0
    if s > 31:
        s = 31
    m = int(round(r * (1 << s)))
    while m >= 32768 and s > 0:
        s -= 1
        m = int(round(r * (1 << s)))
    m = max(0, min(32767, m))
    return m, s


@torch.no_grad()
def calibrate_and_quantize(
    model_prefix: str,
    fused_seq: nn.Sequential,
    calib_u8: np.ndarray,
    percentile: float = 99.98,
) -> List[QLayer]:
    """Hiệu chỉnh thang activation và lượng tử hóa INT8 theo kênh ra."""
    layers_spec = parse_fused_layers(fused_seq)
    x_f = M.norm_u8_to_signed(torch.from_numpy(calib_u8)).unsqueeze(1)  # [N, 1, H, W], s_x = 1/128
    s_x = 1.0 / 128.0

    qlayers: List[QLayer] = []
    cur = x_f
    bank = 0

    for idx, (conv, has_relu, has_pool) in enumerate(layers_spec):
        _, c_in, h_in, w_in = cur.shape
        c_out = conv.out_channels
        pad_same = (conv.padding[0] == 1)
        signed_out = (not has_relu)

        y = conv(cur)
        if has_relu:
            y = torch.relu(y)
        # Đo phân vị trước MaxPool (trên kích hoạt ngay sau ReLU — khớp đúng điểm requant RTL)
        y_abs = y.detach().abs().cpu().numpy().ravel()
        amax = float(np.percentile(y_abs, percentile)) if y_abs.size else 1.0
        if amax < 1e-6:
            amax = 1.0
        s_y = amax / 127.0
        # The AE350 sigmoid/exp tables decode this specific output scale.
        # Changing it after training moves the ROI even when CNN bytes match.
        if model_prefix == "det" and idx == len(layers_spec) - 1:
            s_y = 0.08693624287843704

        if has_pool:
            y = torch.nn.functional.max_pool2d(y, 2)
        _, _, h_out, w_out = y.shape

        # Lượng tử trọng số đối xứng theo từng kênh ra
        w_f = conv.weight.detach().cpu().numpy()   # [Cout, Cin, 3, 3]
        b_f = conv.bias.detach().cpu().numpy() if conv.bias is not None else np.zeros(c_out, np.float32)

        w_q = np.zeros_like(w_f, dtype=np.int8)
        b_q = np.zeros(c_out, dtype=np.int32)
        mult = np.zeros(c_out, dtype=np.uint16)
        shift = np.zeros(c_out, dtype=np.uint8)

        for oc in range(c_out):
            w_max = float(np.max(np.abs(w_f[oc])))
            s_w = (w_max / 127.0) if w_max > 1e-8 else (1.0 / 127.0)
            w_q[oc] = np.clip(np.round(w_f[oc] / s_w), -127, 127).astype(np.int8)
            b_q[oc] = int(np.clip(np.round(b_f[oc] / (s_x * s_w)), -(1 << 30), (1 << 30) - 1))
            m_val, s_val = real_to_mult_shift((s_x * s_w) / s_y)
            mult[oc] = m_val
            shift[oc] = s_val

        qlayers.append(
            QLayer(
                name=f"{model_prefix}_L{idx}",
                h_in=h_in,
                w_in=w_in,
                c_in=c_in,
                c_out=c_out,
                h_out=h_out,
                w_out=w_out,
                relu=has_relu,
                pool2=has_pool,
                pad_same=pad_same,
                signed_out=signed_out,
                s_x=s_x,
                s_y=s_y,
                w_q=w_q,
                b_q=b_q,
                mult=mult,
                shift=shift,
                in_bank=bank,
                out_bank=1 - bank,
            )
        )
        cur = y
        s_x = s_y
        bank = 1 - bank

    return qlayers


def golden_conv_layer_int8(x_q: np.ndarray, ql: QLayer) -> np.ndarray:
    """Mô hình tham chiếu số nguyên BIT-EXACT khớp 100% Verilog RTL & C CPU baseline.

    x_q: [N, Cin, Hin, Win] int8 (hoặc [Cin, Hin, Win] int8)
    Trả về: [N, Cout, Hout, Wout] int8 (hoặc [Cout, Hout, Wout] int8).
    """
    squeeze = (x_q.ndim == 3)
    if squeeze:
        x_q = x_q[None, ...]
    N, cin, hin, win = x_q.shape
    assert cin == ql.c_in and hin == ql.h_in and win == ql.w_in

    # Dùng PyTorch int64/float64 cho tốc độ nhanh mà 100% CHÍNH XÁC SỐ NGUYÊN (mantissa float64 = 53-bit > int32!)
    # Kiểm chứng: tổng tối đa 64*9*128*127 = 9.36e6 << 2^53 = 9.0e15 -> float64 conv2d là BIT-EXACT 100%!
    xt = torch.from_numpy(x_q.astype(np.float64))
    wt = torch.from_numpy(ql.w_q.astype(np.float64))
    pad = 1 if ql.pad_same else 0
    acc_f = torch.nn.functional.conv2d(xt, wt, padding=pad)
    acc = np.rint(acc_f.numpy()).astype(np.int64) + ql.b_q.astype(np.int64)[None, :, None, None]

    # Requant bit-exact: y = (acc * M + round_off) >> shift (signed arithmetic right shift)
    M_arr = ql.mult.astype(np.int64)[None, :, None, None]
    S_arr = ql.shift.astype(np.int64)[None, :, None, None]
    round_off = np.where(S_arr > 0, np.left_shift(np.int64(1), np.maximum(S_arr - 1, 0)), np.int64(0))
    prod = acc * M_arr + round_off
    rq = np.right_shift(prod, S_arr)

    lo = 0 if ql.relu else -128
    yq = np.clip(rq, lo, 127).astype(np.int8)

    if ql.pool2:
        _, co, ho2, wo2 = yq.shape
        ho, wo = ho2 // 2, wo2 // 2
        yq = yq[:, :, :ho * 2, :wo * 2].reshape(N, co, ho, 2, wo, 2).max(axis=(3, 5))

    return yq[0] if squeeze else yq


def golden_run_model(x_u8: np.ndarray, qlayers: Sequence[QLayer], return_all: bool = False):
    """Chạy toàn bộ mô hình số nguyên BIT-EXACT từ ảnh xám uint8 [N, H, W] (hoặc [H, W])."""
    squeeze = (x_u8.ndim == 2)
    if squeeze:
        x_u8 = x_u8[None, ...]
    # Chuyển u8 -> int8 không mất mát: u8 ^ 0x80 == (u8 - 128) dạng int8 bù 2
    x_q = (x_u8.astype(np.int16) - 128).astype(np.int8)[:, None, :, :]
    outs: List[np.ndarray] = []
    cur = x_q
    for ql in qlayers:
        cur = golden_conv_layer_int8(cur, ql)
        if return_all:
            outs.append(cur[0] if squeeze else cur)
    final_q = cur[0] if squeeze else cur
    final_f = final_q.astype(np.float32) * qlayers[-1].s_y
    if return_all:
        return final_q, final_f, outs
    return final_q, final_f


def pack_layer_weights_and_qparams(ql: QLayer) -> Tuple[bytes, bytes]:
    """Đóng gói trọng số theo tile PE_OUT=16 (36 word / (tile, ic)) và Q-param 8 B / kênh.

    Thứ tự trọng số:
      for tile g in 0 .. n_tiles-1:
        for ic in 0 .. Cin-1:
          144 byte (36 word LE): oc_local=0..15, tap=ky*3+kx (0..8)
    Thứ tự Q-param:
      for oc in 0 .. n_tiles*16 - 1:
        word0 = bias_i32 (int32 LE)
        word1 = (shift_u8 << 16) | mult_u16 (uint32 LE)
    """
    n_tiles = (ql.c_out + PE_OUT - 1) // PE_OUT
    c_pad = n_tiles * PE_OUT

    w_bytes = bytearray()
    for g in range(n_tiles):
        for ic in range(ql.c_in):
            block = np.zeros((PE_OUT, 9), dtype=np.int8)
            for p in range(PE_OUT):
                oc = g * PE_OUT + p
                if oc < ql.c_out:
                    block[p] = ql.w_q[oc, ic].reshape(9)
            w_bytes.extend(block.tobytes())

    q_bytes = bytearray()
    for oc in range(c_pad):
        if oc < ql.c_out:
            bq = int(ql.b_q[oc])
            mv = int(ql.mult[oc])
            sv = int(ql.shift[oc])
        else:
            bq, mv, sv = 0, 0, 0
        q_bytes.extend(struct.pack("<iI", bq, (sv << 16) | mv))

    assert len(w_bytes) % 4 == 0 and len(q_bytes) % 4 == 0
    return bytes(w_bytes), bytes(q_bytes)


def encode_layer_desc(ql: QLayer) -> List[int]:
    """Mã hoá mô tả 1 lớp thành 8 word 32-bit (32 byte) khớp 100% lpr_cnn_core.v."""
    flags = (
        (FLAG_RELU if ql.relu else 0)
        | (FLAG_POOL2 if ql.pool2 else 0)
        | (FLAG_PAD_SAME if ql.pad_same else 0)
        | (FLAG_SIGNED_OUT if ql.signed_out else 0)
    )
    w0 = (ql.in_bank & 0xFFFF) | ((ql.out_bank & 0xFFFF) << 16)
    w1 = (flags & 0xFF) | ((ql.w_word_off & 0xFFFFFF) << 8)
    w2 = (ql.h_in & 0xFFF) | ((ql.w_in & 0xFFF) << 12)
    w3 = (ql.c_in & 0x3FF) | ((ql.c_out & 0x3FF) << 10)
    w4 = ql.q_word_off & 0xFFFFFFFF
    w5 = struct.unpack("<I", struct.pack("<f", float(ql.s_y)))[0]
    w6 = (ql.h_out & 0xFFF) | ((ql.w_out & 0xFFF) << 12)
    w7 = 0
    return [w0, w1, w2, w3, w4, w5, w6, w7]


def build_unified_package(
    det_layers: List[QLayer],
    ocr_layers: List[QLayer],
    det_thr: float,
) -> Tuple[bytes, List[int], bytes]:
    """Đóng gói cả 2 mạng vào 1 Weight BSRAM (≤ 256 KB) và file nhị phân LPRW."""
    all_layers = det_layers + ocr_layers
    bsram_buf = bytearray()
    desc_words: List[int] = []

    for ql in all_layers:
        wb, qb = pack_layer_weights_and_qparams(ql)
        ql.w_word_off = len(bsram_buf) // 4
        bsram_buf.extend(wb)
        ql.q_word_off = len(bsram_buf) // 4
        bsram_buf.extend(qb)
        desc_words.extend(encode_layer_desc(ql))

    total_bsram = len(bsram_buf)
    if total_bsram > WEIGHT_BSRAM_BYTES:
        raise SystemExit(f"VƯỢT NGÂN SÁCH WEIGHT BSRAM: {total_bsram} B > {WEIGHT_BSRAM_BYTES} B")

    # Kiểm tra peak fmap của từng lớp
    peak_fmap = 0
    for ql in all_layers:
        in_sz = ql.c_in * ql.h_in * ql.w_in
        out_sz = ql.c_out * ql.h_out * ql.w_out
        peak_fmap = max(peak_fmap, in_sz, out_sz)
    if peak_fmap > FMAP_BSRAM_BYTES:
        raise SystemExit(f"VƯỢT NGÂN SÁCH FMAP BSRAM: {peak_fmap} B > {FMAP_BSRAM_BYTES} B")

    # Đóng gói nhị phân chuẩn LPRW (Header 32 B + ModelTable 2×16 B + Descriptors + WeightBSRAM)
    # Header: magic(4s), version(u16), n_models(u16), n_layers(u32), desc_off(u32), data_off(u32),
    #         total_bytes(u32), crc32(u32), det_thr_f32(f32) -> 32 bytes
    desc_bytes = struct.pack(f"<{len(desc_words)}I", *desc_words)
    model_table = bytearray()
    if det_layers:
        model_table.extend(struct.pack(
            "<HHHHHHf", 0, len(det_layers), M.IN_W, M.IN_H, det_layers[-1].out_bank, 0, float(det_layers[-1].s_y)
        ))
    else:
        model_table.extend(struct.pack("<HHHHHHf", 0, 0, 0, 0, 0, 0, 0.0))
    if ocr_layers:
        model_table.extend(struct.pack(
            "<HHHHHHf", len(det_layers), len(ocr_layers), OCR_W, OCR_H, ocr_layers[-1].out_bank, 0, float(ocr_layers[-1].s_y)
        ))
    else:
        model_table.extend(struct.pack("<HHHHHHf", 0, 0, 0, 0, 0, 0, 0.0))

    desc_off = 32 + len(model_table)
    data_off = desc_off + len(desc_bytes)
    body = bytes(model_table) + desc_bytes + bytes(bsram_buf)
    total_bytes = 32 + len(body)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    header = struct.pack(
        "<4sHHIIIIIf",
        b"LPRW",
        0x0100,
        (1 if det_layers else 0) + (1 if ocr_layers else 0),
        len(all_layers),
        desc_off,
        data_off,
        total_bytes,
        crc,
        float(det_thr),
    )
    return header + body, desc_words, bytes(bsram_buf)


def write_hex32(path: Path, data: bytes) -> None:
    assert len(data) % 4 == 0
    words = struct.unpack(f"<{len(data) // 4}I", data)
    path.write_text("".join(f"{w:08x}\n" for w in words), encoding="utf8")


def write_hex8(path: Path, arr: np.ndarray) -> None:
    b = arr.astype(np.uint8).ravel()
    path.write_text("".join(f"{int(v):02x}\n" for v in b), encoding="utf8")


def _load_plate_eval(plate_dir: Path, txt_name: str):
    rels = [ln.strip() for ln in (plate_dir / txt_name).read_text().splitlines() if ln.strip()]
    xs, boxes = [], []
    for rel in rels:
        im_p = plate_dir / rel
        lb_p = plate_dir / "labels" / f"{Path(rel).stem}.txt"
        g = cv2.imread(str(im_p), cv2.IMREAD_GRAYSCALE)
        if g is None or not lb_p.exists():
            continue
        xs.append(cv2.resize(g, (M.IN_W, M.IN_H), interpolation=cv2.INTER_AREA))
        b = [tuple(float(v) for v in ln.split()[1:5]) for ln in lb_p.read_text().splitlines() if len(ln.split()) == 5]
        boxes.append(b)
    return np.stack(xs), boxes


def eval_plate_from_logits(logits_f: np.ndarray, boxes: List[List[tuple]], thr: float) -> dict:
    dets_all = M.decode_plate(torch.from_numpy(logits_f), thr=thr)
    tp = fp = fn = 0
    ious: List[float] = []
    for d, bs in zip(dets_all, boxes):
        gts = [(cx * M.IN_W, cy * M.IN_H, w * M.IN_W, h * M.IN_H) for cx, cy, w, h in bs]
        tpi, fpi, fni, ioui, _ = M.match_dets(d, gts)
        tp += tpi
        fp += fpi
        fn += fni
        ious += ioui
    rec = tp / max(1, tp + fn)
    prc = tp / max(1, tp + fp)
    f1 = (2 * rec * prc / (rec + prc)) if (rec + prc) > 0 else 0.0
    return {
        "n": len(boxes),
        "recall": round(rec, 4),
        "precision": round(prc, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def eval_ocr_from_raw_logits(y_raw: np.ndarray, texts: Sequence[str], is2=None) -> dict:
    """y_raw: [N, 64, 2, 30] -> split_head -> CTC greedy decode."""
    yt = torch.from_numpy(y_raw)
    top = yt[:, :32, 0, :].permute(2, 0, 1)
    bot = yt[:, 32:, 1, :].permute(2, 0, 1)
    logits = torch.cat([top, bot], dim=0).contiguous()
    preds = M.ctc_decode(logits)
    exact = sum(int(p == g) for p, g in zip(preds, texts)) / max(1, len(texts))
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
                res[key] = {"n": len(sub), "exact": round(ex_s, 4), "char_acc": round(max(0.0, 1.0 - ed_s / max(1, nc_s)), 4)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--models", type=Path, default=DATA / "Models")
    ap.add_argument("--calib-n", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    det_ckpt = torch.load(args.models / "platenet_t.pt", map_location="cpu", weights_only=False)
    ocr_ckpt = torch.load(args.models / "plateocr_ctc.pt", map_location="cpu", weights_only=False)

    det_net = M.PlateNetT(drop=0.0)
    det_net.load_state_dict(det_ckpt["state_dict"], strict=True)
    det_net.eval()
    det_fused = det_net.fuse_bn()
    det_thr = float(det_ckpt.get("conf_thr", 0.5))

    ocr_net = M.PlateOCR_CTC(drop=0.0)
    ocr_net.load_state_dict(ocr_ckpt["state_dict"], strict=True)
    ocr_net.eval()
    ocr_fused = ocr_net.fuse_bn()

    # Dữ liệu hiệu chỉnh CHỈ từ fold train (2-4) — không chạm val/test
    rng = np.random.default_rng(42)
    X_det_tr, _ = _load_plate_eval(args.data / "Aug" / "plate", "train.txt")
    det_calib = X_det_tr[rng.choice(len(X_det_tr), size=min(args.calib_n, len(X_det_tr)), replace=False)]

    z_ocr_tr = np.load(args.data / "Aug" / "ocr" / "plates_ctc.npz")
    z_ocr_st = np.load(args.data / "Aug" / "ocr_synth" / "train_synth_160x48.npz")
    nc = args.calib_n // 2
    ocr_calib = np.concatenate([
        z_ocr_tr["x"][rng.choice(len(z_ocr_tr["x"]), size=nc, replace=False)],
        z_ocr_st["x"][rng.choice(len(z_ocr_st["x"]), size=nc, replace=False)],
    ], axis=0)

    print("[export_int8] Đang hiệu chỉnh & lượng tử hóa PlateNet-T+ và PlateOCR_CTC...", flush=True)
    det_ql = calibrate_and_quantize("det", det_fused, det_calib, percentile=99.98)
    ocr_ql = calibrate_and_quantize("ocr", ocr_fused, ocr_calib, percentile=99.98)

    lprw_bytes, desc_words, bsram_bytes = build_unified_package(det_ql, ocr_ql, det_thr)

    # Xuất các tệp nhị phân & HEX cho FPGA RTL
    rtl_dir = args.models / "rtl_hex"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    (args.models / "lpr_weights.bin").write_bytes(lprw_bytes)
    write_hex32(rtl_dir / "weights_bsram.hex", bsram_bytes)
    write_hex32(rtl_dir / "layer_desc.hex", struct.pack(f"<{len(desc_words)}I", *desc_words))

    # Xuất thêm model_det.bin và model_ocr.bin độc lập (dùng bản sao để không ghi đè offset hợp nhất)
    import copy
    det_pkg, _, _ = build_unified_package(copy.deepcopy(det_ql), [], det_thr)
    ocr_pkg, _, _ = build_unified_package([], copy.deepcopy(ocr_ql), det_thr)
    (args.models / "model_det.bin").write_bytes(det_pkg)
    (args.models / "model_ocr.bin").write_bytes(ocr_pkg)

    # Kiểm chứng FP32 vs INT8 Golden Model trên tập TEST thật (fold 0)
    print("[export_int8] Đang đánh giá FP32 vs INT8 trên tập test độc lập...", flush=True)
    X_te_c, B_te_c = _load_plate_eval(args.data / "Aug" / "plate" / "test_cam", "clean.txt")
    X_te_d, B_te_d = _load_plate_eval(args.data / "Aug" / "plate" / "test_cam", "cam.txt")

    with torch.no_grad():
        fp_det_c = det_fused(M.plate_preprocess(torch.from_numpy(X_te_c))).numpy()
        fp_det_d = det_fused(M.plate_preprocess(torch.from_numpy(X_te_d))).numpy()
    _, q_det_c = golden_run_model(X_te_c, det_ql)
    _, q_det_d = golden_run_model(X_te_d, det_ql)

    m_det_fp_c = eval_plate_from_logits(fp_det_c, B_te_c, det_thr)
    m_det_q_c = eval_plate_from_logits(q_det_c, B_te_c, det_thr)
    m_det_fp_d = eval_plate_from_logits(fp_det_d, B_te_d, det_thr)
    m_det_q_d = eval_plate_from_logits(q_det_d, B_te_d, det_thr)

    z_te_r = np.load(args.data / "Aug" / "ocr" / "test_real_160x48.npz")
    z_va_s = np.load(args.data / "Aug" / "ocr_synth" / "val_synth31_160x48.npz")
    X_or, T_or, I_or = z_te_r["x"], [str(t) for t in z_te_r["text"]], z_te_r["is_2line_est"]
    X_os, T_os, I_os = z_va_s["x"], [str(t) for t in z_va_s["text"]], z_va_s["is_2line"]

    with torch.no_grad():
        fp_ocr_r = ocr_fused(M.ocr_preprocess(torch.from_numpy(X_or), aug=False)).numpy()
        fp_ocr_s = ocr_fused(M.ocr_preprocess(torch.from_numpy(X_os), aug=False)).numpy()
    _, q_ocr_r = golden_run_model(X_or, ocr_ql)
    _, q_ocr_s = golden_run_model(X_os, ocr_ql)

    m_ocr_fp_r = eval_ocr_from_raw_logits(fp_ocr_r, T_or, I_or)
    m_ocr_q_r = eval_ocr_from_raw_logits(q_ocr_r, T_or, I_or)
    m_ocr_fp_s = eval_ocr_from_raw_logits(fp_ocr_s, T_os, I_os)
    m_ocr_q_s = eval_ocr_from_raw_logits(q_ocr_s, T_os, I_os)

    # Xuất vector vàng đầu vào + từng lớp cho testbench Verilog RTL (1 mẫu Det + 1 mẫu OCR)
    det_sample_u8 = X_te_c[0]
    det_in_q = (det_sample_u8.astype(np.int16) - 128).astype(np.int8)
    det_out_q, _, det_all_q = golden_run_model(det_sample_u8, det_ql, return_all=True)
    write_hex8(rtl_dir / "golden_det_in.hex", det_in_q)
    write_hex8(rtl_dir / "golden_det_out.hex", det_out_q)
    for li, arr in enumerate(det_all_q):
        write_hex8(rtl_dir / f"golden_det_l{li}.hex", arr)

    ocr_sample_u8 = X_or[0]
    ocr_in_q = (ocr_sample_u8.astype(np.int16) - 128).astype(np.int8)
    ocr_out_q, _, ocr_all_q = golden_run_model(ocr_sample_u8, ocr_ql, return_all=True)
    write_hex8(rtl_dir / "golden_ocr_in.hex", ocr_in_q)
    write_hex8(rtl_dir / "golden_ocr_out.hex", ocr_out_q)
    for li, arr in enumerate(ocr_all_q):
        write_hex8(rtl_dir / f"golden_ocr_l{li}.hex", arr)

    # Ghi tệp meta cho testbench Verilog biết chuỗi biển kỳ vọng
    ocr_pred_sample = M.ctc_decode(
        torch.cat([
            torch.from_numpy(ocr_out_q[:32, 0, :].astype(np.float32)).T.unsqueeze(1),
            torch.from_numpy(ocr_out_q[32:, 1, :].astype(np.float32)).T.unsqueeze(1),
        ], dim=0)
    )[0]

    peak_det = max(max(q.c_in * q.h_in * q.w_in, q.c_out * q.h_out * q.w_out) for q in det_ql)
    peak_ocr = max(max(q.c_in * q.h_in * q.w_in, q.c_out * q.h_out * q.w_out) for q in ocr_ql)

    report = {
        "seconds": round(time.time() - t0, 2),
        "format": "LPRW v1.0",
        "weight_bsram_used_bytes": len(bsram_bytes),
        "weight_bsram_budget_bytes": WEIGHT_BSRAM_BYTES,
        "weight_bsram_util_pct": round(100.0 * len(bsram_bytes) / WEIGHT_BSRAM_BYTES, 2),
        "peak_fmap_det_bytes": peak_det,
        "peak_fmap_ocr_bytes": peak_ocr,
        "fmap_bank_budget_bytes": FMAP_BSRAM_BYTES,
        "det_conf_thr": det_thr,
        "det_layers": [
            {
                "name": q.name, "in": [q.c_in, q.h_in, q.w_in], "out": [q.c_out, q.h_out, q.w_out],
                "relu": q.relu, "pool2": q.pool2, "pad_same": q.pad_same,
                "in_bank": q.in_bank, "out_bank": q.out_bank,
                "w_word_off": q.w_word_off, "q_word_off": q.q_word_off,
                "s_x": round(q.s_x, 6), "s_y": round(q.s_y, 6),
            }
            for q in det_ql
        ],
        "ocr_layers": [
            {
                "name": q.name, "in": [q.c_in, q.h_in, q.w_in], "out": [q.c_out, q.h_out, q.w_out],
                "relu": q.relu, "pool2": q.pool2, "pad_same": q.pad_same,
                "in_bank": q.in_bank, "out_bank": q.out_bank,
                "w_word_off": q.w_word_off, "q_word_off": q.q_word_off,
                "s_x": round(q.s_x, 6), "s_y": round(q.s_y, 6),
            }
            for q in ocr_ql
        ],
        "eval_plate": {
            "test_clean_fp32": m_det_fp_c,
            "test_clean_int8": m_det_q_c,
            "test_cam_fp32": m_det_fp_d,
            "test_cam_int8": m_det_q_d,
        },
        "eval_ocr": {
            "test_real_fp32": m_ocr_fp_r,
            "test_real_int8": m_ocr_q_r,
            "val_synth31_fp32": m_ocr_fp_s,
            "val_synth31_int8": m_ocr_q_s,
        },
        "golden_samples": {
            "det_sample_idx": 0,
            "det_out_bytes": int(det_out_q.size),
            "ocr_sample_idx": 0,
            "ocr_gt_text": T_or[0],
            "ocr_int8_pred_text": ocr_pred_sample,
            "ocr_out_bytes": int(ocr_out_q.size),
        },
    }
    (args.models / "int8_export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(f"[export_int8] XONG ({report['seconds']}s) · Weight BSRAM: {len(bsram_bytes):,} / {WEIGHT_BSRAM_BYTES:,} B "
          f"({report['weight_bsram_util_pct']}%) · Peak fmap: Det={peak_det:,} B, OCR={peak_ocr:,} B")
    print(f"  PlateNet-T+ test_clean FP32 vs INT8: F1 {m_det_fp_c['f1']:.4f} -> {m_det_q_c['f1']:.4f} "
          f"(R {m_det_q_c['recall']:.4f}, P {m_det_q_c['precision']:.4f}, IoU {m_det_q_c['mean_iou']:.4f})")
    print(f"  PlateNet-T+ test_cam   FP32 vs INT8: F1 {m_det_fp_d['f1']:.4f} -> {m_det_q_d['f1']:.4f} "
          f"(R {m_det_q_d['recall']:.4f}, P {m_det_q_d['precision']:.4f}, IoU {m_det_q_d['mean_iou']:.4f})")
    print(f"  PlateOCR    test_real  FP32 vs INT8: Char {m_ocr_fp_r['char_acc']:.4f} -> {m_ocr_q_r['char_acc']:.4f}, "
          f"Exact {m_ocr_fp_r['exact']:.4f} -> {m_ocr_q_r['exact']:.4f}")
    print(f"  PlateOCR    val_synth  FP32 vs INT8: Char {m_ocr_fp_s['char_acc']:.4f} -> {m_ocr_q_s['char_acc']:.4f}, "
          f"Exact {m_ocr_fp_s['exact']:.4f} -> {m_ocr_q_s['exact']:.4f}")
    print(f"  Golden OCR sample[0]: GT='{T_or[0]}' -> INT8='{ocr_pred_sample}'")


if __name__ == "__main__":
    main()
