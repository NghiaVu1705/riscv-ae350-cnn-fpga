"""PlateNet-T+ và PlateOCR_CTC (PyTorch) — tối ưu cho bộ tăng tốc CNN 16×9 PE trên FPGA.

Cả hai mô hình đều chuẩn hoá đầu vào theo cùng quy ước int8 không mất mát:
    x_q = int8(u8 ^ 0x80) = u8 - 128   ([-128, +127])
    x_f = x_q / 128.0                  ([-1.0, +0.9921875])

PlateNet-T+   vào 160×128×1 xám -> 4 khối [Conv3×3 SAME + BN + ReLU + MaxPool2] (8,16,32,48)
              -> Conv3×3 SAME + BN + ReLU (48) -> Head Conv3×3 SAME (5)
              -> lưới 10×8×5 (obj, x, y, w, h). 42.845 tham số (~42,8 KB int8 sau fuse_bn,
              fmap đỉnh 40.960 B ≤ 41 KB ping-pong BSRAM).
              giải mã: obj=σ(t0)  cx=(gx+σ(t1))·16  cy=(gy+σ(t2))·16  w=32·exp(t3)  h=12·exp(t4)

PlateOCR_CTC  vào 160×48×1 xám -> 2 khối [Conv3×3 SAME + BN + ReLU + MaxPool2] (16, 32)
              -> 4 khối [Conv3×3 VALID + BN + ReLU] (64,64,64,64) -> Head Conv3×3 VALID (64)
              -> [B, 64, 2, 30] -> tách 32 kênh hàng trên + 32 kênh hàng dưới -> [60, B, 32] (T=60).
              171.312 tham số (~169,5 KB int8 sau fuse_bn, fmap đỉnh 30.720 B ≤ 41 KB).

Tổng trọng số + tham số lượng tử cả 2 mạng ≈ 212 KB — nằm gọn ĐỒNG THỜI trong 256 KB Weight BSRAM
của FPGA GW5AST-138B (không cần nạp lại trọng số giữa Detection và OCR).
"""
from __future__ import annotations

import copy
import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from common import ALPHABET, CLASS_OF, CTC_BLANK, N_CTC_CLASS, OCR_H, OCR_T, OCR_W

IN_W, IN_H = 160, 128            # đầu vào PlateNet-T+
GRID_W, GRID_H, CELL = 10, 8, 16
ANCHOR_W, ANCHOR_H = 32.0, 12.0


def _fuse_sequential_conv_bn(seq: nn.Sequential) -> nn.Sequential:
    """Gộp 100% Conv2d + BatchNorm2d và loại bỏ Dropout cho suy luận phần cứng FPGA."""
    net_copy = copy.deepcopy(seq).eval()
    mods = list(net_copy.children())
    fused: List[nn.Module] = []
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            i += 1
            continue
        if (
            isinstance(m, nn.Conv2d)
            and i + 1 < len(mods)
            and isinstance(mods[i + 1], nn.BatchNorm2d)
        ):
            fused.append(fuse_conv_bn_eval(m, mods[i + 1]))
            i += 2
        else:
            fused.append(m)
            i += 1
    return nn.Sequential(*fused).eval()


def norm_u8_to_signed(x_u8: torch.Tensor) -> torch.Tensor:
    """Chuẩn hoá u8 [0..255] -> (u8 - 128) / 128.0 khớp chính xác int8 (u8 ^ 0x80) trên FPGA."""
    return (x_u8.float() - 128.0) * (1.0 / 128.0)


class PlateNetT(nn.Module):
    """PlateNet-T+ (6 tầng Conv3×3 SAME, ~42,8 KB int8, peak fmap 40,96 KB)."""

    def __init__(self, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            # L0: 160x128x1 -> 80x64x8 (40.960 B)
            nn.Conv2d(1, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # L1: 80x64x8 -> 40x32x16 (20.480 B)
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # L2: 40x32x16 -> 20x16x32 (10.240 B)
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # L3: 20x16x32 -> 10x8x48 (3.840 B)
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # L4: 10x8x48 -> 10x8x48 (3.840 B) — tinh chỉnh ngữ cảnh
            nn.Conv2d(48, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            # L5: Head 10x8x48 -> 10x8x5 (400 B, signed)
            nn.Conv2d(48, 5, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:     # [B,1,128,160] -> [B,5,8,10]
        return self.net(x)

    @torch.no_grad()
    def fuse_bn(self) -> nn.Sequential:
        """Trả bản suy luận thuần Conv2d + ReLU + MaxPool2d (loại bỏ BN/Dropout/Identity)."""
        seq = _fuse_sequential_conv_bn(self.net)
        return nn.Sequential(*[m for m in seq if not isinstance(m, nn.Identity)]).eval()


class PlateOCR_CTC(nn.Module):
    """FCN-CTC 7 lớp (160×48 -> [64, 2, 30] -> tách hàng trên/dưới [60, B, 32]).

    Tương thích 100% RTL tăng tốc CNN 16×9 PE (Conv 3×3 SAME/VALID + ReLU + MaxPool 2×2, W≤160,
    BatchNorm2d gộp hết vào weights+bias Conv khi xuất int8 qua `fuse_bn()`).
    """

    def __init__(self, n_class: int = N_CTC_CLASS, drop: float = 0.08):
        super().__init__()
        self.n_class = n_class
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(64, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(64, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 2 * n_class, 3, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:     # [B,1,48,160] -> [60,B,32]
        y = self.net(x)                                     # [B, 64, 2, 30]
        return self.split_head_logits(y)

    def split_head_logits(self, y: torch.Tensor) -> torch.Tensor:
        """[B, 2*n_class, 2, 30] -> [60, B, 32] (30 bước hàng trên nối 30 bước hàng dưới)."""
        top = y[:, :self.n_class, 0, :].permute(2, 0, 1)
        bot = y[:, self.n_class:, 1, :].permute(2, 0, 1)
        return torch.cat([top, bot], dim=0).contiguous()

    @torch.no_grad()
    def fuse_bn(self) -> nn.Sequential:
        """Trả bản suy luận thuần Conv2d + ReLU + MaxPool2d (gộp 100% BatchNorm2d cho FPGA)."""
        seq = _fuse_sequential_conv_bn(self.net)
        return nn.Sequential(*[m for m in seq if not isinstance(m, nn.Identity)]).eval()


def ocr_preprocess(x_u8: torch.Tensor, aug: bool = False) -> torch.Tensor:
    """Chuyển ảnh xám [B,H,W] (hoặc [B,1,H,W]) 0..255 -> (u8 - 128)/128; tuỳ chọn tăng cường online."""
    xf = norm_u8_to_signed(x_u8)
    if xf.ndim == 3:
        xf = xf.unsqueeze(1)
    if aug and xf.shape[0] > 0:
        B, _, H, W = xf.shape
        dev = xf.device
        # Biến đổi hình học nhẹ (xoay ±5°, co dãn 0.90..1.06, trượt ngang/dọc ±4%) bằng affine_grid
        ang = torch.empty(B, device=dev).uniform_(-0.09, 0.09)
        sx = torch.empty(B, device=dev).uniform_(0.92, 1.08)
        sy = torch.empty(B, device=dev).uniform_(0.90, 1.08)
        sh = torch.empty(B, device=dev).uniform_(-0.06, 0.06)
        tx = torch.empty(B, device=dev).uniform_(-0.04, 0.04)
        ty = torch.empty(B, device=dev).uniform_(-0.05, 0.05)
        ca, sa = torch.cos(ang), torch.sin(ang)
        theta = torch.zeros((B, 2, 3), device=dev, dtype=xf.dtype)
        theta[:, 0, 0] = (ca / sx)
        theta[:, 0, 1] = (-sa / sx) + sh
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = (sa / sy)
        theta[:, 1, 1] = (ca / sy)
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, xf.size(), align_corners=False)
        xf = F.grid_sample(xf, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # Mờ quang học nhẹ ngẫu nhiên (30% mẫu)
        blur_mask = (torch.rand((B, 1, 1, 1), device=dev) < 0.25).float()
        if float(blur_mask.sum()) > 0:
            blurred = F.avg_pool2d(F.pad(xf, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
            xf = xf * (1.0 - blur_mask) + blurred * blur_mask

        # Quang học: độ lợi, lệch sáng, nhiễu cảm biến nhẹ
        gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.68, 1.32)
        bias = torch.empty((B, 1, 1, 1), device=dev).uniform_(-0.28, 0.28)
        noise = torch.randn_like(xf) * torch.empty((B, 1, 1, 1), device=dev).uniform_(0.0, 0.05)
        xf = (xf * gain + bias + noise).clamp(-1.0, 127.0 / 128.0)
    return xf


def plate_preprocess(x_u8: torch.Tensor) -> torch.Tensor:
    """Chuyển khung xám 160×128 uint8 -> (u8 - 128)/128.0 khớp 1-1 với FPGA."""
    xf = norm_u8_to_signed(x_u8)
    if xf.ndim == 3:
        xf = xf.unsqueeze(1)
    return xf


class CharNetT(nn.Module):
    """Giữ lại cho tương thích ngược (24×24 -> 31 lớp)."""

    def __init__(self, n_class: int = 31):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, n_class, 3, padding=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------ PlateNet loss ----
def plate_targets(boxes: Sequence[Sequence[Tuple[float, float, float, float]]]):
    """boxes[b] = [(cx,cy,w,h) chuẩn hoá theo khung] -> tensor đích cho lưới 8×10."""
    B = len(boxes)
    obj = np.zeros((B, GRID_H, GRID_W), np.float32)
    box = np.zeros((B, 4, GRID_H, GRID_W), np.float32)
    area = np.zeros((B, GRID_H, GRID_W), np.float32)
    for b, bl in enumerate(boxes):
        for cx, cy, w, h in bl:
            cxp, cyp = cx * IN_W, cy * IN_H
            wp, hp = max(w * IN_W, 2.0), max(h * IN_H, 2.0)
            gx = min(GRID_W - 1, max(0, int(cxp // CELL)))
            gy = min(GRID_H - 1, max(0, int(cyp // CELL)))
            if obj[b, gy, gx] and area[b, gy, gx] >= wp * hp:
                continue
            obj[b, gy, gx] = 1.0
            area[b, gy, gx] = wp * hp
            box[b, :, gy, gx] = (
                cxp / CELL - gx,
                cyp / CELL - gy,
                math.log(wp / ANCHOR_W),
                math.log(hp / ANCHOR_H),
            )
    return torch.from_numpy(obj), torch.from_numpy(box)


def _giou_xywh(p_cx, p_cy, p_w, p_h, t_cx, t_cy, t_w, t_h) -> torch.Tensor:
    px1, py1, px2, py2 = p_cx - p_w * 0.5, p_cy - p_h * 0.5, p_cx + p_w * 0.5, p_cy + p_h * 0.5
    tx1, ty1, tx2, ty2 = t_cx - t_w * 0.5, t_cy - t_h * 0.5, t_cx + t_w * 0.5, t_cy + t_h * 0.5
    ix1, iy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ix2, iy2 = torch.minimum(px2, tx2), torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (p_w * p_h).clamp(min=1e-6)
    area_t = (t_w * t_h).clamp(min=1e-6)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union
    cx1, cy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    cx2, cy2 = torch.maximum(px2, tx2), torch.maximum(py2, ty2)
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-6)
    return iou - (c_area - union) / c_area


def plate_loss(pred: torch.Tensor, obj_t: torch.Tensor, box_t: torch.Tensor) -> torch.Tensor:
    """Focal-weighted BCE objectness + SmoothL1 + GIoU box loss."""
    B = pred.shape[0]
    logits_obj = pred[:, 0]
    p_obj = torch.sigmoid(logits_obj)
    pt = torch.where(obj_t > 0.5, p_obj, 1.0 - p_obj)
    focal_w = ((1.0 - pt) ** 1.5) * (1.0 + 7.0 * obj_t)
    bce = F.binary_cross_entropy_with_logits(logits_obj, obj_t, reduction="none") * focal_w
    loss_obj = bce.sum() / B

    pos = obj_t > 0.5
    if not bool(pos.any()):
        return loss_obj

    sx = torch.sigmoid(pred[:, 1])[pos]
    sy = torch.sigmoid(pred[:, 2])[pos]
    tw = pred[:, 3][pos].clamp(-3.0, 3.0)
    th = pred[:, 4][pos].clamp(-3.0, 3.0)
    t = box_t.permute(0, 2, 3, 1)[pos]                   # [P,4]

    l_reg = (
        F.smooth_l1_loss(sx, t[:, 0], beta=0.1, reduction="sum")
        + F.smooth_l1_loss(sy, t[:, 1], beta=0.1, reduction="sum")
        + F.smooth_l1_loss(tw, t[:, 2], beta=0.1, reduction="sum")
        + F.smooth_l1_loss(th, t[:, 3], beta=0.1, reduction="sum")
    ) / B

    # GIoU trong không gian điểm ảnh tương đối ô lưới
    p_cx, p_cy = sx * CELL, sy * CELL
    p_w, p_h = ANCHOR_W * torch.exp(tw), ANCHOR_H * torch.exp(th)
    t_cx, t_cy = t[:, 0] * CELL, t[:, 1] * CELL
    t_w, t_h = ANCHOR_W * torch.exp(t[:, 2]), ANCHOR_H * torch.exp(t[:, 3])
    giou = _giou_xywh(p_cx, p_cy, p_w, p_h, t_cx, t_cy, t_w, t_h)
    l_giou = (1.0 - giou).sum() / B
    return loss_obj + 2.5 * l_reg + 2.5 * l_giou


# ----------------------------------------------------------- CTC helpers ----
def ctc_targets(texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chuỗi nhãn -> (targets 1D nối liền, target_lens [B]) theo chỉ số 0..30 trong ALPHABET."""
    flat: List[int] = []
    lens: List[int] = []
    for t in texts:
        ids = [CLASS_OF[c] for c in t]
        flat.extend(ids)
        lens.append(len(ids))
    return torch.tensor(flat, dtype=torch.long), torch.tensor(lens, dtype=torch.long)


def ctc_loss(logits: torch.Tensor, targets: torch.Tensor,
             target_lens: torch.Tensor) -> torch.Tensor:
    """logits: [T, B, 32] -> CTCLoss với blank=31."""
    T, B, _ = logits.shape
    log_probs = F.log_softmax(logits, dim=-1)
    input_lens = torch.full((B,), T, dtype=torch.long, device=logits.device)
    return F.ctc_loss(log_probs, targets, input_lens, target_lens,
                      blank=CTC_BLANK, zero_infinity=True)


@torch.no_grad()
def ctc_decode(logits: torch.Tensor) -> List[str]:
    """Greedy CTC decode ([T, B, 32] -> List[str]) — khớp 1-1 với firmware AE350."""
    preds = logits.detach().argmax(dim=-1).cpu().numpy()   # [T, B]
    out: List[str] = []
    for b in range(preds.shape[1]):
        prev = -1
        chars: List[str] = []
        for idx in preds[:, b].tolist():
            if idx != prev and idx != CTC_BLANK and 0 <= idx < len(ALPHABET):
                chars.append(ALPHABET[idx])
            prev = idx
        out.append("".join(chars))
    return out


def char_edit_distance(a: str, b: str) -> int:
    """Khoảng cách Levenshtein giữa chuỗi dự đoán và nhãn thật."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


# ------------------------------------------------------------- giải mã ----
def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


@torch.no_grad()
def decode_plate(pred: torch.Tensor, thr: float = 0.5, nms_iou: float = 0.45):
    """pred [B,5,8,10] -> mỗi ảnh: [(cx,cy,w,h,score)] toạ độ điểm ảnh 160×128, đã NMS."""
    p = pred.detach().float().cpu()
    obj = torch.sigmoid(p[:, 0])
    out = []
    for b in range(p.shape[0]):
        dets = []
        for gy, gx in torch.nonzero(obj[b] >= thr).tolist():
            cx = (gx + float(torch.sigmoid(p[b, 1, gy, gx]))) * CELL
            cy = (gy + float(torch.sigmoid(p[b, 2, gy, gx]))) * CELL
            w = ANCHOR_W * math.exp(max(-3.0, min(3.0, float(p[b, 3, gy, gx]))))
            h = ANCHOR_H * math.exp(max(-3.0, min(3.0, float(p[b, 4, gy, gx]))))
            dets.append((cx, cy, w, h, float(obj[b, gy, gx])))
        dets.sort(key=lambda d: -d[4])
        keep: list = []
        for d in dets:
            if all(_iou(d[:4], k[:4]) < nms_iou for k in keep):
                keep.append(d)
        out.append(keep)
    return out


def match_dets(dets, gts_px, iou_thr: float = 0.5):
    """Ghép tham lam theo điểm. Trả (tp, fp, fn, tổng IoU các cặp khớp, top1_hit)."""
    used, tp, ious = set(), 0, []
    for d in dets:
        best, bj = 0.0, -1
        for j, g in enumerate(gts_px):
            if j in used:
                continue
            i = _iou(d[:4], g)
            if i > best:
                best, bj = i, j
        if best >= iou_thr:
            used.add(bj)
            tp += 1
            ious.append(best)
    top1 = bool(dets) and any(_iou(dets[0][:4], g) >= iou_thr for g in gts_px)
    return tp, len(dets) - tp, len(gts_px) - tp, ious, top1


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)
