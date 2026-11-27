"""PlateNet-T và PlateOCR_CTC (PyTorch) — khớp bộ tăng tốc CNN 16×9 PE trên FPGA.

PlateNet-T    vào 160×128×1 xám -> 4 khối [conv3×3 + ReLU + maxpool2] (8,16,32,32) -> head conv3×3
              -> lưới 10×8×5 (obj,x,y,w,h). 16.581 tham số.
              giải mã: obj=σ(t0)  cx=(gx+σ(t1))·16  cy=(gy+σ(t2))·16  w=32·exp(t3)  h=12·exp(t4)
              loss   : BCE(obj)·(1+7·obj) + 2·[(σ(t1,2)−offset)² + (t3,4 − log(w/32, h/12))²] trên ô dương
PlateOCR_CTC  vào 160×48×1 xám (chuẩn hoá [-1, 1] qua (x/127.5 - 1)) -> 2 khối [conv3×3 + BN + ReLU + maxpool2]
              (16, 32) -> 4 khối conv3×3 VALID + BN + ReLU (64) -> conv3×3 VALID 64→64
              -> [B, 64, 2, 30] -> tách 32 kênh hàng trên + 32 kênh hàng dưới -> [60, B, 32] (T=60 bước CTC).
              171.312 tham số (~171 KB int8 sau khi gộp BN vào Conv; fmap đỉnh 30,7 KB ≤ 41 KB ping-pong;
              chạy 100% trên RTL bộ tăng tốc CNN 16×9 PE Slide 8 mà không cần sửa RTL).
CharNet-T     giữ lại cho tương thích ngược (24×24 -> 31 lớp, 41.183 tham số).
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

IN_W, IN_H = 160, 128            # đầu vào PlateNet-T
GRID_W, GRID_H, CELL = 10, 8, 16
ANCHOR_W, ANCHOR_H = 32.0, 12.0


class PlateNetT(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [1, 8, 16, 32, 32]
        layers: List[nn.Module] = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(32, 5, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:     # [B,1,128,160] -> [B,5,8,10]
        return self.head(self.features(x))


class PlateOCR_CTC(nn.Module):
    """FCN-CTC 7 lớp (160×48 -> [64, 2, 30] -> tách hàng trên/dưới [60, B, 32]).

    Tương thích 100% RTL tăng tốc CNN 16×9 PE (Conv 3×3 SAME/VALID + ReLU + MaxPool 2×2, W≤160,
    BatchNorm2d gộp hết vào weights+bias Conv khi xuất int8 qua `fuse_bn()`).
    Đầu đọc split-channel (32 kênh đầu ở y=0 + 32 kênh sau ở y=1) giúp tách bạch hàng trên/dưới
    của biển 2 dòng và tránh bắn nhầm ở biển 1 dòng mà không thêm bất kỳ phần cứng nào.
    """

    def __init__(self, n_class: int = N_CTC_CLASS):
        super().__init__()
        self.n_class = n_class
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=0, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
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
        net_copy = copy.deepcopy(self.net).eval()
        mods = list(net_copy.children())
        fused: List[nn.Module] = []
        i = 0
        while i < len(mods):
            if (
                isinstance(mods[i], nn.Conv2d)
                and i + 1 < len(mods)
                and isinstance(mods[i + 1], nn.BatchNorm2d)
            ):
                fused.append(fuse_conv_bn_eval(mods[i], mods[i + 1]))
                i += 2
            else:
                fused.append(mods[i])
                i += 1
        return nn.Sequential(*fused).eval()


def ocr_preprocess(x_u8: torch.Tensor, aug: bool = False) -> torch.Tensor:
    """Chuyển ảnh xám [B,H,W] (hoặc [B,1,H,W]) 0..255 -> [-1, 1]; tuỳ chọn jitter quang học & dịch nhẹ."""
    xf = x_u8.float().div(127.5).sub(1.0)
    if xf.ndim == 3:
        xf = xf.unsqueeze(1)
    if aug and xf.shape[0] > 0:
        B, _, H, W = xf.shape
        gain = torch.empty((B, 1, 1, 1), device=xf.device, dtype=xf.dtype).uniform_(0.70, 1.30)
        bias = torch.empty((B, 1, 1, 1), device=xf.device, dtype=xf.dtype).uniform_(-0.30, 0.25)
        xf = (xf * gain + bias).clamp(-1.0, 1.0)
        px, py = 3, 2
        pad_x = F.pad(xf, (px, px, py, py), mode="replicate")
        sx = torch.randint(0, 2 * px + 1, (B, 1, 1, 1), device=xf.device)
        sy = torch.randint(0, 2 * py + 1, (B, 1, 1, 1), device=xf.device)
        yy = torch.arange(H, device=xf.device).view(1, 1, H, 1) + sy
        xx = torch.arange(W, device=xf.device).view(1, 1, 1, W) + sx
        b_idx = torch.arange(B, device=xf.device).view(B, 1, 1, 1)
        xf = pad_x[b_idx, 0, yy, xx]
    return xf


class CharNetT(nn.Module):
    def __init__(self, n_class: int = 31):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, n_class, 3, padding=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:     # [B,1,24,24] -> [B,31]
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
            cxp, cyp, wp, hp = cx * IN_W, cy * IN_H, max(w * IN_W, 1.0), max(h * IN_H, 1.0)
            gx, gy = min(GRID_W - 1, int(cxp // CELL)), min(GRID_H - 1, int(cyp // CELL))
            if obj[b, gy, gx] and area[b, gy, gx] >= wp * hp:       # 2 box chung ô: giữ box to
                continue
            obj[b, gy, gx] = 1.0
            area[b, gy, gx] = wp * hp
            box[b, :, gy, gx] = (cxp / CELL - gx, cyp / CELL - gy,
                                 math.log(wp / ANCHOR_W), math.log(hp / ANCHOR_H))
    return torch.from_numpy(obj), torch.from_numpy(box)


def plate_loss(pred: torch.Tensor, obj_t: torch.Tensor, box_t: torch.Tensor) -> torch.Tensor:
    B = pred.shape[0]
    bce = F.binary_cross_entropy_with_logits(pred[:, 0], obj_t, reduction="none") * (1 + 7 * obj_t)
    loss_obj = bce.sum() / B
    pos = obj_t > 0.5
    if not bool(pos.any()):
        return loss_obj
    sx, sy = torch.sigmoid(pred[:, 1])[pos], torch.sigmoid(pred[:, 2])[pos]
    tw, th = pred[:, 3][pos], pred[:, 4][pos]
    t = box_t.permute(0, 2, 3, 1)[pos]                   # [P,4]
    loss_box = ((sx - t[:, 0]) ** 2 + (sy - t[:, 1]) ** 2 +
                (tw - t[:, 2]) ** 2 + (th - t[:, 3]) ** 2).sum() / B
    return loss_obj + 2.0 * loss_box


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
    """Greedy CTC decode ([T, B, 32] -> List[str]) — khớp 1-1 với hàm @viper trên AE350."""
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
def decode_plate(pred: torch.Tensor, thr: float = 0.5, nms_iou: float = 0.5):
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
