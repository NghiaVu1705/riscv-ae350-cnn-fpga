"""FPGA-friendly Pure-CNN Plate OCR Models (Tang Mega 138K + AE350).

V2 Architecture (PlateOCRFPGANetV2 — default):
  8 sequential pure Conv2d 3x3 SAME (padding=1) layers + BN + ReLU + 2x MaxPool2d(2,2):
    Input : [B, 1, 48, 160]  normalized to [-1.0, 1.0] (p2..p98 contrast stretch)
    Conv1 : 1  -> 16, 3x3 SAME + BN + ReLU + MaxPool(2,2) -> [B, 16, 24, 80] (30.0 KB)
    Conv2 : 16 -> 32, 3x3 SAME + BN + ReLU + MaxPool(2,2) -> [B, 32, 12, 40] (15.0 KB)
    Conv3 : 32 -> 64, 3x3 SAME + BN + ReLU                -> [B, 64, 12, 40] (30.0 KB)
    Conv4 : 64 -> 64, 3x3 SAME + BN + ReLU                -> [B, 64, 12, 40] (30.0 KB)
    Conv5 : 64 -> 80, 3x3 SAME + BN + ReLU                -> [B, 80, 12, 40] (37.5 KB <= 41 KB)
    Conv6 : 80 -> 80, 3x3 SAME + BN + ReLU                -> [B, 80, 12, 40] (37.5 KB <= 41 KB)
    Conv7 : 80 -> 64, 3x3 SAME + BN + ReLU                -> [B, 64, 12, 40] (30.0 KB)
    Conv8 : 64 -> 64, 3x3 SAME (bias=True)                -> [B, 64, 12, 40] (30.0 KB)
  Split-Channel Vertical-Pool Head (0 weights; pure int16 sum over 6 rows on AE350):
    row0 = y[:, 0:32, 0:6, :].mean(dim=2)   (top half 0..23px, 40 steps, zero edge loss)
    row1 = y[:, 32:64, 6:12, :].mean(dim=2) (bottom half 24..47px, 40 steps)
    logits = cat([row0, row1], dim=2).permute(0, 2, 1) -> [B, 80, 32] (T = 80 CTC steps)

  Training-only auxiliary head: aux_2line = Linear(64, 1) on GAP(conv7), stripped in fuse_model_bn().
  FPGA Budget (fused):
    - int8 weights = 246,672 B (240.9 KB), int32 bias = 1,856 B (1.8 KB) -> 242.7 KB <= 250 KB
    - Peak fmap    = 38,400 B (37.5 KB <= 41 KB)
    - All channels multiples of 16, only Conv3x3 SAME + ReLU + MaxPool2d(2,2)
"""
from __future__ import annotations

import copy
from typing import List, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"  # 31 classes
CTC_BLANK = len(ALPHABET)                      # 31
N_CTC_CLASS = CTC_BLANK + 1                    # 32


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, padding: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class PlateOCRFPGANet(nn.Module):
    """Legacy V1 7-layer VALID baseline (171K params, T=60)."""

    def __init__(self, n_classes: int = N_CTC_CLASS, dropout_p: float = 0.0) -> None:
        super().__init__()
        assert n_classes == 32
        self.conv1 = ConvBNReLU(1, 16, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = ConvBNReLU(16, 32, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = ConvBNReLU(32, 64, padding=0)
        self.conv4 = ConvBNReLU(64, 64, padding=0)
        self.conv5 = ConvBNReLU(64, 64, padding=0)
        self.conv6 = ConvBNReLU(64, 64, padding=0)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.conv7 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.drop(x)
        y = self.conv7(x)
        row0 = y[:, :32, 0, :]
        row1 = y[:, 32:, 1, :]
        return torch.cat([row0, row1], dim=2).permute(0, 2, 1)


class PlateOCRFPGANetV2(nn.Module):
    """V2 8-layer ALL-SAME FPGA CNN (242.7 KB int8+bias, 37.5 KB peak fmap, T=80)."""

    def __init__(self, n_classes: int = N_CTC_CLASS, use_aux: bool = True) -> None:
        super().__init__()
        assert n_classes == 32, "Expected 32 CTC classes for split-channel 64-ch head."
        self.conv1 = ConvBNReLU(1, 16, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = ConvBNReLU(16, 32, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = ConvBNReLU(32, 64, padding=1)
        self.conv4 = ConvBNReLU(64, 64, padding=1)
        self.conv5 = ConvBNReLU(64, 80, padding=1)
        self.conv6 = ConvBNReLU(80, 80, padding=1)
        self.conv7 = ConvBNReLU(80, 64, padding=1)
        self.conv8 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True)

        # Training-only auxiliary 1-line/2-line head (discarded in fuse_model_bn)
        self.aux_2line = nn.Linear(64, 1) if use_aux else None

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.pool1(self.conv1(x))   # [B, 16, 24, 80]
        x = self.pool2(self.conv2(x))   # [B, 32, 12, 40]
        x = self.conv3(x)               # [B, 64, 12, 40]
        x = self.conv4(x)               # [B, 64, 12, 40]
        x = self.conv5(x)               # [B, 80, 12, 40]
        x = self.conv6(x)               # [B, 80, 12, 40]
        feat = self.conv7(x)            # [B, 64, 12, 40]
        y = self.conv8(feat)            # [B, 64, 12, 40]

        # Split-channel vertical half-pool: top 6 rows -> ch[0:32], bottom 6 rows -> ch[32:64]
        row0 = y[:, :32, 0:6, :].mean(dim=2)   # [B, 32, 40]
        row1 = y[:, 32:, 6:12, :].mean(dim=2)  # [B, 32, 40]
        logits = torch.cat([row0, row1], dim=2).permute(0, 2, 1)  # [B, 80, 32]

        if return_aux and self.aux_2line is not None:
            aux_logit = self.aux_2line(feat.mean(dim=(2, 3))).squeeze(-1)  # [B]
            return logits, aux_logit
        return logits


class PlateOCRFPGANetV3(nn.Module):
    """V3 9-layer High-Res-Stem ALL-SAME FPGA CNN (236.0 KB int8+bias, 37.5 KB peak fmap, T=80).

    Key upgrades over V2:
      - Deeper high-res 24x80 stem: Conv1(1->16)+P1 -> Conv2a(16->16) -> Conv2b(16->48)+P2
        (preserves tiny 8-12px character strokes before 4x downsampling, 50% wider 48ch into 12x40)
      - Direct sharp vertical row read (y=3 top center, y=8 bottom center) instead of 6-row mean:
        eliminates top/bottom vertical blurring & background dilution, 0 additions on AE350.
      - Strictly <= 250 KB (236.0 KB w+b, 238.4 KB .bin), Peak fmap = 37.5 KB <= 41 KB.
    """

    def __init__(self, n_classes: int = N_CTC_CLASS, use_aux: bool = True) -> None:
        super().__init__()
        assert n_classes == 32, "Expected 32 CTC classes for split-channel 64-ch head."
        self.conv1 = ConvBNReLU(1, 16, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)               # [B, 16, 24, 80] (30.0 KB)
        self.conv2a = ConvBNReLU(16, 16, padding=1)   # [B, 16, 24, 80] (30.0 KB)
        self.conv2b = ConvBNReLU(16, 48, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)               # [B, 48, 12, 40] (22.5 KB)

        self.conv3 = ConvBNReLU(48, 64, padding=1)    # [B, 64, 12, 40] (30.0 KB)
        self.conv4 = ConvBNReLU(64, 64, padding=1)    # [B, 64, 12, 40] (30.0 KB)
        self.conv5 = ConvBNReLU(64, 80, padding=1)    # [B, 80, 12, 40] (37.5 KB <= 41 KB)
        self.conv6 = ConvBNReLU(80, 64, padding=1)    # [B, 64, 12, 40] (30.0 KB)
        self.conv7 = ConvBNReLU(64, 64, padding=1)    # [B, 64, 12, 40] (30.0 KB)
        self.conv8 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True)

        # Training-only auxiliary 1-line/2-line head (discarded in fuse_model_bn)
        self.aux_2line = nn.Linear(64, 1) if use_aux else None

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.pool1(self.conv1(x))
        x = self.conv2a(x)
        x = self.pool2(self.conv2b(x))
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        feat = self.conv7(x)
        y = self.conv8(feat)                          # [B, 64, 12, 40]

        # Direct symmetric vertical row read: y=3 (top center), y=8 (bottom center) -> zero blur
        row0 = y[:, :32, 3, :]                        # [B, 32, 40]
        row1 = y[:, 32:, 8, :]                        # [B, 32, 40]
        logits = torch.cat([row0, row1], dim=2).permute(0, 2, 1)  # [B, 80, 32]

        if return_aux and self.aux_2line is not None:
            aux_logit = self.aux_2line(feat.mean(dim=(2, 3))).squeeze(-1)
            return logits, aux_logit
        return logits


class RepConvBNReLU(nn.Module):
    """RepVGG training block: BN(Conv3x3) + BN(Conv1x1) + [BN(Identity)] -> ReLU.

    Algebraically folds into a SINGLE plain Conv2d(3x3, padding=1, bias=True) + ReLU
    for zero-overhead FPGA inference (0 extra weights, 0 extra FLOPs, 0 RTL changes).
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.branch1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.branch_id = nn.BatchNorm2d(out_ch) if in_ch == out_ch else None
        self.relu = nn.ReLU(inplace=True)
        self.fused_conv: nn.Conv2d | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.relu(self.fused_conv(x))
        out = self.branch3x3(x) + self.branch1x1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.relu(out)

    @staticmethod
    def _fuse_bn_tensor(conv: nn.Conv2d | None, bn: nn.BatchNorm2d, in_ch: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if conv is None:
            # Identity branch -> 3x3 Dirac kernel [in_ch, in_ch, 3, 3]
            kernel = torch.zeros((in_ch, in_ch, 3, 3), dtype=bn.weight.dtype, device=bn.weight.device)
            idx = torch.arange(in_ch, device=bn.weight.device)
            kernel[idx, idx, 1, 1] = 1.0
        else:
            kernel = conv.weight
            if kernel.shape[2] == 1:
                kernel = nn.functional.pad(kernel, [1, 1, 1, 1])
        std = (bn.running_var + bn.eps).sqrt()
        scale = bn.weight / std
        w_fused = kernel * scale.reshape(-1, 1, 1, 1)
        b_fused = bn.bias - bn.running_mean * scale
        return w_fused, b_fused

    def fold_to_conv3x3(self) -> None:
        w3, b3 = self._fuse_bn_tensor(self.branch3x3[0], self.branch3x3[1], self.in_ch)
        w1, b1 = self._fuse_bn_tensor(self.branch1x1[0], self.branch1x1[1], self.in_ch)
        w_tot = w3 + w1
        b_tot = b3 + b1
        if self.branch_id is not None:
            wid, bid = self._fuse_bn_tensor(None, self.branch_id, self.in_ch)
            w_tot = w_tot + wid
            b_tot = b_tot + bid
        conv = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, stride=1, padding=1, bias=True).to(w_tot.device)
        conv.weight.data.copy_(w_tot)
        conv.bias.data.copy_(b_tot)
        self.fused_conv = conv
        self.branch3x3 = None  # type: ignore[assignment]
        self.branch1x1 = None  # type: ignore[assignment]
        self.branch_id = None


class PlateOCRFPGANetV4(nn.Module):
    """V4 RepVGG 9-layer High-Res-Stem ALL-SAME FPGA CNN.

    Training: RepConv3x3 (3x3 + 1x1 + Identity skip highway) across all 8 hidden layers.
    Export  : Folds algebraically into 9 plain sequential Conv2d 3x3 SAME layers!
              Weights+bias = 236.0 KB <= 250 KB, Peak fmap = 37.5 KB <= 41 KB.
    Head    : 3-row center vertical mean y=2:5 (top line) & y=7:10 (bottom line) -> T=80 CTC.
              Zero bumper/border dilution + full tolerance for vertically shifted 1-line strips.
    """

    def __init__(self, n_classes: int = N_CTC_CLASS, use_aux: bool = True) -> None:
        super().__init__()
        assert n_classes == 32
        self.conv1 = RepConvBNReLU(1, 16)
        self.pool1 = nn.MaxPool2d(2, 2)               # [B, 16, 24, 80] (30.0 KB)
        self.conv2a = RepConvBNReLU(16, 16)           # [B, 16, 24, 80] (30.0 KB)
        self.conv2b = RepConvBNReLU(16, 48)
        self.pool2 = nn.MaxPool2d(2, 2)               # [B, 48, 12, 40] (22.5 KB)

        self.conv3 = RepConvBNReLU(48, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv4 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv5 = RepConvBNReLU(64, 80)            # [B, 80, 12, 40] (37.5 KB <= 41 KB)
        self.conv6 = RepConvBNReLU(80, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv7 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv8 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True)

        self.aux_2line = nn.Linear(64, 1) if use_aux else None

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.pool1(self.conv1(x))
        x = self.conv2a(x)
        x = self.pool2(self.conv2b(x))
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        feat = self.conv7(x)
        y = self.conv8(feat)                          # [B, 64, 12, 40]

        # 3-row center vertical pool: y=2..4 (top line center), y=7..9 (bottom line center)
        row0 = y[:, :32, 2:5, :].mean(dim=2)          # [B, 32, 40]
        row1 = y[:, 32:, 7:10, :].mean(dim=2)         # [B, 32, 40]
        logits = torch.cat([row0, row1], dim=2).permute(0, 2, 1)  # [B, 80, 32]

        if return_aux and self.aux_2line is not None:
            aux_logit = self.aux_2line(feat.mean(dim=(2, 3))).squeeze(-1)
            return logits, aux_logit
        return logits


class PlateOCRFPGANetV5(nn.Module):
    """V5 HiRes-12L RepVGG ALL-SAME FPGA CNN (243.0 KB int8+bias, 245.7 KB .bin, 30.0 KB peak fmap, T=80).

    Key upgrades over V4 (directly addressing forensic Q1/Q2, fine-stroke & diagonal 1L failures):
      - 4 high-res 24x80 layers (Conv1+P1 -> Conv2a -> Conv2b -> Conv2c -> Conv2d+P2, RF=15x15px
        BEFORE 4x downsampling!) to resolve fine-stroke loops/crossbars (6/8, H/N, R/H, 3/2, T/1)
        for only 6.9 KB total extra weights!
      - 7 deep stride-4 layers (Conv3..Conv9 -> 71x71px RF = 148% of plate height + 4.5-char context).
      - Zero-dead-zone vertical half-pool y=0:6 (top) & y=6:12 (bottom), pure int16 sum on AE350.
      - 9 RepVGG identity skip highways during training -> folds algebraically into 12 plain Conv3x3 SAME layers!
      - Training-only aux_2line + aux_chars (31-class multi-label) heads stripped cleanly in fuse_model_bn().
      - Strictly <= 250 KB (243.0 KB w+b, 245.7 KB .bin), Peak fmap = 30.0 KB <= 41 KB (11 KB headroom!).
    """

    def __init__(self, n_classes: int = N_CTC_CLASS, use_aux: bool = True) -> None:
        super().__init__()
        assert n_classes == 32
        self.conv1 = RepConvBNReLU(1, 16)
        self.pool1 = nn.MaxPool2d(2, 2)               # [B, 16, 24, 80] (30.0 KB)
        self.conv2a = RepConvBNReLU(16, 16)           # [B, 16, 24, 80] (30.0 KB)
        self.conv2b = RepConvBNReLU(16, 16)           # [B, 16, 24, 80] (30.0 KB)
        self.conv2c = RepConvBNReLU(16, 16)           # [B, 16, 24, 80] (30.0 KB)
        self.conv2d = RepConvBNReLU(16, 48)
        self.pool2 = nn.MaxPool2d(2, 2)               # [B, 48, 12, 40] (22.5 KB)

        self.conv3 = RepConvBNReLU(48, 48)            # [B, 48, 12, 40] (22.5 KB)
        self.conv4 = RepConvBNReLU(48, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv5 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv6 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv7 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv8 = RepConvBNReLU(64, 64)            # [B, 64, 12, 40] (30.0 KB)
        self.conv9 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True)

        self.aux_2line = nn.Linear(64, 1) if use_aux else None
        self.aux_chars = nn.Linear(64, 31) if use_aux else None

    def _backbone(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pool1(self.conv1(x))
        x = self.conv2c(self.conv2b(self.conv2a(x)))
        x = self.pool2(self.conv2d(x))
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        feat = self.conv8(x)
        y = self.conv9(feat)
        return feat, y

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat, y = self._backbone(x)
        row0 = y[:, :32, 0:6, :].mean(dim=2)          # [B, 32, 40]
        row1 = y[:, 32:, 6:12, :].mean(dim=2)         # [B, 32, 40]
        logits = torch.cat([row0, row1], dim=2).permute(0, 2, 1)  # [B, 80, 32]

        if return_aux and self.aux_2line is not None:
            gap = feat.mean(dim=(2, 3))
            aux_logit = self.aux_2line(gap).squeeze(-1)
            return logits, aux_logit
        return logits

    def forward_with_all_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, y = self._backbone(x)
        row0 = y[:, :32, 0:6, :].mean(dim=2)
        row1 = y[:, 32:, 6:12, :].mean(dim=2)
        logits = torch.cat([row0, row1], dim=2).permute(0, 2, 1)
        gap = feat.mean(dim=(2, 3))
        return logits, self.aux_2line(gap).squeeze(-1), self.aux_chars(gap)


def fuse_model_bn(model: nn.Module) -> nn.Module:
    """Fuse all Conv2d+BatchNorm2d (or RepVGG multi-branch) blocks and strip training aux heads."""
    fused = copy.deepcopy(model).eval()
    if isinstance(fused, PlateOCRFPGANetV5):
        for name in ("conv1", "conv2a", "conv2b", "conv2c", "conv2d", "conv3", "conv4", "conv5", "conv6", "conv7", "conv8"):
            block_rep: RepConvBNReLU = getattr(fused, name)
            if block_rep.fused_conv is None:
                block_rep.fold_to_conv3x3()
        fused.aux_2line = None
        fused.aux_chars = None
    elif isinstance(fused, PlateOCRFPGANetV4):
        for name in ("conv1", "conv2a", "conv2b", "conv3", "conv4", "conv5", "conv6", "conv7"):
            block_rep: RepConvBNReLU = getattr(fused, name)
            if block_rep.fused_conv is None:
                block_rep.fold_to_conv3x3()
        fused.aux_2line = None
    elif isinstance(fused, PlateOCRFPGANetV3):
        for name in ("conv1", "conv2a", "conv2b", "conv3", "conv4", "conv5", "conv6", "conv7"):
            block: ConvBNReLU = getattr(fused, name)
            block.conv = fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
        fused.aux_2line = None
    elif isinstance(fused, PlateOCRFPGANetV2):
        for name in ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7"):
            block = getattr(fused, name)
            block.conv = fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
        fused.aux_2line = None
    elif isinstance(fused, PlateOCRFPGANet):
        for name in ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6"):
            block = getattr(fused, name)
            block.conv = fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
        fused.drop = nn.Identity()
    return fused


def ctc_greedy_decode(logits: torch.Tensor, blank: int = CTC_BLANK) -> List[str]:
    """Greedy CTC decoding matching AE350 logic."""
    preds = logits.argmax(dim=-1).cpu().tolist()
    results: List[str] = []
    for seq in preds:
        chars: List[str] = []
        prev = blank
        for idx in seq:
            if idx != prev and idx != blank:
                chars.append(ALPHABET[idx])
            prev = idx
        results.append("".join(chars))
    return results


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = PlateOCRFPGANetV2(use_aux=True)
    x = torch.randn(2, 1, 48, 160)
    out, aux = m(x, return_aux=True)
    fused = fuse_model_bn(m)
    with torch.no_grad():
        m.eval()
        diff = (m(x) - fused(x)).abs().max().item()
    w_bytes = sum(mod.weight.numel() for mod in fused.modules() if isinstance(mod, nn.Conv2d))
    b_bytes = sum(mod.bias.numel() * 4 for mod in fused.modules() if isinstance(mod, nn.Conv2d) and mod.bias is not None)
    print(
        f"V2 Train params: {count_parameters(m):,} | Fused params: {count_parameters(fused):,} | "
        f"Output: {tuple(out.shape)} | Aux: {tuple(aux.shape)} | Fused diff: {diff:.2e}"
    )
    print(f"FPGA int8 weights: {w_bytes:,} B ({w_bytes/1024:.1f} KB) + int32 bias: {b_bytes:,} B ({b_bytes/1024:.1f} KB) = {(w_bytes+b_bytes)/1024:.1f} KB <= 250 KB")
