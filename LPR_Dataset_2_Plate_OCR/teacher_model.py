"""Unconstrained Spatially-Anchored CRNN Teacher (CNN + 2-Layer BiGRU) for Knowledge Distillation.

ONLY used during offline training on strictly leak-free training splits to teach the
FPGA-compatible pure-CNN student (PlateOCRFPGANetV5 <= 250 KB, <= 41 KB fmap).
Never deployed to FPGA!

Key design:
  - Fast 5-stage CNN stem [24, 48, 80, 96, 112] -> [B, 112, 12, 40]
  - Vertical MaxPool(2,1) -> [B, 112, 6, 40] preserving top-3 & bottom-3 vertical sub-bands
  - Dual-branch local + 2-layer BiGRU(hidden=128) sequence head -> [B, 80, 32]
  - Local pre-RNN CTC auxiliary head anchors BiGRU spikes to exact character x-coordinates
    so the pure-CNN FPGA student can distill frame-level distributions without phase shift!
"""
from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from model import N_CTC_CLASS


class TeacherResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Identity()
            if c_in == c_out
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class TeacherCRNN(nn.Module):
    """Fast high-accuracy ResNet-CNN + 2-Layer BiGRU Teacher -> [B, 80, 32]."""

    def __init__(self, n_classes: int = N_CTC_CLASS, hidden: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 20, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),  # [B, 20, 24, 80]
            nn.Conv2d(20, 40, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),  # [B, 40, 12, 40]
            TeacherResBlock(40, 64),
            TeacherResBlock(64, 96),
            TeacherResBlock(96, 112),
        )
        self.vpool = nn.MaxPool2d((2, 1), stride=(2, 1))  # [B, 112, 6, 40]
        in_dim = 112 * 3
        self.proj_top = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
        )
        self.proj_bot = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
        )
        self.rnn = nn.GRU(
            hidden,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.head = nn.Linear(hidden * 2, n_classes)
        # Spatially-anchored local CTC head (keeps BiGRU aligned to x-coords for CNN distillation)
        self.local_head = nn.Linear(hidden, n_classes)
        self.aux_2line = nn.Linear(112, 1)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        feat = self.stem(x)         # [B, 112, 12, 40]
        f = self.vpool(feat)        # [B, 112, 6, 40]
        b, c, _, w = f.shape
        top = f[:, :, 0:3, :].permute(0, 3, 1, 2).reshape(b, w, c * 3)
        bot = f[:, :, 3:6, :].permute(0, 3, 1, 2).reshape(b, w, c * 3)
        seq = torch.cat([self.proj_top(top), self.proj_bot(bot)], dim=1)  # [B, 80, hidden]
        rnn_out, _ = self.rnn(seq)                                         # [B, 80, 2*hidden]
        logits = self.head(rnn_out)                                        # [B, 80, 32]
        if return_aux:
            local_logits = self.local_head(seq)
            aux_2line = self.aux_2line(feat.mean(dim=(2, 3))).squeeze(-1)
            return logits, local_logits, aux_2line
        return logits
