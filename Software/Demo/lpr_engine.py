#!/usr/bin/env python3
"""lpr_engine.py — Shared INT8 (FPGA Bit-Exact) & FP32 (PyTorch) LPR Inference Engine.

Loads:
  - INT8 FPGA Bit-Exact: Data/Models/lpr_weights.bin (LPRW v1.0, identical to FPGA Flash @ 0x700000)
  - FP32 Reference     : Data/Models/platenet_t.pt + Data/Models/plateocr_ctc.pt (fuse_bn)

Used by both:
  1. Software/Demo/demo_image.py  (Image Upload & Processing Demo Studio)
  2. Software/Demo/demo_camera.py (MacBook Live Camera Demo App)
"""
from __future__ import annotations

import math
import re
import struct
import sys
import time
import zlib
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "Software" / "Dataset"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))

import export_int8 as E  # noqa: E402
import models as M  # noqa: E402
from common import ALPHABET, CTC_BLANK, OCR_H, OCR_W  # noqa: E402

DEFAULT_MODELS_DIR = PROJECT_ROOT / "Data" / "Models"
DEFAULT_LPRW = DEFAULT_MODELS_DIR / "lpr_weights.bin"
DEFAULT_DET_PT = DEFAULT_MODELS_DIR / "platenet_t.pt"
DEFAULT_OCR_PT = DEFAULT_MODELS_DIR / "plateocr_ctc.pt"


@dataclass
class PlateDetection:
    box_xyxy: Tuple[int, int, int, int]
    det_score: float
    raw_text: str
    formatted_text: str
    ocr_conf: float
    crop_bgr: np.ndarray
    ocr_input_u8: np.ndarray


@dataclass
class InferenceResult:
    backend: str
    det_ms: float
    ocr_ms: float
    total_ms: float
    image_w: int
    image_h: int
    conf_thr: float
    nms_iou: float
    direct_ocr: bool = False
    detections: List[PlateDetection] = field(default_factory=list)


def format_vn_plate(raw: str) -> str:
    """Format raw alphanumeric Vietnamese plate string cleanly for display.

    Examples:
      59A85353  -> 59A-853.53
      29A1235   -> 29A-1235
      51F12345  -> 51F-123.45
      43D112345 -> 43D1-123.45
      29MD11234 -> 29MD1-1234
    """
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if not s:
        return ""
    # Standard car / motorbike: 2 digits + 1-2 letters (+ optional 1 digit series) + 4-5 digits
    m = re.match(r"^(\d{2}[A-Z]{1,2}\d?)(\d{5})$", s)
    if m and len(m.group(1)) in (3, 4, 5):
        head, tail = m.group(1), m.group(2)
        return f"{head}-{tail[:3]}.{tail[3:]}"
    m = re.match(r"^(\d{2}[A-Z]{1,2}\d?)(\d{4})$", s)
    if m and len(m.group(1)) in (3, 4, 5):
        return f"{m.group(1)}-{m.group(2)}"
    return s


def load_lprw(lprw_path: Path = DEFAULT_LPRW) -> Tuple[List[E.QLayer], List[E.QLayer], float]:
    """Unpack Data/Models/lpr_weights.bin (LPRW v1.0) into bit-exact QLayer lists."""
    raw = lprw_path.read_bytes()
    magic, ver, n_mod, n_lay, desc_off, data_off, total_b, crc, det_thr = struct.unpack_from(
        "<4sHHIIIIIf", raw, 0
    )
    if (magic != b"LPRW" or ver != 0x100 or n_mod not in (1, 2) or desc_off != 64
            or data_off != desc_off + 32 * n_lay or not data_off < total_b == len(raw)):
        raise ValueError(f"Invalid LPRW v1 layout: {lprw_path}")
    calc_crc = zlib.crc32(raw[32:total_b]) & 0xFFFFFFFF
    if calc_crc != crc:
        raise ValueError(f"LPRW CRC32 mismatch: file=0x{crc:08x}, calc=0x{calc_crc:08x}")

    # Parse ModelTable (2 entries x 16 bytes right after 32-byte header)
    m_det = struct.unpack_from("<HHHHHHf", raw, 32)
    m_ocr = struct.unpack_from("<HHHHHHf", raw, 48)
    if n_mod == 2 and (m_det[:4] != (0, 6, 160, 128) or m_ocr[:4] != (6, 7, 160, 48)):
        raise ValueError(f"Unexpected detector/OCR layout in {lprw_path}")
    det_first, det_n = m_det[0], m_det[1]
    ocr_first, ocr_n = m_ocr[0], m_ocr[1]

    desc_words = struct.unpack_from(f"<{n_lay * 8}I", raw, desc_off)
    bsram = raw[data_off:total_b]

    all_layers: List[E.QLayer] = []
    s_x_cur = 1.0 / 128.0
    for idx in range(n_lay):
        if idx == det_first or idx == ocr_first:
            s_x_cur = 1.0 / 128.0
        w0, w1, w2, w3, w4, w5, w6, _w7 = desc_words[idx * 8 : (idx + 1) * 8]
        in_bank = w0 & 0xFFFF
        out_bank = (w0 >> 16) & 0xFFFF
        flags = w1 & 0xFF
        w_word_off = (w1 >> 8) & 0xFFFFFF
        h_in = w2 & 0xFFF
        w_in = (w2 >> 12) & 0xFFF
        c_in = w3 & 0x3FF
        c_out = (w3 >> 10) & 0x3FF
        q_word_off = w4
        (s_y,) = struct.unpack("<f", struct.pack("<I", w5))
        h_out = w6 & 0xFFF
        w_out = (w6 >> 12) & 0xFFF

        relu = bool(flags & E.FLAG_RELU)
        pool2 = bool(flags & E.FLAG_POOL2)
        pad_same = bool(flags & E.FLAG_PAD_SAME)
        signed_out = bool(flags & E.FLAG_SIGNED_OUT)

        n_tiles = (c_out + E.PE_OUT - 1) // E.PE_OUT
        w_byte_off = w_word_off * 4
        w_q = np.zeros((c_out, c_in, 3, 3), dtype=np.int8)
        pos = w_byte_off
        for g in range(n_tiles):
            for ic in range(c_in):
                blk = np.frombuffer(bsram, dtype=np.int8, count=E.PE_OUT * 9, offset=pos).reshape(
                    E.PE_OUT, 3, 3
                )
                pos += E.PE_OUT * 9
                valid = min(E.PE_OUT, c_out - g * E.PE_OUT)
                w_q[g * E.PE_OUT : g * E.PE_OUT + valid, ic] = blk[:valid]

        q_byte_off = q_word_off * 4
        b_q = np.zeros(c_out, dtype=np.int32)
        mult = np.zeros(c_out, dtype=np.uint16)
        shift = np.zeros(c_out, dtype=np.uint8)
        for oc in range(c_out):
            bq, sm = struct.unpack_from("<iI", bsram, q_byte_off + oc * 8)
            b_q[oc] = bq
            mult[oc] = sm & 0xFFFF
            shift[oc] = (sm >> 16) & 0xFF

        prefix = "det" if idx < ocr_first else "ocr"
        local_i = idx - (det_first if idx < ocr_first else ocr_first)
        all_layers.append(
            E.QLayer(
                name=f"{prefix}_L{local_i}",
                h_in=h_in,
                w_in=w_in,
                c_in=c_in,
                c_out=c_out,
                h_out=h_out,
                w_out=w_out,
                relu=relu,
                pool2=pool2,
                pad_same=pad_same,
                signed_out=signed_out,
                s_x=s_x_cur,
                s_y=s_y,
                w_q=w_q,
                b_q=b_q,
                mult=mult,
                shift=shift,
                in_bank=in_bank,
                out_bank=out_bank,
                w_word_off=w_word_off,
                q_word_off=q_word_off,
            )
        )
        s_x_cur = s_y

    det_layers = all_layers[det_first : det_first + det_n]
    ocr_layers = all_layers[ocr_first : ocr_first + ocr_n]
    return det_layers, ocr_layers, float(det_thr)


def _ctc_decode_with_conf(logits_60x32: np.ndarray) -> Tuple[str, float]:
    """Greedy CTC decode on [60, 32] float logits, returning (raw_text, mean_char_prob)."""
    shifted = logits_60x32 - logits_60x32.max(axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    probs = exp_v / np.maximum(exp_v.sum(axis=-1, keepdims=True), 1e-12)
    ids = logits_60x32.argmax(axis=-1)

    prev = -1
    chars: List[str] = []
    confs: List[float] = []
    for t, idx in enumerate(ids.tolist()):
        if idx != prev and idx != CTC_BLANK and 0 <= idx < len(ALPHABET):
            chars.append(ALPHABET[idx])
            confs.append(float(probs[t, idx]))
        prev = idx
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return "".join(chars), mean_conf


class LPREngine:
    """Unified LPR inference engine supporting both INT8 (FPGA bit-exact) and FP32 (PyTorch)."""

    def __init__(
        self,
        lprw_path: Path = DEFAULT_LPRW,
        det_pt: Path = DEFAULT_DET_PT,
        ocr_pt: Path = DEFAULT_OCR_PT,
        device: str = "cpu",
        *,
        int8_only: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.has_int8 = False
        self.has_fp32 = False
        self.det_thr = 0.55

        # 1. Load INT8 FPGA bit-exact weights (LPRW v1.0)
        if lprw_path.exists():
            self.det_q, self.ocr_q, self.det_thr = load_lprw(lprw_path)
            self.has_int8 = True
            self.lprw_bytes = lprw_path.stat().st_size
        else:
            self.det_q, self.ocr_q = [], []
            self.lprw_bytes = 0

        # 2. Load FP32 PyTorch models (fused Conv+BN)
        if not int8_only and det_pt.exists() and ocr_pt.exists():
            ck_det = torch.load(det_pt, map_location="cpu", weights_only=False)
            det_m = M.PlateNetT(drop=0.0)
            det_m.load_state_dict(ck_det["state_dict"])
            self.det_fp32 = det_m.fuse_bn().to(self.device).eval()
            if "conf_thr" in ck_det and not self.has_int8:
                self.det_thr = float(ck_det["conf_thr"])

            ck_ocr = torch.load(ocr_pt, map_location="cpu", weights_only=False)
            ocr_m = M.PlateOCR_CTC(drop=0.0)
            ocr_m.load_state_dict(ck_ocr["state_dict"])
            self.ocr_fp32 = ocr_m.fuse_bn().to(self.device).eval()
            self.has_fp32 = True
        else:
            self.det_fp32 = None
            self.ocr_fp32 = None

        if not self.has_int8 and not self.has_fp32:
            raise FileNotFoundError(
                f"No LPR models found in {lprw_path.parent} (need lpr_weights.bin or *.pt)"
            )

    def _run_det(self, gray_160x128: np.ndarray, backend: str) -> np.ndarray:
        """Returns [1, 5, 8, 10] float32 logits."""
        if backend == "int8":
            if not self.has_int8:
                raise RuntimeError("INT8 model (lpr_weights.bin) not loaded.")
            _, logits_f = E.golden_run_model(gray_160x128, self.det_q)
            return logits_f[None, ...]
        if not self.has_fp32 or self.det_fp32 is None:
            raise RuntimeError("FP32 model (platenet_t.pt) not loaded.")
        with torch.no_grad():
            x = M.plate_preprocess(torch.from_numpy(gray_160x128).unsqueeze(0)).to(self.device)
            y = self.det_fp32(x).cpu().numpy()
        return y

    def _run_ocr(self, gray_160x48: np.ndarray, backend: str) -> np.ndarray:
        """Returns [60, 32] float32 CTC logits."""
        if backend == "int8":
            if not self.has_int8:
                raise RuntimeError("INT8 model (lpr_weights.bin) not loaded.")
            _, y_raw = E.golden_run_model(gray_160x48, self.ocr_q)  # [64, 2, 30]
        else:
            if not self.has_fp32 or self.ocr_fp32 is None:
                raise RuntimeError("FP32 model (plateocr_ctc.pt) not loaded.")
            with torch.no_grad():
                x = M.ocr_preprocess(torch.from_numpy(gray_160x48).unsqueeze(0), aug=False).to(
                    self.device
                )
                y_raw = self.ocr_fp32(x)[0].cpu().numpy()  # [64, 2, 30]
        top = y_raw[:32, 0, :].T  # [30, 32]
        bot = y_raw[32:, 1, :].T  # [30, 32]
        return np.concatenate([top, bot], axis=0)  # [60, 32]

    def run_image(
        self,
        bgr: np.ndarray,
        backend: str = "int8",
        conf_thr: Optional[float] = None,
        nms_iou: float = 0.45,
        max_dets: int = 4,
        direct_ocr: bool = False,
        expand_pct: float = 0.05,
    ) -> InferenceResult:
        """Run full LPR pipeline (or Direct OCR) on a BGR image."""
        if bgr is None or bgr.size == 0:
            raise ValueError("Empty input image")
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        h_img, w_img = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        thr = self.det_thr if conf_thr is None else float(conf_thr)

        t_start = time.perf_counter()
        detections: List[PlateDetection] = []

        if direct_ocr:
            det_ms = 0.0
            t_o0 = time.perf_counter()
            ocr_in = cv2.resize(gray, (OCR_W, OCR_H), interpolation=cv2.INTER_AREA)
            logits = self._run_ocr(ocr_in, backend)
            raw_txt, ocr_conf = _ctc_decode_with_conf(logits)
            ocr_ms = (time.perf_counter() - t_o0) * 1000.0
            detections.append(
                PlateDetection(
                    box_xyxy=(0, 0, w_img - 1, h_img - 1),
                    det_score=1.0,
                    raw_text=raw_txt,
                    formatted_text=format_vn_plate(raw_txt),
                    ocr_conf=ocr_conf,
                    crop_bgr=bgr.copy(),
                    ocr_input_u8=ocr_in,
                )
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return InferenceResult(
                backend=backend,
                det_ms=det_ms,
                ocr_ms=ocr_ms,
                total_ms=total_ms,
                image_w=w_img,
                image_h=h_img,
                conf_thr=thr,
                nms_iou=nms_iou,
                direct_ocr=True,
                detections=detections,
            )

        # Stage 1: PlateNet-T+ Detection (160x128 grayscale)
        t_d0 = time.perf_counter()
        det_in = cv2.resize(gray, (M.IN_W, M.IN_H), interpolation=cv2.INTER_AREA)
        det_logits = self._run_det(det_in, backend)
        raw_dets = M.decode_plate(torch.from_numpy(det_logits), thr=thr, nms_iou=nms_iou)[0]
        raw_dets = raw_dets[:max_dets]
        det_ms = (time.perf_counter() - t_d0) * 1000.0

        # Stage 2: Crop + 5% safety expansion + PlateOCR_CTC (160x48 grayscale)
        t_o0 = time.perf_counter()
        sx = w_img / float(M.IN_W)
        sy = h_img / float(M.IN_H)
        for cx, cy, bw, bh, score in raw_dets:
            x0 = (cx - bw * 0.5) * sx
            y0 = (cy - bh * 0.5) * sy
            x1 = (cx + bw * 0.5) * sx
            y1 = (cy + bh * 0.5) * sy
            px = (x1 - x0) * expand_pct
            py = (y1 - y0) * expand_pct
            ix0 = max(0, min(w_img - 2, int(round(x0 - px))))
            iy0 = max(0, min(h_img - 2, int(round(y0 - py))))
            ix1 = max(ix0 + 2, min(w_img, int(round(x1 + px))))
            iy1 = max(iy0 + 2, min(h_img, int(round(y1 + py))))

            crop_gray = gray[iy0:iy1, ix0:ix1]
            crop_bgr = bgr[iy0:iy1, ix0:ix1].copy()
            interp = cv2.INTER_AREA if (crop_gray.shape[1] >= OCR_W) else cv2.INTER_LINEAR
            ocr_in = cv2.resize(crop_gray, (OCR_W, OCR_H), interpolation=interp)
            logits = self._run_ocr(ocr_in, backend)
            raw_txt, ocr_conf = _ctc_decode_with_conf(logits)
            detections.append(
                PlateDetection(
                    box_xyxy=(ix0, iy0, ix1, iy1),
                    det_score=float(score),
                    raw_text=raw_txt,
                    formatted_text=format_vn_plate(raw_txt),
                    ocr_conf=ocr_conf,
                    crop_bgr=crop_bgr,
                    ocr_input_u8=ocr_in,
                )
            )
        ocr_ms = (time.perf_counter() - t_o0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return InferenceResult(
            backend=backend,
            det_ms=det_ms,
            ocr_ms=ocr_ms,
            total_ms=total_ms,
            image_w=w_img,
            image_h=h_img,
            conf_thr=thr,
            nms_iou=nms_iou,
            direct_ocr=False,
            detections=detections,
        )


class PlateStabilizer:
    """Rolling-window majority vote stabilizer for flicker-free live webcam reading."""

    def __init__(self, window: int = 7, min_votes: int = 2) -> None:
        self.window = window
        self.min_votes = min_votes
        self.recent: deque[str] = deque(maxlen=window)
        self.history: deque[Tuple[str, str, float]] = deque(maxlen=6)  # (time_str, fmt_text, conf)
        self._last_logged: str = ""
        self._last_logged_t: float = 0.0

    def reset(self) -> None:
        self.recent.clear()

    def update(self, detections: Sequence[PlateDetection]) -> Optional[Tuple[str, float]]:
        valid = [d for d in detections if len(d.raw_text) >= 5]
        if not valid:
            if len(self.recent) > 0:
                self.recent.append("")
            return None
        top = valid[0]
        self.recent.append(top.raw_text)
        counts = Counter(t for t in self.recent if t)
        if not counts:
            return None
        best_raw, votes = counts.most_common(1)[0]
        if votes >= self.min_votes:
            fmt = format_vn_plate(best_raw)
            now = time.time()
            if best_raw != self._last_logged or (now - self._last_logged_t) > 5.0:
                self.history.appendleft((time.strftime("%H:%M:%S"), fmt, top.ocr_conf))
                self._last_logged = best_raw
                self._last_logged_t = now
            return fmt, top.ocr_conf
        return format_vn_plate(top.raw_text), top.ocr_conf


def _draw_corner_box(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    clen = max(8, min(22, (x1 - x0) // 5, (y1 - y0) // 4))
    ct = thickness + 2
    # Bright corner ticks
    accent = (min(255, color[0] + 60), min(255, color[1] + 40), min(255, color[2] + 60))
    for (cx, cy, dx, dy) in [
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ]:
        cv2.line(img, (cx, cy), (cx + dx * clen, cy), accent, ct, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * clen), accent, ct, cv2.LINE_AA)


def draw_detections(
    bgr: np.ndarray,
    res: InferenceResult,
    show_hud: bool = True,
    hud_extra: str = "",
    stabilized_text: Optional[str] = None,
) -> np.ndarray:
    """Draw crisp bounding boxes, formatted plate banners, and translucent HUD."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    scale = max(0.55, min(1.05, w / 960.0))
    thick = max(2, int(round(2 * scale)))

    for idx, det in enumerate(res.detections):
        x0, y0, x1, y1 = det.box_xyxy
        color = (72, 232, 118) if idx == 0 else (255, 196, 56)  # emerald green / amber
        if not res.direct_ocr:
            _draw_corner_box(vis, x0, y0, x1, y1, color, thickness=thick)

        disp_txt = stabilized_text if (idx == 0 and stabilized_text) else (det.formatted_text or det.raw_text or "?")
        label = f"{disp_txt}  {det.det_score * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = 0.72 * scale
        f_thick = max(2, int(round(2 * scale)))
        (tw, th), baseline = cv2.getTextSize(label, font, f_scale, f_thick)
        pad_x, pad_y = int(10 * scale), int(7 * scale)

        bx0 = max(4, min(w - tw - 2 * pad_x - 4, x0))
        by1 = y0 - 6
        by0 = by1 - th - 2 * pad_y
        if by0 < 44:
            by0 = min(h - th - 2 * pad_y - 4, y1 + 6)
            by1 = by0 + th + 2 * pad_y
        bx1 = min(w - 4, bx0 + tw + 2 * pad_x)

        # Translucent dark pill background + colored border
        roi = vis[by0:by1, bx0:bx1]
        if roi.size > 0:
            overlay = np.full_like(roi, (18, 24, 22))
            cv2.addWeighted(overlay, 0.84, roi, 0.16, 0, roi)
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), color, 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            label,
            (bx0 + pad_x, by1 - pad_y),
            font,
            f_scale,
            (245, 255, 248),
            f_thick,
            cv2.LINE_AA,
        )

    if show_hud:
        bar_h = int(38 * max(0.85, scale))
        bar = vis[0:bar_h, 0:w]
        if bar.size > 0:
            dark = np.full_like(bar, (15, 20, 26))
            cv2.addWeighted(dark, 0.80, bar, 0.20, 0, bar)
        tag = "INT8 FPGA Bit-Exact" if res.backend == "int8" else "FP32 PyTorch"
        hud_line = (
            f"LPR AE350 Demo  |  {tag}  |  Det {res.det_ms:.1f}ms  OCR {res.ocr_ms:.1f}ms  "
            f"({len(res.detections)} plate)"
        )
        if hud_extra:
            hud_line += f"  |  {hud_extra}"
        cv2.putText(
            vis,
            hud_line,
            (14, int(bar_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * max(0.85, scale),
            (130, 245, 175),
            1,
            cv2.LINE_AA,
        )
    return vis
