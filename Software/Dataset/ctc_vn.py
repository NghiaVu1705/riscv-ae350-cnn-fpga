"""Reference for lpr_ctc_decode_q4_vn with the board's 16-byte output buffer.

Input is the complete signed CHW CNN output. Compute its CRC before unpacking.
Keep this implementation in sync with lpr_core.c via test_board_capture.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common import ALPHABET, CTC_BLANK


@dataclass
class Peak:
    char: int
    time: int
    margin: int
    width: int = 1


def unpack(raw: np.ndarray) -> np.ndarray:
    if raw.shape != (64, 2, 30) or raw.dtype != np.int8:
        raise ValueError("Expected 64×2×30 signed INT8 logits")
    return np.concatenate((raw[:32, 0].T, raw[32:, 1].T)).astype(np.int16) * 16


def decode_vn(raw: np.ndarray) -> tuple[str, int]:
    q4 = unpack(raw)
    peaks: list[Peak] = []
    prev = -1
    for t, c in enumerate(q4.argmax(axis=1).tolist()):
        if c != CTC_BLANK:
            margin = int(q4[t, c]) - int(q4[t, CTC_BLANK])
            if prev == c and peaks:
                peaks[-1].width += 1
                if margin > peaks[-1].margin:
                    peaks[-1].margin, peaks[-1].time = margin, t
            elif len(peaks) < 20:
                peaks.append(Peak(c, t, margin))
        prev = c

    def fit(pattern, offset=0):
        score, chars = 0, []
        for pos, kind in enumerate(pattern):
            row = q4[peaks[offset + pos].time]
            lo, hi = (10, CTC_BLANK) if kind == "L" else (int(pos == 0), 10)
            c = lo + int(row[lo:hi].argmax())
            score += int(row[c])
            chars.append(ALPHABET[c])
        return score, "".join(chars)

    bottom = sum(p.time >= 30 for p in peaks)
    two_line = bottom >= 3 and len(peaks) - bottom >= 2
    if not two_line:
        while len(peaks) > 8:
            penalty, idx = min((p.margin + (p.width - 1) * 96 -
                                (64 if i in (0, len(peaks) - 1) else 0), i)
                               for i, p in enumerate(peaks))
            if penalty > 192:
                break
            del peaks[idx]
        if len(peaks) == 9:
            first, last = peaks[0], peaks[-1]
            if first.width == 1 and first.time <= 6 and peaks[2].char < 10 <= peaks[3].char:
                best = max(fit("DDLDDDDDD")[0], fit("DDLLDDDDD")[0])
                if fit("DDLDDDDD", 1)[0] + first.margin + 128 >= best:
                    del peaks[0]
            elif (last.width == 1 and last.time >= 53 and peaks[3].char < 10 <= peaks[2].char
                  and last.margin <= 480):
                peaks.pop()

    peaks = peaks[:15]
    n = len(peaks)
    margin = min(4095, sum(p.margin for p in peaks) // max(n, 1))
    text = "".join(ALPHABET[p.char] for p in peaks)
    if 7 <= n <= 9:
        score, best_text = fit("DDL" + "D" * (n - 3))
        if n >= 8:
            alt, alt_text = fit("DDLL" + "D" * (n - 4))
            if alt > score + (96 if n == 8 else 0):
                score, best_text = alt, alt_text
        if score + 384 >= sum(int(q4[p.time, p.char]) for p in peaks):
            text = best_text
    return text, margin
