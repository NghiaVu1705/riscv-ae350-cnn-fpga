"""Lightweight CTC decoding, CTC Prefix Beam Search, and VN Plate syntax post-processing.

- ctc_greedy_decode (in model.py): ultra-fast raw greedy decode
- decode_vn_plate: fast greedy + peak-logit VN digit/letter disambiguation (<0.2 ms on AE350)
- ctc_prefix_beam_search: fast pruned prefix beam search (width=8) for both
  unconstrained 31-class decoding (vn_syntax=False) and VN plate re-ranking (vn_syntax=True)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from model import ALPHABET, CTC_BLANK

DIGIT_END = 10   # indices 0..9  -> '0'..'9'
LETTER_START = 10
LETTER_END = 31  # indices 10..30 -> 'A'..'Z' (21 valid letters)
NEG_INF = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_greedy_with_peaks(logits_1d: torch.Tensor, blank: int = CTC_BLANK) -> Tuple[List[int], List[int]]:
    """Decode one sample [T, 32] into (char_indices, peak_timesteps)."""
    preds = logits_1d.argmax(dim=-1).tolist()
    chars: List[int] = []
    peaks: List[int] = []
    prev = blank
    cur_best_t = -1
    cur_best_val = -1e9

    for t, idx in enumerate(preds):
        val = float(logits_1d[t, idx].item())
        if idx != blank:
            if idx == prev:
                if val > cur_best_val:
                    cur_best_val = val
                    cur_best_t = t
            else:
                if cur_best_t >= 0:
                    peaks[-1] = cur_best_t
                chars.append(idx)
                peaks.append(t)
                cur_best_t = t
                cur_best_val = val
        prev = idx
    if cur_best_t >= 0 and peaks:
        peaks[-1] = cur_best_t
    return chars, peaks


def decode_vn_plate(
    logits: torch.Tensor, blank: int = CTC_BLANK, allow_2letter: bool = False
) -> List[str]:
    """Fast constrained VN plate decode for a batch [B, T, 32]."""
    results: List[str] = []
    for b in range(logits.size(0)):
        sample_logits = logits[b]
        chars, peaks = ctc_greedy_with_peaks(sample_logits, blank=blank)
        n = len(chars)
        digit_count = sum(1 for c in chars if c < DIGIT_END)
        valid_8 = (n == 8 and digit_count >= 5)
        valid_7 = (n == 7 and chars[0] < DIGIT_END and chars[1] < DIGIT_END)
        if valid_8 or valid_7:
            for pos in (0, 1):
                if chars[pos] >= DIGIT_END:
                    t = peaks[pos]
                    chars[pos] = int(sample_logits[t, :DIGIT_END].argmax().item())
            if chars[2] < LETTER_START:
                t = peaks[2]
                chars[2] = LETTER_START + int(sample_logits[t, LETTER_START:LETTER_END].argmax().item())
            start_digit_pos = 4 if (allow_2letter and n == 8 and chars[3] >= LETTER_START) else 3
            for pos in range(start_digit_pos, n):
                if chars[pos] >= DIGIT_END:
                    t = peaks[pos]
                    chars[pos] = int(sample_logits[t, :DIGIT_END].argmax().item())
        results.append("".join(ALPHABET[i] for i in chars))
    return results


def _vn_plate_bonus(prefix: Tuple[int, ...]) -> float:
    """Mild log-probability structural bonus for valid Vietnamese plate patterns."""
    n = len(prefix)
    if n == 8:
        ok = (
            prefix[0] < DIGIT_END
            and prefix[1] < DIGIT_END
            and prefix[2] >= LETTER_START
            and all(c < DIGIT_END for c in prefix[3:])
        )
        if ok:
            return 0.85
    elif n == 7:
        ok = (
            prefix[0] < DIGIT_END
            and prefix[1] < DIGIT_END
            and prefix[2] >= LETTER_START
            and all(c < DIGIT_END for c in prefix[3:])
        )
        if ok:
            return 0.45
    return 0.0


def ctc_prefix_beam_search(
    logits: torch.Tensor,
    beam_width: int = 8,
    blank: int = CTC_BLANK,
    vn_syntax: bool = False,
    top_k_classes: int = 6,
    blank_prune_prob: float = 0.995,
) -> List[str]:
    """Pruned CTC prefix beam search for batch [B, T, 32].

    When vn_syntax=False: pure unconstrained CTC beam search (for val_synth31 / arbitrary strings).
    When vn_syntax=True : adds mild VN syntax bonus to re-rank beam hypotheses.
    """
    log_probs_batch = F.log_softmax(logits.float(), dim=-1).cpu()
    blank_log_thresh = math.log(blank_prune_prob)
    results: List[str] = []

    for b in range(log_probs_batch.size(0)):
        lp = log_probs_batch[b]  # [T, 32]
        # beams: dict prefix -> (log_p_blank, log_p_nonblank)
        beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

        for t in range(lp.size(0)):
            row = lp[t]
            p_b_step = float(row[blank].item())
            if p_b_step >= blank_log_thresh:
                # Virtually 100% blank -> only collapse non-blank into blank (no new chars)
                new_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
                for pref, (pb, pnb) in beams.items():
                    tot = _logaddexp(pb, pnb) + p_b_step
                    new_beams[pref] = (tot, NEG_INF)
                beams = new_beams
                continue

            top_vals, top_idxs = torch.topk(row, k=min(top_k_classes, row.numel()))
            top_pairs = list(zip(top_idxs.tolist(), top_vals.tolist()))
            if blank not in top_idxs.tolist():
                top_pairs.append((blank, p_b_step))

            next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
            for pref, (pb, pnb) in beams.items():
                p_tot = _logaddexp(pb, pnb)
                last_c = pref[-1] if pref else -1

                for c, p_c in top_pairs:
                    if c == blank:
                        nb_pb, nb_pnb = next_beams.get(pref, (NEG_INF, NEG_INF))
                        next_beams[pref] = (_logaddexp(nb_pb, p_tot + p_c), nb_pnb)
                    else:
                        if c == last_c:
                            # Staying on same char extends non-blank only
                            nb_pb, nb_pnb = next_beams.get(pref, (NEG_INF, NEG_INF))
                            next_beams[pref] = (nb_pb, _logaddexp(nb_pnb, pnb + p_c))
                            # Repeated char requires a separating blank
                            new_pref = pref + (c,)
                            np_pb, np_pnb = next_beams.get(new_pref, (NEG_INF, NEG_INF))
                            next_beams[new_pref] = (np_pb, _logaddexp(np_pnb, pb + p_c))
                        else:
                            new_pref = pref + (c,)
                            np_pb, np_pnb = next_beams.get(new_pref, (NEG_INF, NEG_INF))
                            next_beams[new_pref] = (np_pb, _logaddexp(np_pnb, p_tot + p_c))

            # Keep top beam_width prefixes
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _logaddexp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beams = dict(scored)

        best_pref = max(
            beams.items(),
            key=lambda kv: _logaddexp(kv[1][0], kv[1][1]) + (_vn_plate_bonus(kv[0]) if vn_syntax else 0.0),
        )[0]
        results.append("".join(ALPHABET[c] for c in best_pref))

    return results
