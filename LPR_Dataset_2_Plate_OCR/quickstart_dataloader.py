#!/usr/bin/env python3
"""Script mau kiem tra va nap du lieu cho Bo Du Lieu 2 (Doc bien so - Plate OCR).

Chay trong thu muc da giai nen:
    python quickstart_dataloader.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent
ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"  # 31 lop (bo I, J, O, Q, W)
CLASS_OF = {c: i for i, c in enumerate(ALPHABET)}
CTC_BLANK = len(ALPHABET)                      # 31


def char_edit_distance(a: str, b: str) -> int:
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


def eval_predictions(preds: Sequence[str], targets: Sequence[str], is_2line: Optional[Sequence[int]] = None) -> Dict:
    def _metrics(pairs: List[Tuple[str, str]]) -> Dict[str, float]:
        if not pairs:
            return {"n": 0, "exact": 0.0, "char_acc": 0.0}
        ex = sum(int(p == g) for p, g in pairs) / len(pairs)
        ed = sum(char_edit_distance(p, g) for p, g in pairs)
        nc = sum(len(g) for _, g in pairs)
        return {"n": len(pairs), "exact": round(ex, 4), "char_acc": round(max(0.0, 1.0 - ed / max(1, nc)), 4)}

    out: Dict = _metrics(list(zip(preds, targets)))
    if is_2line is not None and len(is_2line) == len(targets):
        out["1line"] = _metrics([(p, g) for p, g, f in zip(preds, targets, is_2line) if int(f) == 0])
        out["2line"] = _metrics([(p, g) for p, g, f in zip(preds, targets, is_2line) if int(f) == 1])
    return out


def sample_mixed_batch(
    rng: np.random.Generator,
    X_real: np.ndarray,
    T_real: Sequence[str],
    X_synth: np.ndarray,
    T_synth: Sequence[str],
    batch_size: int = 128,
    synth_frac: float = 0.5,
) -> Tuple[np.ndarray, List[str]]:
    """Tron batch 50% anh that (da tang cuong + sach) voi 50% bien tong hop 31 lop."""
    n_s = int(round(batch_size * synth_frac))
    n_r = batch_size - n_s
    ir = rng.integers(0, len(X_real), size=n_r)
    is_ = rng.integers(0, len(X_synth), size=n_s)
    xb = np.concatenate([X_real[ir], X_synth[is_]], axis=0)
    tb = [str(T_real[i]) for i in ir] + [str(T_synth[i]) for i in is_]
    return xb, tb


def main() -> None:
    d_rdy = ROOT / "ready_160x48"
    z_aug = np.load(d_rdy / "plates_ctc.npz")
    z_tr = np.load(d_rdy / "train_real_160x48.npz")
    z_va = np.load(d_rdy / "val_real_160x48.npz")
    z_te = np.load(d_rdy / "test_real_160x48.npz")
    z_st = np.load(d_rdy / "train_synth_160x48.npz")
    z_sv = np.load(d_rdy / "val_synth31_160x48.npz")
    alpha = json.loads((d_rdy / "alphabet.json").read_text(encoding="utf8"))

    aug_folds = sorted(set(z_aug["fold"].tolist()))
    assert all(f in {2, 3, 4} for f in aug_folds), f"Ro ri fold trong plates_ctc: {aug_folds}"
    assert set(z_va["fold"].tolist()) == {1} and set(z_te["fold"].tolist()) == {0}

    synth_chars = {ch for t in z_st["text"].tolist() for ch in str(t)}
    real_chars = {ch for t in z_tr["text"].tolist() for ch in str(t)}
    assert len(synth_chars) == 31, f"train_synth thieu lop: {len(synth_chars)}/31"

    print(f"[Plate OCR] ALPHABET ({len(alpha['chars'])} lop): {alpha['chars']}")
    print(f"  ready_160x48: aug_real={z_aug['x'].shape} (folds={aug_folds}), "
          f"real(tr/va/te)={len(z_tr['x'])}/{len(z_va['x'])}/{len(z_te['x'])}")
    print(f"                synth(tr/va31)={z_st['x'].shape}/{z_sv['x'].shape} (lop={len(synth_chars)}/31 vs that={len(real_chars)}/31)")

    # Ghep plates_ctc + 3x train_real_160x48 nhu khi huan luyen that
    X_real = np.concatenate([z_aug["x"], z_tr["x"], z_tr["x"], z_tr["x"]], axis=0)
    T_real = [str(t) for t in z_aug["text"]] + [str(t) for t in z_tr["text"]] * 3
    rng = np.random.default_rng(7)
    xb, tb = sample_mixed_batch(rng, X_real, T_real, z_st["x"], z_st["text"], batch_size=64)
    print(f"  Mixed batch demo: shape={xb.shape} dtype={xb.dtype}, vi du nhan={tb[:4]}")
    if torch is not None:
        xt = torch.from_numpy(xb).float().div_(127.5).sub_(1.0).unsqueeze(1)
        print(f"  PyTorch tensor [-1,1]: shape={tuple(xt.shape)}, range=({float(xt.min()):.2f}, {float(xt.max()):.2f})")

    # Kiem tra real_raw/split_manifest.tsv va external/chars74k_31.npz
    with open(ROOT / "real_raw" / "split_manifest.tsv", encoding="utf8", newline="") as f:
        raw_rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(raw_rows) == 855 and (ROOT / "real_raw" / "plates" / raw_rows[0]["plate_file"]).exists()
    first_im = cv2.imread(str(ROOT / "real_raw" / "plates" / raw_rows[0]["plate_file"]), cv2.IMREAD_GRAYSCALE)
    z_c74 = np.load(ROOT / "external" / "chars74k_31.npz")
    print(f"  real_raw={len(raw_rows)} crop goc (mau dau shape={first_im.shape}), chars74k_31={z_c74['x'].shape}")

    sc = eval_predictions(z_va["text"], z_va["text"], z_va["is_2line_est"])
    print(f"  Self-check eval_predictions (du doan chuan): {sc}")
    print("OK — Du lieu Bo 2 san sang huan luyen!")


if __name__ == "__main__":
    main()
