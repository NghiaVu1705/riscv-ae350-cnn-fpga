#!/usr/bin/env python3
"""Đóng gói dataset thành 2 tệp .zip độc lập, kèm hướng dẫn & quickstart dataloader cho 2 đồng đội:
  1) Data/Exports/LPR_Dataset_1_Plate_Detection.zip  (kèm val_cam/ & test_cam/ 4:3 320×240)
  2) Data/Exports/LPR_Dataset_2_Plate_OCR.zip        (~350 MB)

Chạy:
    .venv/bin/python Software/Dataset/package_exports.py
    .venv/bin/python Software/Dataset/package_exports.py --only zip1
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Tuple

import cv2

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT / "Data"
EXPORTS = DATA / "Exports"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

STORE_EXTS = {".jpg", ".jpeg", ".png", ".npz"}


QUICKSTART_DET = '''#!/usr/bin/env python3
"""Script mau kiem tra va nap du lieu cho Bo Du Lieu 1 (Phat hien bien so - Plate Detection).

Chay trong thu muc da giai nen:
    python quickstart_dataloader.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None
    Dataset = object
    DataLoader = None

ROOT = Path(__file__).resolve().parent
Box = Tuple[float, float, float, float]  # cx, cy, w, h chuan hoa [0, 1]


def read_yolo_labels(path: Path) -> List[Box]:
    if not path.exists():
        return []
    out: List[Box] = []
    for ln in path.read_text(encoding="utf8").splitlines():
        parts = ln.split()
        if len(parts) == 5:
            out.append(tuple(float(v) for v in parts[1:5]))  # type: ignore[arg-type]
    return out


def load_split_list(base_dir: Path, txt_name: str) -> List[Tuple[Path, Path]]:
    items: List[Tuple[Path, Path]] = []
    for rel in (base_dir / txt_name).read_text(encoding="utf8").splitlines():
        rel = rel.strip()
        if not rel:
            continue
        img_p = base_dir / rel
        lab_p = base_dir / "labels" / f"{Path(rel).stem}.txt"
        items.append((img_p, lab_p))
    return items


def _check_manifest_folds(manifest_p: Path, allowed_folds: set[int], label: str) -> Tuple[int, List[int]]:
    with open(manifest_p, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\\t"))
    folds = sorted({int(r["fold"]) for r in rows})
    assert all(fl in allowed_folds for fl in folds), f"Phat hien ro ri fold trong {label}: {folds}"
    return len(rows), folds


def box_iou_xywh(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(0.0, a[2] * a[3]) + max(0.0, b[2] * b[3]) - inter
    return inter / union if union > 0 else 0.0


def eval_detections(
    pred_boxes_per_img: List[List[Tuple[float, float, float, float, float]]],
    gt_boxes_per_img: List[List[Box]],
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    """Cham Recall, Precision, F1, Mean IoU (preds da sap theo score giam dan & qua NMS)."""
    tp = fp = fn = 0
    ious: List[float] = []
    for preds, gts in zip(pred_boxes_per_img, gt_boxes_per_img):
        used = set()
        for d in sorted(preds, key=lambda x: -x[4]):
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                v = box_iou_xywh(d[:4], g)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thr and best_j >= 0:
                used.add(best_j)
                tp += 1
                ious.append(best_iou)
            else:
                fp += 1
        fn += len(gts) - len(used)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return {"recall": recall, "precision": precision, "f1": f1, "mean_iou": mean_iou}


class PlateDetDataset(Dataset):
    """Dataset PyTorch mau doc anh xam va resize tuy chon ve (out_w, out_h)."""

    def __init__(self, items: List[Tuple[Path, Path]], out_size: Tuple[int, int] = (160, 128), random_interp: bool = False):
        self.items = items
        self.out_size = out_size
        self.random_interp = random_interp
        self._interps = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_NEAREST]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img_p, lab_p = self.items[idx]
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(img_p)
        interp = random.choice(self._interps) if self.random_interp else cv2.INTER_AREA
        resized = cv2.resize(gray, self.out_size, interpolation=interp)
        boxes = read_yolo_labels(lab_p)
        x = torch.from_numpy(resized).float().div_(255.0).unsqueeze(0) if torch is not None else resized
        return x, boxes


def main() -> None:
    tr_aug = load_split_list(ROOT / "train_aug", "train.txt")
    va_clean = load_split_list(ROOT / "val_cam", "clean.txt")
    va_cam = load_split_list(ROOT / "val_cam", "cam.txt")
    te_clean = load_split_list(ROOT / "test_cam", "clean.txt")
    te_cam = load_split_list(ROOT / "test_cam", "cam.txt")
    tr_real = load_split_list(ROOT / "real", "train.txt")
    va_real = load_split_list(ROOT / "real", "val.txt")
    te_real = load_split_list(ROOT / "real", "test.txt")

    with open(ROOT / "train_aug" / "manifest.tsv", encoding="utf8", newline="") as f:
        aug_rows = list(csv.DictReader(f, delimiter="\\t"))
    aug_folds = sorted({int(r["fold"]) for r in aug_rows})
    n_neg = sum(int(r["neg"]) for r in aug_rows)
    assert all(f in {2, 3, 4} for f in aug_folds), f"Phat hien ro ri fold trong train_aug: {aug_folds}"
    _, va_folds = _check_manifest_folds(ROOT / "val_cam" / "manifest.tsv", {1}, "val_cam")
    _, te_folds = _check_manifest_folds(ROOT / "test_cam" / "manifest.tsv", {0}, "test_cam")

    print(f"[Plate Detection] train_aug={len(tr_aug)} (neg={n_neg}, folds={aug_folds}, khung 320x240 4:3)")
    print(f"                  val_cam : clean={len(va_clean)}, cam={len(va_cam)} (folds={va_folds}, khung 320x240 4:3 — VAL CHINH)")
    print(f"                  test_cam: clean={len(te_clean)}, cam={len(te_cam)} (folds={te_folds}, khung 320x240 4:3 — TEST CUOI)")
    print(f"                  real goc: train={len(tr_real)}, val={len(va_real)}, test={len(te_real)} "
          "(94.5% anh dien thoai doc 3:4/9:16 — KHONG resize truc tiep de cham val/test)")

    # Kiem tra nhanh doc anh/nhan va ham danh gia trên khung 4:3
    missing = [p for p, _ in (tr_aug[:20] + va_clean + va_cam + te_clean + te_cam + tr_real[:10]) if not p.exists()]
    assert not missing, f"Thieu anh: {missing[:3]}"
    sample_tr = cv2.imread(str(tr_aug[0][0]), cv2.IMREAD_GRAYSCALE)
    sample_va = cv2.imread(str(va_clean[0][0]), cv2.IMREAD_GRAYSCALE)
    assert sample_tr.shape == (240, 320) and sample_va.shape == (240, 320)
    print(f"  Mau train_aug[0]: shape={sample_tr.shape}, boxes={read_yolo_labels(tr_aug[0][1])}")
    print(f"  Mau val_cam[0]  : shape={sample_va.shape}, boxes={read_yolo_labels(va_clean[0][1])}")

    # Tu cham thu trên 4:3 val_cam (perfect prediction = 1.0)
    gts = [read_yolo_labels(lp) for _, lp in va_clean[:20]]
    perfect = [[(*b, 0.99) for b in g] for g in gts]
    m = eval_detections(perfect, gts)
    print(f"  Self-check eval_detections (val_cam 4:3, du doan chuan): {m}")

    if torch is not None and DataLoader is not None:
        ds = PlateDetDataset(va_clean[:32], out_size=(160, 128), random_interp=False)
        dl = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=lambda b: (torch.stack([x for x, _ in b]), [y for _, y in b]))
        xb, yb = next(iter(dl))
        print(f"  PyTorch val_cam batch check: x={tuple(xb.shape)}, n_boxes_in_batch={sum(len(y) for y in yb)}")
    print("OK — Du lieu Bo 1 san sang huan luyen!")


if __name__ == "__main__":
    main()
'''


QUICKSTART_OCR = '''#!/usr/bin/env python3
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
        raw_rows = list(csv.DictReader(f, delimiter="\\t"))
    assert len(raw_rows) == 855 and (ROOT / "real_raw" / "plates" / raw_rows[0]["plate_file"]).exists()
    first_im = cv2.imread(str(ROOT / "real_raw" / "plates" / raw_rows[0]["plate_file"]), cv2.IMREAD_GRAYSCALE)
    z_c74 = np.load(ROOT / "external" / "chars74k_31.npz")
    print(f"  real_raw={len(raw_rows)} crop goc (mau dau shape={first_im.shape}), chars74k_31={z_c74['x'].shape}")

    sc = eval_predictions(z_va["text"], z_va["text"], z_va["is_2line_est"])
    print(f"  Self-check eval_predictions (du doan chuan): {sc}")
    print("OK — Du lieu Bo 2 san sang huan luyen!")


if __name__ == "__main__":
    main()
'''


def _add_file(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    ctype = zipfile.ZIP_STORED if src.suffix.lower() in STORE_EXTS else zipfile.ZIP_DEFLATED
    zf.write(src, arcname=arcname, compress_type=ctype, compresslevel=6 if ctype == zipfile.ZIP_DEFLATED else None)


def _add_bytes(zf: zipfile.ZipFile, data: bytes, arcname: str) -> None:
    zi = zipfile.ZipInfo(arcname)
    zi.date_time = time.localtime()[:6]
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _build_split_manifest_tsv() -> bytes:
    plates = C.load_plate(DATA)
    p_by_stem = {p.stem: p for p in plates}
    ocr = C.load_ocr(DATA, plates)

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(["plate_file", "stem", "fold", "split", "session", "text", "width", "height", "ar", "is_2line_est"])
    for o in ocr:
        p = p_by_stem[o.stem]
        crop_p = DATA / "OCR" / "plates" / o.plate_file
        im = cv2.imread(str(crop_p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(crop_p)
        h, wd = im.shape
        ar = (o.box[2] * p.width) / max(1.0, o.box[3] * p.height) if (p.width and p.height) else (wd / max(1, h))
        is2 = int(ar < 1.65)
        w.writerow([o.plate_file, o.stem, o.fold, p.split, p.session, o.text, wd, h, f"{ar:.4f}", is2])
    return buf.getvalue().encode("utf8")


def build_zip_1() -> Path:
    out_zip = EXPORTS / "LPR_Dataset_1_Plate_Detection.zip"
    root = "LPR_Dataset_1_Plate_Detection"
    t0 = time.time()
    n_files = 0
    with zipfile.ZipFile(out_zip, "w", allowZip64=True) as zf:
        _add_file(zf, EXPORTS / "README_1_Plate_Detection.md", f"{root}/README_HUONG_DAN_PHAT_HIEN_BIEN_SO.md")
        _add_bytes(zf, QUICKSTART_DET.encode("utf8"), f"{root}/quickstart_dataloader.py")
        _add_file(zf, DATA / "Aug" / "preview_frames.jpg", f"{root}/preview_frames.jpg")
        n_files += 3

        # train_aug/ (CHỈ fold 2-4)
        aug_p = DATA / "Aug" / "plate"
        for sub in ("images", "labels"):
            for p in sorted((aug_p / sub).iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    _add_file(zf, p, f"{root}/train_aug/{sub}/{p.name}")
                    n_files += 1
        _add_file(zf, aug_p / "train.txt", f"{root}/train_aug/train.txt")
        _add_file(zf, aug_p / "manifest.tsv", f"{root}/train_aug/manifest.tsv")
        _add_bytes(
            zf,
            b"path: .\ntrain: train.txt\nval: ../val_cam/clean.txt\ntest: ../test_cam/cam.txt\nnc: 1\nnames:\n  - plate\n",
            f"{root}/train_aug/dataset.yaml",
        )
        n_files += 3

        # val_cam/ (fold 1) & test_cam/ (fold 0) — 4:3 320x240 khop camera DVP
        for cam_sp in ("val_cam", "test_cam"):
            cam_d = aug_p / cam_sp
            if not cam_d.exists():
                raise SystemExit(f"Thieu {cam_d} — chay augment.py --only-cam-eval truoc.")
            for sub in ("images", "labels"):
                for p in sorted((cam_d / sub).iterdir()):
                    if p.is_file() and not p.name.startswith("."):
                        _add_file(zf, p, f"{root}/{cam_sp}/{sub}/{p.name}")
                        n_files += 1
            for fn in ("clean.txt", "cam.txt", "manifest.tsv", "dataset.yaml"):
                _add_file(zf, cam_d / fn, f"{root}/{cam_sp}/{fn}")
                n_files += 1

        # real/ (Data/Plate/)
        real_p = DATA / "Plate"
        for sub in ("images", "labels"):
            for p in sorted((real_p / sub).iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    _add_file(zf, p, f"{root}/real/{sub}/{p.name}")
                    n_files += 1
        for fn in ("train.txt", "val.txt", "test.txt", "meta.tsv", "dataset.yaml"):
            _add_file(zf, real_p / fn, f"{root}/real/{fn}")
            n_files += 1

    sz_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[zip1] Xong {out_zip.name}: {n_files} tệp · {sz_mb:.1f} MB · {time.time() - t0:.1f}s")
    return out_zip


def build_zip_2() -> Path:
    out_zip = EXPORTS / "LPR_Dataset_2_Plate_OCR.zip"
    root = "LPR_Dataset_2_Plate_OCR"
    t0 = time.time()
    n_files = 0
    with zipfile.ZipFile(out_zip, "w", allowZip64=True) as zf:
        _add_file(zf, EXPORTS / "README_2_Plate_OCR.md", f"{root}/README_HUONG_DAN_DOC_BIEN_SO.md")
        _add_bytes(zf, QUICKSTART_OCR.encode("utf8"), f"{root}/quickstart_dataloader.py")
        n_files += 2

        # previews/
        _add_file(zf, DATA / "Aug" / "preview_rois.png", f"{root}/previews/preview_rois.png")
        _add_file(zf, DATA / "Aug" / "ocr_synth" / "preview_synth_ocr.png", f"{root}/previews/preview_synth_ocr.png")
        _add_file(zf, DATA / "External" / "preview_chars74k.png", f"{root}/previews/preview_chars74k.png")
        n_files += 3

        # ready_160x48/ (không lấy rois/ 10k PNG trùng)
        ocr_d = DATA / "Aug" / "ocr"
        for fn in ("plates_ctc.npz", "train_real_160x48.npz", "val_real_160x48.npz",
                   "test_real_160x48.npz", "alphabet.json"):
            _add_file(zf, ocr_d / fn, f"{root}/ready_160x48/{fn}")
            n_files += 1
        _add_file(zf, ocr_d / "manifest.tsv", f"{root}/ready_160x48/manifest_aug_real.tsv")
        _add_file(zf, DATA / "Aug" / "ocr_synth" / "train_synth_160x48.npz", f"{root}/ready_160x48/train_synth_160x48.npz")
        _add_file(zf, DATA / "Aug" / "ocr_synth" / "val_synth31_160x48.npz", f"{root}/ready_160x48/val_synth31_160x48.npz")
        _add_file(zf, DATA / "Aug" / "ocr_synth" / "_report.json", f"{root}/ready_160x48/synth_report.json")
        n_files += 4

        # real_raw/ (855 crop gốc + split_manifest.tsv + labels.tsv + boxes.tsv; KHÔNG lấy chars/ hay chars24/)
        raw_plates = DATA / "OCR" / "plates"
        for p in sorted(raw_plates.iterdir()):
            if p.is_file() and p.suffix.lower() == ".png":
                _add_file(zf, p, f"{root}/real_raw/plates/{p.name}")
                n_files += 1
        _add_bytes(zf, _build_split_manifest_tsv(), f"{root}/real_raw/split_manifest.tsv")
        _add_file(zf, DATA / "OCR" / "labels.tsv", f"{root}/real_raw/labels.tsv")
        _add_file(zf, DATA / "OCR" / "boxes.tsv", f"{root}/real_raw/boxes.tsv")
        n_files += 3

        # external/
        _add_file(zf, DATA / "External" / "chars74k_31.npz", f"{root}/external/chars74k_31.npz")
        n_files += 1

    sz_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[zip2] Xong {out_zip.name}: {n_files} tệp · {sz_mb:.1f} MB · {time.time() - t0:.1f}s")
    return out_zip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=["both", "zip1", "zip2"], default="both")
    args = ap.parse_args()
    EXPORTS.mkdir(parents=True, exist_ok=True)
    if args.only in ("both", "zip1"):
        build_zip_1()
    if args.only in ("both", "zip2"):
        build_zip_2()


if __name__ == "__main__":
    main()
