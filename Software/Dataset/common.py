"""Nạp dataset đã đồng bộ từ web gán nhãn (Data/Plate + Data/OCR) — dùng chung cho
augment.py, synth_plates.py, train_eval.py và train.py."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                       # .../Final_Project
DATA = PROJECT / "Data"
LABELING = HERE.parent / "Labeling"
if str(LABELING) not in sys.path:               # dùng chung imutil khi cần
    sys.path.append(str(LABELING))              # append: module của Dataset luôn được ưu tiên

ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"    # 31 lớp: 0-9 + 21 chữ (bỏ I J O Q W)
CLASS_OF = {c: i for i, c in enumerate(ALPHABET)}
CTC_BLANK = len(ALPHABET)                       # 31 = ký hiệu blank cho CTCLoss
N_CTC_CLASS = len(ALPHABET) + 1                 # 32 kênh ra (bội số của 16 PE trên FPGA)
OCR_W, OCR_H = 160, 48                          # đầu vào PlateOCR_CTC -> [64, 2, 30]
OCR_T = 60                                      # 30 bước hàng trên + 30 bước hàng dưới = 60 bước CTC

ROLE = {0: "test", 1: "val"}                    # fold còn lại = train (khớp Labeling/splits.py)
Box = Tuple[float, float, float, float]         # cx, cy, w, h chuẩn hoá


def role_of(fold: int) -> str:
    return ROLE.get(fold, "train")


def read_tsv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@dataclass
class PlateRec:
    stem: str
    path: Path
    fold: int
    session: str
    boxes: List[Box]
    texts: str = ""
    width: int = 0
    height: int = 0

    @property
    def split(self) -> str:
        return role_of(self.fold)


@dataclass
class OcrRec:
    plate_file: str
    stem: str
    box: Box
    text: str
    splits: List[float]
    fold: int = 2


def load_plate(data_root: Path = DATA) -> List[PlateRec]:
    pd = data_root / "Plate"
    out: List[PlateRec] = []
    for r in read_tsv(pd / "meta.tsv"):
        stem = r["stem"]
        img = next((p for p in (pd / "images" / f"{stem}.jpg", pd / "images" / f"{stem}.png")
                    if p.exists()), None)
        lab = pd / "labels" / f"{stem}.txt"
        if img is None or not lab.exists():
            continue
        boxes: List[Box] = []
        for ln in lab.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                boxes.append(tuple(float(x) for x in p[1:5]))        # type: ignore[arg-type]
        if boxes:
            out.append(PlateRec(stem, img, int(r["fold"]), r.get("session", ""), boxes,
                                r.get("texts", ""), int(r.get("width") or 0),
                                int(r.get("height") or 0)))
    return out


def load_ocr(data_root: Path = DATA, plates: Optional[Sequence[PlateRec]] = None) -> List[OcrRec]:
    """Mọi dòng/biển có chuỗi ký tự hợp lệ (thuộc ALPHABET) từ Data/OCR/boxes.tsv.

    Với PlateOCR_CTC, KHÔNG còn yêu cầu vạch chia ký tự (`ok=1` hay `splits`);
    nếu có `splits` hợp lệ thì vẫn giữ lại để tương thích ngược.
    """
    fold_of = {p.stem: p.fold for p in (plates if plates is not None else load_plate(data_root))}
    out: List[OcrRec] = []
    for r in read_tsv(data_root / "OCR" / "boxes.tsv"):
        stem = r.get("stem", "")
        text = (r.get("text") or "").strip().upper()
        if stem not in fold_of or not text or any(ch not in CLASS_OF for ch in text):
            continue
        try:
            box = (float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["h"]))
        except (ValueError, TypeError, KeyError):
            continue
        splits: List[float] = []
        raw_sp = r.get("splits")
        if raw_sp:
            try:
                parsed = [float(x) for x in json.loads(raw_sp)]
                if len(parsed) - 1 == len(text):
                    splits = parsed
            except (ValueError, TypeError):
                splits = []
        out.append(OcrRec(r["plate_file"], stem, box, text, splits, fold_of[stem]))
    return out


def parse_folds(s: str) -> List[int]:
    return sorted({int(x) for x in s.split(",") if x.strip() != ""})
