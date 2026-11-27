"""Xuất dataset cho hai mạng trong pipeline:

- Plate (PlateNet-T):  images/ + labels/ dạng YOLO  `0 cx cy w h` chuẩn hoá
  -> đúng tham số (offset, w, h) mà hàm giải mã grid 10×8 dùng.
- OCR (CharNet-T):     plates/ (crop nguyên độ phân giải), chars/ (từng ký
  tự theo vạch chia), chars24/ (đã resize 24×24 xám, trùng đầu vào CharNet),
  labels.tsv, chars.tsv, alphabet 31 lớp.
"""
from __future__ import annotations
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

import imutil

ALPHABET = "".join(
    "0123456789" +
    "ABCDEFGHKLMNPRSTUVXYZ")  # 31 lớp: 10 số + 21 chữ (bỏ I J O Q W)


# ---------------------------------------------------------------- Plate ----
def export_plate(dst: Path, items: List[Tuple[dict, List[dict]]],
                 raw_root: Path) -> Dict:
    """items: [(image_row, [box_row... với text ỔN])]"""
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "images").mkdir(exist_ok=True)
    (dst / "labels").mkdir(exist_ok=True)
    used, n_boxes, val_names, train_names = set(), 0, [], []
    for image, boxes in items:
        if not boxes:
            continue
        stem = sanitize_stem(image["filename"])
        base, ext = stem, Path(image["filename"]).suffix.lower()
        k = 1
        while stem in used:                     # phòng trùng tên
            k += 1
            stem = f"{base}_{k}"
        used.add(stem)
        src = raw_root / image["filename"]
        if not src.exists():
            continue
        shutil.copyfile(src, dst / "images" / (stem + ext))
        lines = ["0 %.6f %.6f %.6f %.6f" % (b["cx"], b["cy"], b["w"], b["h"])
                 for b in boxes]
        (dst / "labels" / (stem + ".txt")).write_text("\n".join(lines) + "\n")
        if int(hashlib.md5(stem.encode()).hexdigest(), 16) % 10 == 9:
            val_names.append(f"images/{stem}{ext}")
        else:
            train_names.append(f"images/{stem}{ext}")
        n_boxes += len(boxes)
    (dst / "train.txt").write_text("\n".join(train_names) + "\n")
    (dst / "val.txt").write_text("\n".join(val_names) + "\n")
    (dst / "dataset.yaml").write_text(
        "path: .\ntrain: train.txt\nval: val.txt\nnc: 1\nnames:\n  - plate\n")
    (dst / "_README.txt").write_text(
        "PlateNet-T dataset — YOLO versioned: 0 cx cy w h (chuẩn hoá w.r.t "
        "kích thước ẢNH GỐC). Grid 10x8 của PlateNet chỉ là cách mạng hoá,\n"
        "nhãn cx cy w h dùng trực tiếp cho loss (σtx, σty, exp(tw/32), exp(th/12)).\n")
    return {"images": len(used), "boxes": n_boxes}


# ------------------------------------------------------------------ OCR ----
def export_ocr(dst: Path, pairs: List[Tuple[dict, dict]],
               crops_root: Path) -> Dict:
    """pairs: [(image_row kosher, box_row có text)]"""
    for sub in ("plates", "chars", "chars24"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    used, plate_rows, char_rows, bad = set(), [], [], []
    for image, box in pairs:
        if not box["text_clean"]:
            continue
        stem = sanitize_stem(image["filename"]) + f"_b{box['id']}"
        k = 1
        while stem in used:
            k += 1
            stem = f"{stem.rsplit('_', 1)[0]}_{k}"
        used.add(stem)
        crop_path = crops_root / box["crop_file"]
        if not crop_path.exists():
            continue
        crop = imutil.load_oriented(crop_path)
        crop.save(dst / "plates" / f"{stem}.png")
        splits = json.loads(box["splits"]) if box["splits"] else None
        text = box["text_clean"]
        if splits and len(splits) >= 2:
            cells = imutil.split_cells(crop, splits)
            if len(cells) != len(text):
                bad.append((stem, len(cells), len(text)))
            for i, cell in enumerate(cells):
                ch = text[i] if i < len(text) else "?"
                cf = f"{stem}_{i:02d}.png"
                cell.save(dst / "chars" / cf)
                g24 = cell.convert("L").resize((24, 24), Image.LANCZOS)
                g24.save(dst / "chars24" / cf)
                char_rows.append((cf, ch, f"{stem}.png", i))
        else:
            bad.append((stem, 0, len(text)))
        plate_rows.append((f"{stem}.png", text))
    with open(dst / "labels.tsv", "w") as f:
        for pf, t in plate_rows:
            f.write(f"{pf}\t{t}\n")
    with open(dst / "chars.tsv", "w") as f:
        for cf, ch, pf, i in char_rows:
            f.write(f"{cf}\t{ch}\t{pf}\t{i}\n")
    (dst / "alphabet.json").write_text(json.dumps({
        "chars": ALPHABET,
        "n_class": len(ALPHABET),
        "note": "31 lớp CharNet-T: 0-9 + 21 chữ cái (bỏ I, J, O, Q, W)",
        "input_size": [24, 24],
        "plate_input": [128, 32],
    }, ensure_ascii=False, indent=2))
    (dst / "_README.txt").write_text(
        "CharNet-T dataset\n"
        "  plates/{name}.png  crop biển (giữ nguyên DPI gốc)\n"
        "  chars/{name}.png   từng ký tự theo vạch chia (như Otsu+chiếu cột)\n"
        "  chars24/{name}.png nhập 24x24 xám dùng thẳng cho CharNet\n"
        "  labels.tsv: plates_file -> chuỗi ký tự (CHỮ hoa + số, không dấu - .)\n"
        "  chars.tsv : chars_file -> ký tự -> plates_file -> vị trí\n")
    return {"plates": len(plate_rows), "chars": len(char_rows), "bad": bad}


def sanitize_stem(filename: str) -> str:
    import re
    stem = Path(filename).stem
    stem = re.sub(r"[^\w\-]+", "_", stem).strip("_")
    return stem or "img"
