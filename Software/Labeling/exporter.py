"""Ghi dữ liệu cho hai mạng của pipeline — các hàm GHI TỪNG MỤC (ảnh / box).

Dùng chung cho đồng bộ tự động khi gán xong (datasync.py) và tải zip.

- Plate (PlateNet-T):  images/ + labels/ dạng YOLO  `0 cx cy w h` chuẩn hoá
  -> đúng tham số (offset, w, h) mà hàm giải mã grid 10×8 dùng.
- OCR (CharNet-T):     plates/ (crop nguyên độ phân giải), chars/ (từng ký
  tự theo vạch chia), chars24/ (đã resize 24×24 xám, trùng đầu vào CharNet),
  labels.tsv, chars.tsv, alphabet 31 lớp.

ẢNH GHI RA LUÔN LÀ PIXEL ĐÃ XOAY ĐỨNG (bake EXIF). Ảnh điện thoại lưu pixel nằm
ngang + thẻ EXIF Orientation, còn nhãn (cx,cy,w,h) tính trên ảnh đã xoay đứng. Nếu
copy nguyên file thì công cụ bỏ qua EXIF (PIL, torchvision, tf.image...) sẽ thấy
ảnh lệch hướng và box sai vị trí — ở dataset này là 354/443 ảnh.

Box có số vạch chia ≠ số ký tự: vẫn ghi crop biển (plates/) nhưng KHÔNG ghi ô ký tự,
vì gán nhãn ký tự theo thứ tự ô sẽ sai (nhãn nhiễu làm hỏng CharNet).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageOps

import imutil

ALPHABET = "".join(
    "0123456789" +
    "ABCDEFGHKLMNPRSTUVXYZ")  # 31 lớp: 10 số + 21 chữ (bỏ I J O Q W)


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[^\w\-]+", "_", stem).strip("_")
    return stem or "img"


# ------------------------------------------------------- ghi nguyên tử ----
def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp{os.getpid()}_{threading.get_ident()}")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(path)
    t.write_text(text, encoding="utf8")
    os.replace(t, path)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(dst)
    shutil.copyfile(src, t)
    os.replace(t, dst)


def atomic_save_image(im: Image.Image, dst: Path, fmt: str, **kw) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = _tmp(dst)
    im.save(t, format=fmt, **kw)
    os.replace(t, dst)


def remove_files(root: Path, rels: Iterable[str]) -> int:
    n = 0
    for rel in rels:
        p = root / rel
        try:
            p.unlink()
            n += 1
        except FileNotFoundError:
            pass
    return n


# ---------------------------------------------------------------- Plate ----
def write_upright(src: Path, dst_dir: Path, stem: str) -> Path:
    """Ghi ảnh gốc thành pixel ĐỨNG. JPEG đã đứng sẵn -> copy nguyên byte."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    with Image.open(src) as im:
        orient = im.getexif().get(274, 1) or 1
        if ext in (".jpg", ".jpeg"):
            out = dst_dir / f"{stem}.jpg"
            if orient == 1:
                atomic_copy(src, out)
                return out
            up = ImageOps.exif_transpose(im).convert("RGB")
            atomic_save_image(up, out, "JPEG", quality=95,
                              icc_profile=im.info.get("icc_profile"))
            return out
        out = dst_dir / f"{stem}.png"
        up = ImageOps.exif_transpose(im)
        if up.mode not in ("RGB", "L"):
            up = up.convert("RGB")
        atomic_save_image(up, out, "PNG")
        return out


def write_plate_item(plate_dir: Path, stem: str, src: Path,
                     boxes: List[dict]) -> Dict[str, str]:
    """Ghi 1 ảnh + nhãn YOLO. Trả về đường dẫn tương đối trong plate_dir."""
    img = write_upright(src, plate_dir / "images", stem)
    lines = ["0 %.6f %.6f %.6f %.6f" % (b["cx"], b["cy"], b["w"], b["h"])
             for b in boxes]
    label_rel = f"labels/{stem}.txt"
    atomic_write_text(plate_dir / label_rel, "\n".join(lines) + "\n")
    return {"image": f"images/{img.name}", "label": label_rel}


# ------------------------------------------------------------------ OCR ----
def write_ocr_box(ocr_dir: Path, stem: str, bid: int, text: str,
                  splits_json: Optional[str], crop: Image.Image,
                  crop_path: Optional[Path] = None,
                  box: Optional[dict] = None) -> Dict:
    """Ghi crop biển + (nếu vạch chia khớp số ký tự) từng ô ký tự.

    Trả về {plate_file, text, chars:[(file, ch, plate_file, i)], files:[rel...],
            bad: None | (số ô, số ký tự), box_row: dòng cho boxes.tsv}.
    """
    name = f"{stem}_b{bid}"
    plate_rel = f"plates/{name}.png"
    if crop_path is not None and crop_path.exists() and crop_path.suffix == ".png":
        atomic_copy(crop_path, ocr_dir / plate_rel)
    else:
        atomic_save_image(crop, ocr_dir / plate_rel, "PNG")
    files = [plate_rel]
    chars: List[Tuple[str, str, str, int]] = []
    bad = None
    splits = json.loads(splits_json) if splits_json else None
    if splits and len(splits) >= 2:
        cells = imutil.split_cells(crop, splits)
        if len(cells) == len(text):
            for i, cell in enumerate(cells):
                cf = f"{name}_{i:02d}.png"
                atomic_save_image(cell, ocr_dir / "chars" / cf, "PNG")
                g24 = cell.convert("L").resize((24, 24), Image.LANCZOS)
                atomic_save_image(g24, ocr_dir / "chars24" / cf, "PNG")
                files += [f"chars/{cf}", f"chars24/{cf}"]
                chars.append((cf, text[i], f"{name}.png", i))
        else:
            bad = (len(cells), len(text))
    else:
        bad = (0, len(text))
    # boxes.tsv: toạ độ box (chuẩn hoá theo ảnh đứng) + vạch chia (chuẩn hoá theo box) —
    # đủ để tăng cường dữ liệu dựng lại crop từ KHUNG HÌNH đã suy giảm
    b = box or {}
    box_row = (f"{name}.png", stem, b.get("cx", ""), b.get("cy", ""), b.get("w", ""),
               b.get("h", ""), text, 0 if bad else 1,
               json.dumps(splits) if splits else "")
    return {"plate_file": f"{name}.png", "text": text, "chars": chars,
            "files": files, "bad": bad, "box_row": box_row}


# -------------------------------------------------------------- chỉ mục ----
META_COLS = ["stem", "file", "orig_name", "width", "height", "capture_time",
             "session", "fold", "split", "n_boxes", "texts", "labeled_by",
             "submitted_at"]


def write_plate_indexes(plate_dir: Path, entries: List[dict]) -> None:
    """entries: [{stem, image, split, <các cột meta>}] đã sắp theo stem."""
    by = {"train": [], "val": [], "test": []}
    for e in entries:
        by[e["split"]].append(e["image"])
    for k, v in by.items():
        atomic_write_text(plate_dir / f"{k}.txt", "".join(x + "\n" for x in v))
    atomic_write_text(plate_dir / "dataset.yaml",
                      "path: .\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
                      "nc: 1\nnames:\n  - plate\n")
    rows = ["\t".join(META_COLS)]
    for e in entries:
        rows.append("\t".join(str(e.get(c, "")).replace("\t", " ").replace("\n", " ")
                              for c in META_COLS))
    atomic_write_text(plate_dir / "meta.tsv", "\n".join(rows) + "\n")
    atomic_write_text(plate_dir / "_README.txt", (
        "PlateNet-T dataset — YOLO rút gọn: `0 cx cy w h` chuẩn hoá theo kích thước\n"
        "ẢNH TRONG images/ (ảnh đã xoay đứng thật, không còn thẻ EXIF Orientation).\n"
        "Lớp 0 = plate; mỗi dòng biển 1 box (biển 2 dòng = 2 box).\n"
        "Đồng bộ TỰ ĐỘNG từ web gán nhãn mỗi khi bấm Hoàn tất — đừng sửa tay trong\n"
        "thư mục này (lần đồng bộ sau sẽ ghi đè).\n\n"
        "Chia tập THEO PHIÊN CHỤP (ảnh chụp liên tiếp cùng cảnh nằm chung 1 fold):\n"
        "  test.txt = fold 0 · val.txt = fold 1 · train.txt = fold 2-4\n"
        "meta.tsv có cột session/fold để chạy cross-validation theo fold.\n"))


def write_ocr_indexes(ocr_dir: Path, plate_rows: List[Tuple[str, str]],
                      char_rows: List[Tuple[str, str, str, int]],
                      bad: List[Tuple[str, int, int]],
                      box_rows: Optional[List[tuple]] = None) -> None:
    atomic_write_text(ocr_dir / "labels.tsv",
                      "".join(f"{pf}\t{t}\n" for pf, t in plate_rows))
    atomic_write_text(ocr_dir / "chars.tsv",
                      "".join(f"{cf}\t{ch}\t{pf}\t{i}\n" for cf, ch, pf, i in char_rows))
    atomic_write_text(ocr_dir / "boxes.tsv",
                      "plate_file\tstem\tcx\tcy\tw\th\ttext\tok\tsplits\n" +
                      "".join("\t".join(str(v) for v in r) + "\n" for r in (box_rows or [])))
    atomic_write_text(ocr_dir / "bad.tsv",
                      "plate_file\tn_cells\tn_chars\n" +
                      "".join(f"{pf}\t{a}\t{b}\n" for pf, a, b in bad))
    atomic_write_text(ocr_dir / "alphabet.json", json.dumps({
        "chars": ALPHABET,
        "n_class": len(ALPHABET),
        "note": "31 lớp CharNet-T: 0-9 + 21 chữ cái (bỏ I, J, O, Q, W)",
        "input_size": [24, 24],
        "plate_input": [128, 32],
    }, ensure_ascii=False, indent=2))
    atomic_write_text(ocr_dir / "_README.txt", (
        "CharNet-T dataset (đồng bộ TỰ ĐỘNG từ web gán nhãn)\n"
        "  plates/{name}.png  crop biển (giữ nguyên DPI gốc)\n"
        "  chars/{name}.png   từng ký tự theo vạch chia (như Otsu+chiếu cột)\n"
        "  chars24/{name}.png nhập 24x24 xám dùng thẳng cho CharNet\n"
        "  labels.tsv: plates_file -> chuỗi ký tự (CHỮ hoa + số, không dấu - .)\n"
        "  chars.tsv : chars_file -> ký tự -> plates_file -> vị trí\n"
        "  boxes.tsv : plates_file -> ảnh nguồn, toạ độ box (chuẩn hoá), chuỗi, vạch chia\n"
        "  bad.tsv   : box có số vạch chia ≠ số ký tự — KHÔNG có ô ký tự trong\n"
        "              chars/ chars24/ (mở lại ảnh trên web, kéo vạch cho khớp)\n"))
