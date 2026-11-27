#!/usr/bin/env python3
"""
augment.py — Tăng cường dữ liệu (data augmentation) cho PlateNet-T + CharNet-T.

Ý tưởng: đội gán nhãn xong (443 ảnh thật), chạy 1 lệnh là dataset nhân lên
10–20 lần MÀ KHÔNG CẦN GÕ LẠI MỘT NHÃN MỚI NÀO:

  ─ PlateNet-T (phát hiện biển): biến đổi cả ảnh + box đồng bộ —
    xoay ±7°, nghi phối cảnh (camera tay), zoom/dời, rồi "quang học":
    sáng/tối, gamma, blur chuyển động/mờ tiêu cự, nhiễu ISO, shadow,
    nén JPEG giả, CLAHE, hạ độ phân giải (chụp xa).
    → KHÔNG BAO GIỜ lật trái-phải (chữ trong gương thì CharNet đọc không ra).

  ─ CharNet-T (đọc ký tự): biến đổi từng ô ký tự 24×24 xám —
    affine nhẹ (xoay ±15°, nghi, dời, scale), biến dạng đàn hồi kiểu MNIST,
    đậm/nhạt nét (dilate/erode), blur, nhiễu, tương phản.

  ─ Tùy chọn --synth: GIẢM THỪA 1 TẦNG NỮA — ghép ký tự thật của dataset
    thành biển "tổng hợp" với chuỗi hợp lệ (dòng 1: số + chữ; dòng 2: 4-5 số)
    → nhãn chuỗi phóng đại vô hạn, nền biển mô phỏng sáng/tối/nét bẩn.

Kết quả ghi vào Data/Aug (cùng schema với Data/Plate & Data/OCR):
  Data/Aug/plate/ images/ labels/ train.txt val.txt dataset.yaml
  Data/Aug/ocr/   chars24_a/ chars_aug.tsv + (nếu --synth) plates/ labels_aug.tsv

Vì nhãn là TỈ LỆ (cx cy w h chuẩn hóa) nên có thể thu nhỏ ảnh xuống --max-side
mà KHÔNG cần đổi nhãn — dataset chia sẻ như ảnh gốc.

Dữ liệu tái lập 100%: seed = md5("plate|tên ảnh|thứ tự") — chạy lại ra đúng như cũ.

Dùng:
    python augment.py                                   # mặc định ×15
    python augment.py --factor 20 --char-factor 25      # ×20 + ký tự ×25
    python augment.py --plate Data/Plate --out Data/Aug # riêng plate
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import albumentations as A
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ALPHABET_FALLBACK = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
REFLECT = cv2.BORDER_REFLECT_101


# ------------------------------------------------------------ tiện ích ----
def seed_for(tag: str, stem: str, k: int) -> None:
    """Seed cả 2 RNG (python random + numpy) theo lần chỉnh sửa cụ thể."""
    s = int(hashlib.md5(f"{tag}|{stem}|aug{k}".encode()).hexdigest()[:12], 16)
    random.seed(s)
    np.random.seed(s % (2 ** 32))


def downscale(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    f = max_side / float(max(w, h))
    return img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)


def load_split(plate_dir: Path) -> dict:
    """stem -> 'train' | 'val' (lấy từ train.txt/val.txt nếu có, else md5 rule)."""
    split = {}
    for name, val in (("train.txt", "train"), ("val.txt", "val")):
        p = plate_dir / name
        if p.exists():
            for ln in p.read_text().splitlines():
                ln = ln.strip()
                if ln.startswith("images/"):
                    ln = ln[7:]
                ln = ln.split(".")[0]
                if ln:
                    split[ln] = val
    return split


def split_of(split: dict, stem: str) -> str:
    if stem in split:
        return split[stem]
    return "val" if int(hashlib.md5(stem.encode()).hexdigest(), 16) % 10 == 9 else "train"


# ------------------------------------------------- pipeline PlateNet ----
def plate_compose() -> A.Compose:
    return A.Compose(
        [
            # ---- hình học (box biến đổi tự động theo bbox_params) ----
            A.Affine(scale=(0.88, 1.22), translate_percent=(-0.07, 0.07), p=0.65),
            A.Rotate(limit=7, border_mode=REFLECT, p=0.55),
            A.Perspective(scale=(0.015, 0.055), border_mode=REFLECT, p=0.45),
            # ---- quang học (box giữ nguyên) ----
            A.RandomBrightnessContrast(brightness_limit=0.28, contrast_limit=0.28, p=0.8),
            A.RandomGamma(gamma_limit=(65, 145), p=0.4),
            A.HueSaturationValue(hue_shift_limit=9, sat_shift_limit=22,
                                 val_shift_limit=10, p=0.5),
            A.OneOf([
                A.MotionBlur(blur_limit=9),
                A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(0.4, 1.3)),
            ], p=0.35),
            A.OneOf([A.ISONoise(), A.GaussNoise(var_limit=(10.0, 90.0))], p=0.35),
            A.Downscale(scale_min=0.45, scale_max=0.85, p=0.18),
            A.RandomShadow(p=0.28),
            A.ImageCompression(quality_limit=(40, 95), p=0.45),
            A.CLAHE(p=0.12),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"],
                                 min_area=0.0, min_visibility=0.55, clip=True),
    )


def box_ok(b, nw: int, nh: int) -> bool:
    """Lọc box thoái hóa sau biến đổi: vẫn đủ to, tỉ lệ D/R hợp lý biển."""
    _, _, w, h = b
    if w < 0.02 or h < 0.02:                    # tối thiểu ~2% cạnh ảnh
        return False
    ar = w / max(h, 1e-6)
    return 0.35 <= ar <= 8.0 and w * h * nw * nh > 20 * 20


def augment_plate(plate_dir: Path, out_dir: Path, factor: int,
                  max_side: int, preview_n: int) -> dict:
    imgs = sorted(p for p in (plate_dir / "images").iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not imgs:
        return {"ok": 0, "skip": 0, "boxes": 0, "note": "Không có ảnh trong " + str(plate_dir)}

    out_img, out_lab = out_dir / "images", out_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    split = load_split(plate_dir)
    train_rows, val_rows, report = [], [], []
    pipeline = plate_compose()
    n_ok = n_skip = n_boxes_total = 0

    for src in imgs:
        stem = src.stem
        raw = plate_dir / "labels" / f"{stem}.txt"
        boxes = []
        if raw.exists():
            for ln in raw.read_text().splitlines():
                parts = ln.split()
                if len(parts) == 5:
                    _, cx, cy, w, h = parts
                    boxes.append((float(cx), float(cy), float(w), float(h)))
        if not boxes:
            report.append(f"{stem},NO-LABEL,0")
            continue

        img0 = downscale(Image.open(src).convert("RGB"), max_side)
        nw, nh = img0.size

        # ---- bản gốc thu nhỏ (dataset tự chứa) ----
        img0.save(out_img / f"{stem}.jpg", quality=90)
        (out_lab / f"{stem}.txt").write_text(
            "\n".join("0 %.6f %.6f %.6f %.6f" % b for b in boxes) + "\n")
        (train_rows if split_of(split, stem) == "train" else val_rows).append(f"images/{stem}.jpg")

        # ---- các bản tăng cường ----
        for k in range(factor):
            seed_for("plate", stem, k)
            res = pipeline(image=np.asarray(img0), bboxes=boxes,
                           class_labels=[0] * len(boxes))
            kept = [b for b in res["bboxes"] if box_ok(b, nw, nh)]
            if not kept:
                n_skip += 1
                report.append(f"{stem}_a{k:02d},SKIP,0")
                continue
            name = f"{stem}_a{k:02d}"
            Image.fromarray(res["image"]).save(out_img / f"{name}.jpg", quality=90)
            (out_lab / f"{name}.txt").write_text(
                "\n".join("0 %.6f %.6f %.6f %.6f" % tuple(np.clip(b, 0, 1)) for b in kept) + "\n")
            (train_rows if split_of(split, stem) == "train" else val_rows).append(f"images/{name}.jpg")
            n_ok += 1
            n_boxes_total += len(kept)

    (out_dir / "train.txt").write_text("\n".join(train_rows) + "\n")
    (out_dir / "val.txt").write_text("\n".join(val_rows) + "\n")
    (out_dir / "dataset.yaml").write_text(
        "path: .\ntrain: train.txt\nval: val.txt\nnc: 1\nnames:\n  - plate\n")
    (out_dir / "_report.csv").write_text(
        "sample,status,n_boxes\n" + "\n".join(report) + "\n")

    if preview_n:
        make_plate_preview(out_dir, train_rows + val_rows, preview_n)
    return {"ok": n_ok, "skip": n_skip, "boxes": n_boxes_total,
            "images": len(train_rows) + len(val_rows)}


def make_plate_preview(out_dir: Path, rows, n: int) -> None:
    """Contact-sheet: vẽ lại box (xanh) vài mẫu tăng cường để soi bằng mắt."""
    import random as _r
    _r.seed(7)
    picks = _r.sample(rows, min(n, len(rows)))
    tiles = []
    for rel in picks:
        p = out_dir / rel
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im)
        lf = out_dir / "labels" / (Path(rel).stem + ".txt")
        if lf.exists():
            for ln in lf.read_text().splitlines():
                _, cx, cy, w, h = (float(x) for x in ln.split())
                W, H = im.size
                dr.rectangle([(cx - w / 2) * W, (cy - h / 2) * H,
                              (cx + w / 2) * W, (cy + h / 2) * H],
                             outline=(60, 220, 90), width=max(2, W // 320))
        tiles.append(im)
    if not tiles:
        return
    tw = 380
    grid = (len(tiles) + 2) // 3
    th = None
    cells = []
    for t in tiles:
        f = tw / t.size[0]
        hh = int(t.size[1] * f)
        th = hh if th is None else max(th, hh)
        cells.append(t.resize((tw, hh)))
    canvas = Image.new("RGB", (tw * 3 + 8 * 4, th * grid + 8 * (grid + 1)), (24, 24, 28))
    for i, c in enumerate(cells):
        r, col = divmod(i, 3)
        canvas.paste(c, (8 + col * (tw + 8), 8 + r * (th + 8)))
    canvas.save(out_dir / "preview_montage.jpg", quality=88)


# --------------------------------------------------- pipeline CharNet ----
def char_compose() -> A.Compose:
    return A.Compose([
        A.Affine(scale=(0.86, 1.18), translate_percent=(-0.13, 0.13),
                 rotate=(-15, 15), shear=(-0.18, 0.18),
                 mode=cv2.BORDER_CONSTANT, cval=255, p=0.9),
        A.ElasticTransform(alpha=12, sigma=4, border_mode=cv2.BORDER_CONSTANT,
                           value=255, p=0.5),
        A.GaussianBlur(blur_limit=3, sigma_limit=(0.35, 1.0), p=0.3),
        A.GaussNoise(var_limit=(4.0, 40.0), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.25, p=0.5),
    ])


def morph_stroke(gray24: np.ndarray, rng: random.Random) -> np.ndarray:
    """Đậm/nhạt nét chữ: MinFilter ← nét đậm, MaxFilter ← nét nhạt (mực đen)."""
    if rng.random() > 0.45:
        return gray24
    im = Image.fromarray(gray24)
    im = im.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))
    return np.asarray(im)


def augment_ocr(ocr_dir: Path, out_dir: Path, factor: int, preview_n: int) -> dict:
    tsv = ocr_dir / "chars.tsv"
    if not tsv.exists():
        return {"ok": 0, "skip": 0, "note": "Không có " + str(tsv)}
    rows = []
    for ln in tsv.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2:
            rows.append(parts)

    out24 = out_dir / "chars24_a"
    out24.mkdir(parents=True, exist_ok=True)
    pipeline = char_compose()
    rng = random.Random(2601)
    n_ok = n_skip = 0
    aug_rows = []

    for cf, ch, *rest in rows:
        p = ocr_dir / "chars24" / cf
        if not p.exists():
            n_skip += 1
            continue
        g0 = np.asarray(Image.open(p).convert("L"))
        for k in range(factor):
            seed_for("char", cf, k)
            g3 = cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR)
            a = pipeline(image=g3)["image"]
            g = morph_stroke(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), rng)
            name = f"{Path(cf).stem}_a{k:02d}.png"
            Image.fromarray(g).save(out24 / name)
            aug_rows.append((name, ch, cf, k))
            n_ok += 1

    with open(out_dir / "chars_aug.tsv", "w") as f:
        for name, ch, cf, k in aug_rows:
            f.write(f"{name}\t{ch}\t{cf}\t{k}\n")
    # sao chép alphabet theo
    src_al = ocr_dir / "alphabet.json"
    if src_al.exists():
        shutil.copyfile(src_al, out_dir / "alphabet.json")

    if preview_n:
        make_char_preview(out24, aug_rows, ocr_dir, preview_n)
    return {"ok": n_ok, "skip": n_skip, "chars_out": len(aug_rows)}


def make_char_preview(out24: Path, rows, ocr_dir: Path, n: int):
    rg = random.Random(11)
    picks = rg.sample(rows, min(n, len(rows)))
    tiles = [Image.open(out24 / p[0]).convert("L").resize((72, 72), Image.NEAREST)
             for p in picks]
    if not tiles:
        return
    grid = (len(tiles) + 9) // 10
    cols = min(10, len(tiles))
    canvas = Image.new("L", (cols * 78 + 8, grid * 78 + 8), 60)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(t, (8 + c * 78, 8 + r * 78))
    canvas.convert("RGB").save(out24.parent / "preview_chars.jpg", quality=88)


# ------------------------------------------------ số-đo tổng hợp (synth) ----
def synth_plates(ocr_dir: Path, out_dir: Path, n: int, seed: int = 900) -> dict:
    """Ghép ký tự thật -> biển chuỗi mới hợp lệ (hệ 2 dòng của đồ án):
       dòng 1 = 1-2 số + 1 chữ, dòng 2 = 4-5 số. Nhãn chính xác 100%."""
    chars_dir = ocr_dir / "chars"
    tsv = ocr_dir / "chars.tsv"
    if not (chars_dir.is_dir() and tsv.exists()):
        return {"ok": 0, "note": "cần Data/OCR/chars/ — chưa có, bỏ qua synth"}
    pool = {}
    for ln in tsv.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2:
            ch, cf = parts[1].strip(), parts[0]
            if (chars_dir / cf).exists() and ch not in pool:
                pool[ch] = chars_dir / cf
    digits = [c for c in "0123456789" if c in pool]
    letters = [c for c in "ABCDEFGHKLMNPRSTUVXYZ" if c in pool]
    if not digits or not letters:
        return {"ok": 0, "note": "pool ký tự chưa đủ số + chữ"}

    plates_out = out_dir / "plates"
    plates_out.mkdir(parents=True, exist_ok=True)
    rg = random.Random(seed)
    rows = []
    for i in range(n):
        line1 = "".join(rg.choice(digits) for _ in range(rg.choice((1, 2)))) + rg.choice(letters)
        line2 = "".join(rg.choice(digits) for _ in range(rg.choice((4, 5))))
        text = (line1, line2)[rg.random() < 0.5]     # mỗi box 1 dòng (quy ước dataset)
        cells = [Image.open(pool[c]).convert("L") for c in text]
        ch_h = 64
        scaled = [c.resize((max(8, int(c.size[0] * ch_h / c.size[1])), ch_h), Image.LANCZOS)
                  for c in cells]
        gap = rg.randint(6, 16)
        W = sum(c.size[0] for c in scaled) + gap * (len(scaled) + 1)
        H = ch_h + 2 * rg.randint(12, 22)
        im = Image.new("L", (W, H), rg.randint(215, 252))
        # gradient sáng/tối ngang biển
        period, phase = rg.uniform(1, 3), rg.random() * 6
        amp = rg.uniform(4, 12)
        col = np.asarray(im).astype(np.float64)[0, :] + \
            np.sin(np.linspace(0, period * np.pi, W) + phase) * amp
        arr = np.clip(np.tile(col[None, :], (H, 1)), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="L")
        x = gap
        for c in scaled:
            y = (H - c.size[1]) // 2 + rg.randint(-2, 2)
            im.paste(c, (x, y))
            x += c.size[0] + gap
        if rg.random() < 0.6:                          # viền biển tối
            ImageDraw.Draw(im).rectangle([0, 0, W - 1, H - 1], outline=60, width=3)
        name = f"syn{i:05d}.png"
        im.save(plates_out / name)
        rows.append((name, text))
    with open(out_dir / "labels_aug.tsv", "w") as f:
        for name, text in rows:
            f.write(f"{name}\t{text}\n")
    return {"ok": n, "plate_chars": len(rows)}


# ---------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--plate", type=Path, default=Path("Data/Plate"))
    ap.add_argument("--ocr", type=Path, default=Path("Data/OCR"))
    ap.add_argument("--out", type=Path, default=Path("Data/Aug"))
    ap.add_argument("--factor", type=int, default=15,
                    help="số bản tăng cường cho MỖI ảnh phát hiện (10-20 theo yêu cầu)")
    ap.add_argument("--char-factor", type=int, default=25,
                    help="số bản tăng cường cho MỖI ô ký tự 24x24")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="thu nhỏ ảnh trước khi biến đổi (nhãn là tỉ lệ — an toàn)")
    ap.add_argument("--synth", type=int, default=0,
                    help="số chuỗi biển TỔNG HỢP từ ký tự thật (0 = tắt)")
    ap.add_argument("--preview", type=int, default=12, help="số mẫu chụp preview để soát")
    args = ap.parse_args()

    PROJECT = Path(__file__).resolve().parent
    sys.chdir(PROJECT)
    print("=" * 64)
    print("  TĂNG CƯỜNG DỮ LIỆU  —  PlateNet-T + CharNet-T")
    print("=" * 64)

    stats = {}
    if args.plate.exists() and (args.plate / "images").is_dir():
        print(f"[1/3] PlateNet  ×{args.factor} từ {args.plate} (max_side={args.max_side})")
        stats["plate"] = augment_plate(args.plate, args.out / "plate", args.factor,
                                       args.max_side, args.preview)
        print("      →", stats["plate"])
    else:
        print(f"[1/3] BỎ QUA — chưa có {args.plate}/images (chưa xuất / chưa nhãn?)")

    if args.ocr.exists():
        print(f"[2/3] CharNet   ×{args.char_factor} từ {args.ocr}")
        stats["ocr"] = augment_ocr(args.ocr, args.out / "ocr", args.char_factor, args.preview)
        print("      →", stats["ocr"])
        if args.synth:
            print(f"[2b] Synth biển hợp lệ: {args.synth} chuỗi")
            stats["synth"] = synth_plates(args.ocr, args.out / "ocr", args.synth)
            print("      →", stats["synth"])
    else:
        print(f"[2/3] BỎ QUA — chưa có {args.ocr}")

    print("-" * 64)
    print("  Ghi vào:", args.out.resolve())
    try:
        (args.out / "README.txt").write_text(
            "Dataset tăng cường — chạy lại bằng `python augment.py` (tái lập 100%:\n"
            "seed theo md5 mẫu). Bản gốc đã thu nhỏ kèm; train/val GIỮ NGUYÊN phân chia\n"
            "của dataset thật -> không rò rỉ val. KHÔNG lật ảnh (chữ bị gương).\n")
    except OSError:
        pass
    print("  XONG.")


if __name__ == "__main__":
    main()
