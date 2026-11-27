"""Tự kiểm tra bộ tăng cường dữ liệu & PlateOCR_CTC trên cảnh tổng hợp có đáp án biết trước.

Chạy hoàn toàn trong thư mục tạm (không đụng Data/ thật):
  cảnh tổng hợp -> (đường ống THẬT) DB -> datasync -> Data/Plate+OCR -> augment.run
rồi kiểm tra:
  1. HÌNH HỌC  box sau biến đổi trùng khít khối magenta đặt đúng tại box;
  2. SYNC      16 cảnh tổng hợp (gồm cả 1 dòng & 2 dòng) đi qua Labeling DB -> Data/;
  3. CTC       PlateOCR_CTC (160×48 -> 2×30×32 split = 60 bước): shape, CTCLoss hữu hạn,
               grad ≠ 0, fuse_bn() tương đương số học cho FPGA, decode roundtrip, plates_ctc.npz;
  4. AUGMENT   sinh 400 khung + 400 crop OCR 160×48;
  5. QA        nhãn trong khung, không rò rỉ fold, tái lập byte-by-byte, cổng đọc được;
  6. TẤT ĐỊNH  chạy 2 lần (4 vs 3 tiến trình) ra đúng từng giá trị;
  7. RÒ RỈ     fold test/val không bao giờ được dùng;
  8. RỖNG      fold rỗng bị từ chối.

Chạy: .venv/bin/python selftest.py [--keep]
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    SANDBOX = tempfile.mkdtemp(prefix="lpr_selftest_")
    os.environ["LPR_SANDBOX"] = SANDBOX
else:
    SANDBOX = os.environ.get("LPR_SANDBOX", "")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                                               # noqa: E402
import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402
from PIL import Image, ImageDraw, ImageFont              # noqa: E402

import common                                            # noqa: E402
import db                                                # noqa: E402
import datasync                                          # noqa: E402
import augment as A                                      # noqa: E402
import camera as C                                       # noqa: E402
import models as M                                       # noqa: E402

FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/System/Library/Fonts/Helvetica.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
LETTERS = "ACHKPXY"


def font(size):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default(size=size)


def rand_text(rng, kind):
    d = "".join(str(int(x)) for x in rng.integers(0, 10, 8))
    if kind == "1line":
        return [f"{d[:2]}{LETTERS[rng.integers(len(LETTERS))]}{d[2:7]}"]
    return [f"{d[:2]}{LETTERS[rng.integers(len(LETTERS))]}", d[2:7]]


def line_geom(text, size, f):
    gap = 0.20 * size
    w = sum((f.getbbox(ch)[2] - f.getbbox(ch)[0]) + gap for ch in text) - gap
    return w, f.getbbox("0")[3] - f.getbbox("0")[1]


def draw_line(draw, text, x, y, size, f):
    gap, cx, glyphs = 0.20 * size, x, []
    for ch in text:
        l, t, r, b = f.getbbox(ch)
        draw.text((cx - l, y - t), ch, font=f, fill=(15, 15, 15))
        glyphs.append((cx, cx + (r - l)))
        cx += (r - l) + gap
    h0 = f.getbbox("0")[3] - f.getbbox("0")[1]
    mx, my = 0.15 * size, 0.20 * h0
    box = (glyphs[0][0] - mx, y - my, glyphs[-1][1] + mx, y + h0 + my)
    bounds = [box[0]] + [(glyphs[i][1] + glyphs[i + 1][0]) / 2 for i in range(len(glyphs) - 1)] + [box[2]]
    return box, [(v - box[0]) / (box[2] - box[0]) for v in bounds]


def make_scene(path, seed, markers=False):
    rng = np.random.default_rng(seed)
    portrait = rng.random() < 0.5
    W, H = (1500, 2000) if portrait else (2000, 1500)
    small = rng.integers(25, 110, (H // 40, W // 40, 3), dtype=np.uint8)
    bg = Image.fromarray(small).resize((W, H), Image.BICUBIC)
    d = ImageDraw.Draw(bg)
    items, tries = [], 0
    n = int(rng.integers(1, 4))
    while len(items) < n and tries < 200:
        tries += 1
        kind = "1line" if rng.random() < 0.5 else "2line"
        size = int(rng.uniform(0.03, 0.065) * W)
        f = font(size)
        lines = rand_text(rng, kind)
        geo = [line_geom(t, size, f) for t in lines]
        pw = int(max(g[0] for g in geo) + 1.0 * size)
        lh = geo[0][1]
        ph = int(len(lines) * lh + (len(lines) - 1) * 0.55 * size + 1.0 * size)
        x0 = int(rng.uniform(0.04 * W, W - pw - 0.04 * W)); y0 = int(rng.uniform(0.04 * H, H - ph - 0.04 * H))
        new = (x0, y0, x0 + pw, y0 + ph)
        if any(C.rect_inter((new[0] - pw, new[1] - ph, new[2] + pw, new[3] + ph), it["plate"]) > 0 for it in items):
            continue
        if not markers:
            d.rectangle(new, fill=(246, 246, 242), outline=(30, 30, 30), width=max(2, size // 25))
        lbs = []
        for k, text in enumerate(lines):
            ly = y0 + 0.5 * size + k * (lh + 0.55 * size)
            lx = x0 + 0.5 * size + (max(g[0] for g in geo) - geo[k][0]) / 2
            scratch = ImageDraw.Draw(Image.new("RGB", (4, 4))) if markers else d
            box, bounds = draw_line(scratch, text, lx, ly, size, f)
            if markers:
                d.rectangle([round(box[0]), round(box[1]), round(box[2]) - 1, round(box[3]) - 1],
                            fill=(255, 0, 255))
            lbs.append({"text": text, "box": box, "splits": bounds})
        items.append({"plate": new, "lines": lbs})
    bg.save(path, "PNG" if markers else "JPEG", **({} if markers else {"quality": 95}))
    return W, H, items


def build_dataset(n_scenes=16):
    db.init_db()
    conn = db.connect()
    for i in range(n_scenes):
        fn = f"S{i:03d}.jpg"
        W, H, items = make_scene(db.RAW / fn, 1000 + i)
        cur = conn.execute("INSERT INTO images(filename,width,height,source,status,submitted_by,"
                           "submitted_at) VALUES(?,?,?,?,?,?,?)",
                           (fn, W, H, "test", "labeled", "selftest", "2026-11-01 00:00:00"))
        for it in items:
            for ln in it["lines"]:
                x0, y0, x1, y1 = ln["box"]
                conn.execute("INSERT INTO boxes(image_id,cx,cy,w,h,text,text_clean,splits,labeled_by)"
                             " VALUES(?,?,?,?,?,?,?,?,?)",
                             (cur.lastrowid, round((x0 + x1) / 2 / W, 5), round((y0 + y1) / 2 / H, 5),
                              round((x1 - x0) / W, 5), round((y1 - y0) / H, 5), ln["text"],
                              ln["text"], str([round(s, 4) for s in ln["splits"]]).replace("'", ""),
                              "selftest"))
    conn.commit()
    conn.close()
    return datasync.reconcile(full=True)


def magenta_bbox(frame, pred):
    x0, y0, x1, y1 = pred
    pad = 0.3 * max(x1 - x0, y1 - y0)
    X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    X1, Y1 = int(min(C.FRAME_W, x1 + pad)), int(min(C.FRAME_H, y1 + pad))
    sub = frame[Y0:Y1, X0:X1].astype(np.int16)
    m = ((sub[..., 2] - sub[..., 1] > 120) & (sub[..., 0] - sub[..., 1] > 120)).astype(np.uint8)
    ys, xs = np.nonzero(m)
    return None if len(xs) < 4 else (X0 + xs.min(), Y0 + ys.min(), X0 + xs.max() + 1, Y0 + ys.max() + 1)


def geometry_check(tmp: Path):
    ious = []
    for seed in range(14):
        p = tmp / f"m{seed}.png"
        W, H, items = make_scene(p, 500 + seed, markers=True)
        src = C.Source(p)
        rects = [C.rect_from_norm(((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H), W, H)
                 for it in items for b in [ln["box"] for ln in it["lines"]]]
        groups = C.group_rects(rects)
        for k in range(30):
            v = C.sample_view(C.make_rng("geo", seed, k), W, H, rects, groups)
            if v is None:
                continue
            frame = C.render_view(src, v, None, 0.0)
            for g in [g for g in groups if g[0] in v.kept]:
                u = C.rect_union([v.rects_frame[i] for i in g])
                wb = magenta_bbox(frame, u)
                ious.append(0.0 if wb is None else C.rect_iou(u, wb))
    return np.array(ious)


def ctc_model_check(out: Path) -> list[str]:
    errs = []
    z = np.load(out / "ocr" / "plates_ctc.npz")
    X, texts = z["x"], [str(t) for t in z["text"]]
    if len(X) != 400 or X.shape[1:] != (common.OCR_H, common.OCR_W) or X.dtype != np.uint8:
        errs.append(f"plates_ctc.npz sai shape/dtype: {X.shape} {X.dtype}")
        return errs
    net = M.PlateOCR_CTC()
    if M.n_params(net) != 171312:
        errs.append(f"số tham số PlateOCR_CTC={M.n_params(net)} != 171312")
    xb = M.ocr_preprocess(torch.from_numpy(X[:8]), aug=False)
    xb_aug = M.ocr_preprocess(torch.from_numpy(X[:8]), aug=True)
    if xb.shape != (8, 1, common.OCR_H, common.OCR_W) or xb_aug.shape != (8, 1, common.OCR_H, common.OCR_W):
        errs.append(f"ocr_preprocess sai shape: {tuple(xb.shape)} / {tuple(xb_aug.shape)}")
    logits = net(xb)
    if logits.shape != (common.OCR_T, 8, 32):
        errs.append(f"output shape={tuple(logits.shape)} != ({common.OCR_T}, 8, 32)")
    tgt, tlen = M.ctc_targets(texts[:8])
    loss = M.ctc_loss(logits, tgt, tlen)
    if not torch.isfinite(loss):
        errs.append(f"ctc_loss không hữu hạn: {loss}")
    loss.backward()
    gnorm = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    if gnorm <= 0:
        errs.append("gradient PlateOCR_CTC == 0")
    net.eval()
    fused = net.fuse_bn()
    if any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules()):
        errs.append("fuse_bn() vẫn còn BatchNorm2d")
    with torch.no_grad():
        ref_logits = net(xb)
        fused_logits = net.split_head_logits(fused(xb))
        max_diff = float((ref_logits - fused_logits).abs().max())
    if max_diff >= 1e-4:
        errs.append(f"fuse_bn() lệch số học: max_abs_diff={max_diff}")
    # Kiểm tra ctc_decode roundtrip
    fake = torch.full((common.OCR_T, 1, 32), -10.0)
    seq = [4, 4, 31, 7, 10, 31, 5, 5, 31]   # "47A5" (test lặp + blank)
    for t_i, cid in enumerate(seq):
        fake[t_i, 0, cid] = 10.0
    for t_i in range(len(seq), common.OCR_T):
        fake[t_i, 0, 31] = 10.0
    dec = M.ctc_decode(fake)[0]
    if dec != "47A5":
        errs.append(f"ctc_decode sai: {dec!r} != '47A5'")
    return errs


def content_digest(root: Path) -> str:
    h = hashlib.md5()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("_report.json", "README.txt") or p.name.startswith("preview_"):
            continue
        h.update(p.relative_to(root).as_posix().encode())
        if p.suffix == ".npz":
            z = np.load(p)
            for k in sorted(z.files):
                h.update(k.encode())
                h.update(np.ascontiguousarray(z[k]).tobytes())
        else:
            h.update(p.read_bytes())
    return h.hexdigest()


def main():
    keep = "--keep" in sys.argv
    problems = []
    try:
        print(f"[0] sandbox {SANDBOX}")
        tmp = Path(SANDBOX) / "geo"
        tmp.mkdir()
        ious = geometry_check(tmp)
        med, p5, frac = float(np.median(ious)), float(np.percentile(ious, 5)), float((ious >= 0.8).mean())
        print(f"[1] HÌNH HỌC: {len(ious)} biển, IoU box↔khối magenta thật: "
              f"median={med:.3f} p5={p5:.3f} ≥0.8: {frac:.1%}")
        if med < 0.93 or frac < 0.97:
            problems.append(f"hình học lệch: median={med:.3f} ≥0.8={frac:.3f}")

        rep0 = build_dataset()
        data = Path(SANDBOX) / "project" / "Data"
        plates = common.load_plate(data)
        ocr = common.load_ocr(data, plates)
        print(f"[2] sync: {len(plates)} ảnh, {len(ocr)} dòng biển, fold {sorted({p.fold for p in plates})}, "
              f"lỗi {len(rep0['errors'])}")
        assert len(plates) == 16 and ocr, "dataset test dựng không đủ"

        train_folds = [2, 3, 4]
        cfg = A.AugCfg(target=400, ocr_target=400)
        out = data / "Aug"
        rep = A.run(data, out, train_folds, cfg, workers=4, preview=12, overwrite=True)

        ctc_errs = ctc_model_check(out)
        print(f"[3] CTC (160×48 -> 2×30×32 = 60 bước, 171.312 params): {'OK' if not ctc_errs else ctc_errs}")
        problems += ctc_errs

        fr, oc = rep["frames"], rep["ocr"]
        print(f"[4] augment: {fr['written']} khung ({fr['negatives']} âm tính, {fr['severity_relaxed']:.1%} giảm độ nặng), "
              f"{oc['rois']} crop CTC 160×48 ({oc['severity_relaxed']:.1%} giảm độ nặng; {oc['failed']} bỏ), "
              f"{rep['seconds']}s")
        if rep["qa"]["problems"]:
            problems += rep["qa"]["problems"]
        if fr["written"] != 400 or oc["rois"] != 400:
            problems.append(f"không đủ số mẫu: khung {fr['written']}/400, crop {oc['rois']}/400")
        print("[5] cổng QA: nhãn trong khung, không rò rỉ fold, tái lập byte-by-byte — "
              + ("OK" if not rep["qa"]["problems"] else "CÓ VẤN ĐỀ"))

        out2 = data / "Aug2"
        A.run(data, out2, train_folds, A.AugCfg(target=400, ocr_target=400), workers=3, preview=0,
              overwrite=True)
        d1, d2 = content_digest(out), content_digest(out2)
        print(f"[6] TẤT ĐỊNH (2 lần chạy, 4 vs 3 tiến trình): {'GIỐNG HỆT' if d1 == d2 else 'KHÁC'} ({d1[:10]})")
        if d1 != d2:
            problems.append("chạy lại cùng seed ra kết quả khác")

        rows = [ln.split("\t") for ln in (out / "plate" / "manifest.tsv").read_text().splitlines()[1:]]
        used = {r[1] for r in rows}
        bad = [p.stem for p in plates if p.stem in used and p.fold not in train_folds]
        print(f"[7] ảnh nguồn đã dùng: {len(used)} — thuộc fold test/val: {len(bad)} (phải là 0)")
        if bad:
            problems.append(f"rò rỉ fold: {bad}")
        try:
            A.run(data, data / "Aug3", [9], A.AugCfg(target=10, ocr_target=10), 2, 0, True)
            problems.append("fold rỗng mà vẫn sinh dữ liệu")
        except SystemExit:
            print("[8] fold rỗng -> từ chối sinh dữ liệu (đúng)")
        if keep:
            print("   xem trước:", out / "preview_frames.jpg", out / "preview_rois.png")
    finally:
        if keep:
            print("giữ sandbox:", SANDBOX)
        else:
            shutil.rmtree(SANDBOX, ignore_errors=True)
    if problems:
        print("\n!!! SELFTEST THẤT BẠI:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\n=== SELFTEST PASS ===")


if __name__ == "__main__":
    main()
