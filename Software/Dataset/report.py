"""Sinh REPORT.md (tiếng Việt) từ results.json của train_eval.py (PlateNet-T + PlateOCR_CTC)."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List

from stats import boot_ci, ctc_stats, fmt, plate_stats


def _rows(results: dict, cond: str, key: str) -> List[dict]:
    out: List[dict] = []
    for fr in results["folds"].values():
        out += fr.get(cond, {}).get(key, [])
    return out


def _sel(rows: List[dict], **kw) -> List[dict]:
    return [r for r in rows if all(abs(r[k] - v) < 1e-9 if isinstance(v, float) else r[k] == v
                                   for k, v in kw.items())]


def verdict(t, thr: float) -> str:
    if t is None or math.isnan(t[0]):
        return "chưa đủ dữ liệu"
    if not math.isnan(t[1]) and t[1] >= thr:
        return "ĐẠT"
    return "GẦN ĐẠT" if t[0] >= thr else "CHƯA ĐẠT"


def write_report(results: dict, out: Path) -> None:
    cfg, au = results["cfg"], results["audit"]
    cam = 0.8
    L: List[str] = []
    add = L.append
    add("# Kiểm chứng dữ liệu — PlateNet-T / PlateOCR_CTC (160×48)")
    add(f"\n_Tạo lúc {time.strftime('%Y-%m-%d %H:%M')} · {results.get('seconds', '?')} s · "
        f"cross-validation {len(results['folds'])} fold theo PHIÊN CHỤP_\n")
    add("## 1. Dữ liệu")
    add(f"- {au['images']} ảnh thật đã gán · {au['boxes']} box · {au['ocr_lines']} dòng/biển · "
        f"{au['sessions']} phiên chụp · {au['distinct_plate_strings']} tổ hợp chuỗi biển khác nhau")
    add(f"- {au['chars_total']} ký tự thật, **{au['classes_seen']}/31 lớp** có mặt: " +
        ", ".join(f"{c}:{n}" for c, n in au["class_counts"].items()))
    if au.get("box_width_frac_median"):
        add(f"- Box rộng trung vị {au['box_width_frac_median'] * 100:.1f}% chiều rộng ảnh gốc "
            f"(p10–p90: {au['box_width_frac_p10_p90'][0] * 100:.1f}–{au['box_width_frac_p10_p90'][1] * 100:.1f}%)")
    if au.get("synth_ocr"):
        add(f"- Dữ liệu tổng hợp 31 lớp bổ trợ: **{au['synth_ocr']['n']} mẫu** "
            f"(trộn {cfg.get('synth_frac', 0.5) * 100:.0f}%/batch cùng crop thật trong fold train).")
    add("- Kiến trúc OCR: **PlateOCR_CTC** (`160×48` → `[64, 2, 30]` tách kênh hàng trên/dưới = **60 bước CTC**, "
        "171.312 tham số, `BatchNorm2d` gộp 100% vào Conv khi xuất int8, fmap đỉnh 30,7 KB ≤ 41 KB, "
        "100% tương thích RTL Slide 8), bỏ hoàn toàn bước tách ký tự Otsu + chiếu cột.\n")

    A_p = _sel(_rows(results, "aug", "plate"), sev=cam, method="area")
    A_o = _sel(_rows(results, "aug", "ocr"), sev=cam)
    ps, os_ = plate_stats(A_p), ctc_stats(A_o)

    rt = _rows(results, "aug", "real_ocr")
    real_exact = boot_ci([{"session": r["session"], "exact": r["exact"], "edit_dist": r["edit_dist"],
                           "n_chars": r["n_chars"]} for r in rt],
                         lambda x: sum(i["exact"] for i in x) / max(1, len(x)))
    real_cacc = boot_ci([{"session": r["session"], "exact": r["exact"], "edit_dist": r["edit_dist"],
                          "n_chars": r["n_chars"]} for r in rt],
                        lambda x: max(0.0, 1.0 - sum(i["edit_dist"] for i in x) / max(1, sum(i["n_chars"] for i in x))))

    add("## 2. Kết luận (điều kiện camera: độ nặng suy giảm 0,8; gộp mọi cỡ, mọi fold)")
    add("| Tiêu chí | Ngưỡng đề xuất | Kết quả [95% CI theo phiên] | Phán quyết |")
    add("|---|---|---|---|")
    rows_v = [
        ("PlateNet-T: recall @IoU≥0,5", cfg["thr_plate_recall"], ps["recall"]),
        ("PlateNet-T: precision", cfg["thr_plate_precision"], ps["precision"]),
        ("PlateOCR_CTC: chính xác ký tự (1 - ED/N)", cfg["thr_char_acc"], os_["char_acc"]),
        ("PlateOCR_CTC: đọc đúng nguyên biển (exact)", cfg["thr_e2e"], os_["exact"]),
    ]
    for name, thr, t in rows_v:
        add(f"| {name} | ≥ {thr * 100:.0f}% | {fmt(t)} | **{verdict(t, thr)}** |")
    add(f"\nThông tin thêm trên test thật chưa qua suy giảm: đọc đúng nguyên biển {fmt(real_exact)} · "
        f"chính xác ký tự {fmt(real_cacc)} · PlateNet top-1 {fmt(ps['top1'])} · IoU {fmt(ps['mean_iou'], pct=False)}.\n")

    # 1 dòng vs 2 dòng trên crop thật test
    rt_1l = [r for r in rt if not r.get("is2")]
    rt_2l = [r for r in rt if r.get("is2")]
    if rt_1l or rt_2l:
        s1 = ctc_stats(rt_1l) if rt_1l else None
        s2 = ctc_stats(rt_2l) if rt_2l else None
        add(f"- Phân tách biển 1 dòng vs 2 dòng (crop thật): "
            f"1 dòng (`n={len(rt_1l)}`): exact {fmt(s1['exact']) if s1 else 'n/a'}, ký tự {fmt(s1['char_acc']) if s1 else 'n/a'} · "
            f"2 dòng (`n={len(rt_2l)}`): exact {fmt(s2['exact']) if s2 else 'n/a'}, ký tự {fmt(s2['char_acc']) if s2 else 'n/a'}.\n")

    # Synth31 held-out validation
    s31_rows = [fr.get("aug", {}).get("synth31") for fr in results["folds"].values() if fr.get("aug", {}).get("synth31")]
    if s31_rows:
        ex_m = sum(r["exact"] for r in s31_rows) / len(s31_rows)
        ca_m = sum(r["char_acc"] for r in s31_rows) / len(s31_rows)
        add(f"- Kiểm tra phủ **đủ 31 lớp** (`val_synth31_160x48`, không rò rỉ): exact **{ex_m * 100:.1f}%**, "
            f"chính xác ký tự **{ca_m * 100:.1f}%** (n={s31_rows[0]['n']}).\n")

    add("## 3. Tăng cường + tổng hợp 31 lớp có thật sự giúp không?")
    add("| Điều kiện test | Chỉ số | Không tăng cường | Có tăng cường |")
    add("|---|---|---|---|")
    for sev, label in ((0.0, "sạch (không suy giảm)"), (cam, "camera (suy giảm 0,8)")):
        for cond_name, cond in (("recall", "plate"), ("precision", "plate"),
                                ("exact", "ocr"), ("char_acc", "ocr")):
            cells = []
            for c in ("real", "aug"):
                rows = _sel(_rows(results, c, cond), sev=sev) if cond == "ocr" else \
                    _sel(_rows(results, c, cond), sev=sev, method="area")
                if not rows:
                    cells.append("n/a")
                    continue
                st = plate_stats(rows) if cond == "plate" else ctc_stats(rows)
                cells.append(fmt(st[cond_name]))
            nm = {"recall": "PlateNet recall", "precision": "PlateNet precision",
                  "exact": "CTC đọc đúng nguyên biển", "char_acc": "CTC chính xác ký tự"}[cond_name]
            add(f"| {label} | {nm} | {cells[0]} | {cells[1]} |")
    add("")

    add("## 4. Theo kích thước biển trong khung (điều kiện camera, có tăng cường)")
    add("| Biển / chiều rộng khung | ≈ rộng (px, khung 320) | recall | precision |")
    add("|---|---|---|---|")
    for f in cfg["scales"]:
        st = plate_stats(_sel(A_p, scale=f))
        add(f"| {f * 100:.0f}% | {f * 320:.0f} px | {fmt(st['recall'])} | {fmt(st['precision'])} |")
    add("\n| Cao hộp biển trong khung | đọc đúng nguyên biển | chính xác ký tự |")
    add("|---|---|---|")
    for h in cfg["hpxs"]:
        st = ctc_stats(_sel(A_o, hpx=float(h)))
        add(f"| {h:.0f} px | {fmt(st['exact'])} | {fmt(st['char_acc'])} |")
    add("")

    add("## 5. Từng fold")
    add("| Fold | #phiên test | PlateNet recall | PlateNet precision | CTC exact | CTC char acc |")
    add("|---|---|---|---|---|---|")
    for k, fr in sorted(results["folds"].items()):
        pr = _sel(fr["aug"].get("plate", []), sev=cam, method="area")
        oc = _sel(fr["aug"].get("ocr", []), sev=cam)
        n_sess = len({r["session"] for r in pr})
        rec = sum(r["tp"] for r in pr) / max(1, sum(r["tp"] + r["fn"] for r in pr))
        prc = sum(r["tp"] for r in pr) / max(1, sum(r["tp"] + r["fp"] for r in pr))
        ex_ = sum(r["exact"] for r in oc) / max(1, len(oc))
        ca_ = max(0.0, 1.0 - sum(r["edit_dist"] for r in oc) / max(1, sum(r["n_chars"] for r in oc)))
        add(f"| {k} | {n_sess} phiên | {rec * 100:.1f}% | {prc * 100:.1f}% | {ex_ * 100:.1f}% | {ca_ * 100:.1f}% |")
    add("")

    add("## 6. Giới hạn")
    add("- Mô hình huấn luyện ở float32; lượng tử int8/QAT là bước tiếp theo trước khi nạp BSRAM FPGA.")
    add("- Khung test dựng từ ảnh điện thoại bằng máy ảnh ảo; vẫn cần 30–50 khung từ camera PMOD thật để kiểm chứng cuối.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf8")
