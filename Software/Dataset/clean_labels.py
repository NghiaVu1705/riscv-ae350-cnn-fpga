#!/usr/bin/env python3
"""Làm sạch nhãn đã kiểm chứng trong labeling.db (idempotent).

- Sửa 15 nhãn gõ nhầm đã soi trực tiếp trên crop biển số.
- Đánh dấu bỏ qua ('skipped', reason='trùng') 3 ảnh trùng từng byte (335.jpg, 336.jpg, 385.jpg).
- Giữ nguyên toàn bộ box (cả biển 1 dòng và 2 dòng) cho kiến trúc PlateNet-T + PlateOCR_CTC.

Dùng:
    python clean_labels.py --dry-run
    python clean_labels.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "Labeling" / "data" / "labeling.db"

# (box_id, expected_filename, expected_old_clean, new_clean)
TYPO_FIXES = [
    (23, "9.jpg", "66C13345", "66C12345"),
    (90, "52.jpg", "58A85339", "59A85339"),
    (106, "68.jpg", "47A53368", "47A54468"),
    (110, "71.jpg", "48A54468", "47A54468"),
    (127, "84.jpg", "59A12345", "59B12345"),
    (177, "102.jpg", "49A54449", "47A54449"),
    (340, "155.jpg", "69A27468", "60A27468"),
    (349, "156.jpg", "69A27468", "60A27468"),
    (357, "160.jpg", "77B17995", "77B17895"),
    (364, "162.jpg", "81B56749", "81A56749"),
    (369, "166.jpg", "81A67849", "81A56749"),
    (440, "239.jpg", "49A92989", "48A92989"),
    (458, "257.jpg", "67A14644", "67D14644"),
    (748, "408.jpg", "51A54669", "51A54668"),
    (752, "409.jpg", "51A54669", "51A54668"),
]

DUPLICATE_FILES = ("335.jpg", "336.jpg", "385.jpg")


def clean_db(db_path: Path, dry_run: bool = False) -> dict:
    if not db_path.exists():
        raise FileNotFoundError(f"Không thấy DB: {db_path}")

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    box_updates = []
    box_already = []
    box_unexpected = []
    dup_updates = []
    dup_already = []

    try:
        for bid, fn, old_clean, new_clean in TYPO_FIXES:
            row = con.execute(
                "SELECT b.id, b.text, b.text_clean, i.filename "
                "FROM boxes b JOIN images i ON b.image_id = i.id WHERE b.id = ?",
                (bid,),
            ).fetchone()
            if row is None:
                box_unexpected.append(f"box_id={bid} ({fn}): không tồn tại")
                continue
            if row["filename"] != fn:
                box_unexpected.append(
                    f"box_id={bid}: filename={row['filename']} != {fn}"
                )
                continue
            cur_clean = row["text_clean"] or ""
            if cur_clean == new_clean and (row["text"] or "") == new_clean:
                box_already.append((bid, fn, new_clean))
            elif cur_clean == old_clean:
                box_updates.append((bid, fn, old_clean, new_clean))
                if not dry_run:
                    con.execute(
                        "UPDATE boxes SET text = ?, text_clean = ?, updated_at = ? WHERE id = ?",
                        (new_clean, new_clean, now, bid),
                    )
            else:
                box_unexpected.append(
                    f"box_id={bid} ({fn}): text_clean={cur_clean!r} (dự kiến {old_clean!r} hoặc {new_clean!r})"
                )

        for fn in DUPLICATE_FILES:
            row = con.execute(
                "SELECT id, filename, status, reason FROM images WHERE filename = ?",
                (fn,),
            ).fetchone()
            if row is None:
                box_unexpected.append(f"image {fn}: không tồn tại")
                continue
            if row["status"] == "skipped" and (row["reason"] or "") == "trùng":
                dup_already.append(fn)
            else:
                dup_updates.append((fn, row["status"], row["reason"]))
                if not dry_run:
                    con.execute(
                        "UPDATE images SET status = 'skipped', reason = 'trùng', "
                        "locked_by = NULL, locked_at = NULL WHERE id = ?",
                        (row["id"],),
                    )

        if box_unexpected:
            con.rollback()
            raise RuntimeError("Dữ liệu DB không khớp dự kiến:\n  - " + "\n  - ".join(box_unexpected))

        if not dry_run:
            con.commit()
    finally:
        con.close()

    return {
        "dry_run": dry_run,
        "box_updated": box_updates,
        "box_already_clean": box_already,
        "dup_skipped": dup_updates,
        "dup_already_skipped": dup_already,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        bak = args.db.with_name(args.db.name + ".bak_20261127")
        if not bak.exists():
            shutil.copy2(args.db, bak)
            print(f"[backup] {bak}")

    res = clean_db(args.db, dry_run=args.dry_run)
    prefix = "[DRY-RUN] " if args.dry_run else ""
    print(f"{prefix}Sửa typo: {len(res['box_updated'])} (đã sạch sẵn: {len(res['box_already_clean'])})")
    for bid, fn, old_c, new_c in res["box_updated"]:
        print(f"  box#{bid} ({fn}): {old_c} -> {new_c}")
    print(f"{prefix}Bỏ qua ảnh trùng: {len(res['dup_skipped'])} (đã bỏ qua sẵn: {len(res['dup_already_skipped'])})")
    for fn, st, rsn in res["dup_skipped"]:
        print(f"  {fn}: {st} -> skipped (trùng)")


if __name__ == "__main__":
    main()
